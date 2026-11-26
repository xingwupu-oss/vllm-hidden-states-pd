import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["OMP_NUM_THREADS"]="1"
import ast,contextlib,hashlib,json,pathlib,sys,time,uuid
from types import SimpleNamespace
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
sys.path.insert(0,"/mnt/p30007122/tools/capture_test")
from capture_contract_v2_candidate import require_complete_capture,CaptureContractError
from pd_assembler_v2 import Assembler,atomic_json
from safetensors.torch import load_file

VLLM=pathlib.Path("/mnt/p30007122/tools/venv_kv/lib/python3.13/site-packages/vllm")
REPLAY=VLLM/"models/deepseek_v41/decoder_replay_layers.py"
GLM=VLLM/"models/deepseek_v32/nvidia/model.py"

def source_nodes():
    tree=ast.parse(REPLAY.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="DecoderReplayLayers")
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="_run")
    env={"torch":torch,"override_forward_context":lambda _:contextlib.nullcontext()}
    module=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),method],type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),str(REPLAY),"exec"),env)
    tree=ast.parse(GLM.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="DeepseekV32Model")
    method2=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="forward")
    append=next(n for n in ast.walk(method2) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=="append"
        and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=="aux_hidden_states")
    return env["_run"],append

def glm_rank(rank,world,output,init_file):
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method="file://"+init_file,rank=rank,world_size=world)
    try:
        _,append=source_nodes()
        partial=torch.tensor([[rank+1.,2*(rank+1.)]],dtype=torch.float32)
        residual=torch.tensor([[10.,20.]],dtype=torch.float32)
        env=dict(hidden_states=partial,residual=residual,aux_hidden_states=[])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[append],type_ignores=[])),str(GLM),"exec"),env)
        observed=env["aux_hidden_states"][0]
        reference=partial.clone()
        dist.all_reduce(reference)
        reference+=residual
        wrong_fix=observed.clone()
        dist.all_reduce(wrong_fix)
        corrected=partial.clone()
        dist.all_reduce(corrected)
        corrected+=residual
        assert not torch.equal(observed,reference)
        assert not torch.equal(wrong_fix,reference)
        assert torch.equal(corrected,reference)
        candidate=observed.unsqueeze(1)
        try:
            require_complete_capture(candidate,torch.ones((1,1),dtype=torch.bool),
                layer_ids=[10],reduction_state="tp_partial",tp_size=world,provenance="full_forward")
        except CaptureContractError:rejected=True
        else:raise AssertionError("partial tensor accepted")
        result=dict(rank=rank,partial=partial.tolist(),residual=residual.tolist(),native_aux=observed.tolist(),
            complete_reference=reference.tolist(),max_abs_error=float((observed-reference).abs().max()),
            naive_allreduce_aux=wrong_fix.tolist(),corrected=corrected.tolist(),contract_rejected_partial=rejected)
        pathlib.Path(output,f"glm-rank-{rank}.json").write_text(json.dumps(result,indent=2))
    finally:
        dist.destroy_process_group()

def fixture(root,p_aux):
    for name in ("registry","meta","spool/P","spool/D"):(root/name).mkdir(parents=True)
    tid="pd-replay";p="cmpl-1111111111111111";d="cmpl-2222222222222222"
    record=dict(transfer_id=tid,p_request_id=p,d_request_id=d,status="completed",created_at=time.time(),
        finished_at=time.time(),usage=dict(prompt_tokens=8,completion_tokens=2))
    atomic_json(root/"registry"/(tid+".json"),record)
    for source,rid,outputs in (("P",p,[20]),("D",d,[20,21])):
        atomic_json(root/"meta"/(rid+"-0.json"),dict(source=source,finished=True,
            prompt_token_ids=list(range(10,18)),output_token_ids=outputs))
        path=root/"spool"/source/"step_fixture";path.mkdir()
        positions=list(range(8)) if source=="P" else [7,8]
        tokens=list(range(10,18)) if source=="P" else [17,20]
        states=list(p_aux) if source=="P" else [torch.full((2,4),100.+j) for j in range(3)]
        meta=dict(source=source,run_id=source+"fixture",layers=[21,30,40],
            positions=positions,input_ids=tokens,row_request_ids=[rid+"-0-abcdef12"]*len(tokens))
        torch.save(dict(meta=meta,hidden_states=states),path/"chunk.pt");(path/"READY").touch()
    return tid

def main():
    torch.set_num_threads(2)
    root=pathlib.Path("/mnt/p30007122/hidden_states")/("target-risk-repro-"+uuid.uuid4().hex);root.mkdir()
    run,_=source_nodes()
    hidden=torch.arange(1,33,dtype=torch.float32).reshape(8,4)
    rows=torch.tensor([2,3,6,7]) # synthetic two-request trailing windows
    def layers(x,*states):return (x+1,x+2,x+3)
    obj=SimpleNamespace(replay_batch=SimpleNamespace(rows=rows,forward_context=None,run_graph=None,num_padded=None),
        run_layers=layers)
    aux=run(obj,hidden)
    full=torch.stack(layers(hidden),dim=1)
    captured=torch.stack(aux,dim=1)
    mask=torch.zeros((8,3),dtype=torch.bool);mask[rows]=True
    assert torch.isfinite(captured).all() and captured.shape==full.shape
    assert torch.equal(captured[rows],full[rows])
    assert bool((captured[[0,1,4,5]]==0).all())
    fixture_root=root/"legacy_assembler_fixture";tid=fixture(fixture_root,aux)
    service=Assembler(fixture_root);service.tick()
    status=json.loads((fixture_root/"assembly_status"/(tid+".json")).read_text())
    assert status["status"]=="completed",status
    saved=load_file(status["output_path"])["hidden_states"]
    assert bool((saved[[0,1,4,5]]==0).all())
    # Padded replay outputs retain exactly the requested rows.
    obj.replay_batch.num_padded=6
    assert all(torch.equal(a,b) for a,b in zip(aux,run(obj,hidden)))
    # Source's no-replay branch restores full coverage.
    obj.replay_batch=None
    assert torch.equal(torch.stack(run(obj,hidden),dim=1),full)
    try:
        require_complete_capture(captured,mask,layer_ids=[21,30,40],
            reduction_state="replicated",tp_size=4,provenance="execution_row_map")
    except CaptureContractError:rejected=True
    else:raise AssertionError("uncomputed rows accepted")
    # Real zeros are legal if execution provenance says they were computed.
    assert require_complete_capture(torch.zeros_like(full),torch.ones_like(mask),
        layer_ids=[21,30,40],reduction_state="replicated",tp_size=4,provenance="full_forward")
    assert require_complete_capture(full,torch.ones_like(mask),layer_ids=[21,30,40],
        reduction_state="replicated",tp_size=4,provenance="full_forward")
    mp.spawn(glm_rank,args=(4,str(root),str(root/"gloo-init")),nprocs=4,join=True)
    glm=[json.loads((root/f"glm-rank-{i}.json").read_text()) for i in range(4)]
    report=dict(directory=str(root),gpu_used=False,live_services_modified=False,
        deepseek=dict(source_method="DecoderReplayLayers._run extracted without modifying method body",
        fixture_tokens=8,computed_rows=rows.tolist(),uncomputed_rows=[0,1,4,5],
        existing_assembler_accepted_uncomputed_zeros=True,candidate_rejected_uncomputed_rows=rejected,
        genuine_computed_zeros_accepted=True,full_forward_control_passed=True,padded_replay_control_passed=True),
        glm=dict(execution="four CPU processes with real Gloo all_reduce; native aux append AST and synthetic partial tensors",
        ranks=glm,warning="Does not execute full GLM model, CUDA kernels or real checkpoint"),
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (REPLAY,GLM)},
        limits=["Synthetic inputs; not target checkpoint end-to-end validation.",
        "Replay execution context replaced with nullcontext; actual row gather/scatter code is unchanged.",
        "Candidate protocol guard is tested independently, not installed in live collector/assembler."],passed=True)
    atomic_json(root/"report.json",report)
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
