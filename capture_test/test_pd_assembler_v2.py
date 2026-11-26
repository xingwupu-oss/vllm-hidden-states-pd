import sys,pathlib,tempfile,json,time,torch,hashlib
sys.path.insert(0,"/mnt/p30007122/tools/capture_test")
from pd_assembler_v2 import Assembler,atomic_json
from safetensors.torch import load_file
torch.set_num_threads(2)
base=pathlib.Path(tempfile.mkdtemp(prefix="assembler-tests-",dir="/mnt/p30007122/hidden_states"))
def fixture(name,mode="ok"):
 root=base/name
 for folder in ("registry","meta","spool/P","spool/D"):(root/folder).mkdir(parents=True)
 rid="pd-"+name;p="cmpl-1111111111111111";d="cmpl-2222222222222222"
 rec=dict(transfer_id=rid,p_request_id=p,d_request_id=d,status="completed",created_at=time.time(),finished_at=time.time(),usage=dict(prompt_tokens=3,completion_tokens=3))
 atomic_json(root/"registry"/(rid+".json"),rec)
 for src,req,out in (("P",p,[20]),("D",d,[20,21,22])):
  atomic_json(root/"meta"/(req+"-0.json"),dict(source=src,finished=True,prompt_token_ids=[10,11,12],output_token_ids=out))
 for src,req,positions,tokens in (("P",p,[0,1,2],[10,11,12]),("D",d,[2,3,4],[12,20,21])):
  if src=="D" and mode=="missing":positions=positions[:-1];tokens=tokens[:-1]
  if src=="D" and mode=="token":tokens[-1]=999
  directory=root/"spool"/src/"step_test_0000";directory.mkdir()
  hs=[torch.ones(len(tokens),4,dtype=torch.bfloat16)*j for j in (1,2,3)]
  if src=="D" and mode=="nan":hs[0][0,0]=float("nan")
  meta=dict(source=src,run_id=src+"run",layers=[8,16,26],row_request_ids=[req+"-0-abcdef12"]*len(tokens),positions=positions,input_ids=tokens)
  torch.save(dict(meta=meta,hidden_states=hs),directory/"chunk.pt")
  if not(src=="D" and mode=="delay"):(directory/"READY").touch()
 return root,rid,rec
root,rid,rec=fixture("success");a=Assembler(root);a.tick()
status=json.loads((root/"assembly_status"/(rid+".json")).read_text());assert status["status"]=="completed",status
path=root/"assembled"/(rid+".safetensors");data=load_file(str(path))
assert data["token_ids"].tolist()==[10,11,12,20,21]
assert data["target_token_ids"].tolist()==[11,12,20,21,22]
assert data["target_loss_mask"].tolist()==[False,False,True,True,True]
assert data["loss_mask"].tolist()==[False,False,False,True,True]
before=(path.stat().st_mtime_ns,hashlib.sha256(path.read_bytes()).hexdigest())
Assembler(root).tick()
assert before==(path.stat().st_mtime_ns,hashlib.sha256(path.read_bytes()).hexdigest())
for mode in ("token","nan"):
 root,rid,rec=fixture(mode,mode);Assembler(root).tick()
 status=json.loads((root/"assembly_status"/(rid+".json")).read_text())
 assert status["status"]=="failed" and not list((root/"assembled").glob("*.safetensors")),(mode,status)
root,rid,rec=fixture("delay","delay");a=Assembler(root);a.tick()
assert json.loads((root/"assembly_status"/(rid+".json")).read_text())["status"]=="pending"
(root/"spool/D/step_test_0000/READY").touch();a.tick()
assert json.loads((root/"assembly_status"/(rid+".json")).read_text())["status"]=="completed"
root,rid,rec=fixture("missing","missing");a=Assembler(root);a.tick()
assert json.loads((root/"assembly_status"/(rid+".json")).read_text())["status"]=="pending"
rec["finished_at"]=time.time()-121;atomic_json(root/"registry"/(rid+".json"),rec);a.tick()
assert json.loads((root/"assembly_status"/(rid+".json")).read_text())["status"]=="failed"
assert not list((root/"assembled").glob("*.safetensors"))
report=dict(passed=True,cases=["complete assembly","training label alignment","restart idempotency","token mismatch rejection","NaN rejection","delayed writer readiness","missing position timeout"],directory=str(base))
atomic_json(base/"report.json",report);print(json.dumps(report,indent=2))

