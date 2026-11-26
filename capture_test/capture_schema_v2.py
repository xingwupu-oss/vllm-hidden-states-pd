"""Strict schema v2 for a source-pinned, verified aux producer."""
import hashlib,importlib.metadata,json
from pathlib import Path
import torch

class CaptureContractError(ValueError):pass
PROFILE_PATH=Path(__file__).with_name("capture_profile_deepseek_v2_lite.json")

def profile():
    return json.loads(PROFILE_PATH.read_text())

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def build_contract(config,layers):
    p=profile();mc=config.model_config;pc=config.parallel_config
    hf=mc.hf_config
    if list(getattr(hf,"architectures",[]) or [])!=p["architectures"]:
        raise CaptureContractError("Unverified model architecture; capture disabled requires HS_CAPTURE_ENABLED=0")
    model_path=Path(mc.model).resolve()
    if str(model_path)!=p["model_path"] or sha(model_path/"config.json")!=p["config_sha256"]:
        raise CaptureContractError("Unverified checkpoint configuration")
    if sha(p["model_source_path"])!=p["model_source_sha256"]:
        raise CaptureContractError("Model source changed; capture profile must be revalidated")
    if importlib.metadata.version("vllm")!=p["vllm_version"]:
        raise CaptureContractError("vLLM version changed; capture profile must be revalidated")
    if not mc.enforce_eager or config.speculative_config is not None:
        raise CaptureContractError("Capture profile requires eager and no speculative decoding")
    for key in ("pipeline_parallel_size","data_parallel_size","decode_context_parallel_size","prefill_context_parallel_size"):
        if getattr(pc,key,1)!=1:raise CaptureContractError("Unverified parallel mode: "+key)
    for key in ("enable_expert_parallel","use_ubatching","use_sequence_parallel_moe"):
        if getattr(pc,key,False):raise CaptureContractError("Unverified execution mode: "+key)
    tp=pc.tensor_parallel_size
    if tp not in (1,4):raise CaptureContractError("Only verified TP=1/4 is allowed")
    if str(mc.dtype)!="torch.bfloat16":raise CaptureContractError("Only verified BF16 activation dtype allowed")
    layers=list(layers)
    if not layers or layers!=sorted(set(layers)) or any(type(i)!=int or not 1<=i<27 for i in layers):
        raise CaptureContractError("Layers must be increasing, unique, within 1..26")
    return dict(schema_version=2,profile_id=p["profile_id"],architectures=p["architectures"],
        model_path=p["model_path"],config_sha256=p["config_sha256"],
        model_source_sha256=p["model_source_sha256"],vllm_version=p["vllm_version"],
        hidden_size=2048,dtype="torch.bfloat16",layers=layers,tp_size=tp,pp_size=1,
        reduction_state="replicated",provenance="full_forward_scheduled_rows",
        execution_mode="eager_no_speculation",tensor_kind="aux",
        layer_semantics="decoder_layer_input_pre_norm_residual")

def validate_chunk(data):
    m=data["meta"];c=m.get("capture_contract")
    if not isinstance(c,dict) or c.get("schema_version")!=2:
        raise CaptureContractError("Missing schema v2 execution contract; legacy data cannot be upgraded by inference")
    p=profile()
    for key in ("profile_id","architectures","model_path","config_sha256","model_source_sha256","vllm_version"):
        if c.get(key)!=p[key]:raise CaptureContractError("Unverified producer identity: "+key)
    exact=dict(hidden_size=2048,dtype="torch.bfloat16",pp_size=1,reduction_state="replicated",
        provenance="full_forward_scheduled_rows",execution_mode="eager_no_speculation",
        tensor_kind="aux",layer_semantics="decoder_layer_input_pre_norm_residual")
    for key,value in exact.items():
        if c.get(key)!=value:raise CaptureContractError("Unsupported capture semantics: "+key)
    layers=c.get("layers")
    if not isinstance(layers,list) or not layers or layers!=sorted(set(layers)) or any(type(i)!=int or not 1<=i<27 for i in layers):
        raise CaptureContractError("Invalid layers")
    if m.get("layers")!=layers or m.get("tp_size")!=c.get("tp_size") or c.get("tp_size") not in (1,4):
        raise CaptureContractError("Layer/TP metadata mismatch")
    if m.get("tp_rank")!=0:raise CaptureContractError("Final samples require designated TP rank 0")
    rows=m.get("valid_rows")
    if type(rows)!=int or rows<1:raise CaptureContractError("Invalid row count")
    for key in ("positions","input_ids","row_request_ids"):
        if len(m.get(key,[]))!=rows:raise CaptureContractError("Metadata row count mismatch")
    hs=data["hidden_states"]
    if len(hs)!=len(layers):raise CaptureContractError("Layer tensor count mismatch")
    for x in hs:
        if tuple(x.shape)!=(rows,2048) or str(x.dtype)!=c["dtype"]:
            raise CaptureContractError("Hidden tensor shape/dtype mismatch")
    mask=data.get("computed_mask")
    if not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool or tuple(mask.shape)!=(rows,len(layers)):
        raise CaptureContractError("Explicit per-token per-layer computed_mask required")
    if not bool(mask.all()):raise CaptureContractError("Uncomputed positions cannot be published as a complete sample")
    return c
