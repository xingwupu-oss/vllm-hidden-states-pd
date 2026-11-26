import pathlib,json,time,uuid,threading,subprocess,urllib.request,concurrent.futures,torch
from safetensors.torch import load_file
from safetensors import safe_open
from capture_schema_v2 import validate_chunk
torch.set_num_threads(4)
base=pathlib.Path("/mnt/p30007122/hidden_states/mooncake_rdma")
out=base/("tp4-concurrent-"+uuid.uuid4().hex);out.mkdir()
seed=json.loads((base/"meta/cmpl-9217a4b3a6c19b6a-0.json").read_text())["prompt_token_ids"]
def metrics():
 return {str(p):urllib.request.urlopen(f"http://localhost:{p}/metrics").read().decode() for p in (8300,8301)}
before=metrics();samples=[];stop=threading.Event()
def monitor():
 while not stop.is_set():
  raw=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
  samples.append(dict(time=time.time(),gpus=[list(map(int,l.split(","))) for l in raw.strip().splitlines()]))
  stop.wait(.25)
thread=threading.Thread(target=monitor);thread.start()
def work(i):
 n=(128,1024,3072)[i%3];m=64 if i%2==0 else 128
 body=dict(model="/mnt/p30007122/models/DeepSeek-V2-Lite-Chat",prompt=(seed*100)[:n],max_tokens=m,temperature=0,ignore_eos=True)
 req=urllib.request.Request("http://localhost:8400/v1/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
 t=time.monotonic()
 with urllib.request.urlopen(req,timeout=180) as f:r=json.load(f);tid=f.headers["X-PD-Transfer-ID"]
 assert r["usage"]["prompt_tokens"]==n and r["usage"]["completion_tokens"]==m
 return dict(index=i,transfer_id=tid,prompt_tokens=n,output_tokens=m,latency_seconds=time.monotonic()-t)
try:
 t=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(work,range(24)))
 elapsed=time.monotonic()-t
finally:stop.set();thread.join()
(out/"responses.json").write_text(json.dumps(results,indent=2));(out/"gpu_samples.json").write_text(json.dumps(samples))
deadline=time.monotonic()+120;runs=set();chunks=[]
for r in results:
 while True:
  with urllib.request.urlopen("http://localhost:8400/v1/capture/"+r["transfer_id"]) as f:s=json.load(f)
  if s["status"]=="completed":break
  assert s["status"]!="failed",s
  assert time.monotonic()<deadline,s
  time.sleep(.3)
 n=r["prompt_tokens"];m=r["output_tokens"]
 data=load_file(s["output_path"])
 assert s["schema_version"]==2
 assert data["computed_mask"].shape==(n+m-1,3) and bool(data["computed_mask"].all())
 with safe_open(s["output_path"],framework="pt") as sf:assert sf.metadata()["schema_version"]=="2"
 assert data["hidden_states"].shape==(n+m-1,3,2048)
 assert data["hidden_states"].dtype==torch.bfloat16
 assert torch.isfinite(data["hidden_states"]).all()
 assert data["positions"].tolist()==list(range(n+m-1))
 assert data["layer_ids"].tolist()==[8,16,26]
 assert data["target_loss_mask"].sum()==m
 key=s["d_request_id"]
 meta=json.loads(next((base/"meta"/(key+suffix+".json")).read_text() for suffix in ("","-0") if (base/"meta"/(key+suffix+".json")).exists()))
 seq=meta["prompt_token_ids"]+meta["output_token_ids"]
 assert data["token_ids"].tolist()==seq[:-1] and data["target_token_ids"].tolist()==seq[1:]
 for path in s["source_files"]:
  x=torch.load(path,map_location="cpu",weights_only=True)
  validate_chunk(x)
  assert x["meta"]["tp_size"]==4 and x["meta"]["tp_rank"]==0,x["meta"]
 runs.update(s["p_run_ids"]);runs.update(s["d_run_ids"])
 chunks.append(sum("/spool/P/" in f for f in s["source_files"]))
 r["p_chunks"]=chunks[-1]
time.sleep(2)
after=metrics()
def counter(raw,key):
 return sum(float(l.rsplit(" ",1)[1]) for l in raw.splitlines() if l.startswith(key+"{"))
keys=("vllm:mooncake_bytes_transferred_sum","vllm:mooncake_num_failed_transfers_total","vllm:mooncake_num_failed_recvs_total")
delta={p:{k:counter(after[p],k)-counter(before[p],k) for k in keys} for p in before}
assert delta["8300"][keys[0]]>0
assert all(d[keys[1]]==0 and d[keys[2]]==0 for d in delta.values())
stats=[]
for f in (base/"spool").glob("*/stats_*.json"):
 s=json.loads(f.read_text())
 if s["run_id"] in runs:
  assert all(s[k]==0 for k in ("dropped","capture_errors","write_errors","reserved_bytes")),s
  stats.append(s)
assert len(stats)==2
gpu={str(i):dict(peak_memory_mib=max(g[1] for s in samples for g in s["gpus"] if g[0]==i),peak_utilization_percent=max(g[2] for s in samples for g in s["gpus"] if g[0]==i)) for i in range(8)}
report=dict(directory=str(out),requests=24,concurrency=8,elapsed_inference_seconds=elapsed,all_assembled=True,rank0_only=True,p_multichunk_requests=sum(c>1 for c in chunks),gpu=gpu,metrics_delta=delta,capture_stats=stats,passed=True)
(out/"report.json").write_text(json.dumps(report,indent=2))
(out/"metrics.json").write_text(json.dumps(dict(before=before,after=after)))
(out/"responses.json").write_text(json.dumps(results,indent=2))
print(json.dumps(report,indent=2))

