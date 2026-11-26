import pathlib,json,uuid,urllib.request,time,concurrent.futures,re,torch
from safetensors.torch import save_file
torch.set_num_threads(4)
root=pathlib.Path("/mnt/p30007122/hidden_states/mooncake_rdma")
out=root/("v2-regression-"+uuid.uuid4().hex);out.mkdir()
def work(i):
 endpoint="chat/completions" if i%2 else "completions"
 text=uuid.uuid4().hex+" Explain RDMA and distributed inference. "+("A server transfers cached keys and values. "*(i*3+1))
 b=dict(model="/mnt/p30007122/models/DeepSeek-V2-Lite-Chat",max_tokens=16+(i%3)*16,temperature=0,ignore_eos=True)
 b.update({"messages":[{"role":"user","content":text}]} if i%2 else {"prompt":text})
 req=urllib.request.Request("http://localhost:8400/v1/"+endpoint,data=json.dumps(b).encode(),headers={"Content-Type":"application/json"})
 with urllib.request.urlopen(req,timeout=180) as f:
  data=json.load(f);tid=f.headers["X-PD-Transfer-ID"]
 reg=json.loads((root/"registry"/(tid+".json")).read_text())
 assert reg["status"]=="completed"
 return dict(index=i,endpoint=endpoint,response=data,registry=reg)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 results=list(pool.map(work,range(12)))
(out/"responses.json").write_text(json.dumps(results,indent=2))
wanted={r["registry"][k] for r in results for k in ("p_request_id","d_request_id")}
rows={rid:{} for rid in wanted};seen=set()
def read_meta(rid):
 for key in (rid,rid+"-0"):
  f=root/"meta"/(key+".json")
  if f.exists():return json.loads(f.read_text())
 raise FileNotFoundError(rid)
deadline=time.monotonic()+30
while True:
 for f in (root/"spool").glob("*/step_*/chunk.pt"):
  if str(f) in seen or not (f.parent/"READY").exists():continue
  seen.add(str(f));x=torch.load(f,weights_only=False,map_location="cpu");m=x["meta"]
  for j,rid in enumerate(m["row_request_ids"]):
   keys=[k for k in wanted if re.fullmatch(re.escape(k)+r"(?:-0)?(?:-[0-9a-f]{8})?",rid)]
   if not keys:continue
   assert len(keys)==1
   assert m["layers"]==[8,16,26],m
   rows[keys[0]][m["positions"][j]]=(m["input_ids"][j],torch.stack([h[j] for h in x["hidden_states"]]),m["run_id"])
 if all(len(rows[r["registry"]["d_request_id"]])>=r["response"]["usage"]["completion_tokens"] for r in results):break
 if time.monotonic()>deadline:break
 time.sleep(.25)
checks=[]
runids=set()
for r in results:
 reg=r["registry"];p=rows[reg["p_request_id"]];d=rows[reg["d_request_id"]]
 meta=read_meta(reg["d_request_id"])
 n=len(meta["prompt_token_ids"]);tokens=meta["prompt_token_ids"]+meta["output_token_ids"][:-1]
 merged=dict(p);merged.update(d);pos=sorted(merged)
 assert pos==list(range(len(tokens))),(r["index"],len(pos),len(tokens))
 assert sorted(p)==list(range(n))
 assert all(merged[k][0]==tokens[k] for k in pos)
 hs=torch.stack([merged[k][1] for k in pos]);assert torch.isfinite(hs).all()
 assert tuple(hs.shape[1:])==(3,2048) and hs.dtype==torch.bfloat16
 runids.update(v[2] for v in p.values());runids.update(v[2] for v in d.values())
 save_file(dict(hidden_states=hs,token_ids=torch.tensor(tokens),positions=torch.tensor(pos),loss_mask=torch.tensor([k>=n for k in pos])),str(out/f"request-{r['index']}.safetensors"),metadata={"layers":"8,16,26","transfer_id":reg["transfer_id"],"alignment":"input token hidden states; final sampled token excluded"})
 checks.append(dict(index=r["index"],endpoint=r["endpoint"],prompt_tokens=n,output_tokens=len(meta["output_token_ids"]),rows=len(pos),passed=True))
time.sleep(2)
stats=[]
for f in (root/"spool").glob("*/stats_*.json"):
 s=json.loads(f.read_text())
 if s["run_id"] in runids:
  assert s["reserved_bytes"]==0 and s["dropped"]==0 and s["capture_errors"]==0 and s["write_errors"]==0,s
  stats.append(s)
assert len(stats)==2,stats
report=dict(directory=str(out),requests=12,concurrency=4,checks=checks,stats=stats,passed=True)
(out/"report.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

