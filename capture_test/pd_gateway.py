"""Experimental DeepSeek PD gateway. Backend services own native request IDs."""
import asyncio,json,os,time,uuid,re
from pathlib import Path
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI,Request,HTTPException
from fastapi.responses import JSONResponse,Response

P=os.getenv("PD_PREFILL_URL","http://127.0.0.1:8300")
D=os.getenv("PD_DECODE_URL","http://127.0.0.1:8301")
BOOT=os.getenv("PD_BOOTSTRAP_URL","http://127.0.0.1:18999")
ENGINE=os.getenv("PD_PREFILL_ENGINE","ds-mooncake-P")
ROOT=Path(os.getenv("PD_REGISTRY_DIR","/mnt/p30007122/hidden_states/mooncake_rdma/registry"))
ROOT.mkdir(parents=True,exist_ok=True)

@asynccontextmanager
async def lifespan(app):
 app.state.client=httpx.AsyncClient(timeout=httpx.Timeout(180,connect=10),trust_env=False)
 app.state.slots=asyncio.Semaphore(int(os.getenv("PD_GATEWAY_CONCURRENCY","4")))
 yield
 await app.state.client.aclose()
app=FastAPI(lifespan=lifespan)

@app.get("/health")
async def health():
 rs=await asyncio.gather(*(app.state.client.get(u+"/health") for u in (P,D)),return_exceptions=True)
 ok=all(isinstance(r,httpx.Response) and r.status_code==200 for r in rs)
 return JSONResponse({"status":"ok" if ok else "unavailable","prefill":P,"decode":D,"transport":"rdma","capture_enabled":os.getenv("HS_CAPTURE_ENABLED","1")!="0"},status_code=200 if ok else 503)

@app.get("/v1/models")
async def models():
 r=await app.state.client.get(D+"/v1/models")
 return JSONResponse(r.json(),status_code=r.status_code)

async def generate(request,endpoint):
 body=await request.json()
 if not isinstance(body,dict):raise HTTPException(400,"JSON object required")
 if body.get("stream"):raise HTTPException(400,"Experimental PD gateway currently supports stream=false only")
 if body.get("n",1)!=1 or body.get("best_of",1)!=1:raise HTTPException(400,"Only n=1 and best_of=1 are supported")
 if "kv_transfer_params" in body:raise HTTPException(400,"kv_transfer_params is managed by this gateway")
 if endpoint=="completions":
  prompt=body.get("prompt")
  if isinstance(prompt,list) and (not prompt or not all(isinstance(v,int) for v in prompt)):
   raise HTTPException(400,"Only a single text prompt or token ID sequence is supported")
 # One transfer ID for connector routing. P and D retain vLLM-generated native IDs.
 transfer_id="pd-"+uuid.uuid4().hex
 # Unique salt prevents local prefix hits from omitting prompt hidden states.
 body=dict(body)
 if "cache_salt" not in body:body["cache_salt"]=transfer_id
 record={"transfer_id":transfer_id,"created_at":time.time(),"endpoint":endpoint,"status":"started",
         "capture_enabled":os.getenv("HS_CAPTURE_ENABLED","1")!="0","client_request_id":body.get("request_id"),"capture_cache_policy":"per_request" if body["cache_salt"]==transfer_id else "caller_supplied"}
 async def persist():
  def write():
   tmp=ROOT/(transfer_id+".json.tmp")
   tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2))
   os.replace(tmp,ROOT/(transfer_id+".json"))
  await asyncio.to_thread(write)
 try:
  await persist()
  async with app.state.slots:
   pre=dict(body)
   # A prefill only needs one sampled token; D returns the full continuation.
   pre.pop("request_id",None)
   pre.pop("max_completion_tokens",None)
   pre.pop("min_tokens",None)
   pre.pop("stream_options",None)
   pre.update(max_tokens=1,stream=False,kv_transfer_params={"do_remote_decode":True,"transfer_id":transfer_id})
   pr=await app.state.client.post(P+"/v1/"+endpoint,json=pre)
   if pr.status_code!=200:
    record.update(status="prefill_error",upstream_status=pr.status_code,error=pr.text[:4000]);await persist()
    return JSONResponse({"error":{"message":"Prefill failed","detail":pr.text},"transfer_id":transfer_id},status_code=pr.status_code)
   pj=pr.json();record["p_request_id"]=pj["id"];record["status"]="prefill_done";await persist()
   dec=dict(body)
   dec["kv_transfer_params"]={"do_remote_prefill":True,"transfer_id":transfer_id,"remote_engine_id":ENGINE,"remote_bootstrap_addr":BOOT}
   dr=await app.state.client.post(D+"/v1/"+endpoint,json=dec)
   if dr.status_code!=200:
    record.update(status="decode_error",upstream_status=dr.status_code,error=dr.text[:4000]);await persist()
    return JSONResponse({"error":{"message":"Decode failed","detail":dr.text},"transfer_id":transfer_id},status_code=dr.status_code)
   dj=dr.json()
   record.update(status="completed",d_request_id=dj["id"],usage=dj.get("usage"),finished_at=time.time())
   await persist()
   return JSONResponse(dj,headers={"X-PD-Transfer-ID":transfer_id,"X-Prefill-Request-ID":pj["id"],"X-Decode-Request-ID":dj["id"]})
 except httpx.RequestError as exc:
  record.update(status="transport_error",error=str(exc));await persist()
  raise HTTPException(502,"P/D upstream connection failed") from exc
 except asyncio.CancelledError:
  record.update(status="client_cancelled",finished_at=time.time());await persist()
  raise

async def generate_until_disconnect(request,endpoint):
 # Drain/cache the request body before watching the ASGI receive channel.
 await request.body()
 async def watch():
  while not await request.is_disconnected():
   await asyncio.sleep(.05)
 operation=asyncio.create_task(generate(request,endpoint))
 watcher=asyncio.create_task(watch())
 try:
  done,_=await asyncio.wait((operation,watcher),return_when=asyncio.FIRST_COMPLETED)
  if operation in done:return await operation
  operation.cancel()
  await asyncio.gather(operation,return_exceptions=True)
  return Response(status_code=499)
 finally:
  watcher.cancel()
  if not operation.done():operation.cancel()
  await asyncio.gather(operation,watcher,return_exceptions=True)

@app.post("/v1/completions")
async def completions(request:Request):return await generate_until_disconnect(request,"completions")
@app.post("/v1/chat/completions")
async def chat(request:Request):return await generate_until_disconnect(request,"chat/completions")


@app.get("/v1/capture/{transfer_id}")
async def capture_status(transfer_id:str):
 if not re.fullmatch(r"pd-[0-9a-f]{32}",transfer_id):raise HTTPException(404,"Unknown capture")
 path=ROOT.parent/"assembly_status"/(transfer_id+".json")
 if path.exists():
  return await asyncio.to_thread(lambda:json.loads(path.read_text()))
 reg=ROOT/(transfer_id+".json")
 if not reg.exists():raise HTTPException(404,"Unknown capture")
 record=await asyncio.to_thread(lambda:json.loads(reg.read_text()))
 return {"transfer_id":transfer_id,"status":"pending","inference_status":record["status"]}
