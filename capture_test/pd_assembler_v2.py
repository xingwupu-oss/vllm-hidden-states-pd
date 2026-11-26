"""Strict, non-streaming, n=1 PD capture assembler. Retains raw spool."""
import argparse,fcntl,json,logging,os,re,time
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture_schema_v2 import validate_chunk,CaptureContractError
import torch
from safetensors.torch import save_file
LOG=logging.getLogger("pd-assembler")
class Pending(Exception):pass
class Invalid(Exception):pass

def atomic_json(path,data):
    tmp=path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    os.replace(tmp,path)

def api_id(worker_id):
    # Current vLLM engine appends an 8-hex nonce; completion sequence may add -0.
    return re.sub(r"-0$","",re.sub(r"-[0-9a-f]{8}$","",worker_id))

class Assembler:
    def __init__(self,root,timeout=120):
        self.root=Path(root);self.timeout=timeout
        self.output=self.root/"assembled";self.status=self.root/"assembly_status"
        self.output.mkdir(parents=True,exist_ok=True);self.status.mkdir(parents=True,exist_ok=True)
        self.seen=set();self.index=defaultdict(list)

    def scan(self):
        for f in (self.root/"spool").glob("*/step_*/chunk.pt"):
            if str(f) in self.seen or not (f.parent/"READY").exists():continue
            try:
                x=torch.load(f,map_location="cpu",weights_only=True)
                m=x["meta"];ids=m["row_request_ids"]
                if len(ids)!=len(m["positions"]) or len(ids)!=len(m["input_ids"]):
                    raise Invalid("chunk metadata length mismatch")
                for rid in set(ids):
                    self.index[(m["source"],api_id(rid))].append((f,rid))
                self.seen.add(str(f))
            except Exception:
                LOG.exception("Cannot index chunk %s",f)

    def metadata(self,rid,source):
        found=[]
        for key in (rid,rid+"-0"):
            path=self.root/"meta"/(key+".json")
            if path.exists():
                m=json.loads(path.read_text())
                if m.get("source")!=source:raise Invalid("API metadata source mismatch")
                if not m.get("finished"):raise Pending("API request not finished")
                found.append(m)
        if len(found)>1:raise Invalid("ambiguous API metadata")
        if not found:raise Pending("API metadata not ready: "+rid)
        return found[0]

    def collect(self,source,rid):
        entries=self.index[(source,rid)]
        if not entries:raise Pending("No completed chunks for "+source)
        worker_ids={w for _,w in entries}
        if len(worker_ids)!=1:raise Invalid("Multiple worker attempts share an API request ID")
        rows={};layer_ids=None;run_ids=set();files=set();contract=None
        for f,worker_id in entries:
            x=torch.load(f,map_location="cpu",weights_only=True);m=x["meta"]
            try:current=validate_chunk(x)
            except (CaptureContractError,KeyError,TypeError,ValueError) as exc:raise Invalid(str(exc)) from exc
            if contract is not None and current!=contract:raise Invalid("Contract changed within request")
            contract=current
            if "run_id" not in m:raise Invalid("Legacy spool has no verified layer/run metadata")
            if layer_ids is None:layer_ids=m["layers"]
            if m["layers"]!=layer_ids:raise Invalid("Layer IDs changed within request")
            hs=x["hidden_states"]
            if len(hs)!=len(layer_ids):raise Invalid("Layer count mismatch")
            for j,w in enumerate(m["row_request_ids"]):
                if w!=worker_id:continue
                pos=m["positions"][j];token=m["input_ids"][j]
                tensor=torch.stack([h[j] for h in hs])
                if pos in rows:
                    if rows[pos][0]!=token or not torch.equal(rows[pos][1],tensor):
                        raise Invalid("Conflicting duplicate position within "+source)
                rows[pos]=(token,tensor)
            run_ids.add(m["run_id"]);files.add(str(f))
        if len(run_ids)!=1:raise Invalid("Request spans multiple worker runs")
        return rows,layer_ids,run_ids,files,contract

    def assemble(self,record):
        rid=record["transfer_id"]
        pmeta=self.metadata(record["p_request_id"],"P")
        dmeta=self.metadata(record["d_request_id"],"D")
        prompt=dmeta["prompt_token_ids"];generated=dmeta["output_token_ids"]
        if pmeta["prompt_token_ids"]!=prompt:raise Invalid("P/D prompt tokens differ")
        if not prompt or not generated:raise Invalid("Empty prompt/output is unsupported")
        usage=record.get("usage") or {}
        if usage.get("prompt_tokens")!=len(prompt) or usage.get("completion_tokens")!=len(generated):
            raise Invalid("API token metadata disagrees with response usage")
        p,pl,pr,pf,pc=self.collect("P",record["p_request_id"])
        d,dl,dr,df,dc=self.collect("D",record["d_request_id"])
        if pc!=dc:raise Invalid("P/D contracts differ")
        if pl!=dl or len(set(pl))!=len(pl):raise Invalid("P/D layer IDs differ or repeat")
        n=len(prompt);sequence=prompt+generated;count=len(sequence)-1
        expected_p=set(range(n));expected_d=set(range(n-1,count))
        if set(p)-expected_p or set(d)-expected_d:raise Invalid("Unexpected P/D token positions")
        if set(p)!=expected_p or set(d)!=expected_d:
            raise Pending(f"Missing positions: P={len(expected_p-set(p))}, D={len(expected_d-set(d))}")
        reference=p[0][1]
        for source,rows in (("P",p),("D",d)):
            for pos,(tok,hs) in rows.items():
                if tok!=sequence[pos]:raise Invalid(f"{source} token mismatch at {pos}")
                if hs.ndim!=2 or not torch.isfinite(hs).all():raise Invalid("Invalid hidden state shape/value")
                if hs.shape!=reference.shape or hs.dtype!=reference.dtype:raise Invalid("Inconsistent row shape/dtype")
        if p[n-1][1].shape!=d[n-1][1].shape or p[n-1][1].dtype!=d[n-1][1].dtype:
            raise Invalid("P/D tensor shape/dtype mismatch")
        # D owns the recomputed final prompt position; not a claim of higher accuracy.
        merged=dict(p);merged.update(d)
        hidden=torch.stack([merged[k][1] for k in range(count)]).contiguous()
        pos=torch.arange(count,dtype=torch.int64)
        tensors={
            "computed_mask":torch.ones((count,len(pl)),dtype=torch.bool),
            "hidden_states":hidden,
            "token_ids":torch.tensor(sequence[:-1],dtype=torch.int64),
            "positions":pos,
            "loss_mask":pos>=n,
            "target_token_ids":torch.tensor(sequence[1:],dtype=torch.int64),
            "target_loss_mask":pos+1>=n,
            "layer_ids":torch.tensor(pl,dtype=torch.int64),
        }
        alignment="hidden_states[i] corresponds to input token_ids[i]; target_token_ids[i] is next token; final sampled token has no hidden state"
        dest=self.output/(rid+".safetensors");tmp=dest.with_suffix(".safetensors.tmp")
        save_file(tensors,str(tmp),metadata={"schema_version":"2","capture_contract":json.dumps(pc),"transfer_id":rid,
            "p_request_id":record["p_request_id"],"d_request_id":record["d_request_id"],
            "layers":json.dumps(pl),"alignment":alignment,"overlap_policy":"D owns final prompt token",
            "layer_semantics":pc["layer_semantics"]})
        os.replace(tmp,dest)
        return dict(status="completed",schema_version=2,capture_contract=pc,transfer_id=rid,output_path=str(dest),
                    rows=count,prompt_tokens=n,output_tokens=len(generated),layers=pl,
                    shape=list(hidden.shape),dtype=str(hidden.dtype),alignment=alignment,
                    p_request_id=record["p_request_id"],d_request_id=record["d_request_id"],
                    p_run_ids=sorted(pr),d_run_ids=sorted(dr),source_files=sorted(pf|df),
                    raw_spool_retained=True,finished_at=time.time())

    def tick(self):
        self.scan()
        for f in (self.root/"registry").glob("pd-*.json"):
            rid=f.stem;status_path=self.status/(rid+".json")
            if status_path.exists():
                prev=json.loads(status_path.read_text())
                if prev.get("status") in ("completed","failed","skipped"):continue
            record={}
            try:
                record=json.loads(f.read_text())
                if record.get("transfer_id")!=rid:raise Invalid("Registry ID mismatch")
                if record["status"]!="completed":
                    if record["status"] in ("started","prefill_done") and time.time()-record["created_at"]<300:continue
                    raise Invalid("Inference did not complete: "+record["status"])
                if record.get("capture_enabled",True) is False:
                    atomic_json(status_path,dict(status="skipped",transfer_id=rid,reason="capture disabled",updated_at=time.time()))
                    continue
                result=self.assemble(record)
                atomic_json(status_path,result)
                LOG.info("Completed %s rows=%s",rid,result["rows"])
            except Pending as exc:
                age=time.time()-record.get("finished_at",record.get("created_at",time.time()))
                state="failed" if age>self.timeout else "pending"
                atomic_json(status_path,dict(status=state,transfer_id=rid,reason=str(exc),updated_at=time.time()))
            except Invalid as exc:
                atomic_json(status_path,dict(status="failed",transfer_id=rid,reason=str(exc),updated_at=time.time()))
                LOG.warning("Rejected %s: %s",rid,exc)
            except Exception as exc:
                # Retry infrastructure failures, preserve spool; do not publish success.
                LOG.exception("Assembler error for %s",rid)
                age=time.time()-record.get("finished_at",record.get("created_at",time.time()))
                atomic_json(status_path,dict(status="failed" if age>self.timeout else "pending",transfer_id=rid,reason="assembler_error: "+str(exc),updated_at=time.time()))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",default="/mnt/p30007122/hidden_states/mooncake_rdma")
    parser.add_argument("--timeout",type=float,default=120)
    parser.add_argument("--once",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    service=Assembler(args.root,args.timeout)
    lock=open(service.root/"assembler.lock","a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        service.tick()
        if args.once:break
        time.sleep(.5)
if __name__=="__main__":main()

