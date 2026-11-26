"""Bounded asynchronous aux capture; no CUDA initialization at import."""
import os, json, queue, threading, time, bisect, uuid, logging, math
from pathlib import Path
import torch
LOG=logging.getLogger(__name__)

class AsyncAuxCapture:
    def __init__(self):
        self.source=os.environ.get("CAPTURE_SOURCE","D").upper()
        self.root=Path(os.environ.get("HS_CAPTURE_SPOOL","/mnt/p30007122/hidden_states/spool"))/self.source
        self.root.mkdir(parents=True,exist_ok=True)
        self.max_bytes=int(os.environ.get("HS_MAX_PINNED_BYTES","536870912"))
        self.slots=threading.BoundedSemaphore(int(os.environ.get("HS_CAPTURE_QUEUE_SIZE","128")))
        self.target_layers=[int(x) for x in os.environ.get("HS_TARGET_LAYERS","8,16,26").split(",")]
        self.run_id=uuid.uuid4().hex
        self.contract=None
        self.step=0
        self.stream=None
        self.lock=threading.Lock()
        self.q=queue.Queue()
        self.stats=dict(reserved_bytes=0,peak_reserved_bytes=0,submitted=0,written=0,dropped=0,capture_errors=0,write_errors=0)
        self.writer=threading.Thread(target=self._writer,daemon=True,name="hs-spool-writer")
        self.writer.start()

    def configure(self,contract):
        self.contract=json.loads(json.dumps(contract))
        self.target_layers=self.contract["layers"]

    def snapshot(self):
        with self.lock:return dict(self.stats,run_id=self.run_id,source=self.source)

    def _drop(self):
        with self.lock:self.stats["dropped"]+=1

    def capture(self,state,aux):
        reserved=False;total=0;sources=[];layers=[];launched=False
        try:
            batch=state.input_batch
            if not batch.req_ids or all(str(r).startswith(("_warmup_","req_")) or "warmup" in str(r) for r in batch.req_ids):return
            valid=(~batch.is_padding).nonzero(as_tuple=False).flatten()
            count=valid.numel()
            if not count or not aux:return
            tp_rank=0;tp_size=1
            if os.getenv("HS_CAPTURE_RANK0_ONLY")=="1":
                from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
                tp_rank=get_tensor_model_parallel_rank();tp_size=get_tensor_model_parallel_world_size()
                if tp_rank!=0:
                    if os.getenv("HS_TP_DIAG_ONCE")!="1" or self.snapshot()["submitted"]>0:return
                    self.root=Path(os.environ["HS_CAPTURE_SPOOL"])/"tp_diagnostic"/self.source/f"rank_{tp_rank}"
                    self.root.mkdir(parents=True,exist_ok=True)
            if len(aux)!=len(self.target_layers):raise ValueError("aux layer count differs from configured layer IDs")
            if self.contract is None:raise ValueError("Missing execution contract")
            if tp_size!=self.contract["tp_size"]:raise ValueError("TP mismatch")
            if any(x.ndim!=2 or x.shape[1]!=2048 or x.dtype!=torch.bfloat16 for x in aux):raise ValueError("Aux shape/dtype mismatch")
            total=sum(count*math.prod(x.shape[1:])*x.element_size() for x in aux)
            if not self.slots.acquire(blocking=False):
                self._drop();return
            with self.lock:
                if self.stats["reserved_bytes"]+total>self.max_bytes:
                    self.stats["dropped"]+=1
                    self.slots.release();return
                self.stats["reserved_bytes"]+=total
                self.stats["peak_reserved_bytes"]=max(self.stats["peak_reserved_bytes"],self.stats["reserved_bytes"])
            reserved=True
            valid_cpu=valid.cpu().tolist()
            starts=batch.query_start_loc.cpu().tolist()
            row_ids=[batch.req_ids[bisect.bisect_right(starts,int(row))-1] for row in valid_cpu]
            meta=dict(step=self.step,source=self.source,run_id=self.run_id,layers=self.target_layers,tp_rank=tp_rank,tp_size=tp_size,
                      request_ids=list(batch.req_ids),row_request_ids=row_ids,
                      positions=batch.positions.index_select(0,valid).cpu().tolist(),
                      input_ids=batch.input_ids.index_select(0,valid).cpu().tolist(),
                      valid_rows=count,created_at=time.time(),capture_contract=self.contract)
            self.step+=1
            # Snapshot on the inference stream before another forward can reuse aux.
            sources=[x.index_select(0,valid) for x in aux]
            layers=[torch.empty(y.shape,dtype=y.dtype,device="cpu",pin_memory=True) for y in sources]
            if self.stream is None:self.stream=torch.cuda.Stream(device=sources[0].device)
            self.stream.wait_stream(torch.cuda.current_stream(sources[0].device))
            with torch.cuda.stream(self.stream):
                for buf,y in zip(layers,sources):
                    launched=True
                    buf.copy_(y,non_blocking=True)
                    y.record_stream(self.stream)
                event=torch.cuda.Event()
                event.record(self.stream)
            # Queue is bounded by slots and byte reservation, including writer work.
            self.q.put_nowait((event,layers,sources,meta,total))
            with self.lock:self.stats["submitted"]+=1
            reserved=False
        except Exception:
            with self.lock:self.stats["capture_errors"]+=1
            LOG.exception("Hidden-state capture failed")
            if reserved:
                if launched:
                    # Keep both ends of any partial copy alive until its stream completes.
                    event=torch.cuda.Event();event.record(self.stream)
                    self.q.put_nowait((event,layers,sources,None,total))
                else:
                    with self.lock:self.stats["reserved_bytes"]-=total
                    self.slots.release()

    def _save(self,layers,meta):
        dest=self.root/f"step_{self.run_id}_{meta['step']:08d}"
        dest.mkdir(exist_ok=False)
        tmp=dest/"chunk.pt.tmp"
        torch.save(dict(hidden_states=layers,meta=meta,computed_mask=torch.ones((meta["valid_rows"],len(layers)),dtype=torch.bool)),tmp)
        os.replace(tmp,dest/"chunk.pt")
        (dest/"READY").touch()

    def _stats_file(self):
        try:
            target=self.root/f"stats_{self.run_id}.json"
            tmp=target.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.snapshot()))
            os.replace(tmp,target)
        except Exception:LOG.exception("Could not persist capture statistics")

    def _writer(self):
        while True:
            try:item=self.q.get(timeout=1)
            except queue.Empty:
                self._stats_file();continue
            event,layers,sources,meta,total=item
            try:
                event.synchronize()
                if meta is not None:
                    self._save(layers,meta)
                    with self.lock:self.stats["written"]+=1
            except Exception:
                with self.lock:self.stats["write_errors"]+=1
                LOG.exception("Hidden-state writer failed")
            finally:
                del item,event,layers,sources,meta
                with self.lock:self.stats["reserved_bytes"]-=total
                self.slots.release()
                self.q.task_done()
                self._stats_file()

capture_runtime=AsyncAuxCapture()

