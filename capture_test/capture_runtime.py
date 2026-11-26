import os, json, queue, threading, time, bisect
from pathlib import Path
import torch

class AsyncAuxCapture:
    def __init__(self):
        self.source=os.environ.get('CAPTURE_SOURCE','D').upper()
        self.root=Path(os.environ.get('HS_CAPTURE_SPOOL','/mnt/p30007122/hidden_states/spool')) / self.source
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes=int(os.environ.get('HS_MAX_PINNED_BYTES','536870912'))
        self.queued_bytes=0
        self.lock=threading.Lock()
        self.q=queue.Queue(maxsize=int(os.environ.get('HS_CAPTURE_QUEUE_SIZE','128')))
        self.step=0
        self.stream=torch.cuda.Stream() if torch.cuda.is_available() else None
        self.writer=threading.Thread(target=self._writer,daemon=True,name='hs-spool-writer')
        self.writer.start()
        self.dropped=0
    def capture(self, state, aux):
        try:
            batch=state.input_batch
            if batch.req_ids and all(str(r).startswith(('_warmup_', 'req_')) or 'warmup' in str(r) for r in batch.req_ids):
                return
            valid=(~batch.is_padding).nonzero(as_tuple=False).flatten()
            if valid.numel()==0: return
            valid_cpu=valid.detach().cpu().tolist()
            starts=batch.query_start_loc.detach().cpu().tolist()
            row_request_ids=[batch.req_ids[max(0,bisect.bisect_right(starts,int(r))-1)] for r in valid_cpu]
            layers=[]; total=0
            for x in aux:
                y=x.index_select(0, valid)
                buf=torch.empty(y.shape, dtype=y.dtype, device='cpu', pin_memory=True)
                if self.stream is not None:
                    cur=torch.cuda.current_stream()
                    self.stream.wait_stream(cur)
                    with torch.cuda.stream(self.stream):
                        buf.copy_(y, non_blocking=True)
                    event=torch.cuda.Event(); event.record(self.stream)
                else:
                    buf.copy_(y); event=None
                layers.append(buf); total += buf.numel()*buf.element_size()
            with self.lock:
                if self.queued_bytes+total > self.max_bytes:
                    self.dropped += 1; return
                self.queued_bytes += total
            meta={'step':self.step,'source':self.source,'layers':list(range(len(layers))),
                  'request_ids':list(batch.req_ids),'row_request_ids':row_request_ids,
                  'positions':batch.positions.index_select(0,valid).cpu().tolist(),
                  'input_ids':batch.input_ids.index_select(0,valid).cpu().tolist(),
                  'valid_rows':int(valid.numel()),'created_at':time.time()}
            self.step += 1
            self.q.put_nowait((event,layers,meta,total))
        except Exception:
            return
    def _writer(self):
        while True:
            item=self.q.get()
            if item is None: return
            event,layers,meta,total=item
            try:
                if event is not None: event.synchronize()
                d=self.root/f"step_{meta['step']:08d}"; d.mkdir(exist_ok=True)
                torch.save({'hidden_states':layers,'meta':meta}, d/'chunk.pt')
                (d/'READY').touch()
            except Exception:
                pass
            finally:
                with self.lock: self.queued_bytes=max(0,self.queued_bytes-total)
            self.q.task_done()

capture_runtime=AsyncAuxCapture()
