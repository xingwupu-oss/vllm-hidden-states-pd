import os, json, time, asyncio
from pathlib import Path

_META=Path(os.environ.get('HS_CAPTURE_META_DIR','/mnt/p30007122/hidden_states/meta'))
_META.mkdir(parents=True,exist_ok=True)

def install_api_capture():
    try:
        from vllm.v1.engine.async_llm import AsyncLLM
    except Exception:
        return
    if getattr(AsyncLLM,'_hs_api_patch',False): return
    original=AsyncLLM.generate
    async def wrapped(self,*args,**kwargs):
        request_id=kwargs.get('request_id') if 'request_id' in kwargs else (args[2] if len(args)>2 else 'unknown')
        seen=[]
        try:
            async for out in original(self,*args,**kwargs):
                seen.append(out)
                yield out
                if getattr(out,'finished',False):
                    prompt_ids=getattr(out,'prompt_token_ids',None)
                    outputs=getattr(out,'outputs',None) or []
                    output_ids=[]
                    for item in outputs:
                        ids=getattr(item,'token_ids',None)
                        if ids is not None: output_ids.extend(list(ids))
                    data={'request_id':str(request_id),'prompt_token_ids':list(prompt_ids or []),
                          'output_token_ids':output_ids,'finished':True,'source':os.environ.get('CAPTURE_SOURCE','D'),
                          'finished_at':time.time()}
                    tmp=_META/(str(request_id)+'.json.tmp')
                    dst=_META/(str(request_id)+'.json')
                    tmp.write_text(json.dumps(data,ensure_ascii=False)); os.replace(tmp,dst)
        except (asyncio.CancelledError,GeneratorExit):
            raise
    AsyncLLM.generate=wrapped
    AsyncLLM._hs_api_patch=True
install_api_capture()
