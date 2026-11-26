import os
if os.environ.get("HS_CAPTURE_ENABLED", "1") != "0":
    """Experimental aux_hidden_states bootstrap and diagnostic capture."""
    import logging, os, json
    if os.environ.get("HS_CAPTURE_V2") == "1":
        from capture_runtime_v2 import capture_runtime
    else:
        from capture_runtime import capture_runtime
    try:
        from api_capture import install_api_capture
        install_api_capture()
    except Exception:
        logging.getLogger(__name__).exception('Failed to install API capture patch')
    _TARGET_LAYERS = tuple(int(x) for x in os.environ.get('HS_TARGET_LAYERS','0,4,8,12').split(',') if x.strip())
    _DIAG = os.environ.get('HS_DIAG_FILE','/mnt/p30007122/hidden_states/meta/aux_diagnostic.json')
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        _orig_load_model = GPUModelRunner.load_model
        _orig_execute_model = GPUModelRunner.execute_model
        if not getattr(GPUModelRunner, '_hs_aux_patch', False):
            def _load_model_with_aux(self, *args, **kwargs):
                from capture_schema_v2 import build_contract
                if os.getenv("HS_CAPTURE_V2")!="1":raise RuntimeError("Strict capture requires HS_CAPTURE_V2=1")
                contract=build_contract(self.vllm_config,_TARGET_LAYERS)
                result = _orig_load_model(self, *args, **kwargs)
                model = getattr(self, 'model', None)
                setter = getattr(model, 'set_aux_hidden_state_layers', None)
                if setter is None: raise RuntimeError(f'aux_hidden_states unsupported by model: {type(model)!r}')
                setter(_TARGET_LAYERS); self.use_aux_hidden_state_outputs = True; self._hs_diag_written = False
                capture_runtime.configure(contract)
                logging.getLogger(__name__).warning("HS schema v2 enabled: %s",contract)
                return result
            def _execute_with_aux_diag(self, *args, **kwargs):
                result = _orig_execute_model(self, *args, **kwargs)
                state = getattr(self, 'execute_model_state', None)
                aux_now = getattr(state, 'aux_hidden_states', None) if state is not None else None
                if aux_now: capture_runtime.capture(state, aux_now)
                if not getattr(self, '_hs_diag_written', False) and aux_now:
                    info={'layers':list(_TARGET_LAYERS),'count':len(aux_now),'shapes':[list(x.shape) for x in aux_now],'dtypes':[str(x.dtype) for x in aux_now],'devices':[str(x.device) for x in aux_now]}
                    os.makedirs(os.path.dirname(_DIAG),exist_ok=True)
                    diag_path=_DIAG
                    if os.getenv("HS_CAPTURE_RANK0_ONLY")=="1":
                        from vllm.distributed import get_tensor_model_parallel_rank
                        info["tp_rank"]=get_tensor_model_parallel_rank()
                        diag_path=_DIAG+f".tp{info['tp_rank']}.json"
                    with open(diag_path,'w') as f: json.dump(info,f)
                    logging.getLogger(__name__).warning('HS aux diagnostic: %s',info); self._hs_diag_written=True
                return result
            GPUModelRunner.load_model=_load_model_with_aux
            GPUModelRunner.execute_model=_execute_with_aux_diag
            GPUModelRunner._hs_aux_patch=True
    except Exception:
        logging.getLogger(__name__).exception('Failed to install aux hidden state patch')
