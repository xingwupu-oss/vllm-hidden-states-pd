#!/bin/bash
set -e
BASE=/mnt/p30007122
export LD_LIBRARY_PATH=$BASE/tools/venv_kv/lib/python3.13/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$BASE/tools/capture_test:${PYTHONPATH:-}
export HS_TARGET_LAYERS=${HS_TARGET_LAYERS:-8,16,26}
export CAPTURE_SOURCE=${CAPTURE_SOURCE:?P or D}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?gpu}
export VLLM_USE_FLASHINFER_SAMPLER=0
export WITH_NVIDIA_PEERMEM=1
export HS_CAPTURE_V2=1
export HS_CAPTURE_RANK0_ONLY=1
export HS_TP_DIAG_ONCE=1
export HS_CAPTURE_ENABLED=${HS_CAPTURE_ENABLED:-1}
export VLLM_MOONCAKE_BOOTSTRAP_PORT=18999
export HS_CAPTURE_SPOOL=$BASE/hidden_states/mooncake_rdma/spool
export HS_CAPTURE_META_DIR=$BASE/hidden_states/mooncake_rdma/meta
export HS_DIAG_FILE=$BASE/hidden_states/mooncake_rdma/meta/aux_${CAPTURE_SOURCE}.json
PORT=${PORT:?port}
ROLE=${ROLE:?role}
exec $BASE/tools/venv_kv/bin/vllm serve $BASE/models/DeepSeek-V2-Lite-Chat \
  --host 0.0.0.0 --port $PORT --tensor-parallel-size 4 \
  --no-enable-extensible-kv-cache --gpu-memory-utilization 0.8 --max-num-batched-tokens 2048 --max-model-len 4096 --max-num-seqs 16 --enforce-eager \
  --kv-transfer-config "{\"kv_connector\":\"MooncakeConnector\",\"engine_id\":\"ds-mooncake-${CAPTURE_SOURCE}\",\"kv_role\":\"$ROLE\",\"kv_port\":14579,\"kv_connector_extra_config\":{\"mooncake_protocol\":\"rdma\",\"device_name\":\"mlx5_0\"}}"
