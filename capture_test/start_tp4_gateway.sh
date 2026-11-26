#!/bin/bash
set -euo pipefail
export PD_GATEWAY_CONCURRENCY=8
exec /mnt/p30007122/tools/capture_test/start_pd_gateway.sh
