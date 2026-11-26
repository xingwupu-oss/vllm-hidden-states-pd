#!/bin/bash
set -euo pipefail
cd /tmp
exec /mnt/p30007122/tools/venv_kv/bin/python -P -m uvicorn pd_gateway:app --app-dir /mnt/p30007122/tools/capture_test --host 0.0.0.0 --port 8400

