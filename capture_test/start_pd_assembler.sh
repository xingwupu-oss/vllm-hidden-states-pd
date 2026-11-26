#!/bin/bash
set -euo pipefail
cd /tmp
exec /mnt/p30007122/tools/venv_kv/bin/python -P /mnt/p30007122/tools/capture_test/pd_assembler_v2.py "$@"

