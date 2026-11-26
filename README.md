# vLLM Hidden States P/D Capture

This repository contains the schema-v2 native aux_hidden_states capture pipeline used with vLLM 0.34.0.

It includes asynchronous P/D capture with bounded pinned-memory queues, Mooncake RDMA deployment scripts, spool chunks with token positions and computed_mask, strict contract validation, request-level P/D assembly into safetensors, and protocol/regression tests.

The current verified profile is DeepSeek-V2-Lite-Chat, BF16, eager mode, TP=1/4 and PP=1. The repository excludes model weights, runtime spool data, logs, credentials and machine-specific caches.

See docs/vllm_hidden_states方案与实现_20261125.md for the complete design, configuration, request flow, output schema and validation scope.

Layout:
- capture_test/: runtime integration, gateway, assembler, launch scripts and tests.
- docs/: design and implementation document.
- capture_test/capture_profile_deepseek_v2_lite.json: verified source-pinned profile.

The capture profile is deliberately strict. New model architectures require their own aux semantics and validation profile before capture is enabled.
