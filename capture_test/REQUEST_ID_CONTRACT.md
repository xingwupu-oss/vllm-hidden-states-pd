# P/D request ID contract

vLLM 的 request_id 在单个 worker 内唯一。P/D 是两个独立 vLLM 进程，因此由上层调度器生成并贯穿两侧的 logical_request_id 作为关联键；两侧原生 vLLM request_id 保留用于各自取消、日志和 spool 定位。

建议请求链路：

1. 调度器生成 `logical_request_id`。
2. P 请求和 D 请求都携带该值（HTTP header `X-Logical-Request-ID` 或内部 RPC 字段）。
3. P/D worker 将该值写入完成元数据。
4. registry daemon 按 logical_request_id 注册配对并合并。

当前已提供 `register_pd_pair.py`，可作为调度器适配层；下一步将把 header 解析直接接入 API router。
