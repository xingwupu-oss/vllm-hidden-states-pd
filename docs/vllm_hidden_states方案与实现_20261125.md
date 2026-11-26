**vLLM Hidden States 采集方案与实现**

整理日期：2026-11-25。适用实现：服务器 192.168.0.195 上的采集 schema v2。本文记录当前方案、配置、代码职责、接口与输出，不展开历史问题处理过程。验证结果来自 2026-11-23 的测试，不代表持续运行状态检查。

当前采用模型原生 aux_hidden_states，在 P、D 两侧独立采集，经有界 pinned memory 队列和异步 Writer 写入 spool，再由独立 Assembler 按请求校验、拼接，生成 safetensors 文件。当前不进行训练。

**1. 能力范围与部署配置**

| 项目 | 当前实现 |
|---|---|
| 模型 | DeepSeek-V2-Lite-Chat |
| vLLM | 0.34.0 |
| Python 环境 | /mnt/p30007122/tools/venv_kv，Python 3.13 |
| GPU | 8 张 A800 80 GiB |
| P 侧 | GPU 0～3，TP=4，端口 8300 |
| D 侧 | GPU 4～7，TP=4，端口 8301 |
| 网关 | 端口 8400，并发额度 8 |
| KV 传输 | MooncakeConnector，RDMA，mlx5_0 |
| Bootstrap | http://127.0.0.1:18999 |
| 执行模式 | eager，BF16 激活 |
| 采集层索引 | 8、16、26 |
| Hidden size | 2048 |
| 正式采集 rank | P、D 各自的 TP rank 0 |
| 输出协议 | schema v2 |

模型路径为 `/mnt/p30007122/models/DeepSeek-V2-Lite-Chat`。`/mnt/p30007122` 是指向 `/workspace/p30007122` 的软链接。

当前服务环境的 vLLM 代码目录：

```text
/mnt/p30007122/tools/venv_kv/lib/python3.13/site-packages/vllm
```

原版 vLLM 并没有一个适用于任意模型、任意层的 HTTP hidden states 开关。部分模型提供原生 aux_hidden_states 接口；采集工程复用该接口，并增加配置、异步导出和 P/D 拼接。相同架构通常能够复用适配，但换架构仍需确认采集点、归约语义和执行模式。

当前实现只放行已限定配置和源码的 DeepSeek-V2-Lite-Chat，允许 TP=1/4，PP、DP、DCP、PCP 均为 1，禁止投机解码、EP、ubatching 等未验证模式。当前实际部署和本次回归为 TP=4。DeepSeek-V4.1、GLM-5.3 尚未开放采集；没有 hook 兜底路径。

**2. 整体结构**

```text
客户端 → 网关 :8400 → P :8300 → D :8301 → 返回生成结果
                        │          ▲
                        └─ KV Cache 经 Mooncake RDMA ─┘
                        │          │
                   P aux 状态   D aux 状态
                        │          │
                   GPU 快照     GPU 快照
                        │          │
                  异步 D2H     异步 D2H
                        │          │
                  P Writer     D Writer
                        │          │
                    spool/P    spool/D
                        └─────┬────┘
                              │
API token 元数据 ────────── Assembler ← 网关 registry
                              │
                    校验、按 position 拼接
                              │
                 assembled/<transfer_id>.safetensors
```

P、D 是不同的推理实例，每个实例包含 API、引擎和多个 GPU Worker；不能把整个部署理解为恰好只有三个操作系统进程。Writer 是采集 Worker 内的 daemon 线程，Assembler 是独立进程。

KV Cache 通过 RDMA 支撑推理；hidden states 由两侧分别写入本机文件系统，Assembler 读取两侧目录。当前没有通过 Redis 缓存 hidden states，也没有通过 KV connector 传输 hidden states。跨机器部署需要另行提供 Assembler 可访问的数据存储或传输通路。

**3. 采集层的准确语义**

启动后调用模型原生接口：

```python
model.set_aux_hidden_state_layers((8, 16, 26))
runner.use_aux_hidden_state_outputs = True
```

当前 DeepSeek-V2 模型实现在执行指定 decoder 层之前保存：

```python
if idx in self.aux_hidden_state_layers:
    aux_hidden_states.append(hidden_states + residual)
hidden_states, residual = layer(...)
```

层索引从 0 开始。索引 8 表示该 decoder 层的输入、归一化前的残差合并状态；16、26 同理。索引 26 是最后一个 decoder 层的输入。

当前不采集最终 normalized hidden state，也不自动在所选层之外追加最后一层输出。配置三个层，最终张量第二维就是 3。

这套接口主要来自 vLLM 对 EAGLE 等内部功能的支持，但采集服务不需要开启投机解码。不同模型的 aux 采集点可能不同，不能直接将这里的层语义推广到所有模型。

**4. 启动开关和配置**

| 参数 | 当前值或默认值 | 作用 |
|---|---|---|
| HS_CAPTURE_ENABLED | 1 | 总开关，0 关闭 |
| HS_TARGET_LAYERS | 8,16,26 | 采集层索引，逗号分隔 |
| HS_CAPTURE_V2 | 1 | 使用当前异步采集器 |
| CAPTURE_SOURCE | P 或 D | 标记采集来源 |
| HS_CAPTURE_RANK0_ONLY | 1 | 正式采集只写 rank 0 |
| HS_TP_DIAG_ONCE | 1 | 其他 TP rank 各写一次诊断数据 |
| HS_MAX_PINNED_BYTES | 536870912 | 每个采集器在途 pinned memory 预算 512 MiB |
| HS_CAPTURE_QUEUE_SIZE | 128 | 每个采集器在途任务额度 |
| HS_CAPTURE_SPOOL | 数据根目录/spool | 原始数据目录 |
| HS_CAPTURE_META_DIR | 数据根目录/meta | API token 元数据目录 |
| HS_DIAG_FILE | P、D 各自路径 | 首次 aux shape、dtype 等诊断 |

这些 HS 参数由本工程增加，并非原版 vLLM 通用启动参数。配置在服务启动时生效，不支持热更新。当前没有单请求开关、单请求层列表或采样比例配置。

开启采集的环境配置示例：

```bash
export HS_CAPTURE_ENABLED=1
export HS_TARGET_LAYERS=8,16,26
export HS_MAX_PINNED_BYTES=536870912
export HS_CAPTURE_QUEUE_SIZE=128
```

关闭时，在 P、D 和网关启动环境中一致设置 `HS_CAPTURE_ENABLED=0`。网关会记录 capture_enabled=false，Assembler 将完成的推理请求标记为 skipped。

层索引必须升序、唯一，当前允许范围为 1～26；P、D 必须一致。已做真实回归的层组合为 8、16、26。

`start_mooncake_tp4_pd.sh` 接受外部配置的总开关、层列表、内存和队列限制；其中 spool、meta、rank 相关参数在脚本中显式设置，改变这些配置需要同步修改脚本。该脚本固定 TP=4，不能仅设置环境变量就变成其他并行规模。

当前主要 vLLM 启动设置：

```text
--tensor-parallel-size 4
--max-model-len 4096
--max-num-batched-tokens 2048
--max-num-seqs 16
--gpu-memory-utilization 0.8
--enforce-eager
--no-enable-extensible-kv-cache
```

P、D 的 KV 配置分别使用 kv_producer、kv_consumer，connector 为 MooncakeConnector，mooncake_protocol=rdma、device_name=mlx5_0；环境包含 WITH_NVIDIA_PEERMEM=1。完整配置以启动脚本为准。

网关参数包括 PD_PREFILL_URL、PD_DECODE_URL、PD_BOOTSTRAP_URL、PD_PREFILL_ENGINE、PD_REGISTRY_DIR、PD_GATEWAY_CONCURRENCY。当前对应 8300、8301、18999、ds-mooncake-P、数据根目录/registry，以及并发 8。

Assembler 的参数为 `--root`、`--timeout`、`--once`。当前 root 为数据根目录，timeout 默认 120 秒；正常持续运行，不使用 --once。每轮完成后等待 0.5 秒再处理下一轮。

**5. 初始化和采集配置记录**

`sitecustomize.py` 在启动时安装接入逻辑，包装 GPUModelRunner.load_model 和 execute_model。加载模型前校验配置，加载后设置 aux 层和 runner 输出标记，再初始化采集器的 capture_contract。

capture_contract 包含 schema_version、profile_id、architectures、model_path、config_sha256、model_source_sha256、vllm_version、hidden_size、dtype、layers、tp_size、pp_size，以及下列语义字段：

```text
reduction_state = replicated
provenance = full_forward_scheduled_rows
execution_mode = eager_no_speculation
tensor_kind = aux
layer_semantics = decoder_layer_input_pre_norm_residual
```

指纹校验覆盖模型配置文件和模型实现源码，不是全部权重文件，也不是 vLLM 整个代码树的哈希。配置记录随每个 chunk 和最终文件保存，用于保证两侧样本语义一致。

**6. 客户端输入与请求关联**

客户端调用网关的 `/v1/completions` 或 `/v1/chat/completions`。当前要求 stream=false、n=1、best_of=1；Completions 接收单条文本或单组 token IDs，不接收多 prompt 批量请求。客户端不传 kv_transfer_params，该字段由网关管理。

```bash
curl -i http://192.168.0.195:8400/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "/mnt/p30007122/models/DeepSeek-V2-Lite-Chat",
    "messages": [{"role": "user", "content": "解释一下张量并行。"}],
    "max_tokens": 64,
    "temperature": 0,
    "stream": false
  }'
```

输入为常规模型名、prompt/messages、生成长度和采样参数；采集层不从请求体读取。

网关生成 transfer_id，用于关联 P/D 和传输。默认为请求生成唯一 cache_salt，使 P 侧执行完整 prompt 计算；客户端通常不应自行覆盖 cache_salt。若自行提供导致部分 prompt 没有执行，不能保证完整采集。

网关先调用 P，设置 max_tokens=1 并准备远端 Decode 所需 KV；记录 P 原生 request ID 后，再调用 D，传入 transfer_id、remote_engine_id 和 bootstrap 地址。D 读取 KV 并完成用户请求，网关记录 D 原生 request ID，返回 D 的响应。

| 标识 | 用途 |
|---|---|
| P request ID | P 侧 vLLM 原生请求 ID |
| D request ID | D 侧 vLLM 原生请求 ID |
| transfer_id | 关联两侧请求、传输和最终文件 |
| run_id | 区分不同 Worker 运行 |
| step | Worker 内采集步骤编号 |

transfer_id 不替换 vLLM request ID。Assembler 按当前 vLLM Worker ID 的后缀规则映射到 API ID，再利用 registry 配对 P/D。

响应体是普通生成结果，不携带 hidden states。响应头包含 X-PD-Transfer-ID、X-Prefill-Request-ID、X-Decode-Request-ID。客户端断开会向上游取消执行，不将取消的请求当作完整样本发布。

**7. 每次 forward 后的采集过程**

1. execute_model 返回后读取 execute_model_state.aux_hidden_states。
2. 读取 input_batch 的请求 ID、query_start_loc、is_padding、positions、input_ids。
3. 排除 padding 和无有效 token 的步骤，跳过当前约定的 warmup 请求。
4. 通过批次边界将每个有效行映射到具体请求，记录 token ID 和绝对 position。
5. 校验 aux 层数、TP 规模、BF16 类型和 hidden 维度。
6. 非阻塞申请任务额度，并在分配 pinned memory 前检查字节预算。
7. 在推理 stream 上对各层使用 index_select，生成有效 token 的独立 GPU 快照。
8. 分配 pinned CPU buffer；专用 CUDA copy stream 等待推理 stream 的快照操作。
9. 以 non_blocking=True 发起 D2H，使用 record_stream 管理源张量生命周期，记录 CUDA event。
10. 保留源和目标引用，将 event、CPU buffer、元数据和预留字节数入队。

当前只将 P、D 各自 rank 0 的结果作为正式样本。对应 aux 是完整的 2048 维状态，无需拼接四个 TP rank 的 hidden 维度。其他 rank 的首次诊断数据写入独立目录，不参与正式组装。

Writer 在线程内等待 event.synchronize，随后写盘并释放引用、内存预留和任务额度。推理线程不等待 Writer 完成写盘。

异步不等于无开销：层内采集和 GPU 快照仍消耗计算资源，元数据中的 .cpu().tolist() 可能产生同步，D2H 占用带宽。当前异步化主要移走大块拷贝完成等待和 spool 写盘工作，未实现完全零同步、零开销。

队列或内存预算不足时，丢弃本次采集并增加 dropped；运行期采集异常记录 capture_errors，写盘异常记录 write_errors。缺失数据会使对应样本无法通过完整性校验。启动配置不受支持时则明确拒绝开启采集。

**8. Spool 与请求元数据**

当前数据根目录：

```text
/mnt/p30007122/hidden_states/mooncake_rdma
```

```text
mooncake_rdma/
  spool/
    P/step_<run_id>_<step>/chunk.pt
    P/step_<run_id>_<step>/READY
    P/stats_<run_id>.json
    D/step_<run_id>_<step>/chunk.pt
    D/step_<run_id>_<step>/READY
    D/stats_<run_id>.json
    tp_diagnostic/P/rank_<n>/...
    tp_diagnostic/D/rank_<n>/...
  meta/<request_id>.json
  registry/<transfer_id>.json
  assembled/<transfer_id>.safetensors
  assembly_status/<transfer_id>.json
```

spool 按 Worker 的 forward step 写文件，一个 chunk 可以包含多个请求。Writer 不按请求拆成多个文件，Assembler 根据 row_request_ids 提取请求行。

```python
chunk = {
    "hidden_states": [layer_8, layer_16, layer_26],  # 每项 BF16 [R, 2048]
    "computed_mask": mask,                       # bool [R, 3]
    "meta": {
        "source": "P 或 D",
        "run_id": "...",
        "step": 0,
        "layers": [8, 16, 26],
        "tp_rank": 0,
        "tp_size": 4,
        "request_ids": [],
        "row_request_ids": [],
        "positions": [],
        "input_ids": [],
        "valid_rows": R,
        "created_at": 0.0,
        "capture_contract": {}
    }
}
```

R 表示该步骤有效 token 行数。先 torch.save 到 chunk.pt.tmp，原子重命名为 chunk.pt，再创建 READY。Assembler 只读取 READY 完成的文件。

computed_mask 是逐 token、逐采集层的有效性标记。当前受限的完整前向路径基于有效调度行写出全 True；它不是任意模型逐层执行情况的动态探测结果，也不根据 hidden 数值是否为零推断有效性。合法全零张量仍可通过验证。

API 层包装 AsyncLLM.generate，请求结束时保存 request_id、prompt_token_ids、output_token_ids、finished、source、finished_at。当前该文件不包含 finish_reason。

registry 保存 transfer_id、两侧原生请求 ID、推理状态、usage、capture_enabled、时间等。两个信息源共同确定请求是否完成，以及完整 token 序列。

**9. Assembler 校验与 P/D 拼接**

Assembler 索引已完成 chunk，读取完成的 registry 和两侧 API 元数据，按请求提取并校验数据：

1. schema v2 和 producer 配置指纹正确，P/D contract 完全一致。
2. 层索引、形状、dtype、rank、TP 元数据符合约定。
3. computed_mask 存在、shape 正确且全部为 True，归约状态为 replicated。
4. 同一来源的请求不混用不同 Worker 运行；重复 position 不存在 token 或数值冲突。
5. P/D prompt 一致，token 数量与响应 usage 一致。
6. positions 完整且没有越界，逐行 token ID 与 API 序列一致。
7. hidden states 有限，不含 NaN、Inf。

暂未收齐保持 pending；默认请求完成后等待 120 秒，仍不完整则 failed。明确不符合协议则拒绝发布最终样本。旧协议 chunk 不会被自动推断升级；已有 completed 状态和文件保持不变。

设 prompt 长度 N、生成长度 M，且两者均大于零，当前覆盖范围为：

```text
P：0 ... N-1
D：N-1 ... N+M-2
最终：0 ... N+M-2，共 N+M-1 行
```

D 重新计算最后一个 prompt token，所以两侧在 N-1 重叠，固定取 D 的该行。这是位置归属规则，不表示 D 数值更准确。

最后一个生成 token 只被采样得到，没有作为下一次 forward 的输入，因此当前不保存它自身的 hidden state，也不为此额外执行 forward。

```text
Prompt：       A B C
Generated：          D E F
P hidden：     A B C
D hidden：         C D E
最终 hidden：  A B C D E
next-token：   B C D E F
```

推理完成和文件完成是不同事件。每个请求独立组装，不需要等待全部请求结束。最终文件临时写入后原子重命名；原始 spool 当前保留，不自动清理。

**10. 最终输出字段**

输出路径为 assembled/<transfer_id>.safetensors。设 T=N+M-1、L=采集层数、H=2048：

| 字段 | 类型与 shape | 含义 |
|---|---|---|
| hidden_states | BF16 [T,L,H] | 所选层的输入状态 |
| computed_mask | bool [T,L] | 每个 token、每个采集层有效性 |
| token_ids | int64 [T] | hidden 对应的输入 token |
| positions | int64 [T] | 绝对位置 0 到 T-1 |
| layer_ids | int64 [L] | 当前 [8,16,26] |
| loss_mask | bool [T] | 当前输入 token 是否属于生成部分，position>=N |
| target_token_ids | int64 [T] | 下一个 token，完整序列的 sequence[1:] |
| target_loss_mask | bool [T] | 目标 token 是否属于生成部分，position+1>=N |

对前述示例，token_ids 为 A B C D E；target_token_ids 为 B C D E F；loss_mask 为 False False False True True；target_loss_mask 为 False False True True True。做 next-token 目标时需要使用对应的 target 字段，不能混淆两种 mask。

safetensors metadata 保存 schema_version="2"、capture_contract JSON、transfer_id、P/D request ID、layers、alignment、overlap_policy、layer_semantics。

hidden 张量本体大小为 T×L×H×2 字节。例如 prompt 1024、生成 128 时，T=1151，当前三个层约 13.49 MiB。此数值不包含原始 spool、其他字段和文件开销，不是整个请求的磁盘占用。

**11. 状态查询与数据读取**

从生成响应头取得 X-PD-Transfer-ID，再查询：

```bash
curl http://192.168.0.195:8400/v1/capture/pd-替换为实际32位十六进制ID
```

| 状态 | 含义 |
|---|---|
| pending | 等待推理完成或采集数据就绪 |
| completed | 已校验并写出最终文件 |
| failed | 请求或采集数据不满足完整样本要求 |
| skipped | 请求关闭采集 |

完成状态返回 output_path、shape、dtype、层列表、token 数、capture_contract、P/D request ID、run ID、source_files 等。

在服务器的 venv_kv 环境中读取：

```python
import json
from safetensors import safe_open
from safetensors.torch import load_file

path = "/mnt/p30007122/hidden_states/mooncake_rdma/assembled/pd-实际ID.safetensors"
data = load_file(path)
print(data["hidden_states"].shape)
print(data["layer_ids"])
assert bool(data["computed_mask"].all())
with safe_open(path, framework="pt") as f:
    metadata = f.metadata()
    contract = json.loads(metadata["capture_contract"])
    print(contract)
```

采集统计写在各来源的 stats_<run_id>.json，包括 reserved_bytes、peak_reserved_bytes、submitted、written、dropped、capture_errors、write_errors。服务健康接口为 `/health`，模型列表接口为 `/v1/models`。

**12. 代码组成与接入范围**

工程目录：`/mnt/p30007122/tools/capture_test`。

| 文件 | 职责 |
|---|---|
| sitecustomize.py | 包装 GPUModelRunner 加载和执行，配置原生 aux |
| capture_runtime_v2.py | GPU 快照、D2H、背压、Writer 和统计 |
| capture_schema_v2.py | 配置记录构建和 chunk 校验 |
| capture_profile_deepseek_v2_lite.json | 当前受支持模型配置和源码指纹 |
| api_capture.py | 请求完成后的 token 元数据 |
| pd_gateway.py | P/D 调度、ID 关联、取消传播、状态查询 |
| pd_assembler_v2.py | 完整性校验、按位置拼接、原子写最终文件 |
| start_mooncake_tp4_pd.sh | P/D TP4 服务启动 |
| start_pd_gateway.sh | 网关启动 |
| start_tp4_gateway.sh | 当前并发 8 的网关启动配置 |
| start_pd_assembler.sh | Assembler 启动 |
| test_capture_schema_v2.py | 隔离协议测试 |
| test_tp4_concurrent.py | 真实 P4/D4 并发回归 |

本次 schema v2 更新修改了 capture_runtime_v2.py、sitecustomize.py、pd_assembler_v2.py、test_tp4_concurrent.py，增加了协议校验模块、profile 和协议测试。原文件保留 .before_schema_v2 备份。

这次协议升级没有修改模型权重或 vLLM 模型实现文件；采集通过外部启动接入代码调用模型已有接口。这里只描述本次升级范围，不将其解释为整个环境历史上从未发生其他改动。

**13. 已完成验证与适用边界**

2026-11-23 的真实回归使用 P4/D4、Mooncake RDMA、24 个请求、并发 8，覆盖 prompt 128/1024/3072 与生成 64/128 token。24 个请求均组装成功，其中 10 个请求包含多个 P chunk。

该轮传输计数为 4,204,265,472 字节，约 4.20 GB；传输和接收失败为 0。P 提交并写出 26 个 chunk，D 提交并写出 400 个 chunk；两侧 dropped、capture_errors、write_errors 均为 0。所有正式文件来自 rank 0，逐行 token 对齐、shape、有效性标记和 schema 校验通过。

独立测试覆盖完整组装、next-token 标签对齐、重启幂等性、token 不匹配、NaN、延迟 READY、缺失位置超时，以及未计算标记、partial 归约、旧协议、指纹不匹配、非指定 rank、P/D contract 不一致的拒绝；合法全零状态允许保存。

验证记录：

```text
/mnt/p30007122/hidden_states/assembler-tests-_ohwrn7o/report.json
/mnt/p30007122/hidden_states/mooncake_rdma/tp4-concurrent-8bc886ec01aa42be8ac2a10de12adc9e/report.json
/mnt/p30007122/tools/capture_test/capture_schema_v2_rollout.txt
```

上述结果验证当前模型和执行配置下的链路，不代表任意模型、CUDA Graph、PP、投机解码或跨机采集已验证；也不代表零性能开销、已进行训练或已支持最终 normalized hidden state。

对新模型，沿用采集队列、spool、Assembler 和输出协议前，需要确认其原生 aux 接口、层语义、完整 token 覆盖、TP 归约状态，并为模型架构建立验证配置。未提供 aux 的模型需要增加模型侧采集出口，或另行设计并验证其他适配方式；当前工程没有自动兜底。
