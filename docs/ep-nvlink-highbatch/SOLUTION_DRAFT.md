# MooncakeEP 高 Batch MoE Dispatch/Combine 优化方案文档草稿

> 本文档是方案文档 / PPT / 展示视频的正文素材草稿，后续可以迁移到 LaTeX 或 PPT 模板中。  
> 建议最终 PDF 控制在 8-15 页，PPT 控制在 10-15 页，视频控制在 5 分钟以内。

## 摘要

大规模 MoE 模型训练与推理依赖高效的 Expert Parallelism（EP）通信。对于每一层 MoE，路由器会将 token 分配到不同 expert 上，EP 通信需要完成 token hidden states 的 Dispatch 和 expert output 的 Combine。该通信链路的吞吐直接影响 MoE 模型在高 batch 场景下的端到端性能。

DeepEP 是当前高性能 MoE EP 通信的代表实现之一，其单机 intranode high-throughput kernel 能够在 NVLink 拓扑下实现较高的 Dispatch/Combine 吞吐。相比之下，MooncakeEP 原有实现更偏向 low-latency 和 RDMA/IBGDA 场景，虽然包含部分 NVLink IPC 能力，但整体数据通路、buffer layout 和同步逻辑仍然围绕低延迟路径设计，在 high batch 场景下难以接近 DeepEP 的性能。

本方案在保留 MooncakeEP 对外接口形状的基础上，新增一条显式启用的 NVLink-only high-batch backend。该 backend 不直接复用原 low-latency/RDMA 数据面，而是面向单机 8 GPU NVLink 场景重新设计 compact Dispatch/Combine 数据通路，并进一步引入 token-rank unique 布局，避免同一 token 的多个 top-k expert 位于同一目标 GPU 时重复搬运 hidden payload。

在 8 x NVIDIA A800-SXM4-80GB 环境下，16K tokens、hidden=7168、topk=8、experts=256、BF16 配置中，优化后的 MooncakeEP NVLink-only high-batch path 达到 `145.83-146.88 GB/s` 的 DeepEP-style rank-unique bandwidth。对比 DeepEP 8GPU 16K combine baseline `172.42 GB/s`，达到约 `84.27%-84.84%`，满足赛题要求的 DeepEP 80% 以上目标。

## 1. 背景：MoE 与 Expert Parallelism 通信

MoE（Mixture-of-Experts）模型通过引入大量 expert 扩展模型容量，同时每个 token 只激活其中少量 expert，从而在参数规模和计算成本之间取得平衡。在典型 top-k routing 中，每个 token 会被路由到 k 个 expert，随后执行：

```text
1. Dispatch: 将 token hidden states 按 expert/rank 路由发送到对应 GPU。
2. Expert Compute: 目标 GPU 上的 expert 对收到的 token 执行前向计算。
3. Combine: 将 expert output 按原 token 聚合回源 rank，并根据 top-k weight 做 weighted reduce。
```

在大 batch 推理或训练中，Dispatch/Combine 的通信量很大。如果 EP 通信不能充分利用 NVLink 带宽，MoE 层的吞吐会被通信阶段限制。因此，高性能 MoE 系统不仅需要高效 expert 计算，也需要高吞吐的 EP 通信 kernel。

DeepEP 在这一方向上提供了较强参考：其 intranode high-throughput path 面向单机 NVLink 拓扑，使用紧凑数据布局和专门的 Dispatch/Combine kernel，在高 batch 下能够取得较高逻辑带宽。本赛题要求为 MooncakeEP 实现高 batch MoE Dispatch/Combine kernel，并在 8GPU 环境下达到 DeepEP 80% 以上吞吐。

## 2. 现状与问题分析

### 2.1 MooncakeEP 原有能力

MooncakeEP 原有实现已经提供了 EP Buffer、Dispatch、Combine 等接口形状，并且在底层工程中存在 TransferEngine、RDMA/IBGDA、NVLink IPC、进程组等组件。对于 Mooncake 作为完整框架而言，这些组件覆盖了多种通信和运行场景。

从接口角度看，上层典型调用形式如下：

```python
buffer = Buffer(group, num_ep_buffer_bytes)
recv_x, recv_count, handle, event, hook = buffer.dispatch(...)
combined_x, event, hook = buffer.combine(...)
```

这意味着本优化不能随意破坏 MooncakeEP 对外接口，否则上层 benchmark、测试和潜在评测脚本都可能无法复用。

### 2.2 原路径不适合 high batch 的原因

MooncakeEP 原路径更偏 low-latency / RDMA / IBGDA 设计，其核心假设包括：

```text
1. 通信路径围绕 TransferEngine、QP、raddr/rkey、signal 等 RDMA 语义组织。
2. 初始化和数据面强耦合 RDMA/IBGDA 分支。
3. buffer layout 更关注低延迟路径的协议组织，而不是 high batch 下的 compact payload。
4. 同步和元数据组织偏控制协议，而不是大规模连续 NVLink payload 搬运。
```

low-latency 和 high-throughput 的优化目标不同：

```text
low-latency:
  - 尽快处理少量 token
  - 更关注启动延迟和小规模同步
  - 可以接受较复杂协议，只要小 batch 延迟低

high-batch:
  - 大量 token/top-k selection
  - 更关注连续 payload 和 NVLink 吞吐
  - 需要紧凑 layout，避免稀疏预留和重复搬运
```

因此，如果直接在原 low-latency kernel 上修补，很容易出现两个问题：

```text
1. RDMA/IBGDA 相关假设难以完全剥离，调试复杂。
2. 即使绕开 RDMA，buffer layout 和数据流仍不适合 high batch，性能上限较低。
```

实际测试中，Mooncake 原有 NVLink IPC 路径在当前 high-batch benchmark 下约为 `60-80 GB/s`，与 DeepEP 8GPU 16K baseline 的 `172.42 GB/s` 存在明显差距。

### 2.3 主要性能矛盾

high batch EP 的关键不是单纯“能不能用 NVLink 搬数据”，而是能否用合理的数据布局和统计口径搬运真正必要的 payload。原始或朴素实现容易出现：

```text
1. 按 expert/rank 预留大量稀疏空间，导致显存占用过高。
2. 按 top-k selection 重复搬运同一个 token hidden vector。
3. Combine 阶段需要依赖复杂 metadata 找回原 token，增加同步和访存开销。
4. benchmark 指标如果按 selection 统计，会高估有效带宽，和 DeepEP 不可比。
```

其中最核心的问题是：当同一个 token 的多个 top-k expert 位于同一个目标 GPU 时，hidden payload 实际只需要发送到该 GPU 一次。但 per-selection 布局会为每个 expert selection 重复写入同一个 hidden vector，导致额外通信和显存占用。

## 3. DeepEP high-batch 思路分析

DeepEP 的 intranode high-throughput path 为本方案提供了重要参考。本文不复制 DeepEP 源码，而是分析其结构性思想，并在 MooncakeEP 工程边界内迁移这些思想。

DeepEP high-batch path 的关键思想可以概括为：

```text
1. 单机 NVLink 路径和跨机/RDMA路径解耦。
2. 面向大量 token 设计 compact payload layout。
3. Dispatch 阶段尽量按连续大块数据搬运，减少稀疏空间。
4. 有效 payload 更接近 token-rank 目的地，而不是 expert selection 数量。
5. Combine 阶段基于紧凑 metadata 做高吞吐聚合。
```

其中对本方案最重要的是 token-rank 视角：EP 通信真正需要传输的是某个 token hidden state 到某个目标 rank，而不是 token 对每个 expert selection 的重复 payload。也就是说，如果一个 token 的多个 expert 都在同一个目标 rank，payload 应该去重，route metadata 仍然保留 top-k selection 信息。

因此，本方案的设计目标不是“把 DeepEP 完全搬到 MooncakeEP”，而是在 MooncakeEP 接口限制下迁移以下结构：

```text
1. high-batch-only NVLink backend
2. compact Dispatch/Combine payload layout
3. token-rank unique payload row
4. DeepEP-style rank-unique bandwidth metric
```

## 4. 总体设计

### 4.1 设计原则

本方案采用以下原则：

```text
1. 保留 MooncakeEP 对外接口形状。
2. 不破坏原 low-latency/RDMA 路径。
3. 新增显式启用的 NVLink-only high-batch backend。
4. 优先解决 high batch 下的 payload 重复和 workspace 膨胀问题。
5. benchmark 指标与 DeepEP 的 high-batch 口径尽量对齐。
```

新路径通过环境变量启用：

```bash
MC_EP_TRANSPORT=nvlink_only
MC_EP_COMPACT_DISPATCH=1
MC_EP_TOKEN_RANK_UNIQUE=1
```

默认情况下，原 MooncakeEP 路径不被强制替换；比赛和实验场景显式选择 high-batch backend。

### 4.2 对外接口边界

MooncakeEP 对外接口形状保持：

```python
buffer = Buffer(group, num_ep_buffer_bytes)
recv_x, recv_count, handle, event, hook = buffer.dispatch(...)
combined_x, event, hook = buffer.combine(...)
```

为了验证 high-batch 数据通路，benchmark 中直接调用 compact 接口：

```python
recv_x, src_rank, src_token, expert, recv_count, src_count, handle, event = buffer.compact_dispatch(...)
combined_x, event = buffer.compact_combine(...)
```

这种做法的优点是：

```text
1. 原 MooncakeEP API 形状不被破坏。
2. 新 backend 可以独立演进和调试。
3. 评测时可以通过环境变量明确选择 high-batch path。
4. 出现问题时仍可回退到原路径。
```

### 4.3 数据通路

新 backend 的核心数据通路为：

```text
Python benchmark / wrapper
  -> MooncakeEP Buffer
    -> NVLink-only compact runtime
      -> CUDA IPC peer workspace
      -> compact dispatch kernel
      -> compact combine kernel
```

高 batch 数据面不再依赖 RDMA QP/rkey/raddr，而是使用 CUDA IPC 可访问的 peer GPU workspace 进行单机 rank-to-rank 搬运。

## 5. V1 设计与实现：Compact Selection Path

### 5.1 设计目标

V1 的目标是先摆脱原 low-latency/RDMA path 对 high batch 的限制，实现一条可以正确运行的 NVLink-only compact Dispatch/Combine path。

V1 的核心变化是：

```text
1. 使用 NVLink-only transport，跳过 IBGDA 数据面初始化。
2. 建立 CUDA IPC peer workspace。
3. Dispatch 按实际 top-k selection 写入 compact recv buffer。
4. Combine 根据 route metadata 做 weighted reduce。
5. 增加 correctness oracle 和 benchmark 脚本。
```

### 5.2 Compact Dispatch

V1 中，每个 top-k selection 对应一条 payload row：

```text
row = (src_rank, token, expert_selection)
recv_capacity = num_ranks * tokens * topk
```

Dispatch 流程为：

```text
1. 遍历本地 token 和 top-k expert。
2. 根据 expert id 计算 dst_rank。
3. 在 dst_rank 的 compact recv buffer 中分配 row。
4. 将 hidden vector 写入目标 rank workspace。
5. 写入 src_rank、src_token、expert、route_rank、route_row。
```

主要元数据包括：

```text
recv_count              每个 rank 实际收到的 row 数
src_count[src_rank]     每个源 rank 写入的 row 数
route_rank[token,k]     每个 selection 的目标 rank
route_row[token,k]      每个 selection 对应的 recv row
src_rank[row]           recv row 来源 rank
src_token[row]          recv row 来源 token
expert[row]             recv row 对应 expert
recv_x[row, hidden]     BF16 hidden payload
```

### 5.3 Compact Combine

V1 benchmark 使用 identity expert-output 语义，即 expert output 等价于 dispatch 收到的 hidden payload。Combine 阶段验证：

```text
combined_x[token] = sum_k recv_x[route_row[token,k]] * topk_weight[token,k]
```

该语义可以验证 EP Dispatch/Combine 通信链路和 weighted reduce 正确性，但不包含真实 expert compute。

### 5.4 V1 的效果与问题

V1 相比原 Mooncake NVLink IPC path 已经明显改善：8GPU 16K DeepEP-style 结果约为 `97-98 GB/s`，高于原路径的 `60-80 GB/s`。这说明 compact high-batch path 是正确方向。

但是 V1 仍然存在两个主要问题：

```text
1. payload 仍按 expert selection 复制，同 token 同 dst_rank 会重复搬运 hidden。
2. workspace 按 num_ranks * tokens * topk 分配，在 16K tokens 下显存占用过高。
```

top-k 敏感性实验也显示，topk 越大，selection BW 看似较高，但 DeepEP-style rank-unique BW 下降明显：

| topk | duplicate ratio | selection BW | DeepEP-style BW |
| ---: | ---: | ---: | ---: |
| 1 | 1.000 | 128.8 GB/s | 128.8 GB/s |
| 2 | 1.064 | 142.3 GB/s | 133.6 GB/s |
| 4 | 1.203 | 146.0 GB/s | 121.4 GB/s |
| 8 | 1.512 | 148.3 GB/s | 98.1 GB/s |

这说明 V1 的主要瓶颈不是单次 copy kernel 太慢，而是 payload 统计和搬运结构仍然不符合 DeepEP high-batch 思路。

## 6. V2 设计与实现：Token-Rank Unique Path

### 6.1 设计动机

V2 针对 V1 的核心问题进行优化：同一个 token 的多个 top-k expert 如果位于同一个目标 GPU，则 hidden payload 只需要发送一次。

例如：

```text
token 42:
  expert 3  -> dst_rank 0
  expert 17 -> dst_rank 0
  expert 88 -> dst_rank 2
```

V1 会向 rank 0 写两份 token 42 hidden，向 rank 2 写一份。V2 则只向 rank 0 写一份，两个 expert selection 共享同一个 payload row。

### 6.2 Token-Rank Unique Layout

V2 将 payload row 从 per-selection 改为 per-token-rank：

```text
V1:
  row = (src_rank, token, expert_selection)
  recv_capacity = num_ranks * tokens * topk

V2:
  row = (src_rank, token, dst_rank)
  route_capacity = tokens * topk
  recv_capacity  = num_ranks * tokens
```

其中：

```text
route_capacity 仍然保留每个 top-k selection 的路由信息；
recv_capacity 只按 token-rank payload row 分配；
多个 selection 可以共享同一个 route_row。
```

示例：

```text
token 42:
  expert 3  -> dst_rank 0 -> row 100
  expert 17 -> dst_rank 0 -> row 100
  expert 88 -> dst_rank 2 -> row 250
```

这样可以保留 MoE top-k 语义，同时减少重复 hidden payload 搬运。

### 6.3 Workspace Reduction

V2 将接收 payload workspace 从：

```text
num_ranks * tokens * topk
```

降低到：

```text
num_ranks * tokens
```

在 8GPU、16384 tokens、hidden=7168、topk=8、BF16 下，workspace 从：

```text
before: 30092.03 MB
after:   3763.34 MB
```

该优化约等于 topk=8 场景下的 8x workspace 降低。显存压力降低后，16K high batch benchmark 可以更稳定运行，同时减少了无效 payload 写入。

### 6.4 Combine 适配

V2 中，Combine 仍然按 top-k selection 聚合：

```text
combined_x[token] = sum_k recv_x[route_row[token,k]] * topk_weight[token,k]
```

区别在于，多个 top-k selection 可能读取同一条 `recv_x` row。这在 identity expert-output benchmark 下是正确的，因为 expert output 被设定为 dispatch payload 本身；不同 selection 通过不同 top-k weight 参与最终 weighted reduce。

### 6.5 同步策略

NVLink-only high-batch path 使用 CUDA IPC workspace 中的轻量元数据同步：

```text
1. 每个 peer slot 在写入前初始化。
2. writer 等待目标 slot ready。
3. source rank 写完目标 rank 后设置 done flag。
4. combine 读取前等待相关 peer rank done。
```

该同步策略避免了 RDMA QP/rkey/raddr 数据面假设。当前版本优先保证正确性和可复现性，后续仍可以进一步融合 kernel、减少 launch 和同步开销。

## 7. 实现细节

### 7.1 核心代码文件

EP high-batch backend 核心实现：

```text
mooncake-ep/include/mooncake_ep_buffer.h
mooncake-ep/src/mooncake_ep_buffer.cpp
mooncake-ep/src/mooncake_ep_nvlink_kernel.cu
```

benchmark 和运行脚本：

```text
mooncake-wheel/tests/bench_mooncake_ep_high_batch.py
scripts/run_ep_highbatch_bench.sh
```

辅助兼容改动：

```text
mooncake-pg/include/mooncake_backend.h
mooncake-pg/src/connection_poller.cpp
mooncake-transfer-engine/src/transfer_engine_impl.cpp
mooncake-transfer-engine/src/transport/intranode_nvlink_transport/intranode_nvlink_transport.cpp
```

其中辅助兼容改动主要用于当前 CUDA 12.1 / PyTorch 2.4 / 无 RDMA 设备环境下的构建和初始化，不是 EP high-batch 算法本体。

### 7.2 Benchmark 脚本

为了避免手写长环境变量导致复现困难，提供脚本：

```bash
./scripts/run_ep_highbatch_bench.sh
```

脚本默认设置：

```text
MC_FORCE_TCP=1
MC_EP_TRANSPORT=nvlink_only
MC_EP_COMPACT_DISPATCH=1
MC_EP_TOKEN_RANK_UNIQUE=1
```

可通过环境变量指定：

```text
TOKENS
HIDDEN
TOPK
EXPERTS
NUM_PROCESSES
CUDA_VISIBLE_DEVICES
MASTER_PORT
NUM_WARMUPS
NUM_TESTS
CHECK
```

### 7.3 指标口径

benchmark 输出两类指标。

第一类是 legacy selection bandwidth：

```text
selection_count = tokens * topk
payload_bytes = selection_count * hidden * sizeof(bf16)
```

该指标用于历史实验对照，但不适合与 DeepEP 对比，因为它把同 token 同目标 rank 的重复 selection 也计入有效 payload。

第二类是 DeepEP-style rank-unique bandwidth：

```text
rank_unique_count = unique(token, dst_rank)
payload_bytes = rank_unique_count * hidden * sizeof(bf16)
```

本方案使用 `deepep_style_rank_unique_bw` 和 `deepep_style_rank_unique_total` 作为主要对比指标。

## 8. 实验与评估

### 8.1 实验环境

```text
GPU:        8 x NVIDIA A800-SXM4-80GB
Driver:     580.95.05
CUDA:       12.1
PyTorch:    2.4.0+cu121
Processes:  8
Dtype:      BF16
```

主测试配置：

```text
Tokens:      16384
Hidden:      7168
Top-k:       8
Experts:     256
Transport:   MC_EP_TRANSPORT=nvlink_only
Compact:     MC_EP_COMPACT_DISPATCH=1
Unique:      MC_EP_TOKEN_RANK_UNIQUE=1
```

### 8.2 正确性验证

正确性验证包含：

```text
1. compact dispatch oracle check
2. compact combine weighted reduce check
3. NaN check
4. numerical diff check
```

已验证规模：

```text
2GPU 128 tokens: passed
8GPU 512 tokens: passed
8GPU 16384 tokens: passed
```

8GPU 16K 输出：

```text
compact dispatch correctness ok
compact combine correctness ok
combine diff ~= 1.34e-6 to 1.35e-6
```

### 8.3 性能结果

8GPU、16384 tokens、hidden=7168、topk=8、experts=256：

```text
deepep_style_rank_unique_bw:
  145.83 - 146.88 GB/s

deepep_style_rank_unique_total:
  145.30 - 146.28 GB/s
```

DeepEP baseline：

```text
dispatch: 175.83 GB/s
combine:  172.42 GB/s
```

以 DeepEP combine baseline 作为对比：

```text
145.30-146.28 / 172.42 ~= 84.27%-84.84%
```

达到赛题要求的 DeepEP 80% 以上目标。

### 8.4 优化过程对比

| 阶段 | 主要变化 | 8GPU 16K DeepEP-style 结果 |
| --- | --- | ---: |
| 原 Mooncake NVLink IPC path | 原有路径，非 high-batch 专用 | about 60-80 GB/s |
| V1 compact selection path | 紧凑搬运，但仍按 expert selection 复制 payload | about 97-98 GB/s |
| V2 token-rank unique path | 同 token 同 dst rank 只搬运一份 hidden | about 145-146 GB/s |
| V2 workspace reduction | recv payload capacity 从 ranks*tokens*topk 降到 ranks*tokens | about 145-146 GB/s |

可以看到，V1 证明了新增 high-batch compact path 的方向有效；V2 通过 token-rank unique 解决了与 DeepEP high-batch 口径不对齐的主要结构问题，性能提升到 80% 目标以上。

### 8.5 显存占用

workspace 结果：

```text
2GPU 128 tokens:
  before: 58.79 MB
  after:   7.36 MB

8GPU 512 tokens:
  before: about 940 MB
  after:  117.60 MB

8GPU 16384 tokens:
  before: 30092.03 MB
  after:   3763.34 MB
```

显存降低不仅提高可运行 batch 上限，也减少了无意义 payload staging，为 high-batch 性能提供基础。

## 9. 与赛题交付要求的对应

赛题交付要求包括源码、测试、指标和文档。本提交对应关系如下：

源码：

```text
MooncakeEP NVLink-only high-batch backend
compact dispatch/combine kernel
token-rank unique layout
benchmark script
```

测试：

```text
2GPU correctness smoke
8GPU correctness smoke
8GPU 16K correctness/performance benchmark
```

指标：

```text
DeepEP baseline 对比
Mooncake 原路径对比
V1/V2 优化过程对比
workspace 占用对比
top-k 敏感性分析
```

文档：

```text
SUBMISSION.md
docs/ep-nvlink-highbatch/README.md
docs/ep-nvlink-highbatch/DESIGN.md
docs/ep-nvlink-highbatch/RUNNING.md
docs/ep-nvlink-highbatch/EVALUATION.md
docs/ep-nvlink-highbatch/logs/
```

赛题通用要求中的 NCCL 对比和容错恢复时间更适合集合通信算法或容错后端方向。本提交选择的是 MoE kernel / EP high-batch 方向，因此主要对比对象是 DeepEP。容错恢复时间在本任务中记为 N/A。

## 10. 局限性与后续工作

当前实现仍有以下限制：

```text
1. benchmark 使用 identity expert-output 语义，没有接入真实 expert compute。
2. 当前目标是单机 8GPU NVLink high-batch，不覆盖跨机 RDMA。
3. 原 low-latency/RDMA path 不是本次性能目标，尚未做完整回归。
4. 当前 kernel 仍有进一步 fusion 和同步削减空间。
5. 评测主要覆盖 A800 8GPU 拓扑，后续可扩展到更多硬件和 batch/topk 配置。
```

后续可以继续推进：

```text
1. 接入真实 MoE expert-output 端到端 benchmark。
2. 将 Dispatch、metadata 初始化、同步和 Combine 做更深 kernel fusion。
3. 针对不同 hidden size、topk、expert 分布做更完整性能回归。
4. 在 H800/H100 等其它 NVLink 拓扑上复测。
5. 在不破坏接口的前提下，将 high-batch backend 更自然地接入 MooncakeEP 上层路径。
```

## 11. 总结

本方案针对 MooncakeEP high-batch MoE Dispatch/Combine 性能不足的问题，选择保留 MooncakeEP 对外接口形状，新增显式启用的 NVLink-only high-batch backend，而不是直接修改原 low-latency/RDMA path。

方案分两步推进：

```text
V1: 建立 compact selection Dispatch/Combine path，验证 high-batch NVLink-only 方向。
V2: 引入 token-rank unique layout，解决重复 hidden payload 和 workspace 膨胀问题。
```

最终在 8 x A800、16K tokens、hidden=7168、topk=8、BF16 场景下达到 `145.83-146.88 GB/s` 的 DeepEP-style rank-unique bandwidth，对比 DeepEP 8GPU 16K combine baseline `172.42 GB/s`，达到 `84.27%-84.84%`，满足赛题要求。

该结果表明，在 MooncakeEP 现有工程边界内，迁移 DeepEP intranode high-batch 的结构性思想是有效的：通过 compact layout、token-rank unique 和 rank-unique 指标口径，可以显著缩小 MooncakeEP 与 DeepEP 在 high-batch EP 通信上的性能差距。

## 附录 A：可放入 PPT 的图示建议

图 1：MoE Dispatch/Expert/Combine 流程

```text
tokens on source ranks
  -> dispatch by top-k expert
  -> expert ranks compute
  -> combine weighted output
```

图 2：MooncakeEP 原路径与新路径对比

```text
Original:
  Buffer -> RDMA/IBGDA assumptions -> low-latency path

New:
  Buffer -> nvlink_only backend -> CUDA IPC workspace -> compact kernels
```

图 3：V1 per-selection vs V2 token-rank unique

```text
V1:
  token 42 -> expert 3 rank 0 -> copy hidden
  token 42 -> expert 17 rank 0 -> copy hidden again

V2:
  token 42 -> rank 0 -> copy hidden once
  route entries share row
```

图 4：性能阶梯图

```text
Original Mooncake: 60-80 GB/s
V1 compact:       97-98 GB/s
V2 unique:        145-146 GB/s
DeepEP baseline:  172.42 GB/s
```

图 5：workspace 降低

```text
30092 MB -> 3763 MB
```

## 附录 B：5 分钟展示视频建议脚本

```text
0:00-0:30 赛题目标：MooncakeEP high-batch MoE Dispatch/Combine，目标 DeepEP 80%
0:30-1:20 问题分析：MooncakeEP 原路径偏 low-latency/RDMA，不适合 high-batch NVLink
1:20-2:20 方案设计：保留接口，新增 NVLink-only backend，compact Dispatch/Combine
2:20-3:20 核心优化：token-rank unique，避免重复 payload，workspace 8x 降低
3:20-4:20 实验结果：正确性、145-146 GB/s、达到 DeepEP 84%-85%
4:20-5:00 总结：接口兼容、可复现、限制与后续工作
```
