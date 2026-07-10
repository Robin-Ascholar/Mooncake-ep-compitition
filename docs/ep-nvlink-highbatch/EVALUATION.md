# 实验报告

## 目标

证明 MooncakeEP 新增 NVLink-only high-batch Dispatch/Combine path 在 8GPU 高 batch 场景下达到 DeepEP baseline 的 80% 以上。

## 环境

```text
GPU:        8 x NVIDIA A800-SXM4-80GB
Driver:     580.95.05
CUDA:       12.1
PyTorch:    2.4.0+cu121
Processes:  8
```

主 benchmark 配置：

```text
Tokens:      16384
Hidden:      7168
Top-k:       8
Experts:     256
Dtype:       BF16
Transport:   MC_EP_TRANSPORT=nvlink_only
Compact:     MC_EP_COMPACT_DISPATCH=1
Unique:      MC_EP_TOKEN_RANK_UNIQUE=1
```

## 指标口径

benchmark 输出两类带宽。

`legacy_selection_bw`：

```text
selection_count = tokens * topk
payload_bytes = selection_count * hidden * sizeof(bf16)
```

该指标保留用于历史对照，但不适合作为 DeepEP 对比指标，因为它会把同 token 同目标 rank 的重复 top-k selection 也计入有效 payload。

`deepep_style_rank_unique_bw` / `deepep_style_rank_unique_total`：

```text
rank_unique_count = unique(token, dst_rank)
payload_bytes = rank_unique_count * hidden * sizeof(bf16)
```

这是本提交采用的主指标，更接近 DeepEP intranode high-batch 的 payload 统计方式。

## 正确性

benchmark 包含：

```text
compact dispatch oracle check
compact combine weighted reduce check
NaN check
numerical diff check
```

8GPU 16K tokens 已验证：

```text
compact dispatch correctness ok
compact combine correctness ok
combine diff ~= 1.34e-6 to 1.35e-6
```

## 性能结果

8GPU、16384 tokens、hidden=7168、topk=8、experts=256：

```text
deepep_style_rank_unique_bw:
  145.83 - 146.88 GB/s

deepep_style_rank_unique_total:
  145.30 - 146.28 GB/s
```

DeepEP baseline 来自 `docs/ep-nvlink-highbatch/archive/DeepEP八卡高Batch性能测试_2026-06-14.txt` 中的 8GPU 16K 记录：

```text
dispatch: 175.83 GB/s
combine:  172.42 GB/s
```

比例：

```text
145.30-146.28 / 172.42 ~= 84.27%-84.84%
```

满足赛题 80% 目标。

## 优化过程

| 阶段 | 主要变化 | 8GPU 16K DeepEP-style 结果 |
| --- | --- | ---: |
| 原 Mooncake NVLink IPC path | 原有路径，非 high-batch 专用 | about 60-80 GB/s |
| compact selection path | 紧凑搬运，但仍按 expert selection 复制 payload | about 97-98 GB/s |
| token-rank unique path | 同 token 同 dst rank 只搬运一份 hidden | about 145-146 GB/s |
| token-rank unique + workspace reduction | 降低 workspace，占用从 30092 MB 到 3763 MB | about 145-146 GB/s |

## Workspace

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

## Top-k 敏感性

token-rank unique 前，top-k 越大，同 token 同 rank 重复 payload 越明显：

| topk | duplicate ratio | selection BW | DeepEP-style BW |
| ---: | ---: | ---: | ---: |
| 1 | 1.000 | 128.8 GB/s | 128.8 GB/s |
| 2 | 1.064 | 142.3 GB/s | 133.6 GB/s |
| 4 | 1.203 | 146.0 GB/s | 121.4 GB/s |
| 8 | 1.512 | 148.3 GB/s | 98.1 GB/s |

这说明早期 per-selection compact path 虽然表面 selection BW 较高，但与 DeepEP 对齐后会因为重复 payload 下降。token-rank unique 直接针对这个问题。

## 与 NCCL / 容错指标的关系

赛题 8.4 是多个方向的通用交付要求，其中 NCCL 对比更适合集合通信算法方向，容错恢复时间更适合容错后端方向。

本提交选择的是 MoE kernel / EP high-batch 方向，因此主要对比对象是 DeepEP。正确性方面使用 dispatch oracle 和 combine weighted reduce reference；容错恢复时间在本方向中记为 N/A。

## 已知限制

- 当前 benchmark 使用 identity expert-output 语义，不包含真实 expert 计算。
- 当前路径只针对单机 8GPU NVLink high-batch。
- 原 low-latency/RDMA path 不是本次性能目标。
- DeepEP baseline 原始记录保存在 `docs/ep-nvlink-highbatch/archive/DeepEP八卡高Batch性能测试_2026-06-14.txt`，MooncakeEP 复现日志保存在 `docs/ep-nvlink-highbatch/logs/`。
