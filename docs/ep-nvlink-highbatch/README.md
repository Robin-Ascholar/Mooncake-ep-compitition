# MooncakeEP High-Batch NVLink 提交说明

## 赛题方向

本提交对应 CCF Mooncake 赛题 8.2 基础任务第二项：

```text
为 Mooncake EP 实现针对高 batch size 场景的 MoE Dispatch/Combine 高吞吐 kernel。
目标是在 8 GPU 环境下，与 DeepEP 对比吞吐不低于其 80%。
```

本工作聚焦单机 8 卡 NVLink high-batch Expert Parallelism 通信，不覆盖跨机 RDMA 或容错后端任务。

## 文件结构

正式提交材料：

```text
README.md                 赛题方向、核心贡献和主结果
DESIGN.md                 设计说明
RUNNING.md                构建与复现命令
EVALUATION.md             实验报告和指标口径
SOLUTION_DRAFT.md         方案文档 / PPT / 展示视频正文草稿
COMMUNITY.md              社区贡献说明和未完成事项
SUBMISSION_CHECKLIST.md   提交检查清单
```

支撑材料：

```text
logs/                     构建、正确性和性能测试输出
comparison/               与 upstream origin/main 的 diff 辅助材料
archive/                  开发过程记录和早期实验文档
```

评审优先阅读顺序建议：

```text
1. ../../SUBMISSION.md
2. README.md
3. EVALUATION.md
4. RUNNING.md
5. DESIGN.md
6. SOLUTION_DRAFT.md
```

## 核心贡献

- 保留 MooncakeEP 对外 Buffer 接口形状，新增显式启用的 NVLink-only high-batch backend。
- 新增 compact Dispatch/Combine 数据通路，避免沿用原 low-latency/RDMA 路径中的稀疏 buffer 布局。
- 实现 token-rank unique 布局：同一个 token 的多个 top-k expert 如果落在同一个目标 rank，只搬运一次 hidden payload。
- 将 8GPU 16K token 场景下 workspace 从约 30092 MB 降到约 3763 MB。
- 新增 DeepEP-style rank-unique 统计口径，用于与 DeepEP intranode high-batch benchmark 对齐。
- 提供可直接运行的 benchmark 脚本：`scripts/run_ep_highbatch_bench.sh`。

## 主要结果

测试环境：

```text
GPU:        8 x NVIDIA A800-SXM4-80GB
Driver:     580.95.05
CUDA:       12.1
PyTorch:    2.4.0+cu121
Tokens:     16384
Hidden:     7168
Top-k:      8
Experts:    256
Dtype:      BF16
```

主结果：

```text
MooncakeEP optimized NVLink-only path:
  deepep_style_rank_unique_bw:    145.83-146.88 GB/s
  deepep_style_rank_unique_total: 145.30-146.28 GB/s

DeepEP baseline:
  16K combine bandwidth about 172.42 GB/s

Ratio:
  about 84%-85%
```

因此当前结果达到赛题要求的 DeepEP 80% 以上。

## 快速运行

8GPU 16K 主测试：

```bash
cd Mooncake
MC_EP_TOKEN_RANK_UNIQUE=1 \
TOKENS=16384 \
NUM_PROCESSES=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
MASTER_PORT=29825 \
NUM_WARMUPS=1 \
NUM_TESTS=2 \
./scripts/run_ep_highbatch_bench.sh
```

8GPU smoke test：

```bash
cd Mooncake
MC_EP_TOKEN_RANK_UNIQUE=1 \
TOKENS=512 \
NUM_PROCESSES=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
MASTER_PORT=29823 \
NUM_WARMUPS=1 \
NUM_TESTS=2 \
./scripts/run_ep_highbatch_bench.sh
```

更多构建和测试命令见 [RUNNING.md](RUNNING.md)。

## 代码位置

核心实现：

```text
mooncake-ep/include/mooncake_ep_buffer.h
mooncake-ep/src/mooncake_ep_buffer.cpp
mooncake-ep/src/mooncake_ep_nvlink_kernel.cu
```

benchmark：

```text
mooncake-wheel/tests/bench_mooncake_ep_high_batch.py
scripts/run_ep_highbatch_bench.sh
```

提交说明：

```text
docs/ep-nvlink-highbatch/DESIGN.md
docs/ep-nvlink-highbatch/EVALUATION.md
docs/ep-nvlink-highbatch/RUNNING.md
docs/ep-nvlink-highbatch/COMMUNITY.md
docs/ep-nvlink-highbatch/logs/README.md
docs/ep-nvlink-highbatch/comparison/README_origin_diff.md
```

## 指标说明

提交中建议使用：

```text
deepep_style_rank_unique_bw
deepep_style_rank_unique_total
```

不要使用 `legacy_selection_bw` 作为 DeepEP 对比指标。`legacy_selection_bw` 会按 top-k selection 重复计算 payload，不适合与 DeepEP intranode high-batch 的 token-rank payload 口径直接比较。

## 已知限制

- 当前 benchmark 使用 identity expert-output 语义，验证 Dispatch/Combine 通信和 weighted combine，不包含真实 expert 计算。
- 当前目标是单机 8GPU NVLink high-batch。
- 本提交不实现容错后端，容错恢复时间指标不适用于本任务方向。
- 原 low-latency/RDMA path 不是本次性能优化目标。
