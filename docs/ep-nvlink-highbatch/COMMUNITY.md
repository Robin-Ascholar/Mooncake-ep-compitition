# 社区贡献说明

## 提交形式

建议以公开 GitHub 仓库形式提交：

```text
https://github.com/Robin-Ascholar/Mooncake-ep-compitition
```

如后续向官方 GitLink 仓库提交 PR，可在这里补充 PR 链接。

## 关联任务

本提交对应：

```text
8.2 基础任务第二项：
为 Mooncake EP 实现针对高 batch size 场景的 MoE Dispatch/Combine 高吞吐 kernel。
```

## 改动范围

核心 EP 改动：

```text
mooncake-ep/include/mooncake_ep_buffer.h
mooncake-ep/src/mooncake_ep_buffer.cpp
mooncake-ep/src/mooncake_ep_nvlink_kernel.cu
mooncake-wheel/tests/bench_mooncake_ep_high_batch.py
scripts/run_ep_highbatch_bench.sh
```

环境兼容改动：

```text
mooncake-pg/include/mooncake_backend.h
mooncake-pg/src/connection_poller.cpp
mooncake-transfer-engine/src/transfer_engine_impl.cpp
mooncake-transfer-engine/src/transport/intranode_nvlink_transport/intranode_nvlink_transport.cpp
```

## 未完成事项

- 接入真实 MoE expert-output 端到端 benchmark。
- 对原 low-latency/RDMA path 做完整回归。
- 进一步融合 kernel，减少同步和 launch 开销。
- 在更多 GPU 拓扑和不同 token/top-k 配置上扩展回归数据。

## 说明

本提交的目标是比赛高 batch MoE Dispatch/Combine 性能，不声称替代 Mooncake 的所有通信后端，也不覆盖容错后端方向。
