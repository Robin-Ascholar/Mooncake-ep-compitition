# 设计说明：MooncakeEP NVLink-only High-Batch Backend

## 背景

MooncakeEP 原路径更偏 low-latency EP 通信，内部包含 RDMA/IBGDA、QP、raddr/rkey、TransferEngine 等假设。虽然原代码里有 NVLink IPC 相关能力，但控制流、buffer layout、同步和注册逻辑仍然嵌在低延迟/RDMA 路径中。

高 batch MoE Dispatch/Combine 的主要瓶颈不同：

```text
low-latency path: 少量 token、启动延迟、小规模同步
high-batch path: 大量 token/top-k selection、连续 payload、NVLink 带宽、紧凑 layout
```

因此本提交采用的方案是：

```text
保留 MooncakeEP 对外接口形状；
新增显式启用的 NVLink-only high-batch backend；
不把原 RDMA low-latency path 硬改成 high-batch path。
```

## 接口边界

MooncakeEP 对外接口形状保持不变：

```python
buffer = Buffer(group, num_ep_buffer_bytes)
recv_x, recv_count, handle, event, hook = buffer.dispatch(...)
combined_x, event, hook = buffer.combine(...)
```

benchmark 中为了直接验证 high-batch 数据通路，调用 compact 接口：

```python
recv_x, src_rank, src_token, expert, recv_count, src_count, handle, event = buffer.compact_dispatch(...)
combined_x, event = buffer.compact_combine(...)
```

新路径由环境变量显式启用：

```bash
MC_EP_TRANSPORT=nvlink_only
MC_EP_COMPACT_DISPATCH=1
MC_EP_TOKEN_RANK_UNIQUE=1
```

默认接口形状不变，旧路径不会被本提交强制替换。

## Compact Dispatch

compact dispatch 直接通过 CUDA IPC/NVLink peer pointer 写入目标 rank 的 workspace。

流程：

```text
1. 每个 rank 读取本地 token hidden states 和 topk_idx。
2. 根据 expert id 计算 dst_rank。
3. 在 dst_rank compact recv buffer 中分配连续 row。
4. 将 BF16 hidden payload 写到目标 rank workspace。
5. 写入 src_rank、src_token、expert、route_rank、route_row 等元数据。
6. combine 阶段用 route metadata 找回 payload。
```

主要元数据：

```text
recv_count              每个目标 rank 收到多少 payload row
src_count[src_rank]     每个源 rank 写入多少 payload row
route_rank[token,k]     top-k selection 的目标 rank
route_row[token,k]      top-k selection 对应的 recv row
src_rank[row]           recv row 来源 rank
src_token[row]          recv row 来源 token
expert[row]             recv row 对应 expert
recv_x[row, hidden]     BF16 hidden payload
```

## Token-Rank Unique

原 compact selection path 的问题是按 expert selection 搬运 payload：

```text
row = (src_rank, token, expert_selection)
recv_capacity = num_ranks * tokens * topk
```

如果同一个 token 的多个 top-k expert 落在同一个 dst_rank，这会重复搬运相同 hidden vector。

token-rank unique 改为：

```text
row = (src_rank, token, dst_rank)
route_capacity = tokens * topk
recv_capacity  = num_ranks * tokens
```

即 route 数组仍然保留每个 top-k selection 的映射，但 payload row 按 token-rank destination 去重。

示例：

```text
token 42:
  expert 3  -> dst_rank 0 -> row 100
  expert 17 -> dst_rank 0 -> row 100
  expert 88 -> dst_rank 2 -> row 250
```

这样 rank 0 只收到一次 token 42 的 hidden payload，多个 selection 共享同一个 `route_row`。

## Compact Combine

当前 benchmark 使用 identity expert-output 语义，expert 输出等于 dispatch 收到的 hidden payload。combine 验证 weighted reduce：

```text
combined_x[token] = sum_k recv_x[route_row[token,k]] * topk_weight[token,k]
```

token-rank unique 模式下，多个 selection 可以读取同一条 `recv_x` row，但使用不同 top-k 权重。这保持 benchmark 语义正确，同时避免 dispatch 重复搬运。

## Workspace

旧 compact selection layout：

```text
recv_capacity = num_ranks * tokens * topk
```

token-rank unique layout：

```text
route_capacity = tokens * topk
recv_capacity  = num_ranks * tokens
```

8GPU、16384 tokens、topk=8、hidden=7168、BF16 下：

```text
before: 30092.03 MB
after:   3763.34 MB
```

这个优化同时降低显存压力和无效 payload 写入，是当前性能提升的关键。

## 同步

高 batch path 不依赖 RDMA QP/rkey/raddr 数据面，而使用 CUDA IPC workspace 中的轻量同步元数据。

当前策略：

```text
1. peer slot 写入前初始化。
2. writer 等待目标 slot ready。
3. source rank 写完目标 rank 后设置 done flag。
4. combine 读取前等待相关 peer rank done。
```

第一版优先保证正确性和可复现性。后续可继续做 kernel fusion 和同步削减。

## 与 DeepEP 的关系

本提交没有复制 DeepEP 源码，而是在 MooncakeEP 工程边界内迁移 DeepEP intranode high-batch 的结构性思想：

```text
1. 单机 NVLink high-batch path 独立于 RDMA low-latency path。
2. 使用 compact payload layout。
3. 真实 payload 按 token-rank destination 统计。
4. 避免同 token 同 rank 的 top-k selection 重复搬运 hidden。
5. 用 rank-unique 口径与 DeepEP 结果对齐。
```

## 辅助兼容改动

当前工作树还包含少量 PG/TransferEngine 改动：

```text
mooncake-pg/include/mooncake_backend.h
mooncake-pg/src/connection_poller.cpp
mooncake-transfer-engine/src/transfer_engine_impl.cpp
mooncake-transfer-engine/src/transport/intranode_nvlink_transport/intranode_nvlink_transport.cpp
```

它们主要用于当前 CUDA 12.1 / PyTorch 2.4 / 无 RDMA 环境的构建和运行兼容，不是 high-batch EP 算法本体。
