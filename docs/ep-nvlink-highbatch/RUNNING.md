# 构建与运行说明

## 环境依赖

已验证环境：

```text
GPU:        8 x NVIDIA A800-SXM4-80GB
Driver:     580.95.05
CUDA:       12.1
PyTorch:    2.4.0+cu121
Python:     3.10
```

高 batch benchmark 需要单机 8 卡 NVLink 拓扑。当前环境无 RDMA 设备时，控制面使用 TCP fallback：

```bash
MC_FORCE_TCP=1
```

## 构建

在本环境中使用：

```bash
cd Mooncake
env CPATH=/output/local/usr/include:/output/local/usr/include/x86_64-linux-gnu:/output/local/usr/include/jsoncpp \
LIBRARY_PATH=/output/local/usr/lib/x86_64-linux-gnu \
LD_LIBRARY_PATH=/output/local/usr/lib/x86_64-linux-gnu \
PATH=/output/local/usr/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
/output/local/usr/bin/cmake --build ./build_ep_abi0 -j4
```

如果评测环境的本地依赖路径不同，需要相应调整 `CPATH`、`LIBRARY_PATH`、`LD_LIBRARY_PATH` 和 cmake 路径。

## 运行脚本

推荐使用：

```bash
./scripts/run_ep_highbatch_bench.sh
```

脚本会设置：

```text
MC_FORCE_TCP=1
MC_EP_TRANSPORT=nvlink_only
MC_EP_COMPACT_DISPATCH=1
MC_EP_TOKEN_RANK_UNIQUE=1
PYTHONPATH=mooncake-wheel:mooncake-wheel/tests
LD_LIBRARY_PATH=...
```

可通过环境变量修改规模：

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

## 正确性测试

2GPU smoke：

```bash
cd Mooncake
MC_EP_TOKEN_RANK_UNIQUE=1 \
TOKENS=128 \
NUM_PROCESSES=2 \
CUDA_VISIBLE_DEVICES=0,1 \
MASTER_PORT=29822 \
NUM_WARMUPS=1 \
NUM_TESTS=2 \
./scripts/run_ep_highbatch_bench.sh
```

8GPU smoke：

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

期望输出包含：

```text
compact dispatch correctness ok
compact combine correctness ok
fallback=False
```

## 性能测试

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

只测性能、不做 correctness check：

```bash
cd Mooncake
MC_EP_TOKEN_RANK_UNIQUE=1 \
CHECK=0 \
TOKENS=16384 \
NUM_PROCESSES=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
MASTER_PORT=29826 \
NUM_WARMUPS=1 \
NUM_TESTS=3 \
./scripts/run_ep_highbatch_bench.sh
```

## 初始化时间

可以使用 init-only 模式观察初始化是否成功：

```bash
cd Mooncake
INIT_ONLY=1 \
MC_EP_TOKEN_RANK_UNIQUE=1 \
TOKENS=512 \
NUM_PROCESSES=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
MASTER_PORT=29827 \
./scripts/run_ep_highbatch_bench.sh
```

## 常见日志

无 RDMA 环境下出现以下日志通常不是失败：

```text
No RDMA devices found
Using TCP transport (MC_FORCE_TCP set)
Preferred HCA list is empty
```

关键是最终输出中应看到：

```text
runtime_nvlink_only=True
fast_path=True
fallback=False
```
