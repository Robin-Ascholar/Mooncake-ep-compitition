# CCF Mooncake Competition Submission

## Selected Task

This repository is submitted for CCF Mooncake task 8.2, basic task 2:

```text
Implement high-throughput MoE Dispatch/Combine kernels for Mooncake EP under high batch size.
The target is at least 80% of DeepEP throughput on 8 GPUs.
```

## What Was Implemented

This fork keeps the MooncakeEP public Buffer interface shape and adds an opt-in NVLink-only high-batch backend for single-node 8GPU Expert Parallelism communication.

The optimized path is enabled by:

```bash
MC_EP_TRANSPORT=nvlink_only
MC_EP_COMPACT_DISPATCH=1
MC_EP_TOKEN_RANK_UNIQUE=1
```

Core changes:

```text
mooncake-ep/include/mooncake_ep_buffer.h
mooncake-ep/src/mooncake_ep_buffer.cpp
mooncake-ep/src/mooncake_ep_nvlink_kernel.cu
mooncake-wheel/tests/bench_mooncake_ep_high_batch.py
scripts/run_ep_highbatch_bench.sh
```

## Main Contribution

The key optimization is a token-rank unique compact layout:

```text
old payload row: (src_rank, token, expert_selection)
new payload row: (src_rank, token, dst_rank)
```

When multiple top-k experts of the same token are located on the same destination GPU, the hidden vector is transferred once and shared by all corresponding route entries.

This reduces the 8GPU 16K workspace from about 30092 MB to about 3763 MB and improves the DeepEP-style rank-unique throughput to about 145-146 GB/s.

## Main Result

Environment:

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

Result:

```text
deepep_style_rank_unique_bw:    145.83-146.88 GB/s
deepep_style_rank_unique_total: 145.30-146.28 GB/s
DeepEP 8GPU 16K combine baseline: 172.42 GB/s
Ratio: 84.27%-84.84%
```

## Reproduction

Build:

```bash
cd Mooncake
env CPATH=/output/local/usr/include:/output/local/usr/include/x86_64-linux-gnu:/output/local/usr/include/jsoncpp \
LIBRARY_PATH=/output/local/usr/lib/x86_64-linux-gnu \
LD_LIBRARY_PATH=/output/local/usr/lib/x86_64-linux-gnu \
PATH=/output/local/usr/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
/output/local/usr/bin/cmake --build ./build_ep_abi0 -j4
```

Run the main 8GPU benchmark:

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

Detailed instructions are in [RUNNING.md](docs/ep-nvlink-highbatch/RUNNING.md).

## Documentation Map

- [Design](docs/ep-nvlink-highbatch/DESIGN.md)
- [Evaluation](docs/ep-nvlink-highbatch/EVALUATION.md)
- [Running](docs/ep-nvlink-highbatch/RUNNING.md)
- [Solution Draft for Report/PPT](docs/ep-nvlink-highbatch/SOLUTION_DRAFT.md)
- [Community and Remaining Work](docs/ep-nvlink-highbatch/COMMUNITY.md)
- [Submission Checklist](docs/ep-nvlink-highbatch/SUBMISSION_CHECKLIST.md)
- [Benchmark Logs](docs/ep-nvlink-highbatch/logs/README.md)
- [Origin Comparison Artifacts](docs/ep-nvlink-highbatch/comparison/README_origin_diff.md)

## Scope and Limitations

- This submission targets single-node 8GPU NVLink high-batch MooncakeEP.
- It does not implement a fault-tolerant backend.
- The benchmark uses identity expert-output semantics to validate Dispatch/Combine communication and weighted combine correctness.
- The original low-latency/RDMA path is not the target of this optimization.
