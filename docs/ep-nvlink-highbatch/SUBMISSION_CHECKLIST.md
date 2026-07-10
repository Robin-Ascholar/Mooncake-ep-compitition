# 提交检查清单

## 必备材料

- [ ] 源码仓库可公开访问。
- [ ] `docs/ep-nvlink-highbatch/README.md` 说明赛题方向、完成内容、核心贡献和使用方式。
- [ ] `docs/ep-nvlink-highbatch/RUNNING.md` 包含环境依赖、构建命令、启动命令、测试命令。
- [ ] `docs/ep-nvlink-highbatch/EVALUATION.md` 包含实验环境、baseline、指标和结果分析。
- [ ] `docs/ep-nvlink-highbatch/DESIGN.md` 说明接口边界、数据流、layout、同步和限制。
- [ ] `docs/ep-nvlink-highbatch/COMMUNITY.md` 说明仓库地址、PR 情况和未完成事项。
- [ ] `scripts/run_ep_highbatch_bench.sh` 可直接运行。
- [ ] `docs/ep-nvlink-highbatch/logs/` 中保留关键 benchmark 输出。

## 建议保留日志

```text
docs/ep-nvlink-highbatch/logs/build_log.txt
docs/ep-nvlink-highbatch/logs/mooncake_2gpu_128_check.txt
docs/ep-nvlink-highbatch/logs/mooncake_8gpu_512_smoke.txt
docs/ep-nvlink-highbatch/logs/mooncake_8gpu_16k_check.txt
docs/ep-nvlink-highbatch/archive/DeepEP八卡高Batch性能测试_2026-06-14.txt
docs/ep-nvlink-highbatch/archive/MooncakeEP_IPC与DeepEP高Batch对比_2026-06-19.txt
```

如果部分 baseline 日志没有原始文件，至少应在 `EVALUATION.md` 中说明数值来源。

## 提交前建议重跑

```bash
cd Mooncake
env CPATH=/output/local/usr/include:/output/local/usr/include/x86_64-linux-gnu:/output/local/usr/include/jsoncpp \
LIBRARY_PATH=/output/local/usr/lib/x86_64-linux-gnu \
LD_LIBRARY_PATH=/output/local/usr/lib/x86_64-linux-gnu \
PATH=/output/local/usr/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
/output/local/usr/bin/cmake --build ./build_ep_abi0 -j4
```

```bash
MC_EP_TOKEN_RANK_UNIQUE=1 TOKENS=128 NUM_PROCESSES=2 CUDA_VISIBLE_DEVICES=0,1 MASTER_PORT=29822 NUM_WARMUPS=1 NUM_TESTS=2 ./scripts/run_ep_highbatch_bench.sh
```

```bash
MC_EP_TOKEN_RANK_UNIQUE=1 TOKENS=512 NUM_PROCESSES=8 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MASTER_PORT=29823 NUM_WARMUPS=1 NUM_TESTS=2 ./scripts/run_ep_highbatch_bench.sh
```

```bash
MC_EP_TOKEN_RANK_UNIQUE=1 TOKENS=16384 NUM_PROCESSES=8 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MASTER_PORT=29825 NUM_WARMUPS=1 NUM_TESTS=2 ./scripts/run_ep_highbatch_bench.sh
```

## 汇报重点

- 不是重写 Mooncake，而是在 MooncakeEP 接口形状下新增 high-batch NVLink-only backend。
- 最关键优化是 token-rank unique。
- DeepEP 对齐指标是 `deepep_style_rank_unique_bw` / `deepep_style_rank_unique_total`。
- 当前 8GPU 16K 结果约 145-146 GB/s，约为 DeepEP 172 GB/s 的 84%-85%。
