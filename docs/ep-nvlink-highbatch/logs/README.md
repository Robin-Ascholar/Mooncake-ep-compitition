# Benchmark Logs

This directory stores local reproducibility logs for the MooncakeEP high-batch NVLink submission.

Generated on 2026-07-10 in the current A800 8GPU environment.

## Files

```text
build_log.txt
  CMake build log for EP/PG Python extensions.

mooncake_2gpu_128_check.txt
  2GPU correctness smoke test, 128 tokens.

mooncake_8gpu_512_smoke.txt
  8GPU correctness smoke test, 512 tokens.

mooncake_8gpu_16k_check.txt
  Main 8GPU 16K correctness and performance run.

mooncake_8gpu_init_only.txt
  8GPU init-only check.
```

## Main Result

From `mooncake_8gpu_16k_check.txt`:

```text
deepep_style_rank_unique_bw:    145.83 - 146.88 GB/s
deepep_style_rank_unique_total: 145.30 - 146.28 GB/s
compact dispatch correctness ok
compact combine correctness ok
```

DeepEP 8GPU 16K baseline is documented in:

```text
docs/ep-nvlink-highbatch/archive/DeepEP八卡高Batch性能测试_2026-06-14.txt
```

The relevant baseline row is:

```text
16384 tokens: dispatch 175.83 GB/s, combine 172.42 GB/s
```
