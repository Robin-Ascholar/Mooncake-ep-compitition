# Origin Comparison Artifacts

This directory keeps generated comparison artifacts between the competition branch and the upstream Mooncake baseline.

Current competition branch:

```text
ep-nvlink-compact-highbatch
```

Upstream baseline remote:

```text
origin/main
```

## Recommended Review Commands

Show all changes from upstream:

```bash
git diff origin/main..HEAD
```

Show the high-batch EP implementation and benchmark changes:

```bash
git diff origin/main..HEAD -- mooncake-ep mooncake-wheel scripts docs/ep-nvlink-highbatch
```

Show only changed file names:

```bash
git diff --name-status origin/main..HEAD
```

Show summary statistics:

```bash
git diff --stat origin/main..HEAD
```

## Generated Files

```text
origin_main_vs_ep_nvlink_code.files.txt
origin_main_vs_ep_nvlink_code.stat.txt
```

These files make the main code delta easy to inspect without opening the full GitHub diff immediately. The full patch is intentionally not stored in the repository because GitHub and `git diff origin/main..HEAD` already provide the authoritative full diff.

## Main Code Areas

Core EP high-batch backend:

```text
mooncake-ep/include/mooncake_ep_buffer.h
mooncake-ep/src/mooncake_ep_buffer.cpp
mooncake-ep/src/mooncake_ep_nvlink_kernel.cu
```

Benchmark and wrapper:

```text
mooncake-wheel/tests/bench_mooncake_ep_high_batch.py
scripts/run_ep_highbatch_bench.sh
```

Submission documentation and logs:

```text
SUBMISSION.md
docs/ep-nvlink-highbatch/
```
