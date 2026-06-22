# origin/main 与 NVLink compact 分支对比说明

当前分支：

```text
ep-nvlink-compact-highbatch
```

官方基线：

```text
origin/main
```

本分支相对官方基线只有两个提交：

```text
cdd5999 Add NVLink-only compact EP high-batch path
37585dd Add NVLink high-batch experiment docs
```

## 快速查看命令

查看全部改动：

```bash
git diff origin/main..HEAD
```

只看代码改动，不看实验文档：

```bash
git diff origin/main..HEAD -- mooncake-ep mooncake-wheel
```

只看文件列表：

```bash
git diff --name-status origin/main..HEAD
```

只看代码改动统计：

```bash
git diff --stat origin/main..HEAD -- mooncake-ep mooncake-wheel
```

## 已生成的对比文件

```text
comparison/origin_main_vs_ep_nvlink_code.files.txt
comparison/origin_main_vs_ep_nvlink_code.stat.txt
comparison/origin_main_vs_ep_nvlink_code.patch
```

其中：

```text
origin_main_vs_ep_nvlink_code.files.txt
```

是代码改动文件列表。

```text
origin_main_vs_ep_nvlink_code.stat.txt
```

是代码改动行数摘要。

```text
origin_main_vs_ep_nvlink_code.patch
```

是完整代码 patch，可以直接看到每一行改动。

## 代码改动摘要

代码侧共 9 个文件变化：

```text
mooncake-ep/include/mooncake_ep_api.cuh
mooncake-ep/include/mooncake_ep_buffer.h
mooncake-ep/setup.py
mooncake-ep/src/CMakeLists.txt
mooncake-ep/src/ep_py.cpp
mooncake-ep/src/mooncake_ep_buffer.cpp
mooncake-ep/src/mooncake_ep_nvlink_kernel.cu
mooncake-wheel/mooncake/mooncake_ep_buffer.py
mooncake-wheel/tests/bench_mooncake_ep_high_batch.py
```

核心变化：

1. 新增 NVLink-only compact dispatch/combine CUDA backend。
2. 保留原 MooncakeEP `dispatch/combine` API，不破坏默认 RDMA/low-latency path。
3. 新增实验接口 `compact_dispatch/compact_combine`。
4. 新增 `MC_EP_TRANSPORT=nvlink_only` 和 `MC_EP_COMPACT_DISPATCH=1` 实验路径。
5. 新增 high-batch benchmark。
6. 将实验文档放入 `docs/ep-nvlink-highbatch/`。

## GitHub 页面查看方式

在 GitHub 仓库页面切换到：

```text
ep-nvlink-compact-highbatch
```

然后可以打开 compare 页面，比较：

```text
main...ep-nvlink-compact-highbatch
```

如果 GitHub 默认分支不是官方 `main`，本地命令会更准确：

```bash
git diff origin/main..ep-nvlink-compact-highbatch -- mooncake-ep mooncake-wheel
```
