#ifndef MOONCAKE_EP_BUFFER_H
#define MOONCAKE_EP_BUFFER_H

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mooncake_ibgda/memheap.h>
#include <mooncake_ibgda/mlx5gda.h>
#include <mooncake_ep_api.cuh>
#include <mooncake_ep_configs.cuh>
#include <mooncake_ep_event.h>
#include <mooncake_ep_exception.cuh>
#include <torch/torch.h>

namespace mooncake {

inline size_t ep_align_up_size(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

inline size_t compact_dispatch_buffer_size_hint(
    int num_max_dispatch_tokens_per_rank, int hidden, int num_ranks) {
    const int max_topk = 8;
    const char* token_rank_unique_env = std::getenv("MC_EP_TOKEN_RANK_UNIQUE");
    const bool token_rank_unique =
        token_rank_unique_env != nullptr &&
        std::strcmp(token_rank_unique_env, "0") != 0;
    const size_t route_capacity =
        static_cast<size_t>(num_max_dispatch_tokens_per_rank) * max_topk;
    const size_t recv_capacity =
        static_cast<size_t>(num_ranks) *
        static_cast<size_t>(num_max_dispatch_tokens_per_rank) *
        (token_rank_unique ? 1 : max_topk);
    const size_t compact_meta_bytes =
        ep_align_up_size(128ULL + (1 + static_cast<size_t>(num_ranks) * 2) *
                                      sizeof(int) +
                             route_capacity * sizeof(int) * 2 +
                             recv_capacity * sizeof(int) * 3,
                         128ULL);
    const size_t compact_x_bytes =
        ep_align_up_size(recv_capacity * hidden * sizeof(nv_bfloat16),
                         NUM_BUFFER_ALIGNMENT_BYTES);
    return 2 * ep_align_up_size(compact_meta_bytes + compact_x_bytes,
                                NUM_BUFFER_ALIGNMENT_BYTES);
}

struct BufferLayout {
    int* rdma_send_signal_buffer;
    int* rdma_recv_signal_buffer;
    void* rdma_send_data_buffer;
    void* rdma_recv_data_buffer;
};

struct BufferPair {
    size_t total_bytes = 0;
    BufferLayout buffers[2];

    template <typename out_ptr_t = void*, typename count_ptr_t = uint8_t*,
              typename in_ptr_t = void*>
    static out_ptr_t advance(const in_ptr_t& ptr, size_t count) {
        return reinterpret_cast<out_ptr_t>(reinterpret_cast<count_ptr_t>(ptr) +
                                           count);
    }

    BufferPair(void* rdma_buffer, int num_max_dispatch_tokens_per_rank,
               int hidden, int num_ranks, int num_experts) {
        size_t signaling_buffer_bytes = num_experts * sizeof(int);
        size_t send_recv_buffer_bytes =
            num_experts * num_max_dispatch_tokens_per_rank *
            (2 * sizeof(int4) + hidden * sizeof(nv_bfloat16));
        for (int i = 0; i < 2; ++i) {
            size_t rdma_base_offset = total_bytes +
                                      2 * i * signaling_buffer_bytes +
                                      2 * i * send_recv_buffer_bytes;
            buffers[i] = {
                advance<int*>(rdma_buffer, rdma_base_offset),
                advance<int*>(rdma_buffer,
                              rdma_base_offset + signaling_buffer_bytes),
                advance<int*>(rdma_buffer,
                              rdma_base_offset + 2 * signaling_buffer_bytes),
                advance<int*>(rdma_buffer, rdma_base_offset +
                                               2 * signaling_buffer_bytes +
                                               send_recv_buffer_bytes),
            };
        }
        total_bytes += 4 * signaling_buffer_bytes + 4 * send_recv_buffer_bytes;
    }
};

struct MooncakeEpBuffer {
   private:
    // Device info and communication
    int device_id;
    int rank, num_ranks;
    int clock_rate_khz;

    // MXA Buffer
    int buffer_idx{};
    int64_t num_ep_buffer_bytes;
    void* gdr_buffer = nullptr;

    // IBGDA
    static constexpr size_t CTRL_BUF_SIZE = 1024ULL * 1024 * 1024;  // 1024 MiB
    void* ctrl_buf = nullptr;
    // RDMA memory region for `gdr_buffer`. Must be nullptr when IBGDA init
    // fails.
    ibv_mr* mr = nullptr;
    std::vector<mlx5gda_qp*> qps;
    ibv_gid gid;
    void* raddrs = nullptr;
    void* rkeys = nullptr;
    void* qp_devctxs = nullptr;
    std::string device_name;
    bool is_roce_ = false;
    bool ibgda_disabled_ = false;
    int gid_index_ = -1;  // Dynamically discovered GID index
    int USE_QP_COUNT = MAX_QP_COUNT;

    mlx5dv_devx_umem* ctrl_buf_umem;
    ibv_pd* pd;
    mlx5dv_pd mpd;
    memheap* ctrl_buf_heap;

    // Fabric memory (MNNVL)
    bool use_fabric_mem_ = false;
    CUmemGenericAllocationHandle fabric_mem_handle_{};
    size_t fabric_alloc_size_ = 0;

    // NVLink P2P
    int32_t* nvlink_available = nullptr;
    void** ipc_peer_ptrs_host = nullptr;
    void** ipc_peer_ptrs = nullptr;
    bool p2p_ipc_all_enabled_ = false;
    bool nvlink_only_ = false;
    int nvlink_dispatch_seq_ = 1;
    int nvlink_combine_seq_ = 1;

    // Stream for communication
    at::cuda::CUDAStream comm_stream;

    // Workspace
    void* workspace = nullptr;

   public:
    MooncakeEpBuffer(int rank, int num_ranks, int64_t num_ep_buffer_bytes,
                     std::string device_name);

    ~MooncakeEpBuffer() noexcept(false);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor,
               torch::Tensor, torch::Tensor, std::optional<EventHandle>,
               std::optional<std::function<void()>>>
    dispatch(const torch::Tensor& x, const torch::Tensor& topk_idx,
             torch::Tensor& active_ranks, int num_max_dispatch_tokens_per_rank,
             int num_experts, int timeout_us, bool use_fp8, bool async,
             bool return_recv_hook);

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
               torch::Tensor, torch::Tensor, int, int,
               std::optional<EventHandle>>
    compact_dispatch(const torch::Tensor& x, const torch::Tensor& topk_idx,
                     torch::Tensor& active_ranks,
                     int num_max_dispatch_tokens_per_rank, int num_experts,
                     bool async);

    std::tuple<torch::Tensor, std::optional<EventHandle>>
    compact_combine(const torch::Tensor& topk_idx,
                    const torch::Tensor& topk_weights,
                    torch::Tensor& active_ranks,
                    int num_max_dispatch_tokens_per_rank, int num_experts,
                    int dispatch_buffer_idx, int dispatch_done_seq,
                    bool async, const std::optional<torch::Tensor>& out);

    std::tuple<torch::Tensor, std::optional<EventHandle>,
               std::optional<std::function<void()>>>
    combine(const torch::Tensor& x, const torch::Tensor& topk_idx,
            const torch::Tensor& topk_weights, const torch::Tensor& src_info,
            const torch::Tensor& layout_range, torch::Tensor& active_ranks,
            int num_max_dispatch_tokens_per_rank, int num_experts,
            int timeout_us, bool zero_copy, bool async, bool return_recv_hook,
            const std::optional<torch::Tensor>& out);

    torch::Tensor get_next_combine_buffer(int num_max_dispatch_tokens_per_rank,
                                          int hidden, int num_experts);

    int init_ibgda();

    bool ibgda_disabled() { return ibgda_disabled_; }

    bool is_roce() { return is_roce_; }

    bool is_nvlink_only() { return nvlink_only_; }

    // Decide whether EP can safely run CUDA kernels (\"fast-path\").
    //
    // There are two independent ways EP kernels can work:
    // - IBGDA RDMA path: requires successful IBGDA init (qps/mr/etc).
    // - NVLink P2P+IPC path: requires full P2P+IPC across ranks on the same
    // node.
    //
    // IMPORTANT INVARIANT:
    // If `p2p_ipc_all_enabled_ == true`, `sync_nvlink_ipc_handles()` guarantees
    // `nvlink_available[dst_rank] == 1` for every rank pair, so the CUDA
    // kernels will never take the IBGDA branch and therefore do NOT require
    // `qps`.
    bool use_fast_path() {
        if (!ibgda_disabled_) {
            return true;  // IBGDA available
        }
        // IBGDA disabled: only allow fast-path if we can rely on NVLink
        // P2P+IPC.
        if (!p2p_ipc_all_enabled_) {
            LOG(WARNING) << "Failed to initialize IBGDA. "
                         << "Using fallback implementation. "
                         << "Performance will be degraded.";
        }
        return p2p_ipc_all_enabled_;
    }

    void update_local_qpns();

    void sync_ib(const std::vector<int64_t>& remote_addrs,
                 const std::vector<int32_t>& remote_keys,
                 const std::vector<int32_t>& remote_qpns,
                 const std::vector<int32_t>& remote_lids,
                 const std::vector<int>& active_ranks_mask);

    void sync_roce(const std::vector<int64_t>& remote_addrs,
                   const std::vector<int32_t>& remote_keys,
                   const std::vector<int32_t>& remote_qpns,
                   const std::vector<int64_t>& subnet_prefixes,
                   const std::vector<int64_t>& interface_ids,
                   const std::vector<int>& active_ranks_mask);

    std::tuple<int64_t, int32_t> get_mr_info() {
        EP_HOST_ASSERT(!nvlink_only_ && mr != nullptr);
        return {(int64_t)mr->addr, (int32_t)mr->rkey};
    }

    std::tuple<int64_t, int64_t> get_gid() {
        EP_HOST_ASSERT(!nvlink_only_);
        return {(int64_t)gid.global.subnet_prefix,
                (int64_t)gid.global.interface_id};
    }

    std::vector<int32_t> get_local_qpns() {
        EP_HOST_ASSERT(!nvlink_only_);
        std::vector<int32_t> local_qpns;
        for (int i = 0; i < USE_QP_COUNT; ++i) {
            local_qpns.push_back((int32_t)qps[i]->qpn);
        }
        return local_qpns;
    }

    std::vector<int32_t> get_local_lids() {
        EP_HOST_ASSERT(!nvlink_only_);
        std::vector<int32_t> local_lids;
        for (int i = 0; i < USE_QP_COUNT; ++i) {
            local_lids.push_back((int32_t)qps[i]->port_attr.lid);
        }
        return local_lids;
    }

    std::vector<int32_t> get_ipc_handle();
    void sync_nvlink_ipc_handles(
        const std::vector<std::vector<int32_t>>& remote_handles,
        const std::vector<int>& active_ranks_mask);
};

inline size_t get_ep_buffer_size_hint(int num_max_dispatch_tokens_per_rank,
                                      int hidden, int num_ranks,
                                      int num_experts) {
    const char* transport = std::getenv("MC_EP_TRANSPORT");
    if (transport != nullptr && std::strcmp(transport, "nvlink_only") == 0) {
        const int max_topk = 8;
        const size_t msg_bytes =
            ((static_cast<size_t>(hidden) * sizeof(nv_bfloat16) +
              sizeof(int4) + NUM_BUFFER_ALIGNMENT_BYTES - 1) /
             NUM_BUFFER_ALIGNMENT_BYTES) *
            NUM_BUFFER_ALIGNMENT_BYTES;
        const size_t max_messages =
            static_cast<size_t>(num_ranks) *
            static_cast<size_t>(num_max_dispatch_tokens_per_rank) * max_topk;
        const size_t metadata_bytes = 64ULL * 1024 * 1024;
        size_t total_bytes = 2 * max_messages * msg_bytes + metadata_bytes;
        const char* compact_dispatch = std::getenv("MC_EP_COMPACT_DISPATCH");
        if (compact_dispatch != nullptr &&
            std::strcmp(compact_dispatch, "0") != 0) {
            return compact_dispatch_buffer_size_hint(
                num_max_dispatch_tokens_per_rank, hidden, num_ranks);
        }
        const char* direct_dispatch = std::getenv("MC_EP_DIRECT_DISPATCH");
        if (direct_dispatch != nullptr &&
            std::strcmp(direct_dispatch, "0") != 0) {
            const int num_local_experts = num_experts / num_ranks;
            const size_t direct_x_bytes =
                static_cast<size_t>(num_local_experts) * num_ranks *
                num_max_dispatch_tokens_per_rank * hidden *
                sizeof(nv_bfloat16);
            const size_t direct_src_info_bytes =
                static_cast<size_t>(num_local_experts) * num_ranks *
                num_max_dispatch_tokens_per_rank * sizeof(int);
            const size_t direct_meta_bytes =
                1024ULL * 1024ULL +
                static_cast<size_t>(num_local_experts) * num_ranks *
                    (sizeof(int) * 2 + sizeof(int64_t));
            total_bytes += 2 * (direct_x_bytes + direct_src_info_bytes +
                                direct_meta_bytes);
        }
        return total_bytes;
    }
    return BufferPair(nullptr, num_max_dispatch_tokens_per_rank, hidden,
                      num_ranks, num_experts)
        .total_bytes;
}

}  // namespace mooncake

#endif  // MOONCAKE_EP_BUFFER_H
