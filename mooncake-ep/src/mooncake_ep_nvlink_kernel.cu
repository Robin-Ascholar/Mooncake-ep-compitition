// clang-format off

#include <cuda/atomic>

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include <mooncake_ep_api.cuh>
#include <mooncake_ep_configs.cuh>
#include <mooncake_ep_exception.cuh>

namespace mooncake {

namespace {

constexpr int kMessageHeaderBytes = 16;
constexpr int kMetadataAlignBytes = 128;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 8;
constexpr int kNvlinkCopyThreads = kWarpSize * kWarpsPerBlock;
constexpr int kMaxCopyBlocks = 512;

__host__ __device__ static inline size_t align_up_size(size_t value,
                                                       size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

__host__ __device__ static inline size_t message_bytes_for_hidden(int hidden) {
    return align_up_size(static_cast<size_t>(hidden) * sizeof(nv_bfloat16) +
                             kMessageHeaderBytes,
                         NUM_BUFFER_ALIGNMENT_BYTES);
}

__host__ __device__ static inline size_t metadata_bytes_for_ranks(int num_ranks) {
    return align_up_size(kMetadataAlignBytes +
                             NUM_MAX_NVL_PEERS * sizeof(int) +
                             static_cast<size_t>(num_ranks) *
                                 NUM_MAX_LOCAL_EXPERTS * sizeof(int64_t),
                         kMetadataAlignBytes);
}

static inline int copy_blocks_for_items(int items) {
    if (items <= 0) return 1;
    const int blocks = (items + kWarpsPerBlock - 1) / kWarpsPerBlock;
    return blocks < kMaxCopyBlocks ? blocks : kMaxCopyBlocks;
}

__host__ __device__ static inline char* dispatch_slot_base(
    void* buffer, int buffer_idx, int num_ranks, int num_max_tokens,
    int num_topk, int hidden) {
    const size_t max_messages_per_dst =
        static_cast<size_t>(num_max_tokens) * num_topk;
    const size_t per_buffer_bytes =
        metadata_bytes_for_ranks(num_ranks) +
        static_cast<size_t>(num_ranks) * max_messages_per_dst *
            message_bytes_for_hidden(hidden);
    return reinterpret_cast<char*>(buffer) + static_cast<size_t>(buffer_idx) *
                                                align_up_size(
                                                    per_buffer_bytes,
                                                    NUM_BUFFER_ALIGNMENT_BYTES);
}

__host__ __device__ static inline int* ready_ptr(char* base) {
    return reinterpret_cast<int*>(base);
}

__host__ __device__ static inline int* send_counts_ptr(char* base) {
    return reinterpret_cast<int*>(base + kMetadataAlignBytes);
}

__host__ __device__ static inline int64_t* send_layout_ptr(char* base) {
    return reinterpret_cast<int64_t*>(
        base + kMetadataAlignBytes + NUM_MAX_NVL_PEERS * sizeof(int));
}

__host__ __device__ static inline char* messages_base(char* base, int num_ranks) {
    return base + metadata_bytes_for_ranks(num_ranks);
}

static bool use_bucketed_dispatch() {
    const char* value = std::getenv("MC_EP_BUCKETED_DISPATCH");
    return value != nullptr && std::strcmp(value, "0") != 0;
}

static bool use_combine_pack_split() {
    const char* value = std::getenv("MC_EP_COMBINE_PACK_SPLIT");
    return value != nullptr && std::strcmp(value, "0") != 0;
}

static bool use_direct_zero_x() {
    const char* value = std::getenv("MC_EP_DIRECT_ZERO_X");
    return value != nullptr && std::strcmp(value, "0") != 0;
}

static bool use_compact_combine_token() {
    const char* value = std::getenv("MC_EP_COMPACT_COMBINE_TOKEN");
    return value == nullptr || std::strcmp(value, "0") != 0;
}

static bool use_token_rank_unique() {
    const char* value = std::getenv("MC_EP_TOKEN_RANK_UNIQUE");
    return value != nullptr && std::strcmp(value, "0") != 0;
}

__host__ __device__ static inline char* message_ptr(
    char* slot_base, int dst_rank, int msg_idx, int num_ranks,
    int num_max_tokens, int num_topk, int hidden) {
    const size_t max_messages_per_dst =
        static_cast<size_t>(num_max_tokens) * num_topk;
    const size_t msg_bytes = message_bytes_for_hidden(hidden);
    return messages_base(slot_base, num_ranks) +
           (static_cast<size_t>(dst_rank) * max_messages_per_dst + msg_idx) *
               msg_bytes;
}

__host__ __device__ static inline size_t direct_meta_bytes_for_ranks(
    int num_ranks, int num_local_experts, int num_max_tokens) {
    return align_up_size(kMetadataAlignBytes +
                             static_cast<size_t>(num_ranks) *
                                 num_local_experts * sizeof(int) * 2 +
                             static_cast<size_t>(num_local_experts) *
                                 sizeof(int) +
                             static_cast<size_t>(num_local_experts) *
                                 num_ranks * sizeof(int64_t) +
                             static_cast<size_t>(num_local_experts) *
                                 num_ranks * num_max_tokens * sizeof(int),
                         kMetadataAlignBytes);
}

__host__ __device__ static inline size_t direct_output_bytes_for_shape(
    int num_ranks, int num_local_experts, int num_max_tokens, int hidden) {
    return align_up_size(static_cast<size_t>(num_local_experts) * num_ranks *
                             num_max_tokens * hidden * sizeof(nv_bfloat16),
                         NUM_BUFFER_ALIGNMENT_BYTES);
}

__host__ __device__ static inline size_t direct_slot_bytes(
    int num_ranks, int num_local_experts, int num_max_tokens, int hidden) {
    return direct_meta_bytes_for_ranks(num_ranks, num_local_experts,
                                       num_max_tokens) +
           direct_output_bytes_for_shape(num_ranks, num_local_experts,
                                         num_max_tokens, hidden);
}

__host__ __device__ static inline size_t legacy_dispatch_total_bytes(
    int num_ranks, int num_max_tokens, int num_topk, int hidden) {
    const size_t max_messages_per_dst =
        static_cast<size_t>(num_max_tokens) * num_topk;
    const size_t per_buffer_bytes =
        metadata_bytes_for_ranks(num_ranks) +
           static_cast<size_t>(num_ranks) * max_messages_per_dst *
            message_bytes_for_hidden(hidden);
    return 2 * align_up_size(per_buffer_bytes, NUM_BUFFER_ALIGNMENT_BYTES);
}

__host__ __device__ static inline char* direct_slot_base(
    void* buffer, int buffer_idx, int num_ranks, int num_local_experts,
    int num_max_tokens, int num_topk, int hidden) {
    const size_t direct_region_base =
        legacy_dispatch_total_bytes(num_ranks, num_max_tokens, num_topk,
                                    hidden);
    const size_t slot_bytes =
        align_up_size(direct_slot_bytes(num_ranks, num_local_experts,
                                        num_max_tokens, hidden),
                      NUM_BUFFER_ALIGNMENT_BYTES);
    return reinterpret_cast<char*>(buffer) + direct_region_base +
           static_cast<size_t>(buffer_idx) * slot_bytes;
}

__host__ __device__ static inline int* direct_counts_matrix_ptr(char* base) {
    return reinterpret_cast<int*>(base + kMetadataAlignBytes);
}

__host__ __device__ static inline int* direct_write_offsets_ptr(
    char* base, int num_ranks, int num_local_experts) {
    return direct_counts_matrix_ptr(base) +
           static_cast<size_t>(num_ranks) * num_local_experts;
}

__host__ __device__ static inline int* direct_recv_count_ptr(
    char* base, int num_ranks, int num_local_experts) {
    return direct_write_offsets_ptr(base, num_ranks, num_local_experts) +
           static_cast<size_t>(num_ranks) * num_local_experts;
}

__host__ __device__ static inline int64_t* direct_layout_range_ptr(
    char* base, int num_ranks, int num_local_experts) {
    return reinterpret_cast<int64_t*>(
        direct_recv_count_ptr(base, num_ranks, num_local_experts) +
        num_local_experts);
}

__host__ __device__ static inline int* direct_src_info_ptr(
    char* base, int num_ranks, int num_local_experts) {
    return reinterpret_cast<int*>(
        direct_layout_range_ptr(base, num_ranks, num_local_experts) +
        static_cast<size_t>(num_local_experts) * num_ranks);
}

__host__ __device__ static inline nv_bfloat16* direct_recv_x_ptr(
    char* base, int num_ranks, int num_local_experts, int num_max_tokens) {
    return reinterpret_cast<nv_bfloat16*>(
        base + direct_meta_bytes_for_ranks(num_ranks, num_local_experts,
                                           num_max_tokens));
}

__host__ __device__ static inline size_t compact_meta_bytes_for_shape(
    int num_ranks, int route_capacity, int recv_capacity) {
    return align_up_size(kMetadataAlignBytes +
                             (1 + num_ranks * 2) * sizeof(int) +
                             static_cast<size_t>(route_capacity) *
                                 sizeof(int) * 2 +
                             static_cast<size_t>(recv_capacity) * sizeof(int) *
                                 3,
                         kMetadataAlignBytes);
}

__host__ __device__ static inline size_t compact_output_bytes_for_shape(
    int max_recv_selections, int hidden) {
    return align_up_size(static_cast<size_t>(max_recv_selections) * hidden *
                             sizeof(nv_bfloat16),
                         NUM_BUFFER_ALIGNMENT_BYTES);
}

__host__ __device__ static inline size_t compact_slot_bytes(
    int num_ranks, int route_capacity, int recv_capacity, int hidden) {
    return compact_meta_bytes_for_shape(num_ranks, route_capacity,
                                        recv_capacity) +
           compact_output_bytes_for_shape(recv_capacity, hidden);
}

__host__ __device__ static inline char* compact_slot_base(
    void* buffer, int buffer_idx, int num_ranks, int num_max_tokens,
    int num_topk, int hidden, bool token_rank_unique) {
    const int route_capacity = num_max_tokens * num_topk;
    const int recv_capacity =
        num_ranks * num_max_tokens * (token_rank_unique ? 1 : num_topk);
    const size_t slot_bytes =
        align_up_size(compact_slot_bytes(num_ranks, route_capacity,
                                         recv_capacity, hidden),
                      NUM_BUFFER_ALIGNMENT_BYTES);
    return reinterpret_cast<char*>(buffer) +
           static_cast<size_t>(buffer_idx) * slot_bytes;
}

__host__ __device__ static inline int* compact_recv_count_ptr(char* base) {
    return reinterpret_cast<int*>(base + kMetadataAlignBytes);
}

__host__ __device__ static inline int* compact_done_ptr(char* base) {
    return compact_recv_count_ptr(base) + 1;
}

__host__ __device__ static inline int* compact_src_count_ptr(char* base,
                                                             int num_ranks) {
    return compact_done_ptr(base) + num_ranks;
}

__host__ __device__ static inline int* compact_route_rank_ptr(char* base,
                                                              int num_ranks) {
    return compact_src_count_ptr(base, num_ranks) + num_ranks;
}

__host__ __device__ static inline int* compact_route_row_ptr(
    char* base, int num_ranks, int route_capacity) {
    return compact_route_rank_ptr(base, num_ranks) + route_capacity;
}

__host__ __device__ static inline int* compact_src_rank_ptr(
    char* base, int num_ranks, int route_capacity) {
    return compact_route_row_ptr(base, num_ranks, route_capacity) +
           route_capacity;
}

__host__ __device__ static inline int* compact_src_token_ptr(
    char* base, int num_ranks, int route_capacity, int recv_capacity) {
    return compact_src_rank_ptr(base, num_ranks, route_capacity) +
           recv_capacity;
}

__host__ __device__ static inline int* compact_expert_ptr(
    char* base, int num_ranks, int route_capacity, int recv_capacity) {
    return compact_src_token_ptr(base, num_ranks, route_capacity,
                                 recv_capacity) +
           recv_capacity;
}

__host__ __device__ static inline nv_bfloat16* compact_recv_x_ptr(
    char* base, int num_ranks, int route_capacity, int recv_capacity) {
    return reinterpret_cast<nv_bfloat16*>(
        base + compact_meta_bytes_for_shape(num_ranks, route_capacity,
                                            recv_capacity));
}


__device__ static inline void store_release_system(int* ptr, int value) {
    __threadfence_system();
    cuda::atomic_ref<int, cuda::thread_scope_system> ref(*ptr);
    ref.store(value, cuda::memory_order_release);
}

__device__ static inline int load_acquire_system(int* ptr) {
    cuda::atomic_ref<int, cuda::thread_scope_system> ref(*ptr);
    return ref.load(cuda::memory_order_acquire);
}

__device__ static inline int atomic_add_system(int* ptr, int value) {
    cuda::atomic_ref<int, cuda::thread_scope_system> ref(*ptr);
    return ref.fetch_add(value, cuda::memory_order_relaxed);
}

__device__ static inline void wait_ready_value(int* ptr, int value) {
    while (load_acquire_system(ptr) < value) {
        __nanosleep(NUM_WAIT_NANOSECONDS);
    }
}

__global__ void direct_init_slot_kernel(char* local_base, int num_ranks,
                                        int num_local_experts,
                                        int num_max_tokens, int hidden,
                                        int ready_seq, bool zero_x) {
    const size_t meta_bytes =
        direct_meta_bytes_for_ranks(num_ranks, num_local_experts,
                                    num_max_tokens);
    const size_t x_elems = static_cast<size_t>(num_local_experts) * num_ranks *
                           num_max_tokens * hidden;
    const size_t src_info_count =
        static_cast<size_t>(num_local_experts) * num_ranks * num_max_tokens;
    int* src_info = direct_src_info_ptr(local_base, num_ranks, num_local_experts);
    nv_bfloat16* recv_x =
        direct_recv_x_ptr(local_base, num_ranks, num_local_experts,
                          num_max_tokens);

    for (size_t byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
         byte_idx < meta_bytes; byte_idx += static_cast<size_t>(gridDim.x) *
                                      blockDim.x) {
        reinterpret_cast<unsigned char*>(local_base)[byte_idx] = 0;
    }
    for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < src_info_count; idx += static_cast<size_t>(gridDim.x) *
                                      blockDim.x) {
        src_info[idx] = -1;
    }
    if (zero_x) {
        for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < x_elems;
             idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
            recv_x[idx] = __float2bfloat16(0.0f);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        store_release_system(ready_ptr(local_base), ready_seq);
    }
}

__global__ void direct_count_to_peer_kernel(
    void* const* ipc_peer_ptrs, const int64_t* topk_idx, int num_tokens,
    int num_topk, int num_experts, int rank, int num_ranks, int num_max_tokens,
    int hidden, int buffer_idx, int ready_seq) {
    const int total = num_tokens * num_topk;
    const int num_local_experts = num_experts / num_ranks;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t expert_id_64 = topk_idx[idx];
    if (expert_id_64 < 0 || expert_id_64 >= num_experts) return;
    const int expert_id = static_cast<int>(expert_id_64);
    const int dst_rank = expert_id / num_local_experts;
    const int local_expert = expert_id - dst_rank * num_local_experts;

    char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[dst_rank]);
    char* peer_base = direct_slot_base(peer_root, buffer_idx, num_ranks,
                                       num_local_experts, num_max_tokens,
                                       num_topk, hidden);
    wait_ready_value(ready_ptr(peer_base), ready_seq);
    int* counts = direct_counts_matrix_ptr(peer_base);
    atomic_add_system(counts + local_expert * num_ranks + rank, 1);
}

__global__ void direct_mark_count_done_kernel(
    void* const* ipc_peer_ptrs, int rank, int num_ranks,
    int num_local_experts, int num_max_tokens, int num_topk, int hidden,
    int buffer_idx, int ready_seq, int count_done_seq) {
    const int dst_rank = blockIdx.x;
    char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[dst_rank]);
    char* peer_base = direct_slot_base(peer_root, buffer_idx, num_ranks,
                                       num_local_experts, num_max_tokens,
                                       num_topk, hidden);
    wait_ready_value(ready_ptr(peer_base), ready_seq);
    store_release_system(ready_ptr(peer_base) + 1 + rank, count_done_seq);
}

__global__ void direct_wait_count_done_kernel(char* local_base, int num_ranks,
                                              int count_done_seq) {
    const int src_rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (src_rank >= num_ranks) return;
    while (load_acquire_system(ready_ptr(local_base) + 1 + src_rank) <
           count_done_seq) {
        __nanosleep(NUM_WAIT_NANOSECONDS);
    }
}

__global__ void direct_build_layout_kernel(char* local_base, int num_ranks,
                                           int num_local_experts,
                                           int layout_ready_seq) {
    const int local_expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_expert >= num_local_experts) return;

    int begin = 0;
    int* counts = direct_counts_matrix_ptr(local_base);
    int64_t* layout =
        direct_layout_range_ptr(local_base, num_ranks, num_local_experts);
    for (int src_rank = 0; src_rank < num_ranks; ++src_rank) {
        const int count = counts[local_expert * num_ranks + src_rank];
        layout[local_expert * num_ranks + src_rank] =
            (static_cast<int64_t>(begin) << 32) |
            static_cast<uint32_t>(count);
        begin += count;
    }
    direct_recv_count_ptr(local_base, num_ranks, num_local_experts)
        [local_expert] = begin;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        store_release_system(ready_ptr(local_base), layout_ready_seq);
    }
}

__global__ void direct_fill_to_peer_kernel(
    void* const* ipc_peer_ptrs, const nv_bfloat16* x, const int64_t* topk_idx,
    int num_tokens, int hidden, int num_max_tokens, int num_topk,
    int num_experts, int rank, int num_ranks, int buffer_idx,
    int layout_ready_seq) {
    const int total = num_tokens * num_topk;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    const int warp_stride = gridDim.x * kWarpsPerBlock;
    const int num_local_experts = num_experts / num_ranks;
    const int vecs = hidden * static_cast<int>(sizeof(nv_bfloat16)) /
                     static_cast<int>(sizeof(int4));

    for (int selection = blockIdx.x * kWarpsPerBlock + warp; selection < total;
         selection += warp_stride) {
        const int token_idx = selection / num_topk;
        const int64_t expert_id_64 = topk_idx[selection];
        if (expert_id_64 < 0 || expert_id_64 >= num_experts) continue;
        const int expert_id = static_cast<int>(expert_id_64);
        const int dst_rank = expert_id / num_local_experts;
        const int local_expert = expert_id - dst_rank * num_local_experts;

        char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[dst_rank]);
        char* peer_base = direct_slot_base(peer_root, buffer_idx, num_ranks,
                                           num_local_experts, num_max_tokens,
                                           num_topk, hidden);
        while (load_acquire_system(ready_ptr(peer_base)) < layout_ready_seq) {
            __nanosleep(NUM_WAIT_NANOSECONDS);
        }

        int dst_token = 0;
        if (lane == 0) {
            int* write_offsets =
                direct_write_offsets_ptr(peer_base, num_ranks,
                                         num_local_experts);
            const int offset = atomic_add_system(
                write_offsets + local_expert * num_ranks + rank, 1);
            const int64_t range =
                direct_layout_range_ptr(peer_base, num_ranks,
                                        num_local_experts)
                    [local_expert * num_ranks + rank];
            const int begin = static_cast<int>(range >> 32);
            dst_token = begin + offset;
            EP_DEVICE_ASSERT(dst_token < num_ranks * num_max_tokens);
            direct_src_info_ptr(peer_base, num_ranks, num_local_experts)
                [static_cast<size_t>(local_expert) * num_ranks *
                     num_max_tokens +
                 dst_token] = token_idx;
        }
        dst_token = __shfl_sync(0xffffffffu, dst_token, 0);

        const int4* src = reinterpret_cast<const int4*>(
            x + static_cast<size_t>(token_idx) * hidden);
        int4* dst = reinterpret_cast<int4*>(
            direct_recv_x_ptr(peer_base, num_ranks, num_local_experts,
                              num_max_tokens) +
            (static_cast<size_t>(local_expert) * num_ranks * num_max_tokens +
             dst_token) *
                hidden);
        for (int i = lane; i < vecs; i += kWarpSize) {
            dst[i] = src[i];
        }
    }
}

__global__ void direct_mark_fill_done_kernel(
    void* const* ipc_peer_ptrs, int rank, int num_ranks,
    int num_local_experts, int num_max_tokens, int num_topk, int hidden,
    int buffer_idx, int layout_ready_seq, int fill_done_seq) {
    const int dst_rank = blockIdx.x;
    char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[dst_rank]);
    char* peer_base = direct_slot_base(peer_root, buffer_idx, num_ranks,
                                       num_local_experts, num_max_tokens,
                                       num_topk, hidden);
    while (load_acquire_system(ready_ptr(peer_base)) < layout_ready_seq) {
        __nanosleep(NUM_WAIT_NANOSECONDS);
    }
    store_release_system(ready_ptr(peer_base) + 1 + num_ranks + rank,
                         fill_done_seq);
}

__global__ void direct_wait_fill_done_kernel(char* local_base, int num_ranks,
                                             int fill_done_seq) {
    const int src_rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (src_rank >= num_ranks) return;
    while (load_acquire_system(ready_ptr(local_base) + 1 + num_ranks +
                               src_rank) < fill_done_seq) {
        __nanosleep(NUM_WAIT_NANOSECONDS);
    }
}

__global__ void compact_init_slot_kernel(char* local_base, int num_ranks,
                                         int route_capacity, int recv_capacity,
                                         int ready_seq) {
    const size_t meta_bytes =
        compact_meta_bytes_for_shape(num_ranks, route_capacity,
                                     recv_capacity);
    int* route_rank = compact_route_rank_ptr(local_base, num_ranks);
    int* route_row =
        compact_route_row_ptr(local_base, num_ranks, route_capacity);
    int* src_rank =
        compact_src_rank_ptr(local_base, num_ranks, route_capacity);
    int* src_token =
        compact_src_token_ptr(local_base, num_ranks, route_capacity,
                              recv_capacity);
    int* expert =
        compact_expert_ptr(local_base, num_ranks, route_capacity,
                           recv_capacity);

    for (size_t byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
         byte_idx < meta_bytes; byte_idx += static_cast<size_t>(gridDim.x) *
                                      blockDim.x) {
        reinterpret_cast<unsigned char*>(local_base)[byte_idx] = 0;
    }
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < route_capacity; idx += gridDim.x * blockDim.x) {
        route_rank[idx] = -1;
        route_row[idx] = -1;
    }
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < recv_capacity; idx += gridDim.x * blockDim.x) {
        src_rank[idx] = -1;
        src_token[idx] = -1;
        expert[idx] = -1;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        store_release_system(ready_ptr(local_base), ready_seq);
    }
}

__global__ void compact_fill_to_peer_kernel(
    void* const* ipc_peer_ptrs, const nv_bfloat16* x, const int64_t* topk_idx,
    int num_tokens, int hidden, int num_max_tokens, int num_topk,
    int num_experts, int rank, int num_ranks, int buffer_idx,
    int ready_seq) {
    const int total = num_tokens * num_topk;
    const int route_capacity = num_max_tokens * num_topk;
    const int recv_capacity = num_ranks * num_max_tokens * num_topk;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    const int warp_stride = gridDim.x * kWarpsPerBlock;
    const int num_local_experts = num_experts / num_ranks;
    const int vecs = hidden * static_cast<int>(sizeof(nv_bfloat16)) /
                     static_cast<int>(sizeof(int4));

    for (int selection = blockIdx.x * kWarpsPerBlock + warp; selection < total;
         selection += warp_stride) {
        const int token_idx = selection / num_topk;
        const int topk_pos = selection - token_idx * num_topk;
        const int64_t expert_id_64 = topk_idx[selection];
        if (expert_id_64 < 0 || expert_id_64 >= num_experts) continue;
        const int expert_id = static_cast<int>(expert_id_64);
        const int dst_rank = expert_id / num_local_experts;
        char* local_root = reinterpret_cast<char*>(ipc_peer_ptrs[rank]);
        char* local_base = compact_slot_base(local_root, buffer_idx, num_ranks,
                                             num_max_tokens, num_topk, hidden,
                                             false);

        char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[dst_rank]);
        char* peer_base = compact_slot_base(peer_root, buffer_idx, num_ranks,
                                            num_max_tokens, num_topk, hidden,
                                            false);
        wait_ready_value(ready_ptr(peer_base), ready_seq);

        int dst_idx = 0;
        if (lane == 0) {
            const int max_messages_per_src = num_max_tokens * num_topk;
            const int local_idx = atomic_add_system(
                compact_src_count_ptr(peer_base, num_ranks) + rank, 1);
            atomic_add_system(compact_recv_count_ptr(peer_base), 1);
            EP_DEVICE_ASSERT(local_idx < max_messages_per_src);
            dst_idx = rank * max_messages_per_src + local_idx;
            EP_DEVICE_ASSERT(dst_idx < recv_capacity);
            compact_src_rank_ptr(peer_base, num_ranks,
                                 route_capacity)[dst_idx] = rank;
            compact_src_token_ptr(peer_base, num_ranks,
                                  route_capacity, recv_capacity)[dst_idx] =
                token_idx;
            compact_expert_ptr(peer_base, num_ranks,
                               route_capacity, recv_capacity)[dst_idx] =
                expert_id;
            const int route_idx = token_idx * num_topk + topk_pos;
            compact_route_rank_ptr(local_base, num_ranks)[route_idx] =
                dst_rank;
            compact_route_row_ptr(local_base, num_ranks,
                                  route_capacity)[route_idx] = dst_idx;
        }
        dst_idx = __shfl_sync(0xffffffffu, dst_idx, 0);

        const int4* src = reinterpret_cast<const int4*>(
            x + static_cast<size_t>(token_idx) * hidden);
        int4* dst = reinterpret_cast<int4*>(
            compact_recv_x_ptr(peer_base, num_ranks, route_capacity,
                               recv_capacity) +
            static_cast<size_t>(dst_idx) * hidden);
        for (int i = lane; i < vecs; i += kWarpSize) {
            dst[i] = src[i];
        }
    }
}

__global__ void compact_fill_to_peer_unique_kernel(
    void* const* ipc_peer_ptrs, const nv_bfloat16* x, const int64_t* topk_idx,
    int num_tokens, int hidden, int num_max_tokens, int num_topk,
    int num_experts, int rank, int num_ranks, int buffer_idx,
    int ready_seq) {
    const int route_capacity = num_max_tokens * num_topk;
    const int recv_capacity = num_ranks * num_max_tokens;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    const int warp_stride = gridDim.x * kWarpsPerBlock;
    const int num_local_experts = num_experts / num_ranks;
    const int max_messages_per_src = num_max_tokens;
    const int vecs = hidden * static_cast<int>(sizeof(nv_bfloat16)) /
                     static_cast<int>(sizeof(int4));

    for (int token_idx = blockIdx.x * kWarpsPerBlock + warp;
         token_idx < num_tokens; token_idx += warp_stride) {
        int dst_ranks[NUM_MAX_NVL_PEERS];
        int num_unique = 0;
        if (lane == 0) {
            for (int k = 0; k < NUM_MAX_NVL_PEERS; ++k) dst_ranks[k] = -1;
            for (int topk_pos = 0; topk_pos < num_topk; ++topk_pos) {
                const int selection = token_idx * num_topk + topk_pos;
                const int64_t expert_id_64 = topk_idx[selection];
                if (expert_id_64 < 0 || expert_id_64 >= num_experts) continue;
                const int dst_rank =
                    static_cast<int>(expert_id_64) / num_local_experts;
                bool seen = false;
                for (int i = 0; i < num_unique; ++i) {
                    if (dst_ranks[i] == dst_rank) {
                        seen = true;
                        break;
                    }
                }
                if (!seen && num_unique < NUM_MAX_NVL_PEERS) {
                    dst_ranks[num_unique++] = dst_rank;
                }
            }
        }
        num_unique = __shfl_sync(0xffffffffu, num_unique, 0);
        if (num_unique == 0) continue;

        char* local_root = reinterpret_cast<char*>(ipc_peer_ptrs[rank]);
        char* local_base = compact_slot_base(local_root, buffer_idx, num_ranks,
                                             num_max_tokens, num_topk, hidden,
                                             true);

        const int4* src = reinterpret_cast<const int4*>(
            x + static_cast<size_t>(token_idx) * hidden);
        for (int unique_idx = 0; unique_idx < num_unique; ++unique_idx) {
            int dst_rank = -1;
            if (lane == 0) dst_rank = dst_ranks[unique_idx];
            dst_rank = __shfl_sync(0xffffffffu, dst_rank, 0);
            if (dst_rank < 0 || dst_rank >= num_ranks) continue;

            char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[dst_rank]);
            char* peer_base =
                compact_slot_base(peer_root, buffer_idx, num_ranks,
                                  num_max_tokens, num_topk, hidden, true);
            wait_ready_value(ready_ptr(peer_base), ready_seq);

            int dst_idx = 0;
            if (lane == 0) {
                const int local_idx = atomic_add_system(
                    compact_src_count_ptr(peer_base, num_ranks) + rank, 1);
                atomic_add_system(compact_recv_count_ptr(peer_base), 1);
                EP_DEVICE_ASSERT(local_idx < max_messages_per_src);
                dst_idx = rank * max_messages_per_src + local_idx;
                EP_DEVICE_ASSERT(dst_idx < recv_capacity);
                compact_src_rank_ptr(peer_base, num_ranks,
                                     route_capacity)[dst_idx] = rank;
                compact_src_token_ptr(peer_base, num_ranks,
                                      route_capacity, recv_capacity)[dst_idx] =
                    token_idx;
                compact_expert_ptr(peer_base, num_ranks,
                                   route_capacity, recv_capacity)[dst_idx] =
                    -1;

                for (int topk_pos = 0; topk_pos < num_topk; ++topk_pos) {
                    const int selection = token_idx * num_topk + topk_pos;
                    const int64_t expert_id_64 = topk_idx[selection];
                    if (expert_id_64 < 0 || expert_id_64 >= num_experts)
                        continue;
                    const int selection_dst_rank =
                        static_cast<int>(expert_id_64) / num_local_experts;
                    if (selection_dst_rank != dst_rank) continue;
                    compact_route_rank_ptr(local_base, num_ranks)[selection] =
                        dst_rank;
                    compact_route_row_ptr(local_base, num_ranks,
                                          route_capacity)[selection] =
                        dst_idx;
                }
            }
            dst_idx = __shfl_sync(0xffffffffu, dst_idx, 0);

            int4* dst = reinterpret_cast<int4*>(
                compact_recv_x_ptr(peer_base, num_ranks, route_capacity,
                                   recv_capacity) +
                static_cast<size_t>(dst_idx) * hidden);
            for (int i = lane; i < vecs; i += kWarpSize) {
                dst[i] = src[i];
            }
        }
    }
}

__global__ void compact_mark_done_kernel(
    void* const* ipc_peer_ptrs, int rank, int num_ranks, int num_max_tokens,
    int num_topk, int hidden, int buffer_idx, int ready_seq,
    int done_seq, bool token_rank_unique) {
    const int dst_rank = blockIdx.x;
    char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[dst_rank]);
    char* peer_base = compact_slot_base(peer_root, buffer_idx, num_ranks,
                                        num_max_tokens, num_topk, hidden,
                                        token_rank_unique);
    wait_ready_value(ready_ptr(peer_base), ready_seq);
    store_release_system(compact_done_ptr(peer_base) + rank, done_seq);
}

__global__ void compact_wait_done_kernel(char* local_base, int num_ranks,
                                         int done_seq) {
    const int src_rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (src_rank >= num_ranks) return;
    while (load_acquire_system(compact_done_ptr(local_base) + src_rank) <
           done_seq) {
        __nanosleep(NUM_WAIT_NANOSECONDS);
    }
}

__global__ void pack_local_messages_kernel(
    char* local_base, const nv_bfloat16* x, const int64_t* topk_idx,
    int num_tokens, int hidden, int num_max_tokens, int num_topk,
    int num_experts, int rank, int num_ranks) {
    const int total = num_tokens * num_topk;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    const int warp_stride = gridDim.x * kWarpsPerBlock;
    const int num_local_experts = num_experts / num_ranks;
    const int max_messages_per_dst = num_max_tokens * num_topk;
    const int vecs = hidden * static_cast<int>(sizeof(nv_bfloat16)) /
                     static_cast<int>(sizeof(int4));

    for (int selection = blockIdx.x * kWarpsPerBlock + warp; selection < total;
         selection += warp_stride) {
        const int token_idx = selection / num_topk;
        const int topk_pos = selection - token_idx * num_topk;
        const int64_t expert_id_64 = topk_idx[selection];
        if (expert_id_64 < 0 || expert_id_64 >= num_experts) continue;

        const int expert_id = static_cast<int>(expert_id_64);
        const int dst_rank = expert_id / num_local_experts;
        const int local_expert = expert_id - dst_rank * num_local_experts;

        int msg_idx = 0;
        if (lane == 0) {
            int* send_counts = send_counts_ptr(local_base);
            msg_idx = atomicAdd(send_counts + dst_rank, 1);
            EP_DEVICE_ASSERT(msg_idx < max_messages_per_dst);

            char* msg = message_ptr(local_base, dst_rank, msg_idx, num_ranks,
                                    num_max_tokens, num_topk, hidden);
            int* header = reinterpret_cast<int*>(msg);
            header[0] = token_idx;
            header[1] = local_expert;
            header[2] = topk_pos;
            header[3] = rank;
        }
        msg_idx = __shfl_sync(0xffffffffu, msg_idx, 0);

        char* msg = message_ptr(local_base, dst_rank, msg_idx, num_ranks,
                                num_max_tokens, num_topk, hidden);
        const int4* src = reinterpret_cast<const int4*>(
            x + static_cast<size_t>(token_idx) * hidden);
        int4* dst = reinterpret_cast<int4*>(msg + kMessageHeaderBytes);
        for (int i = lane; i < vecs; i += kWarpSize) {
            dst[i] = src[i];
        }
    }
}

__global__ void mark_ready_kernel(char* local_base, int ready_seq) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        store_release_system(ready_ptr(local_base), ready_seq);
    }
}

__global__ void count_local_messages_by_expert_kernel(
    int* send_counts_by_expert, const int64_t* topk_idx, int num_tokens,
    int num_topk, int num_experts, int num_ranks) {
    const int total = num_tokens * num_topk;
    const int num_local_experts = num_experts / num_ranks;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t expert_id_64 = topk_idx[idx];
    if (expert_id_64 < 0 || expert_id_64 >= num_experts) return;

    const int expert_id = static_cast<int>(expert_id_64);
    const int dst_rank = expert_id / num_local_experts;
    const int local_expert = expert_id - dst_rank * num_local_experts;
    atomicAdd(send_counts_by_expert + dst_rank * num_local_experts +
                  local_expert,
              1);
}

__global__ void build_send_layout_kernel(char* local_base,
                                         const int* send_counts_by_expert,
                                         int num_local_experts,
                                         int num_ranks) {
    const int dst_rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst_rank >= num_ranks) return;

    int begin = 0;
    int64_t* layout = send_layout_ptr(local_base);
    for (int local_expert = 0; local_expert < num_local_experts;
         ++local_expert) {
        const int count =
            send_counts_by_expert[dst_rank * num_local_experts + local_expert];
        layout[dst_rank * NUM_MAX_LOCAL_EXPERTS + local_expert] =
            (static_cast<int64_t>(begin) << 32) |
            static_cast<uint32_t>(count);
        begin += count;
    }
    send_counts_ptr(local_base)[dst_rank] = begin;
}

__global__ void fill_local_messages_bucketed_kernel(
    char* local_base, const nv_bfloat16* x, const int64_t* topk_idx,
    int* send_write_offsets, int num_tokens, int hidden, int num_max_tokens,
    int num_topk, int num_experts, int rank, int num_ranks) {
    const int total = num_tokens * num_topk;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    const int warp_stride = gridDim.x * kWarpsPerBlock;
    const int num_local_experts = num_experts / num_ranks;
    const int max_messages_per_dst = num_max_tokens * num_topk;
    const int vecs = hidden * static_cast<int>(sizeof(nv_bfloat16)) /
                     static_cast<int>(sizeof(int4));

    for (int selection = blockIdx.x * kWarpsPerBlock + warp; selection < total;
         selection += warp_stride) {
        const int token_idx = selection / num_topk;
        const int topk_pos = selection - token_idx * num_topk;
        const int64_t expert_id_64 = topk_idx[selection];
        if (expert_id_64 < 0 || expert_id_64 >= num_experts) continue;

        const int expert_id = static_cast<int>(expert_id_64);
        const int dst_rank = expert_id / num_local_experts;
        const int local_expert = expert_id - dst_rank * num_local_experts;

        int msg_idx = 0;
        if (lane == 0) {
            const int offset = atomicAdd(
                send_write_offsets + dst_rank * num_local_experts +
                    local_expert,
                1);
            const int64_t range =
                send_layout_ptr(local_base)[dst_rank * NUM_MAX_LOCAL_EXPERTS +
                                            local_expert];
            const int begin = static_cast<int>(range >> 32);
            msg_idx = begin + offset;
            EP_DEVICE_ASSERT(msg_idx < max_messages_per_dst);

            char* msg = message_ptr(local_base, dst_rank, msg_idx, num_ranks,
                                    num_max_tokens, num_topk, hidden);
            int* header = reinterpret_cast<int*>(msg);
            header[0] = token_idx;
            header[1] = local_expert;
            header[2] = topk_pos;
            header[3] = rank;
        }
        msg_idx = __shfl_sync(0xffffffffu, msg_idx, 0);

        char* msg = message_ptr(local_base, dst_rank, msg_idx, num_ranks,
                                num_max_tokens, num_topk, hidden);
        const int4* src = reinterpret_cast<const int4*>(
            x + static_cast<size_t>(token_idx) * hidden);
        int4* dst = reinterpret_cast<int4*>(msg + kMessageHeaderBytes);
        for (int i = lane; i < vecs; i += kWarpSize) {
            dst[i] = src[i];
        }
    }
}

__device__ static inline void wait_peer_ready(char* peer_base, int ready_seq) {
    while (load_acquire_system(ready_ptr(peer_base)) < ready_seq) {
        __nanosleep(NUM_WAIT_NANOSECONDS);
    }
}

__global__ void count_recv_messages_kernel(
    int* recv_counts_matrix, void* const* ipc_peer_ptrs, int dst_rank,
    int num_ranks, int num_max_tokens, int num_topk, int hidden,
    int num_experts, int ready_seq, int buffer_idx) {
    const int src_rank = blockIdx.y;
    char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[src_rank]);
    char* peer_base = dispatch_slot_base(peer_root, buffer_idx, num_ranks,
                                         num_max_tokens, num_topk, hidden);
    wait_peer_ready(peer_base, ready_seq);

    const int count = send_counts_ptr(peer_base)[dst_rank];
    const int msg_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (msg_idx >= count) return;

    char* msg = message_ptr(peer_base, dst_rank, msg_idx, num_ranks,
                            num_max_tokens, num_topk, hidden);
    const int local_expert = reinterpret_cast<int*>(msg)[1];
    const int num_local_experts = num_experts / num_ranks;
    EP_DEVICE_ASSERT(local_expert >= 0 && local_expert < num_local_experts);
    atomicAdd(recv_counts_matrix + local_expert * num_ranks + src_rank, 1);
}

__global__ void build_layout_kernel(int* packed_recv_count,
                                    int64_t* packed_recv_layout_range,
                                    const int* recv_counts_matrix,
                                    int num_local_experts, int num_ranks) {
    const int local_expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_expert >= num_local_experts) return;

    int begin = 0;
    for (int src_rank = 0; src_rank < num_ranks; ++src_rank) {
        const int count = recv_counts_matrix[local_expert * num_ranks + src_rank];
        packed_recv_layout_range[local_expert * num_ranks + src_rank] =
            (static_cast<int64_t>(begin) << 32) |
            static_cast<uint32_t>(count);
        begin += count;
    }
    packed_recv_count[local_expert] = begin;
}

__global__ void count_recv_messages_bucketed_kernel(
    int* recv_counts_matrix, void* const* ipc_peer_ptrs, int dst_rank,
    int num_ranks, int num_max_tokens, int num_topk, int hidden,
    int num_experts, int ready_seq, int buffer_idx) {
    const int src_rank = blockIdx.y;
    const int local_expert = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_local_experts = num_experts / num_ranks;
    if (local_expert >= num_local_experts) return;

    char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[src_rank]);
    char* peer_base = dispatch_slot_base(peer_root, buffer_idx, num_ranks,
                                         num_max_tokens, num_topk, hidden);
    wait_peer_ready(peer_base, ready_seq);

    const int64_t range =
        send_layout_ptr(peer_base)[dst_rank * NUM_MAX_LOCAL_EXPERTS +
                                   local_expert];
    const int count = static_cast<int>(range & 0xffffffffu);
    recv_counts_matrix[local_expert * num_ranks + src_rank] = count;
}

__global__ void fill_recv_messages_kernel(
    nv_bfloat16* packed_recv_x, int* packed_recv_src_info,
    const int64_t* packed_recv_layout_range, int* write_offsets_matrix,
    void* const* ipc_peer_ptrs, int dst_rank, int num_ranks, int num_max_tokens,
    int num_topk, int hidden, int num_experts, int ready_seq, int buffer_idx) {
    const int src_rank = blockIdx.y;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    const int warp_stride = gridDim.x * kWarpsPerBlock;
    char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[src_rank]);
    char* peer_base = dispatch_slot_base(peer_root, buffer_idx, num_ranks,
                                         num_max_tokens, num_topk, hidden);
    wait_peer_ready(peer_base, ready_seq);

    const int count = send_counts_ptr(peer_base)[dst_rank];
    const int num_local_experts = num_experts / num_ranks;
    const int vecs = hidden * static_cast<int>(sizeof(nv_bfloat16)) /
                     static_cast<int>(sizeof(int4));

    for (int msg_idx = blockIdx.x * kWarpsPerBlock + warp; msg_idx < count;
         msg_idx += warp_stride) {
        char* msg = message_ptr(peer_base, dst_rank, msg_idx, num_ranks,
                                num_max_tokens, num_topk, hidden);
        const int* header = reinterpret_cast<int*>(msg);
        const int token_idx = header[0];
        const int local_expert = header[1];
        EP_DEVICE_ASSERT(local_expert >= 0 && local_expert < num_local_experts);

        int dst_token = 0;
        if (lane == 0) {
            const int offset = atomicAdd(write_offsets_matrix +
                                             local_expert * num_ranks + src_rank,
                                         1);
            const int64_t range =
                packed_recv_layout_range[local_expert * num_ranks + src_rank];
            const int begin = static_cast<int>(range >> 32);
            dst_token = begin + offset;
            EP_DEVICE_ASSERT(dst_token < num_ranks * num_max_tokens);
            packed_recv_src_info[local_expert * num_ranks * num_max_tokens +
                                 dst_token] = token_idx;
        }
        dst_token = __shfl_sync(0xffffffffu, dst_token, 0);

        const int4* src = reinterpret_cast<const int4*>(msg + kMessageHeaderBytes);
        int4* dst = reinterpret_cast<int4*>(
            packed_recv_x +
            (static_cast<size_t>(local_expert) * num_ranks * num_max_tokens +
             dst_token) *
                hidden);
        for (int i = lane; i < vecs; i += kWarpSize) {
            dst[i] = src[i];
        }
    }
}

__global__ void fill_recv_messages_bucketed_kernel(
    nv_bfloat16* packed_recv_x, int* packed_recv_src_info,
    const int64_t* packed_recv_layout_range, void* const* ipc_peer_ptrs,
    int dst_rank, int num_ranks, int num_max_tokens, int num_topk, int hidden,
    int num_experts, int ready_seq, int buffer_idx) {
    const int bucket = blockIdx.y;
    const int num_local_experts = num_experts / num_ranks;
    const int local_expert = bucket / num_ranks;
    const int src_rank = bucket - local_expert * num_ranks;
    if (local_expert >= num_local_experts) return;

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[src_rank]);
    char* peer_base = dispatch_slot_base(peer_root, buffer_idx, num_ranks,
                                         num_max_tokens, num_topk, hidden);
    wait_peer_ready(peer_base, ready_seq);

    const int64_t peer_range =
        send_layout_ptr(peer_base)[dst_rank * NUM_MAX_LOCAL_EXPERTS +
                                   local_expert];
    const int peer_begin = static_cast<int>(peer_range >> 32);
    const int count = static_cast<int>(peer_range & 0xffffffffu);
    const int64_t recv_range =
        packed_recv_layout_range[local_expert * num_ranks + src_rank];
    const int recv_begin = static_cast<int>(recv_range >> 32);
    const int vecs = hidden * static_cast<int>(sizeof(nv_bfloat16)) /
                     static_cast<int>(sizeof(int4));

    for (int offset = blockIdx.x * kWarpsPerBlock + warp; offset < count;
         offset += gridDim.x * kWarpsPerBlock) {
        const int msg_idx = peer_begin + offset;
        const int dst_token = recv_begin + offset;
        EP_DEVICE_ASSERT(dst_token < num_ranks * num_max_tokens);

        char* msg = message_ptr(peer_base, dst_rank, msg_idx, num_ranks,
                                num_max_tokens, num_topk, hidden);
        const int* header = reinterpret_cast<int*>(msg);
        const int token_idx = header[0];
        if (lane == 0) {
            packed_recv_src_info[local_expert * num_ranks * num_max_tokens +
                                 dst_token] = token_idx;
        }

        const int4* src = reinterpret_cast<const int4*>(msg + kMessageHeaderBytes);
        int4* dst = reinterpret_cast<int4*>(
            packed_recv_x +
            (static_cast<size_t>(local_expert) * num_ranks * num_max_tokens +
             dst_token) *
                hidden);
        for (int i = lane; i < vecs; i += kWarpSize) {
            dst[i] = src[i];
        }
    }
}

__global__ void pack_combine_messages_kernel(
    char* local_base, const nv_bfloat16* x, const int* src_info,
    const int64_t* layout_range, int num_local_experts, int hidden,
    int num_max_tokens, int num_topk, int num_experts, int rank,
    int num_ranks) {
    (void)num_experts;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    const int bucket = blockIdx.x;
    const int local_expert = bucket / num_ranks;
    const int src_rank = bucket - local_expert * num_ranks;
    if (local_expert >= num_local_experts) return;

    const int64_t range = layout_range[local_expert * num_ranks + src_rank];
    const int begin = static_cast<int>(range >> 32);
    const int count = static_cast<int>(range & 0xffffffffu);
    const int max_messages_per_dst = num_max_tokens * num_topk;
    const int vecs = hidden * static_cast<int>(sizeof(nv_bfloat16)) /
                     static_cast<int>(sizeof(int4));

    for (int offset_in_src = warp; offset_in_src < count;
         offset_in_src += kWarpsPerBlock) {
        const int packed_idx = begin + offset_in_src;
        const int token_idx =
            src_info[local_expert * num_ranks * num_max_tokens + packed_idx];
        if (token_idx < 0 || token_idx >= num_max_tokens) continue;

        int msg_idx = 0;
        if (lane == 0) {
            int* send_counts = send_counts_ptr(local_base);
            msg_idx = atomicAdd(send_counts + src_rank, 1);
            EP_DEVICE_ASSERT(msg_idx < max_messages_per_dst);

            char* msg = message_ptr(local_base, src_rank, msg_idx, num_ranks,
                                    num_max_tokens, num_topk, hidden);
            int* header = reinterpret_cast<int*>(msg);
            header[0] = token_idx;
            header[1] = rank * num_local_experts + local_expert;
            header[2] = 0;
            header[3] = rank;
        }
        msg_idx = __shfl_sync(0xffffffffu, msg_idx, 0);

        char* msg = message_ptr(local_base, src_rank, msg_idx, num_ranks,
                                num_max_tokens, num_topk, hidden);
        const int4* src = reinterpret_cast<const int4*>(
            x + (static_cast<size_t>(local_expert) * num_ranks * num_max_tokens +
                 packed_idx) *
                    hidden);
        int4* dst = reinterpret_cast<int4*>(msg + kMessageHeaderBytes);
        for (int i = lane; i < vecs; i += kWarpSize) {
            dst[i] = src[i];
        }
    }
}

__global__ void pack_combine_messages_split_kernel(
    char* local_base, const nv_bfloat16* x, const int* src_info,
    const int64_t* layout_range, int num_local_experts, int hidden,
    int num_max_tokens, int num_topk, int num_experts, int rank,
    int num_ranks) {
    (void)num_experts;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    const int bucket = blockIdx.y;
    const int local_expert = bucket / num_ranks;
    const int src_rank = bucket - local_expert * num_ranks;
    if (local_expert >= num_local_experts) return;

    const int64_t range = layout_range[local_expert * num_ranks + src_rank];
    const int begin = static_cast<int>(range >> 32);
    const int count = static_cast<int>(range & 0xffffffffu);
    const int max_messages_per_dst = num_max_tokens * num_topk;
    const int vecs = hidden * static_cast<int>(sizeof(nv_bfloat16)) /
                     static_cast<int>(sizeof(int4));

    for (int offset_in_src = blockIdx.x * kWarpsPerBlock + warp;
         offset_in_src < count; offset_in_src += gridDim.x * kWarpsPerBlock) {
        const int packed_idx = begin + offset_in_src;
        const int token_idx =
            src_info[local_expert * num_ranks * num_max_tokens + packed_idx];
        if (token_idx < 0 || token_idx >= num_max_tokens) continue;

        int msg_idx = 0;
        if (lane == 0) {
            int* send_counts = send_counts_ptr(local_base);
            msg_idx = atomicAdd(send_counts + src_rank, 1);
            EP_DEVICE_ASSERT(msg_idx < max_messages_per_dst);

            char* msg = message_ptr(local_base, src_rank, msg_idx, num_ranks,
                                    num_max_tokens, num_topk, hidden);
            int* header = reinterpret_cast<int*>(msg);
            header[0] = token_idx;
            header[1] = rank * num_local_experts + local_expert;
            header[2] = 0;
            header[3] = rank;
        }
        msg_idx = __shfl_sync(0xffffffffu, msg_idx, 0);

        char* msg = message_ptr(local_base, src_rank, msg_idx, num_ranks,
                                num_max_tokens, num_topk, hidden);
        const int4* src = reinterpret_cast<const int4*>(
            x + (static_cast<size_t>(local_expert) * num_ranks * num_max_tokens +
                 packed_idx) *
                    hidden);
        int4* dst = reinterpret_cast<int4*>(msg + kMessageHeaderBytes);
        for (int i = lane; i < vecs; i += kWarpSize) {
            dst[i] = src[i];
        }
    }
}

__global__ void reduce_combine_messages_kernel(
    float* combined_accum, void* const* ipc_peer_ptrs,
    const int64_t* topk_idx, const float* topk_weights, int dst_rank,
    int num_ranks, int num_combined_tokens, int hidden, int num_max_tokens,
    int num_topk, int num_experts, int ready_seq, int buffer_idx) {
    const int peer_rank = blockIdx.y;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    const int warp_stride = gridDim.x * kWarpsPerBlock;
    char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[peer_rank]);
    char* peer_base = dispatch_slot_base(peer_root, buffer_idx, num_ranks,
                                         num_max_tokens, num_topk, hidden);
    wait_peer_ready(peer_base, ready_seq);

    const int count = send_counts_ptr(peer_base)[dst_rank];

    for (int msg_idx = blockIdx.x * kWarpsPerBlock + warp; msg_idx < count;
         msg_idx += warp_stride) {
        char* msg = message_ptr(peer_base, dst_rank, msg_idx, num_ranks,
                                num_max_tokens, num_topk, hidden);
        const int* header = reinterpret_cast<int*>(msg);
        const int token_idx = header[0];
        const int expert_id = header[1];
        if (token_idx < 0 || token_idx >= num_combined_tokens ||
            expert_id < 0 || expert_id >= num_experts) {
            continue;
        }

        float weight = 0.0f;
        for (int k = 0; k < num_topk; ++k) {
            if (topk_idx[token_idx * num_topk + k] == expert_id) {
                weight += topk_weights[token_idx * num_topk + k];
            }
        }
        if (weight == 0.0f) continue;

        const nv_bfloat16* payload =
            reinterpret_cast<const nv_bfloat16*>(msg + kMessageHeaderBytes);
        float* dst = combined_accum + static_cast<size_t>(token_idx) * hidden;
        for (int h = lane; h < hidden; h += kWarpSize) {
            atomicAdd(dst + h, __bfloat162float(payload[h]) * weight);
        }
    }
}

__global__ void cast_combine_accum_kernel(nv_bfloat16* combined_x,
                                          const float* combined_accum,
                                          int total_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    combined_x[idx] = __float2bfloat16(combined_accum[idx]);
}

__global__ void compact_reduce_combine_kernel(
    float* combined_accum, void* const* ipc_peer_ptrs,
    const int64_t* topk_idx, const float* topk_weights, int rank,
    int num_ranks, int num_combined_tokens, int hidden, int num_max_tokens,
    int num_topk, int num_experts, int dispatch_buffer_idx,
    int dispatch_done_seq, bool token_rank_unique) {
    const int peer_rank = blockIdx.y;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    const int warp_stride = gridDim.x * kWarpsPerBlock;
    const int route_capacity = num_max_tokens * num_topk;
    const int recv_capacity =
        num_ranks * num_max_tokens * (token_rank_unique ? 1 : num_topk);

    char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[peer_rank]);
    char* peer_base =
        compact_slot_base(peer_root, dispatch_buffer_idx, num_ranks,
                          num_max_tokens, num_topk, hidden,
                          token_rank_unique);
    while (load_acquire_system(compact_done_ptr(peer_base) + rank) <
           dispatch_done_seq) {
        __nanosleep(NUM_WAIT_NANOSECONDS);
    }

    const int max_messages_per_src =
        num_max_tokens * (token_rank_unique ? 1 : num_topk);
    const int count = compact_src_count_ptr(peer_base, num_ranks)[rank];
    const int row_base = rank * max_messages_per_src;
    const nv_bfloat16* recv_x =
        compact_recv_x_ptr(peer_base, num_ranks, route_capacity,
                           recv_capacity);
    const int* src_rank =
        compact_src_rank_ptr(peer_base, num_ranks, route_capacity);
    const int* src_token =
        compact_src_token_ptr(peer_base, num_ranks, route_capacity,
                              recv_capacity);
    const int* expert =
        compact_expert_ptr(peer_base, num_ranks, route_capacity,
                           recv_capacity);

    for (int local_row = blockIdx.x * kWarpsPerBlock + warp; local_row < count;
         local_row += warp_stride) {
        const int row = row_base + local_row;
        if (src_rank[row] != rank) continue;
        const int token_idx = src_token[row];
        const int expert_id = expert[row];
        if (token_idx < 0 || token_idx >= num_combined_tokens ||
            expert_id < 0 || expert_id >= num_experts) {
            continue;
        }

        float weight = 0.0f;
        for (int k = 0; k < num_topk; ++k) {
            if (topk_idx[token_idx * num_topk + k] == expert_id) {
                weight += topk_weights[token_idx * num_topk + k];
            }
        }
        if (weight == 0.0f) continue;

        const nv_bfloat16* payload =
            recv_x + static_cast<size_t>(row) * hidden;
        float* dst = combined_accum + static_cast<size_t>(token_idx) * hidden;
        for (int h = lane; h < hidden; h += kWarpSize) {
            atomicAdd(dst + h, __bfloat162float(payload[h]) * weight);
        }
    }
}

__global__ void compact_wait_route_done_kernel(
    void* const* ipc_peer_ptrs, int rank, int num_ranks, int num_max_tokens,
    int num_topk, int hidden, int dispatch_buffer_idx, int dispatch_done_seq,
    bool token_rank_unique) {
    const int peer_rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (peer_rank >= num_ranks) return;
    char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[peer_rank]);
    char* peer_base =
        compact_slot_base(peer_root, dispatch_buffer_idx, num_ranks,
                          num_max_tokens, num_topk, hidden,
                          token_rank_unique);
    while (load_acquire_system(compact_done_ptr(peer_base) + rank) <
           dispatch_done_seq) {
        __nanosleep(NUM_WAIT_NANOSECONDS);
    }
}

__global__ void compact_token_combine_kernel(
    nv_bfloat16* combined_x, void* const* ipc_peer_ptrs,
    const int64_t* topk_idx, const float* topk_weights, int rank,
    int num_ranks, int num_combined_tokens, int hidden, int num_max_tokens,
    int num_topk, int num_experts, int dispatch_buffer_idx,
    bool token_rank_unique) {
    const int elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elems = num_combined_tokens * hidden;
    if (elem_idx >= total_elems) return;

    const int token_idx = elem_idx / hidden;
    const int h = elem_idx - token_idx * hidden;
    const int route_capacity = num_max_tokens * num_topk;
    const int recv_capacity =
        num_ranks * num_max_tokens * (token_rank_unique ? 1 : num_topk);

    char* local_root = reinterpret_cast<char*>(ipc_peer_ptrs[rank]);
    char* local_base =
        compact_slot_base(local_root, dispatch_buffer_idx, num_ranks,
                          num_max_tokens, num_topk, hidden,
                          token_rank_unique);
    const int* route_rank = compact_route_rank_ptr(local_base, num_ranks);
    const int* route_row =
        compact_route_row_ptr(local_base, num_ranks, route_capacity);

    float accum = 0.0f;
    for (int k = 0; k < num_topk; ++k) {
        const int selection = token_idx * num_topk + k;
        const int64_t expert_id = topk_idx[selection];
        if (expert_id < 0 || expert_id >= num_experts) continue;

        const int peer_rank = route_rank[selection];
        const int row = route_row[selection];
        if (peer_rank < 0 || peer_rank >= num_ranks || row < 0 ||
            row >= recv_capacity) {
            continue;
        }

        char* peer_root = reinterpret_cast<char*>(ipc_peer_ptrs[peer_rank]);
        char* peer_base =
            compact_slot_base(peer_root, dispatch_buffer_idx, num_ranks,
                              num_max_tokens, num_topk, hidden,
                              token_rank_unique);
        const nv_bfloat16* recv_x =
            compact_recv_x_ptr(peer_base, num_ranks, route_capacity,
                               recv_capacity);
        const float weight = topk_weights[selection];
        accum += __bfloat162float(
                     recv_x[static_cast<size_t>(row) * hidden + h]) *
                 weight;
    }
    combined_x[elem_idx] = __float2bfloat16(accum);
}

}  // namespace

void nvlink_only_dispatch_bf16(
    void* packed_recv_x, int* packed_recv_src_info,
    int64_t* packed_recv_layout_range, int* packed_recv_count,
    int32_t* active_ranks, void* local_buffer, void* const* ipc_peer_ptrs,
    const void* x, const int64_t* topk_idx, int num_tokens, int hidden,
    int num_max_dispatch_tokens_per_rank, int num_topk, int num_experts,
    int rank, int num_ranks, void* workspace, cudaStream_t stream,
    int buffer_idx, int ready_seq, size_t num_ep_buffer_bytes) {
    (void)active_ranks;
    EP_HOST_ASSERT(num_topk <= 8);
    EP_HOST_ASSERT(num_ranks <= NUM_MAX_NVL_PEERS);
    EP_HOST_ASSERT(hidden % (sizeof(int4) / sizeof(nv_bfloat16)) == 0);
    EP_HOST_ASSERT(num_tokens <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(num_experts % num_ranks == 0);

    const int num_local_experts = num_experts / num_ranks;
    const int max_messages_per_dst = num_max_dispatch_tokens_per_rank * num_topk;
    const size_t per_buffer_bytes =
        metadata_bytes_for_ranks(num_ranks) +
        static_cast<size_t>(num_ranks) * max_messages_per_dst *
            message_bytes_for_hidden(hidden);
    EP_HOST_ASSERT((static_cast<size_t>(buffer_idx) + 1) *
                       align_up_size(per_buffer_bytes,
                                     NUM_BUFFER_ALIGNMENT_BYTES) <=
                   static_cast<size_t>(num_ep_buffer_bytes));

    char* local_base = dispatch_slot_base(local_buffer, buffer_idx, num_ranks,
                                          num_max_dispatch_tokens_per_rank,
                                          num_topk, hidden);
    CUDA_CHECK(cudaMemsetAsync(local_base, 0,
                               metadata_bytes_for_ranks(num_ranks),
                               stream));
    CUDA_CHECK(cudaMemsetAsync(packed_recv_count, 0,
                               static_cast<size_t>(num_local_experts) *
                                   sizeof(int),
                               stream));
    CUDA_CHECK(cudaMemsetAsync(packed_recv_layout_range, 0,
                               static_cast<size_t>(num_local_experts) *
                                   num_ranks * sizeof(int64_t),
                               stream));
    CUDA_CHECK(cudaMemsetAsync(packed_recv_src_info, 0xFF,
                               static_cast<size_t>(num_local_experts) *
                                   num_ranks *
                                   num_max_dispatch_tokens_per_rank *
                                   sizeof(int),
                               stream));
    int* recv_counts_matrix = reinterpret_cast<int*>(workspace);
    int* write_offsets_matrix =
        recv_counts_matrix + num_local_experts * num_ranks;
    CUDA_CHECK(cudaMemsetAsync(recv_counts_matrix, 0,
                               static_cast<size_t>(num_local_experts) *
                                   num_ranks * sizeof(int) * 2,
                               stream));

    const int threads = kNvlinkCopyThreads;
    const int selections = num_tokens * num_topk;
    const int pack_blocks = copy_blocks_for_items(selections);
    const bool bucketed_dispatch = use_bucketed_dispatch();
    int* send_counts_by_expert =
        write_offsets_matrix + num_local_experts * num_ranks;
    int* send_write_offsets =
        send_counts_by_expert + num_local_experts * num_ranks;
    if (bucketed_dispatch) {
        CUDA_CHECK(cudaMemsetAsync(send_counts_by_expert, 0,
                                   static_cast<size_t>(num_local_experts) *
                                       num_ranks * sizeof(int) * 2,
                                   stream));
        const int count_threads = 256;
        const int count_blocks = (selections + count_threads - 1) / count_threads;
        count_local_messages_by_expert_kernel<<<count_blocks, count_threads, 0,
                                                stream>>>(
            send_counts_by_expert, topk_idx, num_tokens, num_topk,
            num_experts, num_ranks);
        CUDA_CHECK(cudaGetLastError());

        const int send_layout_threads = 128;
        const int send_layout_blocks =
            (num_ranks + send_layout_threads - 1) / send_layout_threads;
        build_send_layout_kernel<<<send_layout_blocks, send_layout_threads, 0,
                                   stream>>>(
            local_base, send_counts_by_expert, num_local_experts, num_ranks);
        CUDA_CHECK(cudaGetLastError());

        fill_local_messages_bucketed_kernel<<<pack_blocks, threads, 0, stream>>>(
            local_base, reinterpret_cast<const nv_bfloat16*>(x), topk_idx,
            send_write_offsets, num_tokens, hidden,
            num_max_dispatch_tokens_per_rank, num_topk, num_experts, rank,
            num_ranks);
        CUDA_CHECK(cudaGetLastError());
    } else {
        pack_local_messages_kernel<<<pack_blocks, threads, 0, stream>>>(
            local_base, reinterpret_cast<const nv_bfloat16*>(x), topk_idx,
            num_tokens, hidden, num_max_dispatch_tokens_per_rank, num_topk,
            num_experts, rank, num_ranks);
        CUDA_CHECK(cudaGetLastError());
    }

    mark_ready_kernel<<<1, 1, 0, stream>>>(local_base, ready_seq);
    CUDA_CHECK(cudaGetLastError());

    if (bucketed_dispatch) {
        const int count_bucket_threads = 128;
        dim3 count_grid(
            (num_local_experts + count_bucket_threads - 1) /
                count_bucket_threads,
            num_ranks);
        count_recv_messages_bucketed_kernel<<<count_grid, count_bucket_threads,
                                               0, stream>>>(
            recv_counts_matrix, ipc_peer_ptrs, rank, num_ranks,
            num_max_dispatch_tokens_per_rank, num_topk, hidden, num_experts,
            ready_seq, buffer_idx);
        CUDA_CHECK(cudaGetLastError());
    } else {
        dim3 count_grid((max_messages_per_dst + threads - 1) / threads,
                        num_ranks);
        count_recv_messages_kernel<<<count_grid, threads, 0, stream>>>(
            recv_counts_matrix, ipc_peer_ptrs, rank, num_ranks,
            num_max_dispatch_tokens_per_rank, num_topk, hidden, num_experts,
            ready_seq, buffer_idx);
        CUDA_CHECK(cudaGetLastError());
    }

    const int layout_threads = 128;
    const int layout_blocks =
        (num_local_experts + layout_threads - 1) / layout_threads;
    build_layout_kernel<<<layout_blocks, layout_threads, 0, stream>>>(
        packed_recv_count, packed_recv_layout_range, recv_counts_matrix,
        num_local_experts, num_ranks);
    CUDA_CHECK(cudaGetLastError());

    if (bucketed_dispatch) {
        dim3 fill_grid(copy_blocks_for_items(max_messages_per_dst),
                       num_local_experts * num_ranks);
        fill_recv_messages_bucketed_kernel<<<fill_grid, threads, 0, stream>>>(
            reinterpret_cast<nv_bfloat16*>(packed_recv_x), packed_recv_src_info,
            packed_recv_layout_range, ipc_peer_ptrs, rank, num_ranks,
            num_max_dispatch_tokens_per_rank, num_topk, hidden, num_experts,
            ready_seq, buffer_idx);
        CUDA_CHECK(cudaGetLastError());
    } else {
        CUDA_CHECK(cudaMemsetAsync(write_offsets_matrix, 0,
                                   static_cast<size_t>(num_local_experts) *
                                       num_ranks * sizeof(int),
                                   stream));
        dim3 fill_grid(copy_blocks_for_items(max_messages_per_dst), num_ranks);
        fill_recv_messages_kernel<<<fill_grid, threads, 0, stream>>>(
            reinterpret_cast<nv_bfloat16*>(packed_recv_x), packed_recv_src_info,
            packed_recv_layout_range, write_offsets_matrix, ipc_peer_ptrs, rank,
            num_ranks, num_max_dispatch_tokens_per_rank, num_topk, hidden,
            num_experts, ready_seq, buffer_idx);
        CUDA_CHECK(cudaGetLastError());
    }
}

void nvlink_only_dispatch_direct_bf16(
    int32_t* active_ranks, void* local_buffer, void* const* ipc_peer_ptrs,
    const void* x, const int64_t* topk_idx, int num_tokens, int hidden,
    int num_max_dispatch_tokens_per_rank, int num_topk, int num_experts,
    int rank, int num_ranks, cudaStream_t stream, int buffer_idx,
    int ready_seq, size_t num_ep_buffer_bytes) {
    (void)active_ranks;
    EP_HOST_ASSERT(num_topk <= 8);
    EP_HOST_ASSERT(num_ranks <= NUM_MAX_NVL_PEERS);
    EP_HOST_ASSERT(hidden % (sizeof(int4) / sizeof(nv_bfloat16)) == 0);
    EP_HOST_ASSERT(num_tokens <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(num_experts % num_ranks == 0);

    const int num_local_experts = num_experts / num_ranks;
    const size_t region_base =
        legacy_dispatch_total_bytes(num_ranks,
                                    num_max_dispatch_tokens_per_rank,
                                    num_topk, hidden);
    const size_t slot_bytes =
        align_up_size(direct_slot_bytes(num_ranks, num_local_experts,
                                        num_max_dispatch_tokens_per_rank,
                                        hidden),
                      NUM_BUFFER_ALIGNMENT_BYTES);
    EP_HOST_ASSERT(region_base + (static_cast<size_t>(buffer_idx) + 1) *
                                     slot_bytes <=
                   static_cast<size_t>(num_ep_buffer_bytes));

    char* local_base =
        direct_slot_base(local_buffer, buffer_idx, num_ranks,
                         num_local_experts,
                         num_max_dispatch_tokens_per_rank, num_topk, hidden);

    const int threads = kNvlinkCopyThreads;
    const size_t init_items =
        direct_meta_bytes_for_ranks(num_ranks, num_local_experts,
                                    num_max_dispatch_tokens_per_rank) +
        direct_output_bytes_for_shape(num_ranks, num_local_experts,
                                      num_max_dispatch_tokens_per_rank,
                                      hidden);
    const int init_blocks =
        static_cast<int>(std::min<size_t>((init_items + threads - 1) / threads,
                                          kMaxCopyBlocks));
    const int count_done_seq = ready_seq + 1;
    const int layout_ready_seq = ready_seq + 2;
    const int fill_done_seq = ready_seq + 3;
    const bool zero_x = use_direct_zero_x();

    direct_init_slot_kernel<<<init_blocks, threads, 0, stream>>>(
        local_base, num_ranks, num_local_experts,
        num_max_dispatch_tokens_per_rank, hidden, ready_seq, zero_x);
    CUDA_CHECK(cudaGetLastError());

    const int selections = num_tokens * num_topk;
    const int count_threads = 256;
    const int count_blocks = (selections + count_threads - 1) / count_threads;
    direct_count_to_peer_kernel<<<count_blocks, count_threads, 0, stream>>>(
        ipc_peer_ptrs, topk_idx, num_tokens, num_topk, num_experts, rank,
        num_ranks, num_max_dispatch_tokens_per_rank, hidden, buffer_idx,
        ready_seq);
    CUDA_CHECK(cudaGetLastError());

    direct_mark_count_done_kernel<<<num_ranks, 1, 0, stream>>>(
        ipc_peer_ptrs, rank, num_ranks, num_local_experts,
        num_max_dispatch_tokens_per_rank, num_topk, hidden, buffer_idx,
        ready_seq, count_done_seq);
    CUDA_CHECK(cudaGetLastError());

    direct_wait_count_done_kernel<<<1, 128, 0, stream>>>(
        local_base, num_ranks, count_done_seq);
    CUDA_CHECK(cudaGetLastError());

    const int layout_threads = 128;
    const int layout_blocks =
        (num_local_experts + layout_threads - 1) / layout_threads;
    direct_build_layout_kernel<<<layout_blocks, layout_threads, 0, stream>>>(
        local_base, num_ranks, num_local_experts, layout_ready_seq);
    CUDA_CHECK(cudaGetLastError());

    const int fill_blocks = copy_blocks_for_items(selections);
    direct_fill_to_peer_kernel<<<fill_blocks, threads, 0, stream>>>(
        ipc_peer_ptrs, reinterpret_cast<const nv_bfloat16*>(x), topk_idx,
        num_tokens, hidden, num_max_dispatch_tokens_per_rank, num_topk,
        num_experts, rank, num_ranks, buffer_idx, layout_ready_seq);
    CUDA_CHECK(cudaGetLastError());

    direct_mark_fill_done_kernel<<<num_ranks, 1, 0, stream>>>(
        ipc_peer_ptrs, rank, num_ranks, num_local_experts,
        num_max_dispatch_tokens_per_rank, num_topk, hidden, buffer_idx,
        layout_ready_seq, fill_done_seq);
    CUDA_CHECK(cudaGetLastError());

    direct_wait_fill_done_kernel<<<1, 128, 0, stream>>>(
        local_base, num_ranks, fill_done_seq);
    CUDA_CHECK(cudaGetLastError());
}

void nvlink_only_compact_dispatch_bf16(
    void* compact_recv_x, int* compact_src_rank, int* compact_src_token,
    int* compact_expert, int* compact_recv_count, int32_t* active_ranks,
    void* local_buffer, void* const* ipc_peer_ptrs, const void* x,
    const int64_t* topk_idx, int num_tokens, int hidden,
    int num_max_dispatch_tokens_per_rank, int num_topk, int num_experts,
    int rank, int num_ranks, cudaStream_t stream, int buffer_idx,
    int ready_seq, size_t num_ep_buffer_bytes) {
    (void)compact_recv_x;
    (void)compact_src_rank;
    (void)compact_src_token;
    (void)compact_expert;
    (void)compact_recv_count;
    (void)active_ranks;
    EP_HOST_ASSERT(num_topk <= 8);
    EP_HOST_ASSERT(num_ranks <= NUM_MAX_NVL_PEERS);
    EP_HOST_ASSERT(hidden % (sizeof(int4) / sizeof(nv_bfloat16)) == 0);
    EP_HOST_ASSERT(num_tokens <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(num_experts % num_ranks == 0);

    const bool token_rank_unique = use_token_rank_unique();
    const int route_capacity = num_max_dispatch_tokens_per_rank * num_topk;
    const int recv_capacity =
        num_ranks * num_max_dispatch_tokens_per_rank *
        (token_rank_unique ? 1 : num_topk);
    const size_t slot_bytes =
        align_up_size(compact_slot_bytes(num_ranks, route_capacity,
                                         recv_capacity, hidden),
                      NUM_BUFFER_ALIGNMENT_BYTES);
    EP_HOST_ASSERT((static_cast<size_t>(buffer_idx) + 1) * slot_bytes <=
                   static_cast<size_t>(num_ep_buffer_bytes));

    char* local_base =
        compact_slot_base(local_buffer, buffer_idx, num_ranks,
                          num_max_dispatch_tokens_per_rank, num_topk, hidden,
                          token_rank_unique);

    const int threads = kNvlinkCopyThreads;
    const size_t init_items =
        compact_meta_bytes_for_shape(num_ranks, route_capacity,
                                     recv_capacity);
    const int init_blocks =
        static_cast<int>(std::min<size_t>((init_items + threads - 1) / threads,
                                          kMaxCopyBlocks));
    const int done_seq = ready_seq + 1;

    compact_init_slot_kernel<<<init_blocks, threads, 0, stream>>>(
        local_base, num_ranks, route_capacity, recv_capacity, ready_seq);
    CUDA_CHECK(cudaGetLastError());

    if (token_rank_unique) {
        const int fill_blocks = copy_blocks_for_items(num_tokens);
        compact_fill_to_peer_unique_kernel<<<fill_blocks, threads, 0, stream>>>(
            ipc_peer_ptrs, reinterpret_cast<const nv_bfloat16*>(x), topk_idx,
            num_tokens, hidden, num_max_dispatch_tokens_per_rank, num_topk,
            num_experts, rank, num_ranks, buffer_idx, ready_seq);
    } else {
        const int selections = num_tokens * num_topk;
        const int fill_blocks = copy_blocks_for_items(selections);
        compact_fill_to_peer_kernel<<<fill_blocks, threads, 0, stream>>>(
            ipc_peer_ptrs, reinterpret_cast<const nv_bfloat16*>(x), topk_idx,
            num_tokens, hidden, num_max_dispatch_tokens_per_rank, num_topk,
            num_experts, rank, num_ranks, buffer_idx, ready_seq);
    }
    CUDA_CHECK(cudaGetLastError());

    compact_mark_done_kernel<<<num_ranks, 1, 0, stream>>>(
        ipc_peer_ptrs, rank, num_ranks, num_max_dispatch_tokens_per_rank,
        num_topk, hidden, buffer_idx, ready_seq, done_seq,
        token_rank_unique);
    CUDA_CHECK(cudaGetLastError());

    compact_wait_done_kernel<<<1, 128, 0, stream>>>(
        local_base, num_ranks, done_seq);
    CUDA_CHECK(cudaGetLastError());
}

void nvlink_only_compact_combine_bf16(
    void* combined_x, float* combined_accum, void* local_buffer,
    void* const* ipc_peer_ptrs, const int64_t* topk_idx,
    const float* topk_weights, int num_combined_tokens, int hidden,
    int num_max_dispatch_tokens_per_rank, int num_topk, int num_experts,
    int rank, int num_ranks, cudaStream_t stream, int dispatch_buffer_idx,
    int dispatch_done_seq) {
    (void)local_buffer;
    const bool token_combine = use_compact_combine_token();
    const bool token_rank_unique = use_token_rank_unique();
    EP_HOST_ASSERT(num_topk <= 8);
    EP_HOST_ASSERT(num_ranks <= NUM_MAX_NVL_PEERS);
    EP_HOST_ASSERT(hidden % (sizeof(int4) / sizeof(nv_bfloat16)) == 0);
    EP_HOST_ASSERT(num_combined_tokens <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(num_experts % num_ranks == 0);

    const int threads = kNvlinkCopyThreads;
    if (token_combine) {
        const int wait_blocks = (num_ranks + threads - 1) / threads;
        compact_wait_route_done_kernel<<<wait_blocks, threads, 0, stream>>>(
            ipc_peer_ptrs, rank, num_ranks, num_max_dispatch_tokens_per_rank,
            num_topk, hidden, dispatch_buffer_idx, dispatch_done_seq,
            token_rank_unique);
        CUDA_CHECK(cudaGetLastError());

        const int total_elems = num_combined_tokens * hidden;
        const int combine_blocks = (total_elems + threads - 1) / threads;
        compact_token_combine_kernel<<<combine_blocks, threads, 0, stream>>>(
            reinterpret_cast<nv_bfloat16*>(combined_x), ipc_peer_ptrs,
            topk_idx, topk_weights, rank, num_ranks, num_combined_tokens,
            hidden, num_max_dispatch_tokens_per_rank, num_topk, num_experts,
            dispatch_buffer_idx, token_rank_unique);
        CUDA_CHECK(cudaGetLastError());
    } else {
        CUDA_CHECK(cudaMemsetAsync(combined_accum, 0,
                                   static_cast<size_t>(num_combined_tokens) *
                                       hidden * sizeof(float),
                                   stream));
        const int selections = num_combined_tokens * num_topk;
        dim3 reduce_grid(copy_blocks_for_items(selections), num_ranks);
        compact_reduce_combine_kernel<<<reduce_grid, threads, 0, stream>>>(
            combined_accum, ipc_peer_ptrs, topk_idx, topk_weights, rank,
            num_ranks, num_combined_tokens, hidden,
            num_max_dispatch_tokens_per_rank, num_topk, num_experts,
            dispatch_buffer_idx, dispatch_done_seq, token_rank_unique);
        CUDA_CHECK(cudaGetLastError());

        const int total_elems = num_combined_tokens * hidden;
        const int cast_blocks = (total_elems + threads - 1) / threads;
        cast_combine_accum_kernel<<<cast_blocks, threads, 0, stream>>>(
            reinterpret_cast<nv_bfloat16*>(combined_x), combined_accum,
            total_elems);
        CUDA_CHECK(cudaGetLastError());
    }
}

void nvlink_only_combine_bf16(
    void* combined_x, float* combined_accum, void* local_buffer,
    void* const* ipc_peer_ptrs, const void* x, const int64_t* topk_idx,
    const float* topk_weights, const int* src_info,
    const int64_t* layout_range, int num_combined_tokens, int hidden,
    int num_max_dispatch_tokens_per_rank, int num_topk, int num_experts,
    int rank, int num_ranks, void* workspace, cudaStream_t stream,
    int buffer_idx, int ready_seq, size_t num_ep_buffer_bytes) {
    (void)workspace;
    EP_HOST_ASSERT(num_topk <= 8);
    EP_HOST_ASSERT(num_ranks <= NUM_MAX_NVL_PEERS);
    EP_HOST_ASSERT(hidden % (sizeof(int4) / sizeof(nv_bfloat16)) == 0);
    EP_HOST_ASSERT(num_combined_tokens <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(num_experts % num_ranks == 0);

    const int num_local_experts = num_experts / num_ranks;
    const int max_messages_per_dst = num_max_dispatch_tokens_per_rank * num_topk;
    const size_t per_buffer_bytes =
        metadata_bytes_for_ranks(num_ranks) +
        static_cast<size_t>(num_ranks) * max_messages_per_dst *
            message_bytes_for_hidden(hidden);
    EP_HOST_ASSERT((static_cast<size_t>(buffer_idx) + 1) *
                       align_up_size(per_buffer_bytes,
                                     NUM_BUFFER_ALIGNMENT_BYTES) <=
                   static_cast<size_t>(num_ep_buffer_bytes));

    char* local_base = dispatch_slot_base(local_buffer, buffer_idx, num_ranks,
                                          num_max_dispatch_tokens_per_rank,
                                          num_topk, hidden);
    CUDA_CHECK(cudaMemsetAsync(local_base, 0,
                               metadata_bytes_for_ranks(num_ranks),
                               stream));
    CUDA_CHECK(cudaMemsetAsync(combined_accum, 0,
                               static_cast<size_t>(num_combined_tokens) *
                                   hidden * sizeof(float),
                               stream));

    const int threads = kNvlinkCopyThreads;
    if (use_combine_pack_split()) {
        dim3 pack_grid(copy_blocks_for_items(max_messages_per_dst),
                       num_local_experts * num_ranks);
        pack_combine_messages_split_kernel<<<pack_grid, threads, 0, stream>>>(
            local_base, reinterpret_cast<const nv_bfloat16*>(x), src_info,
            layout_range, num_local_experts, hidden,
            num_max_dispatch_tokens_per_rank, num_topk, num_experts, rank,
            num_ranks);
    } else {
        const int pack_blocks = num_local_experts * num_ranks;
        pack_combine_messages_kernel<<<pack_blocks, threads, 0, stream>>>(
            local_base, reinterpret_cast<const nv_bfloat16*>(x), src_info,
            layout_range, num_local_experts, hidden,
            num_max_dispatch_tokens_per_rank, num_topk, num_experts, rank,
            num_ranks);
    }
    CUDA_CHECK(cudaGetLastError());

    mark_ready_kernel<<<1, 1, 0, stream>>>(local_base, ready_seq);
    CUDA_CHECK(cudaGetLastError());

    dim3 reduce_grid(copy_blocks_for_items(max_messages_per_dst), num_ranks);
    reduce_combine_messages_kernel<<<reduce_grid, threads, 0, stream>>>(
        combined_accum, ipc_peer_ptrs, topk_idx, topk_weights, rank,
        num_ranks, num_combined_tokens, hidden,
        num_max_dispatch_tokens_per_rank, num_topk, num_experts, ready_seq,
        buffer_idx);
    CUDA_CHECK(cudaGetLastError());

    const int total_elems = num_combined_tokens * hidden;
    const int cast_blocks = (total_elems + threads - 1) / threads;
    cast_combine_accum_kernel<<<cast_blocks, threads, 0, stream>>>(
        reinterpret_cast<nv_bfloat16*>(combined_x), combined_accum,
        total_elems);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace mooncake
