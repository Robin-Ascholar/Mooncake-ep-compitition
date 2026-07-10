#include <mooncake_ep_buffer.h>
#include <arpa/inet.h>
#include <glog/logging.h>

namespace mooncake {

#if CUDA_VERSION >= 12030
#define MOONCAKE_EP_HAS_FABRIC_MEM 1
#else
#define MOONCAKE_EP_HAS_FABRIC_MEM 0
#endif

namespace {

static inline size_t align_up_size(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

static inline bool use_direct_dispatch_env() {
    const char* value = std::getenv("MC_EP_DIRECT_DISPATCH");
    return value != nullptr && std::strcmp(value, "0") != 0;
}

static inline bool use_compact_combine_token_env() {
    const char* value = std::getenv("MC_EP_COMPACT_COMBINE_TOKEN");
    return value == nullptr || std::strcmp(value, "0") != 0;
}

static inline bool use_token_rank_unique_env() {
    const char* value = std::getenv("MC_EP_TOKEN_RANK_UNIQUE");
    return value != nullptr && std::strcmp(value, "0") != 0;
}

static constexpr size_t kDirectMetadataAlignBytes = 128;
static constexpr size_t kDirectMessageHeaderBytes = 16;

static inline size_t direct_legacy_metadata_bytes_for_ranks(int num_ranks) {
    return align_up_size(kDirectMetadataAlignBytes +
                             NUM_MAX_NVL_PEERS * sizeof(int) +
                             static_cast<size_t>(num_ranks) *
                                 NUM_MAX_LOCAL_EXPERTS * sizeof(int64_t),
                         kDirectMetadataAlignBytes);
}

static inline size_t direct_message_bytes_for_hidden(int hidden) {
    return align_up_size(static_cast<size_t>(hidden) * sizeof(nv_bfloat16) +
                             kDirectMessageHeaderBytes,
                         NUM_BUFFER_ALIGNMENT_BYTES);
}

static inline size_t direct_legacy_total_bytes(int num_ranks, int num_max_tokens,
                                               int num_topk, int hidden) {
    const size_t max_messages_per_dst =
        static_cast<size_t>(num_max_tokens) * num_topk;
    const size_t per_buffer_bytes =
        direct_legacy_metadata_bytes_for_ranks(num_ranks) +
        static_cast<size_t>(num_ranks) * max_messages_per_dst *
            direct_message_bytes_for_hidden(hidden);
    return 2 * align_up_size(per_buffer_bytes, NUM_BUFFER_ALIGNMENT_BYTES);
}

static inline size_t direct_meta_bytes_for_ranks(int num_ranks,
                                                 int num_local_experts,
                                                 int num_max_tokens) {
    return align_up_size(kDirectMetadataAlignBytes +
                             static_cast<size_t>(num_ranks) *
                                 num_local_experts * sizeof(int) * 2 +
                             static_cast<size_t>(num_local_experts) *
                                 sizeof(int) +
                             static_cast<size_t>(num_local_experts) *
                                 num_ranks * sizeof(int64_t) +
                             static_cast<size_t>(num_local_experts) *
                                 num_ranks * num_max_tokens * sizeof(int),
                         kDirectMetadataAlignBytes);
}

static inline size_t direct_output_bytes_for_shape(int num_ranks,
                                                   int num_local_experts,
                                                   int num_max_tokens,
                                                   int hidden) {
    return align_up_size(static_cast<size_t>(num_local_experts) * num_ranks *
                             num_max_tokens * hidden * sizeof(nv_bfloat16),
                         NUM_BUFFER_ALIGNMENT_BYTES);
}

static inline size_t direct_slot_bytes(int num_ranks, int num_local_experts,
                                       int num_max_tokens, int hidden) {
    return direct_meta_bytes_for_ranks(num_ranks, num_local_experts,
                                       num_max_tokens) +
           direct_output_bytes_for_shape(num_ranks, num_local_experts,
                                         num_max_tokens, hidden);
}

static inline char* direct_slot_base(void* buffer, int buffer_idx,
                                     int num_ranks, int num_local_experts,
                                     int num_max_tokens, int num_topk,
                                     int hidden) {
    const size_t direct_region_base =
        direct_legacy_total_bytes(num_ranks, num_max_tokens, num_topk, hidden);
    const size_t slot_bytes =
        align_up_size(direct_slot_bytes(num_ranks, num_local_experts,
                                        num_max_tokens, hidden),
                      NUM_BUFFER_ALIGNMENT_BYTES);
    return reinterpret_cast<char*>(buffer) + direct_region_base +
           static_cast<size_t>(buffer_idx) * slot_bytes;
}

static inline int* direct_counts_matrix_ptr(char* base) {
    return reinterpret_cast<int*>(base + kDirectMetadataAlignBytes);
}

static inline int* direct_write_offsets_ptr(char* base, int num_ranks,
                                            int num_local_experts) {
    return direct_counts_matrix_ptr(base) +
           static_cast<size_t>(num_ranks) * num_local_experts;
}

static inline int* direct_recv_count_ptr(char* base, int num_ranks,
                                         int num_local_experts) {
    return direct_write_offsets_ptr(base, num_ranks, num_local_experts) +
           static_cast<size_t>(num_ranks) * num_local_experts;
}

static inline int64_t* direct_layout_range_ptr(char* base, int num_ranks,
                                               int num_local_experts) {
    return reinterpret_cast<int64_t*>(
        direct_recv_count_ptr(base, num_ranks, num_local_experts) +
        num_local_experts);
}

static inline int* direct_src_info_ptr(char* base, int num_ranks,
                                       int num_local_experts) {
    return reinterpret_cast<int*>(
        direct_layout_range_ptr(base, num_ranks, num_local_experts) +
        static_cast<size_t>(num_local_experts) * num_ranks);
}

static inline nv_bfloat16* direct_recv_x_ptr(char* base, int num_ranks,
                                             int num_local_experts,
                                             int num_max_tokens) {
    return reinterpret_cast<nv_bfloat16*>(
        base + direct_meta_bytes_for_ranks(num_ranks, num_local_experts,
                                           num_max_tokens));
}

static inline size_t compact_meta_bytes_for_shape(int num_ranks,
                                                  int route_capacity,
                                                  int recv_capacity) {
    return align_up_size(kDirectMetadataAlignBytes +
                             (1 + num_ranks * 2) * sizeof(int) +
                             static_cast<size_t>(route_capacity) *
                                 sizeof(int) * 2 +
                             static_cast<size_t>(recv_capacity) * sizeof(int) *
                                 3,
                         kDirectMetadataAlignBytes);
}

static inline size_t compact_output_bytes_for_shape(int max_recv_selections,
                                                    int hidden) {
    return align_up_size(static_cast<size_t>(max_recv_selections) * hidden *
                             sizeof(nv_bfloat16),
                         NUM_BUFFER_ALIGNMENT_BYTES);
}

static inline size_t compact_slot_bytes(int num_ranks, int route_capacity,
                                        int recv_capacity, int hidden) {
    return compact_meta_bytes_for_shape(num_ranks, route_capacity,
                                        recv_capacity) +
           compact_output_bytes_for_shape(recv_capacity, hidden);
}

static inline char* compact_slot_base(void* buffer, int buffer_idx,
                                      int num_ranks, int num_max_tokens,
                                      int num_topk, int hidden) {
    const int route_capacity = num_max_tokens * num_topk;
    const int recv_capacity =
        num_ranks * num_max_tokens *
        (use_token_rank_unique_env() ? 1 : num_topk);
    const size_t slot_bytes =
        align_up_size(compact_slot_bytes(num_ranks, route_capacity,
                                         recv_capacity, hidden),
                      NUM_BUFFER_ALIGNMENT_BYTES);
    return reinterpret_cast<char*>(buffer) +
           static_cast<size_t>(buffer_idx) * slot_bytes;
}

static inline int* compact_recv_count_ptr(char* base) {
    return reinterpret_cast<int*>(base + kDirectMetadataAlignBytes);
}

static inline int* compact_done_ptr(char* base) {
    return compact_recv_count_ptr(base) + 1;
}

static inline int* compact_src_count_ptr(char* base, int num_ranks) {
    return compact_done_ptr(base) + num_ranks;
}

static inline int* compact_route_rank_ptr(char* base, int num_ranks) {
    return compact_src_count_ptr(base, num_ranks) + num_ranks;
}

static inline int* compact_route_row_ptr(char* base, int num_ranks,
                                         int route_capacity) {
    return compact_route_rank_ptr(base, num_ranks) + route_capacity;
}

static inline int* compact_src_rank_ptr(char* base, int num_ranks,
                                        int route_capacity) {
    return compact_route_row_ptr(base, num_ranks, route_capacity) +
           route_capacity;
}

static inline int* compact_src_token_ptr(char* base, int num_ranks,
                                         int route_capacity,
                                         int recv_capacity) {
    return compact_src_rank_ptr(base, num_ranks, route_capacity) +
           recv_capacity;
}

static inline int* compact_expert_ptr(char* base, int num_ranks,
                                      int route_capacity, int recv_capacity) {
    return compact_src_token_ptr(base, num_ranks, route_capacity,
                                 recv_capacity) +
           recv_capacity;
}

static inline nv_bfloat16* compact_recv_x_ptr(char* base, int num_ranks,
                                              int route_capacity,
                                              int recv_capacity) {
    return reinterpret_cast<nv_bfloat16*>(
        base + compact_meta_bytes_for_shape(num_ranks, route_capacity,
                                            recv_capacity));
}

}  // namespace

// Check if all GPUs support fabric memory handles (MNNVL).
// Mirrors the check in nvlink_transport.cpp.
static bool supportFabricMem() {
#if MOONCAKE_EP_HAS_FABRIC_MEM
    const char* nvlink_ipc = getenv("MC_USE_NVLINK_IPC");

    bool fabric_enabled = nvlink_ipc && strcmp(nvlink_ipc, "0") == 0;
    if (!fabric_enabled) return false;

    int num_devices = 0;
    cudaError_t err = cudaGetDeviceCount(&num_devices);
    if (err != cudaSuccess || num_devices == 0) return false;

    for (int dev = 0; dev < num_devices; ++dev) {
        int supported = 0;
        cuDeviceGetAttribute(
            &supported, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, dev);
        if (!supported) return false;
    }
    return true;
#else
    return false;
#endif
}

// Check if IPv6 address is an IPv4-mapped address (::ffff:x.x.x.x)
static inline bool ipv6_addr_v4mapped(const struct in6_addr* a) {
    return ((a->s6_addr32[0] | a->s6_addr32[1]) == 0 &&
            a->s6_addr32[2] == htonl(0x0000ffff));
}

// Dynamically find the best GID index (RoCE v2 + IPv4-mapped address, or IB)
// Returns GID index on success, -1 on failure
static int findBestGidIndex(ibv_context* ctx, uint8_t port,
                            ibv_port_attr& port_attr) {
    for (int i = 0; i < port_attr.gid_tbl_len; i++) {
        ibv_gid_entry gid_entry;
        int ret = ibv_query_gid_ex(ctx, port, i, &gid_entry, 0);
        if (ret) {
            continue;
        }

        bool is_v4mapped = ipv6_addr_v4mapped(
            reinterpret_cast<const struct in6_addr*>(gid_entry.gid.raw));

        // Look for IPv4-mapped address + RoCE v2, or IB type
        if ((is_v4mapped && gid_entry.gid_type == IBV_GID_TYPE_ROCE_V2) ||
            gid_entry.gid_type == IBV_GID_TYPE_IB) {
            return i;
        }
    }
    return -1;
}

MooncakeEpBuffer::MooncakeEpBuffer(int rank, int num_ranks,
                                   int64_t num_ep_buffer_bytes,
                                   std::string device_name)
    : rank(rank),
      num_ranks(num_ranks),
      num_ep_buffer_bytes(num_ep_buffer_bytes),
      device_name(std::move(device_name)),
      comm_stream(at::cuda::getStreamFromPool(true)) {
    USE_QP_COUNT = MAX_QP_COUNT / num_ranks * num_ranks;
    const char* transport = getenv("MC_EP_TRANSPORT");
    nvlink_only_ =
        transport != nullptr && std::strcmp(transport, "nvlink_only") == 0;
    // Get ranks
    CUDA_CHECK(cudaGetDevice(&device_id));
    CUDA_CHECK(cudaDeviceGetAttribute(&clock_rate_khz, cudaDevAttrClockRate,
                                      device_id));

    // Allocate gdr_buffer. On MNNVL clusters, use cuMemCreate with a fabric
    // handle so the buffer is accessible cross-node via NVLink fabric.
    // On IB clusters or single-node setups, fall back to cudaMalloc.
    use_fabric_mem_ = !nvlink_only_ && supportFabricMem();
    if (use_fabric_mem_) {
#if MOONCAKE_EP_HAS_FABRIC_MEM
        CUdevice cu_dev;
        CUresult res = cuDeviceGet(&cu_dev, device_id);
        if (res != CUDA_SUCCESS) {
            LOG(ERROR) << "[EP] cuDeviceGet failed: " << res;
            throw std::runtime_error("cuDeviceGet failed");
        }

        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = cu_dev;
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;

        int rdma_flag = 0;
        cuDeviceGetAttribute(
            &rdma_flag,
            CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED,
            cu_dev);
        if (rdma_flag) prop.allocFlags.gpuDirectRDMACapable = 1;

        size_t granularity = 0;
        res = cuMemGetAllocationGranularity(&granularity, &prop,
                                            CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (res != CUDA_SUCCESS) {
            LOG(ERROR) << "[EP] cuMemGetAllocationGranularity failed: " << res;
            throw std::runtime_error("cuMemGetAllocationGranularity failed");
        }

        fabric_alloc_size_ =
            (num_ep_buffer_bytes + granularity - 1) & ~(granularity - 1);
        if (fabric_alloc_size_ == 0) fabric_alloc_size_ = granularity;

        res = cuMemCreate(&fabric_mem_handle_, fabric_alloc_size_, &prop, 0);
        if (res != CUDA_SUCCESS) {
            LOG(ERROR) << "[EP] cuMemCreate(FABRIC) failed: " << res;
            throw std::runtime_error("cuMemCreate failed");
        }

        CUdeviceptr dptr = 0;
        res = cuMemAddressReserve(&dptr, fabric_alloc_size_, granularity, 0, 0);
        if (res != CUDA_SUCCESS) {
            cuMemRelease(fabric_mem_handle_);
            LOG(ERROR) << "[EP] cuMemAddressReserve failed: " << res;
            throw std::runtime_error("cuMemAddressReserve failed");
        }

        res = cuMemMap(dptr, fabric_alloc_size_, 0, fabric_mem_handle_, 0);
        if (res != CUDA_SUCCESS) {
            cuMemAddressFree(dptr, fabric_alloc_size_);
            cuMemRelease(fabric_mem_handle_);
            LOG(ERROR) << "[EP] cuMemMap failed: " << res;
            throw std::runtime_error("cuMemMap failed");
        }

        // Grant read/write access to all devices in the fabric clique
        int device_count = 0;
        cudaGetDeviceCount(&device_count);
        std::vector<CUmemAccessDesc> access(device_count);
        for (int i = 0; i < device_count; ++i) {
            access[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access[i].location.id = i;
            access[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        res = cuMemSetAccess(dptr, fabric_alloc_size_, access.data(),
                             device_count);
        if (res != CUDA_SUCCESS) {
            cuMemUnmap(dptr, fabric_alloc_size_);
            cuMemAddressFree(dptr, fabric_alloc_size_);
            cuMemRelease(fabric_mem_handle_);
            LOG(ERROR) << "[EP] cuMemSetAccess failed: " << res;
            throw std::runtime_error("cuMemSetAccess failed");
        }

        gdr_buffer = reinterpret_cast<void*>(dptr);
        LOG(INFO) << "[EP] Allocated " << fabric_alloc_size_
                  << " bytes with fabric handle on GPU " << device_id;
#else
        throw std::runtime_error(
            "fabric memory requested but CUDA headers do not support it");
#endif
    } else {
        CUDA_CHECK(cudaMalloc(&gdr_buffer, num_ep_buffer_bytes));
    }
    if (!nvlink_only_) {
        CUDA_CHECK(cudaMalloc(&raddrs, num_ranks * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&rkeys, num_ranks * sizeof(uint32_t)));
        CUDA_CHECK(
            cudaMalloc(&qp_devctxs, USE_QP_COUNT * sizeof(mlx5gda_qp_devctx)));
    }

    // Allocate NVLink P2P arrays
    CUDA_CHECK(cudaMalloc(&nvlink_available, num_ranks * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(nvlink_available, 0, num_ranks * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&ipc_peer_ptrs_host, num_ranks * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&ipc_peer_ptrs, num_ranks * sizeof(void*)));
    for (int i = 0; i < num_ranks; ++i) {
        ipc_peer_ptrs_host[i] = nullptr;
    }
    CUDA_CHECK(cudaMemset(ipc_peer_ptrs, 0, num_ranks * sizeof(void*)));

    if (nvlink_only_) {
        ibgda_disabled_ = true;
        LOG(INFO) << "[EP] Using NVLink-only transport on rank " << rank
                  << ", skipping IBGDA initialization";
    } else if (int ret = init_ibgda(); ret != 0) {
        ibgda_disabled_ = true;
    }

    // Create 32 MiB workspace
    CUDA_CHECK(cudaMalloc(&workspace, NUM_WORKSPACE_BYTES));
    CUDA_CHECK(cudaMemsetAsync(workspace, 0, NUM_WORKSPACE_BYTES, comm_stream));
}

MooncakeEpBuffer::~MooncakeEpBuffer() noexcept(false) {
    if (use_fabric_mem_) {
        CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(gdr_buffer);
        cuMemUnmap(dptr, fabric_alloc_size_);
        cuMemAddressFree(dptr, fabric_alloc_size_);
        cuMemRelease(fabric_mem_handle_);
    } else {
        cudaFree(gdr_buffer);
    }
    if (raddrs) cudaFree(raddrs);
    if (rkeys) cudaFree(rkeys);
    if (qp_devctxs) cudaFree(qp_devctxs);
    if (nvlink_available) cudaFree(nvlink_available);
    if (ipc_peer_ptrs) cudaFree(ipc_peer_ptrs);
    if (ipc_peer_ptrs_host) {
        // Close IPC handles
        for (int i = 0; i < num_ranks; ++i) {
            if (ipc_peer_ptrs_host[i] != nullptr &&
                ipc_peer_ptrs_host[i] != gdr_buffer) {
                cudaIpcCloseMemHandle(ipc_peer_ptrs_host[i]);
            }
        }
        cudaFreeHost(ipc_peer_ptrs_host);
    }
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor,
           torch::Tensor, torch::Tensor, std::optional<EventHandle>,
           std::optional<std::function<void()>>>
MooncakeEpBuffer::dispatch(const torch::Tensor& x,
                           const torch::Tensor& topk_idx,
                           torch::Tensor& active_ranks,
                           int num_max_dispatch_tokens_per_rank,
                           int num_experts, int timeout_us, bool use_fp8,
                           bool async, bool return_recv_hook) {
    // Tensor checks
    // By default using `ptp128c` FP8 cast
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous() and
                   x.scalar_type() == torch::kBFloat16);
    EP_HOST_ASSERT(x.size(1) % sizeof(int4) == 0 and x.size(1) % 128 == 0);
    EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_contiguous());
    EP_HOST_ASSERT(x.size(0) == topk_idx.size(0) and
                   x.size(0) <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
    EP_HOST_ASSERT(num_experts % num_ranks == 0);
    EP_HOST_ASSERT(USE_QP_COUNT % num_ranks == 0);

    auto num_tokens = static_cast<int>(x.size(0)),
         hidden = static_cast<int>(x.size(1));
    auto num_scales = hidden / 128,
         num_topk = static_cast<int>(topk_idx.size(1));
    int num_local_experts = num_experts / num_ranks;

    if (nvlink_only_) {
        EP_HOST_ASSERT(!use_fp8 &&
                       "nvlink_only dispatch phase 2 supports BF16 only");
        EP_HOST_ASSERT(!return_recv_hook &&
                       "nvlink_only dispatch hook mode is not implemented");

        auto compute_stream = at::cuda::getCurrentCUDAStream();
        auto launch_stream = comm_stream;
        stream_wait(launch_stream, compute_stream);

        const int dispatch_buffer_idx = buffer_idx;
        buffer_idx ^= 1;
        const int ready_seq = nvlink_dispatch_seq_++;
        torch::Tensor packed_recv_x;
        torch::Tensor packed_recv_src_info;
        torch::Tensor packed_recv_layout_range;
        torch::Tensor packed_recv_count;
        if (use_direct_dispatch_env()) {
            char* direct_base = direct_slot_base(
                gdr_buffer, dispatch_buffer_idx, num_ranks, num_local_experts,
                num_max_dispatch_tokens_per_rank, num_topk, hidden);
            packed_recv_x = torch::from_blob(
                direct_recv_x_ptr(direct_base, num_ranks, num_local_experts,
                                  num_max_dispatch_tokens_per_rank),
                {num_local_experts,
                 num_ranks * num_max_dispatch_tokens_per_rank, hidden},
                x.options().dtype(torch::kBFloat16));
            packed_recv_src_info = torch::from_blob(
                direct_src_info_ptr(direct_base, num_ranks, num_local_experts),
                {num_local_experts,
                 num_ranks * num_max_dispatch_tokens_per_rank},
                torch::dtype(torch::kInt32).device(torch::kCUDA));
            packed_recv_layout_range = torch::from_blob(
                direct_layout_range_ptr(direct_base, num_ranks,
                                        num_local_experts),
                {num_local_experts, num_ranks},
                torch::dtype(torch::kInt64).device(torch::kCUDA));
            packed_recv_count = torch::from_blob(
                direct_recv_count_ptr(direct_base, num_ranks,
                                      num_local_experts),
                {num_local_experts},
                torch::dtype(torch::kInt32).device(torch::kCUDA));

            mooncake::nvlink_only_dispatch_direct_bf16(
                active_ranks.data_ptr<int32_t>(), gdr_buffer, ipc_peer_ptrs,
                x.data_ptr(), topk_idx.data_ptr<int64_t>(), num_tokens, hidden,
                num_max_dispatch_tokens_per_rank, num_topk, num_experts, rank,
                num_ranks, launch_stream.stream(), dispatch_buffer_idx,
                ready_seq * 4, static_cast<size_t>(num_ep_buffer_bytes));
        } else {
            packed_recv_x = torch::empty(
                {num_local_experts,
                 num_ranks * num_max_dispatch_tokens_per_rank, hidden},
                x.options().dtype(torch::kBFloat16));
            packed_recv_src_info = torch::empty(
                {num_local_experts,
                 num_ranks * num_max_dispatch_tokens_per_rank},
                torch::dtype(torch::kInt32).device(torch::kCUDA));
            packed_recv_layout_range =
                torch::empty({num_local_experts, num_ranks},
                             torch::dtype(torch::kInt64).device(torch::kCUDA));
            packed_recv_count = torch::empty(
                {num_local_experts},
                torch::dtype(torch::kInt32).device(torch::kCUDA));

            mooncake::nvlink_only_dispatch_bf16(
                packed_recv_x.data_ptr(), packed_recv_src_info.data_ptr<int>(),
                packed_recv_layout_range.data_ptr<int64_t>(),
                packed_recv_count.data_ptr<int>(),
                active_ranks.data_ptr<int32_t>(), gdr_buffer, ipc_peer_ptrs,
                x.data_ptr(), topk_idx.data_ptr<int64_t>(), num_tokens, hidden,
                num_max_dispatch_tokens_per_rank, num_topk, num_experts, rank,
                num_ranks, workspace, launch_stream.stream(),
                dispatch_buffer_idx, ready_seq,
                static_cast<size_t>(num_ep_buffer_bytes));
        }

        std::optional<EventHandle> event;
        if (async) {
            event = EventHandle(launch_stream);
        } else {
            stream_wait(compute_stream, launch_stream);
        }

        return {packed_recv_x,
                std::nullopt,
                packed_recv_count,
                packed_recv_src_info,
                packed_recv_layout_range,
                event,
                std::nullopt};
    }

    // Buffer control
    BufferPair layout(gdr_buffer, num_max_dispatch_tokens_per_rank, hidden,
                      num_ranks, num_experts);
    EP_HOST_ASSERT(layout.total_bytes <= num_ep_buffer_bytes);
    auto buffer = layout.buffers[buffer_idx];
    auto next_buffer = layout.buffers[buffer_idx ^= 1];

    // Wait previous tasks to be finished
    // NOTES: the hook mode will always use the default stream
    auto compute_stream = at::cuda::getCurrentCUDAStream();
    auto launch_stream = return_recv_hook ? compute_stream : comm_stream;
    EP_HOST_ASSERT(not(async and return_recv_hook));
    if (not return_recv_hook) stream_wait(launch_stream, compute_stream);

    // Allocate packed tensors
    auto packed_recv_x = torch::empty(
        {num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank,
         hidden},
        x.options().dtype(use_fp8 ? torch::kFloat8_e4m3fn : torch::kBFloat16));
    auto packed_recv_src_info = torch::empty(
        {num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank},
        torch::dtype(torch::kInt32).device(torch::kCUDA));
    auto packed_recv_layout_range =
        torch::empty({num_local_experts, num_ranks},
                     torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto packed_recv_count = torch::zeros(
        {num_local_experts}, torch::dtype(torch::kInt32).device(torch::kCUDA));

    // Allocate column-majored scales
    auto packed_recv_x_scales = std::optional<torch::Tensor>();
    float* packed_recv_x_scales_ptr = nullptr;
    if (use_fp8) {
        EP_HOST_ASSERT((num_ranks * num_max_dispatch_tokens_per_rank) % 4 ==
                           0 and
                       "TMA requires the number of tokens to be multiple of 4");
        packed_recv_x_scales =
            torch::empty({num_local_experts, num_scales,
                          num_ranks * num_max_dispatch_tokens_per_rank},
                         torch::dtype(torch::kFloat32).device(torch::kCUDA));
        packed_recv_x_scales =
            torch::transpose(packed_recv_x_scales.value(), 1, 2);
        packed_recv_x_scales_ptr = packed_recv_x_scales->data_ptr<float>();
    }

    int64_t timeout_ticks =
        timeout_us == -1 ? -1
                         : (int64_t)clock_rate_khz * (int64_t)timeout_us / 1000;

    auto launcher = [=](int phases) {
        mooncake::dispatch(
            packed_recv_x.data_ptr(), packed_recv_x_scales_ptr,
            packed_recv_src_info.data_ptr<int>(),
            packed_recv_layout_range.data_ptr<int64_t>(),
            packed_recv_count.data_ptr<int>(), active_ranks.data_ptr<int32_t>(),
            gdr_buffer, buffer.rdma_send_signal_buffer,
            buffer.rdma_recv_signal_buffer, buffer.rdma_send_data_buffer,
            buffer.rdma_recv_data_buffer, nullptr, nullptr, raddrs, rkeys,
            qp_devctxs, nvlink_available, ipc_peer_ptrs, x.data_ptr(),
            topk_idx.data_ptr<int64_t>(), next_buffer.rdma_recv_signal_buffer,
            num_tokens, hidden, num_max_dispatch_tokens_per_rank, num_topk,
            num_experts, rank, num_ranks, use_fp8, workspace, launch_stream,
            timeout_ticks, phases);
    };
    launcher(return_recv_hook
                 ? LOW_LATENCY_SEND_PHASE
                 : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        // NOTES: we must ensure the all tensors will not be deallocated
        // before the stream-wait happens, so in Python API, we must wrap
        // all tensors into the event handle.
        event = EventHandle(launch_stream);
    } else if (not return_recv_hook) {
        stream_wait(compute_stream, launch_stream);
    }

    // Receiver callback
    std::optional<std::function<void()>> recv_hook = std::nullopt;
    if (return_recv_hook)
        recv_hook = [=]() { launcher(LOW_LATENCY_RECV_PHASE); };

    // Return values
    return {packed_recv_x,
            packed_recv_x_scales,
            packed_recv_count,
            packed_recv_src_info,
            packed_recv_layout_range,
            event,
            recv_hook};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, int, int, std::optional<EventHandle>>
MooncakeEpBuffer::compact_dispatch(const torch::Tensor& x,
                                   const torch::Tensor& topk_idx,
                                   torch::Tensor& active_ranks,
                                   int num_max_dispatch_tokens_per_rank,
                                   int num_experts, bool async) {
    EP_HOST_ASSERT(nvlink_only_ &&
                   "compact_dispatch is only implemented for nvlink_only");
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous() and
                   x.scalar_type() == torch::kBFloat16);
    EP_HOST_ASSERT(x.size(1) % sizeof(int4) == 0 and x.size(1) % 128 == 0);
    EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_contiguous());
    EP_HOST_ASSERT(x.size(0) == topk_idx.size(0) and
                   x.size(0) <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
    EP_HOST_ASSERT(num_experts % num_ranks == 0);

    auto num_tokens = static_cast<int>(x.size(0));
    auto hidden = static_cast<int>(x.size(1));
    auto num_topk = static_cast<int>(topk_idx.size(1));
    const int route_capacity = num_max_dispatch_tokens_per_rank * num_topk;
    const int recv_capacity =
        num_ranks * num_max_dispatch_tokens_per_rank *
        (use_token_rank_unique_env() ? 1 : num_topk);

    auto compute_stream = at::cuda::getCurrentCUDAStream();
    auto launch_stream = comm_stream;
    stream_wait(launch_stream, compute_stream);

    const int dispatch_buffer_idx = buffer_idx;
    buffer_idx ^= 1;
    const int ready_seq = nvlink_dispatch_seq_++ * 2;
    const int done_seq = ready_seq + 1;

    char* compact_base =
        compact_slot_base(gdr_buffer, dispatch_buffer_idx, num_ranks,
                          num_max_dispatch_tokens_per_rank, num_topk, hidden);
    auto compact_recv_x = torch::from_blob(
        compact_recv_x_ptr(compact_base, num_ranks, route_capacity,
                           recv_capacity),
        {recv_capacity, hidden}, x.options().dtype(torch::kBFloat16));
    auto compact_src_rank = torch::from_blob(
        compact_src_rank_ptr(compact_base, num_ranks, route_capacity),
        {recv_capacity},
        torch::dtype(torch::kInt32).device(torch::kCUDA));
    auto compact_src_token = torch::from_blob(
        compact_src_token_ptr(compact_base, num_ranks, route_capacity,
                              recv_capacity),
        {recv_capacity}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    auto compact_expert = torch::from_blob(
        compact_expert_ptr(compact_base, num_ranks, route_capacity,
                           recv_capacity),
        {recv_capacity}, torch::dtype(torch::kInt32).device(torch::kCUDA));
    auto compact_recv_count = torch::from_blob(
        compact_recv_count_ptr(compact_base), {1},
        torch::dtype(torch::kInt32).device(torch::kCUDA));
    auto compact_src_count = torch::from_blob(
        compact_src_count_ptr(compact_base, num_ranks), {num_ranks},
        torch::dtype(torch::kInt32).device(torch::kCUDA));

    mooncake::nvlink_only_compact_dispatch_bf16(
        compact_recv_x.data_ptr(), compact_src_rank.data_ptr<int>(),
        compact_src_token.data_ptr<int>(), compact_expert.data_ptr<int>(),
        compact_recv_count.data_ptr<int>(), active_ranks.data_ptr<int32_t>(),
        gdr_buffer, ipc_peer_ptrs, x.data_ptr(), topk_idx.data_ptr<int64_t>(),
        num_tokens, hidden, num_max_dispatch_tokens_per_rank, num_topk,
        num_experts, rank, num_ranks, launch_stream.stream(),
        dispatch_buffer_idx, ready_seq,
        static_cast<size_t>(num_ep_buffer_bytes));

    std::optional<EventHandle> event;
    if (async) {
        event = EventHandle(launch_stream);
    } else {
        stream_wait(compute_stream, launch_stream);
    }

    return {compact_recv_x,      compact_src_rank, compact_src_token,
            compact_expert,      compact_recv_count, compact_src_count,
            dispatch_buffer_idx, done_seq,          event};
}

std::tuple<torch::Tensor, std::optional<EventHandle>>
MooncakeEpBuffer::compact_combine(const torch::Tensor& topk_idx,
                                  const torch::Tensor& topk_weights,
                                  torch::Tensor& active_ranks,
                                  int num_max_dispatch_tokens_per_rank,
                                  int num_experts, int dispatch_buffer_idx,
                                  int dispatch_done_seq, bool async,
                                  const std::optional<torch::Tensor>& out) {
    (void)active_ranks;
    EP_HOST_ASSERT(nvlink_only_ &&
                   "compact_combine is only implemented for nvlink_only");
    EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_contiguous());
    EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
    EP_HOST_ASSERT(topk_weights.dim() == 2 and topk_weights.is_contiguous());
    EP_HOST_ASSERT(topk_weights.scalar_type() == torch::kFloat32);
    EP_HOST_ASSERT(topk_idx.size(0) == topk_weights.size(0) and
                   topk_idx.size(1) == topk_weights.size(1));
    EP_HOST_ASSERT(topk_idx.size(0) <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(num_experts % num_ranks == 0);
    EP_HOST_ASSERT(dispatch_buffer_idx == 0 || dispatch_buffer_idx == 1);

    auto num_combined_tokens = static_cast<int>(topk_idx.size(0));
    auto num_topk = static_cast<int>(topk_idx.size(1));

    torch::Tensor combined_x;
    int hidden = 0;
    if (out.has_value()) {
        EP_HOST_ASSERT(out->dim() == 2 and out->is_contiguous());
        EP_HOST_ASSERT(out->scalar_type() == torch::kBFloat16);
        EP_HOST_ASSERT(out->size(0) == num_combined_tokens);
        hidden = static_cast<int>(out->size(1));
        combined_x = out.value();
    } else {
        EP_HOST_ASSERT(false &&
                       "compact_combine requires an output tensor in this "
                       "prototype so hidden is explicit");
    }
    EP_HOST_ASSERT(hidden % sizeof(int4) == 0 and hidden % 128 == 0);

    auto compute_stream = at::cuda::getCurrentCUDAStream();
    auto launch_stream = comm_stream;
    stream_wait(launch_stream, compute_stream);

    torch::Tensor combined_accum;
    float* combined_accum_ptr = nullptr;
    if (!use_compact_combine_token_env()) {
        combined_accum = torch::empty(
            {num_combined_tokens, hidden},
            torch::dtype(torch::kFloat32).device(torch::kCUDA));
        combined_accum_ptr = combined_accum.data_ptr<float>();
    }

    mooncake::nvlink_only_compact_combine_bf16(
        combined_x.data_ptr(), combined_accum_ptr, gdr_buffer,
        ipc_peer_ptrs, topk_idx.data_ptr<int64_t>(),
        topk_weights.data_ptr<float>(), num_combined_tokens, hidden,
        num_max_dispatch_tokens_per_rank, num_topk, num_experts, rank,
        num_ranks, launch_stream.stream(), dispatch_buffer_idx,
        dispatch_done_seq);

    std::optional<EventHandle> event;
    if (async) {
        event = EventHandle(launch_stream);
    } else {
        stream_wait(compute_stream, launch_stream);
    }
    return {combined_x, event};
}

std::tuple<torch::Tensor, std::optional<EventHandle>,
           std::optional<std::function<void()>>>
MooncakeEpBuffer::combine(const torch::Tensor& x, const torch::Tensor& topk_idx,
                          const torch::Tensor& topk_weights,
                          const torch::Tensor& src_info,
                          const torch::Tensor& layout_range,
                          torch::Tensor& active_ranks,
                          int num_max_dispatch_tokens_per_rank, int num_experts,
                          int timeout_us, bool zero_copy, bool async,
                          bool return_recv_hook,
                          const std::optional<torch::Tensor>& out) {
    // Tensor checks
    EP_HOST_ASSERT(x.dim() == 3 and x.is_contiguous() and
                   x.scalar_type() == torch::kBFloat16);
    EP_HOST_ASSERT(x.size(0) == num_experts / num_ranks);
    EP_HOST_ASSERT(x.size(1) == num_ranks * num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(x.size(2) % sizeof(int4) == 0 and x.size(2) % 128 == 0);
    EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_contiguous());
    EP_HOST_ASSERT(topk_idx.size(0) == topk_weights.size(0) and
                   topk_idx.size(1) == topk_weights.size(1));
    EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
    EP_HOST_ASSERT(topk_weights.dim() == 2 and topk_weights.is_contiguous());
    EP_HOST_ASSERT(topk_weights.size(0) <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(topk_weights.scalar_type() == torch::kFloat32);
    EP_HOST_ASSERT(src_info.dim() == 2 and src_info.is_contiguous());
    EP_HOST_ASSERT(src_info.scalar_type() == torch::kInt32 and
                   x.size(0) == src_info.size(0));
    EP_HOST_ASSERT(layout_range.dim() == 2 and layout_range.is_contiguous());
    EP_HOST_ASSERT(layout_range.scalar_type() == torch::kInt64);
    EP_HOST_ASSERT(layout_range.size(0) == num_experts / num_ranks and
                   layout_range.size(1) == num_ranks);
    auto hidden = static_cast<int>(x.size(2));
    auto num_local_experts = num_experts / num_ranks,
         num_topk = static_cast<int>(topk_weights.size(1));
    auto num_combined_tokens = static_cast<int>(topk_weights.size(0));

    if (nvlink_only_) {
        EP_HOST_ASSERT(x.scalar_type() == torch::kBFloat16 &&
                       "nvlink_only combine phase 2 supports BF16 only");
        EP_HOST_ASSERT(!return_recv_hook &&
                       "nvlink_only combine hook mode is not implemented");

        auto compute_stream = at::cuda::getCurrentCUDAStream();
        auto launch_stream = comm_stream;
        stream_wait(launch_stream, compute_stream);

        torch::Tensor combined_x;
        if (out.has_value()) {
            EP_HOST_ASSERT(out->dim() == 2 and out->is_contiguous());
            EP_HOST_ASSERT(out->size(0) == num_combined_tokens and
                           out->size(1) == hidden);
            EP_HOST_ASSERT(out->scalar_type() == x.scalar_type());
            combined_x = out.value();
        } else {
            combined_x = torch::empty({num_combined_tokens, hidden}, x.options());
        }
        auto combined_accum = torch::empty(
            {num_combined_tokens, hidden},
            torch::dtype(torch::kFloat32).device(torch::kCUDA));

        const int combine_buffer_idx = buffer_idx;
        buffer_idx ^= 1;
        const int ready_seq = nvlink_combine_seq_++;
        mooncake::nvlink_only_combine_bf16(
            combined_x.data_ptr(), combined_accum.data_ptr<float>(),
            gdr_buffer, ipc_peer_ptrs, x.data_ptr(),
            topk_idx.data_ptr<int64_t>(), topk_weights.data_ptr<float>(),
            src_info.data_ptr<int>(), layout_range.data_ptr<int64_t>(),
            num_combined_tokens, hidden, num_max_dispatch_tokens_per_rank,
            num_topk, num_experts, rank, num_ranks, workspace,
            launch_stream.stream(), combine_buffer_idx, ready_seq,
            static_cast<size_t>(num_ep_buffer_bytes));

        std::optional<EventHandle> event;
        if (async) {
            event = EventHandle(launch_stream);
        } else {
            stream_wait(compute_stream, launch_stream);
        }

        return {combined_x, event, std::nullopt};
    }

    // Buffer control
    BufferPair layout(gdr_buffer, num_max_dispatch_tokens_per_rank, hidden,
                      num_ranks, num_experts);
    EP_HOST_ASSERT(layout.total_bytes <= num_ep_buffer_bytes);
    auto buffer = layout.buffers[buffer_idx];
    auto next_buffer = layout.buffers[buffer_idx ^= 1];

    // Wait previous tasks to be finished
    // NOTES: the hook mode will always use the default stream
    auto compute_stream = at::cuda::getCurrentCUDAStream();
    auto launch_stream = return_recv_hook ? compute_stream : comm_stream;
    EP_HOST_ASSERT(not(async and return_recv_hook));
    if (not return_recv_hook) stream_wait(launch_stream, compute_stream);

    // Allocate output tensor
    torch::Tensor combined_x;
    if (out.has_value()) {
        EP_HOST_ASSERT(out->dim() == 2 and out->is_contiguous());
        EP_HOST_ASSERT(out->size(0) == num_combined_tokens and
                       out->size(1) == hidden);
        EP_HOST_ASSERT(out->scalar_type() == x.scalar_type());
        combined_x = out.value();
    } else {
        combined_x = torch::empty({num_combined_tokens, hidden}, x.options());
    }

    int64_t timeout_ticks =
        timeout_us == -1 ? -1
                         : (int64_t)clock_rate_khz * (int64_t)timeout_us / 1000;

    // Kernel launch
    auto launcher = [=](int phases) {
        mooncake::combine(
            combined_x.data_ptr(), active_ranks.data_ptr<int32_t>(), gdr_buffer,
            buffer.rdma_send_signal_buffer, buffer.rdma_recv_signal_buffer,
            buffer.rdma_send_data_buffer, buffer.rdma_recv_data_buffer, nullptr,
            nullptr, raddrs, rkeys, qp_devctxs, nvlink_available, ipc_peer_ptrs,
            x.data_ptr(), topk_idx.data_ptr<int64_t>(),
            topk_weights.data_ptr<float>(), src_info.data_ptr<int>(),
            layout_range.data_ptr<int64_t>(),
            next_buffer.rdma_recv_signal_buffer, num_combined_tokens, hidden,
            num_max_dispatch_tokens_per_rank, num_topk, num_experts, rank,
            num_ranks, workspace, launch_stream, timeout_ticks, phases,
            zero_copy);
    };
    launcher(return_recv_hook
                 ? LOW_LATENCY_SEND_PHASE
                 : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        // NOTES: we must ensure the all tensors will not be deallocated
        // before the stream-wait happens, so in Python API, we must wrap
        // all tensors into the event handle.
        event = EventHandle(launch_stream);
    } else if (not return_recv_hook) {
        stream_wait(compute_stream, launch_stream);
    }

    // Receiver callback
    std::optional<std::function<void()>> recv_hook = std::nullopt;
    if (return_recv_hook)
        recv_hook = [=]() { launcher(LOW_LATENCY_RECV_PHASE); };

    // Return values
    return {combined_x, event, recv_hook};
}

torch::Tensor MooncakeEpBuffer::get_next_combine_buffer(
    int num_max_dispatch_tokens_per_rank, int hidden, int num_experts) {
    BufferPair layout(gdr_buffer, num_max_dispatch_tokens_per_rank, hidden,
                      num_ranks, num_experts);

    auto buffer = layout.buffers[buffer_idx];
    auto dtype = torch::kBFloat16;
    size_t num_bytes_per_combine_msg = hidden * sizeof(nv_bfloat16);
    auto num_msg_elems = static_cast<int>(num_bytes_per_combine_msg /
                                          elementSize(torch::kBFloat16));

    EP_HOST_ASSERT(num_bytes_per_combine_msg % elementSize(torch::kBFloat16) ==
                   0);
    return torch::from_blob(
        buffer.rdma_send_data_buffer,
        {num_experts / num_ranks, num_ranks * num_max_dispatch_tokens_per_rank,
         hidden},
        {num_ranks * num_max_dispatch_tokens_per_rank * num_msg_elems,
         num_msg_elems, 1},
        torch::TensorOptions().dtype(dtype).device(torch::kCUDA));
}

int MooncakeEpBuffer::init_ibgda() {
    int num_devices;
    ibv_device** dev_list = ibv_get_device_list(&num_devices);
    int nic_id = -1;
    for (int i = 0; i < num_devices; ++i) {
        const char* name = ibv_get_device_name(dev_list[i]);
        if (name && device_name == name) {
            nic_id = i;
            break;
        }
    }
    if (nic_id == -1) {
        LOG(WARNING) << "[EP] Device matching name '" << device_name
                     << "' not found; disabling IBGDA";
        if (dev_list) ibv_free_device_list(dev_list);
        return -1;
    }
    LOG(INFO) << "[EP] GPU " << device_id << " uses NIC " << nic_id
              << " out of " << num_devices << " NIC(s)";
    ibv_context* ctx = ibv_open_device(dev_list[nic_id]);
    if (!ctx) {
        perror("Failed to open device");
        return -1;
    }

    // Query port attributes to get GID table length
    ibv_port_attr port_attr;
    const uint8_t port_num = 1;
    if (ibv_query_port(ctx, port_num, &port_attr)) {
        perror("Failed to query port");
        return -1;
    }

    // Dynamically find the best GID index (replaces hardcoded index 3)
    gid_index_ = findBestGidIndex(ctx, port_num, port_attr);
    if (gid_index_ < 0) {
        LOG(ERROR) << "[EP] Failed to find a suitable GID index on "
                   << device_name;
        return -1;
    }

    if (ibv_query_gid(ctx, port_num, gid_index_, &gid)) {
        perror("Failed to query gid");
        return -1;
    }
    ibv_free_device_list(dev_list);

    pd = ibv_alloc_pd(ctx);
    if (!pd) {
        perror("Failed to allocate protection domain");
        return -1;
    }
    mlx5dv_obj dv_obj = {};
    dv_obj.pd.in = pd;
    dv_obj.pd.out = &mpd;
    if (mlx5dv_init_obj(&dv_obj, MLX5DV_OBJ_PD)) {
        perror("Failed to initialize mlx5dv object");
    }
    mr = ibv_reg_mr(pd, gdr_buffer, num_ep_buffer_bytes,
                    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                        IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_ATOMIC);
    if (!mr) {
        perror("Failed to reg mr");
    }

    // Allocate ctrl_buf without zero-initialization. Individual regions will be
    // initialized as needed: CQ needs -1 (hardware requirement), DBR needs 0.
    // WQ doesn't need initialization as it's zeroed before each use.
    CUDA_CHECK(cudaMalloc(&ctrl_buf, CTRL_BUF_SIZE));
    ctrl_buf_umem = mlx5dv_devx_umem_reg(ctx, ctrl_buf, CTRL_BUF_SIZE,
                                         IBV_ACCESS_LOCAL_WRITE);
    if (!ctrl_buf_umem) {
        perror("Failed to register control buffer as umem");
        fprintf(stderr,
                "If the error is `Bad address`, probably because your GPU "
                "does not support GPUDirect RDMA.\n");
        // Keep internal state consistent: IBGDA init failed, so `mr` must not
        // be treated as valid.
        if (mr) {
            ibv_dereg_mr(mr);
            mr = nullptr;
        }
        return -1;
    }
    ctrl_buf_heap = memheap_create(CTRL_BUF_SIZE);
    if (!ctrl_buf_heap) {
        perror("Failed to create memory heap");
        return -1;
    }
    // Individual regions (CQ, DBR) will be initialized as needed via async
    // memset.
    for (int i = 0; i < USE_QP_COUNT; ++i) {
        mlx5gda_qp* qp =
            mlx5gda_create_rc_qp(mpd, ctrl_buf, ctrl_buf_umem, ctrl_buf_heap,
                                 pd, 16384, 1, comm_stream.stream());
        if (!qp) {
            perror("Failed to create QP");
            return -1;
        }
        is_roce_ = qp->port_attr.link_layer == IBV_LINK_LAYER_ETHERNET;
        if (mlx5gda_modify_rc_qp_rst2init(qp, 0)) {
            perror("Failed to mlx5gda_modify_rc_qp_rst2init");
            return -1;
        }
        // Ensure all async memset operations are complete before accessing QP
        // structures
        CUDA_CHECK(cudaStreamSynchronize(comm_stream.stream()));

        mlx5gda_qp_devctx qp_devctx = {
            .qpn = qp->qpn,
            .wqeid_mask = qp->num_wqebb - 1,
            .wq = (mlx5gda_wqebb*)(ctrl_buf + qp->wq_offset),
            .cq = (mlx5_cqe64*)(ctrl_buf + qp->send_cq->cq_offset),
            .dbr = (mlx5gda_wq_dbr*)(ctrl_buf + qp->dbr_offset),
            .bf = (char*)qp->uar->reg_addr,
        };
        cudaMemcpy(qp_devctxs + i * sizeof(mlx5gda_qp_devctx), &qp_devctx,
                   sizeof(mlx5gda_qp_devctx), cudaMemcpyHostToDevice);
        qps.push_back(qp);
    }
    return 0;
}

void MooncakeEpBuffer::update_local_qpns() {
    for (int i = 0; i < USE_QP_COUNT; ++i) {
        if (qps[i]) {
            mlx5gda_destroy_qp(ctrl_buf_heap, qps[i]);
            qps[i] = nullptr;
        }
    }

    for (int i = 0; i < USE_QP_COUNT; ++i) {
        mlx5gda_qp* qp =
            mlx5gda_create_rc_qp(mpd, ctrl_buf, ctrl_buf_umem, ctrl_buf_heap,
                                 pd, 16384, 1, comm_stream.stream());
        if (!qp) {
            perror("Failed to recreate QP");
            ibgda_disabled_ = true;
            return;
        }
        is_roce_ = qp->port_attr.link_layer == IBV_LINK_LAYER_ETHERNET;
        if (mlx5gda_modify_rc_qp_rst2init(qp, 0)) {
            perror("Failed to mlx5gda_modify_rc_qp_rst2init");
            ibgda_disabled_ = true;
            return;
        }
        // Ensure all async memset operations are complete before accessing QP
        // structures
        CUDA_CHECK(cudaStreamSynchronize(comm_stream.stream()));

        mlx5gda_qp_devctx qp_devctx = {
            .qpn = qp->qpn,
            .wqeid_mask = qp->num_wqebb - 1,
            .wq = (mlx5gda_wqebb*)(ctrl_buf + qp->wq_offset),
            .cq = (mlx5_cqe64*)(ctrl_buf + qp->send_cq->cq_offset),
            .dbr = (mlx5gda_wq_dbr*)(ctrl_buf + qp->dbr_offset),
            .bf = (char*)qp->uar->reg_addr,
        };
        cudaMemcpy(qp_devctxs + i * sizeof(mlx5gda_qp_devctx), &qp_devctx,
                   sizeof(mlx5gda_qp_devctx), cudaMemcpyHostToDevice);
        qps[i] = qp;
    }
}

void MooncakeEpBuffer::sync_ib(const std::vector<int64_t>& remote_addrs,
                               const std::vector<int32_t>& remote_keys,
                               const std::vector<int32_t>& remote_qpns,
                               const std::vector<int32_t>& remote_lids,
                               const std::vector<int>& active_ranks_mask) {
    for (int i = 0; i < USE_QP_COUNT; ++i) {
        int peer_rank = i * num_ranks / USE_QP_COUNT;
        if (active_ranks_mask[peer_rank] == 0) continue;
        ibv_ah_attr ah_attr = {
            .dlid = (uint16_t)remote_lids[i],
            .port_num = 0,
        };
        if (mlx5gda_modify_rc_qp_init2rtr(
                qps[i], ah_attr, (uint32_t)remote_qpns[i], IBV_MTU_4096)) {
            perror("Failed to mlx5gda_modify_rc_qp_init2rtr");
            exit(1);
        }
        if (mlx5gda_modify_rc_qp_rtr2rts(qps[i])) {
            perror("Failed to mlx5gda_modify_rc_qp_rtr2rts");
            exit(1);
        }
    }
    for (int i = 0; i < num_ranks; ++i) {
        if (active_ranks_mask[i] == 0) continue;
        uint64_t raddr =
            i == rank ? (uint64_t)mr->addr : (uint64_t)remote_addrs[i];
        cudaMemcpy(raddrs + i * sizeof(uint64_t), &raddr, sizeof(uint64_t),
                   cudaMemcpyHostToDevice);
        uint32_t rkey = i == rank ? mr->lkey : (uint32_t)remote_keys[i];
        cudaMemcpy(rkeys + i * sizeof(uint32_t), &rkey, sizeof(uint32_t),
                   cudaMemcpyHostToDevice);
    }
}

void MooncakeEpBuffer::sync_roce(const std::vector<int64_t>& remote_addrs,
                                 const std::vector<int32_t>& remote_keys,
                                 const std::vector<int32_t>& remote_qpns,
                                 const std::vector<int64_t>& subnet_prefixes,
                                 const std::vector<int64_t>& interface_ids,
                                 const std::vector<int>& active_ranks_mask) {
    for (int i = 0; i < USE_QP_COUNT; ++i) {
        int peer_rank = i * num_ranks / USE_QP_COUNT;
        if (active_ranks_mask[peer_rank] == 0) continue;
        ibv_gid remote_gid{};
        remote_gid.global.subnet_prefix = subnet_prefixes[peer_rank];
        remote_gid.global.interface_id = interface_ids[peer_rank];
        ibv_ah_attr ah_attr = {};
        ah_attr.is_global = 1;
        ah_attr.grh.dgid = remote_gid;
        ah_attr.grh.sgid_index =
            gid_index_;  // Use dynamically discovered GID index
        ah_attr.grh.hop_limit = 1;
        ah_attr.port_num = 1;
        ah_attr.dlid = qps[i]->port_attr.lid | 0xC000;
        if (mlx5gda_modify_rc_qp_init2rtr(
                qps[i], ah_attr, (uint32_t)remote_qpns[i], IBV_MTU_4096)) {
            perror("Failed to mlx5gda_modify_rc_qp_init2rtr");
            exit(1);
        }
        if (mlx5gda_modify_rc_qp_rtr2rts(qps[i])) {
            perror("Failed to mlx5gda_modify_rc_qp_rtr2rts");
            exit(1);
        }
    }
    for (int i = 0; i < num_ranks; ++i) {
        if (active_ranks_mask[i] == 0) continue;
        uint64_t raddr =
            i == rank ? (uint64_t)mr->addr : (uint64_t)remote_addrs[i];
        cudaMemcpy(raddrs + i * sizeof(uint64_t), &raddr, sizeof(uint64_t),
                   cudaMemcpyHostToDevice);
        uint32_t rkey = i == rank ? mr->lkey : (uint32_t)remote_keys[i];
        cudaMemcpy(rkeys + i * sizeof(uint32_t), &rkey, sizeof(uint32_t),
                   cudaMemcpyHostToDevice);
    }
}

std::vector<int32_t> MooncakeEpBuffer::get_ipc_handle() {
    if (use_fabric_mem_) {
        // Fabric memory is globally accessible via cuMemSetAccess — no IPC
        // handle exchange needed. Return an empty vector so the caller knows
        // to skip IPC for this rank.
        return {};
    }
    cudaIpcMemHandle_t handle;
    CUDA_CHECK(cudaIpcGetMemHandle(&handle, gdr_buffer));
    // Convert handle bytes to int32_t array
    const size_t handle_size = sizeof(cudaIpcMemHandle_t);
    const size_t num_int32s =
        (handle_size + sizeof(int32_t) - 1) / sizeof(int32_t);
    std::vector<int32_t> handle_ints(num_int32s);
    memcpy(handle_ints.data(), &handle, handle_size);
    return handle_ints;
}

void MooncakeEpBuffer::sync_nvlink_ipc_handles(
    const std::vector<std::vector<int32_t>>& remote_handles,
    const std::vector<int>& active_ranks_mask) {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));

    std::vector<int32_t> nvlink_array(num_ranks, 0);
    nvlink_array[rank] = 1;

    if (use_fabric_mem_) {
        // MNNVL: fabric addresses are globally visible across the clique.
        // All ranks can directly access each other's gdr_buffer without IPC
        // handle exchange — cuMemSetAccess already granted all devices
        // read/write access during allocation.
        for (int i = 0; i < num_ranks; ++i) {
            if (active_ranks_mask[i] == 0) continue;
            nvlink_array[i] = 1;
            // Each rank's gdr_buffer is directly accessible; the remote
            // addresses will be exchanged via the RDMA address sync path
            // (sync_ib / sync_roce) or via a separate fabric address exchange.
            // For local rank, point to our own buffer.
            ipc_peer_ptrs_host[i] = (i == rank) ? gdr_buffer : nullptr;
        }
        p2p_ipc_all_enabled_ = true;
        LOG(INFO) << "[EP] Fabric memory enabled, skipping IPC handle exchange";
    } else {
        // Non-MNNVL: use cudaIpc for intra-node P2P (original path)
        int node_id = rank / device_count;
        int group_start = node_id * device_count;
        int group_end = std::min(group_start + device_count, num_ranks);

        for (int dst_rank = group_start; dst_rank < group_end; ++dst_rank) {
            if (active_ranks_mask[dst_rank] == 0) continue;
            if (dst_rank == rank) {
                ipc_peer_ptrs_host[dst_rank] = gdr_buffer;
                continue;
            }

            int dst_device = dst_rank % device_count;
            int can_access_peer = 0;
            cudaError_t err = cudaDeviceCanAccessPeer(&can_access_peer,
                                                      device_id, dst_device);
            if (err == cudaSuccess && can_access_peer) {
                nvlink_array[dst_rank] = 1;

                if (dst_rank >= static_cast<int>(remote_handles.size())) {
                    LOG(WARNING)
                        << "[EP] Rank " << rank
                        << " missing IPC handle for rank " << dst_rank;
                    continue;
                }

                const size_t handle_size = sizeof(cudaIpcMemHandle_t);
                const size_t num_int32s =
                    (handle_size + sizeof(int32_t) - 1) / sizeof(int32_t);
                const auto& handle_ints = remote_handles[dst_rank];
                if (handle_ints.size() < num_int32s) {
                    LOG(WARNING)
                        << "[EP] Rank " << rank
                        << " invalid IPC handle size for rank " << dst_rank;
                    continue;
                }

                cudaIpcMemHandle_t remote_handle;
                memcpy(&remote_handle, handle_ints.data(), handle_size);

                void* peer_ptr = nullptr;
                cudaError_t ipc_err =
                    cudaIpcOpenMemHandle(&peer_ptr, remote_handle,
                                         cudaIpcMemLazyEnablePeerAccess);
                if (ipc_err != cudaSuccess) {
                    LOG(WARNING)
                        << "[EP] Rank " << rank
                        << " failed to open IPC handle for rank "
                        << dst_rank << ": " << cudaGetErrorString(ipc_err);
                    nvlink_array[dst_rank] = 0;
                } else {
                    ipc_peer_ptrs_host[dst_rank] = peer_ptr;
                }
            }
        }

        p2p_ipc_all_enabled_ = true;
        for (int i = 0; i < num_ranks; ++i) {
            if (active_ranks_mask[i] == 0) continue;
            if (nvlink_array[i] == 0 || ipc_peer_ptrs_host[i] == nullptr) {
                p2p_ipc_all_enabled_ = false;
                break;
            }
        }
        if (p2p_ipc_all_enabled_ && num_ranks > 1) {
            int first_node_id = 0 / device_count;
            int last_node_id = (num_ranks - 1) / device_count;
            if (first_node_id != last_node_id) {
                p2p_ipc_all_enabled_ = false;
            }
        }
    }

    CUDA_CHECK(cudaMemcpy(nvlink_available, nvlink_array.data(),
                          num_ranks * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ipc_peer_ptrs, ipc_peer_ptrs_host,
                          num_ranks * sizeof(void*), cudaMemcpyHostToDevice));
}

}  // namespace mooncake
