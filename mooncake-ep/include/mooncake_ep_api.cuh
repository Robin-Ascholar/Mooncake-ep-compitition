#pragma once

#include <cuda_runtime.h>

namespace mooncake {

void dispatch(void* packed_recv_x, float* packed_recv_x_scales,
              int* packed_recv_src_info, int64_t* packed_recv_layout_range,
              int* packed_recv_count, int32_t* active_ranks, void* mxa_buffer,
              int* rdma_send_signal_buffer, int* rdma_recv_signal_buffer,
              void* rdma_send_data_buffer, void* rdma_recv_data_buffer,
              void* cuda_counter_buffer, void* cuda_data_buffer, void* raddrs,
              void* rkeys, void* qp_devctxs, const int32_t* nvlink_available,
              void* const* ipc_peer_ptrs, const void* x,
              const int64_t* topk_idx, int* next_clean_buffer, int num_tokens,
              int hidden, int num_max_dispatch_tokens_per_rank, int num_topk,
              int num_experts, int rank, int num_ranks, bool use_fp8,
              void* workspace, cudaStream_t stream, int64_t timeout_ticks,
              int phases);

void nvlink_only_dispatch_bf16(
    void* packed_recv_x, int* packed_recv_src_info,
    int64_t* packed_recv_layout_range, int* packed_recv_count,
    int32_t* active_ranks, void* local_buffer, void* const* ipc_peer_ptrs,
    const void* x, const int64_t* topk_idx, int num_tokens, int hidden,
    int num_max_dispatch_tokens_per_rank, int num_topk, int num_experts,
    int rank, int num_ranks, void* workspace, cudaStream_t stream,
    int buffer_idx, int ready_seq, size_t num_ep_buffer_bytes);

void nvlink_only_dispatch_direct_bf16(
    int32_t* active_ranks, void* local_buffer, void* const* ipc_peer_ptrs,
    const void* x, const int64_t* topk_idx, int num_tokens, int hidden,
    int num_max_dispatch_tokens_per_rank, int num_topk, int num_experts,
    int rank, int num_ranks, cudaStream_t stream, int buffer_idx,
    int ready_seq, size_t num_ep_buffer_bytes);

void nvlink_only_compact_dispatch_bf16(
    void* compact_recv_x, int* compact_src_rank, int* compact_src_token,
    int* compact_expert, int* compact_recv_count, int32_t* active_ranks,
    void* local_buffer, void* const* ipc_peer_ptrs, const void* x,
    const int64_t* topk_idx, int num_tokens, int hidden,
    int num_max_dispatch_tokens_per_rank, int num_topk, int num_experts,
    int rank, int num_ranks, cudaStream_t stream, int buffer_idx,
    int ready_seq, size_t num_ep_buffer_bytes);

void nvlink_only_compact_combine_bf16(
    void* combined_x, float* combined_accum, void* local_buffer,
    void* const* ipc_peer_ptrs, const int64_t* topk_idx,
    const float* topk_weights, int num_combined_tokens, int hidden,
    int num_max_dispatch_tokens_per_rank, int num_topk, int num_experts,
    int rank, int num_ranks, cudaStream_t stream, int dispatch_buffer_idx,
    int dispatch_done_seq);

void combine(void* combined_x, int32_t* active_ranks, void* mxa_buffer,
             int* rdma_send_signal_buffer, int* rdma_recv_signal_buffer,
             void* rdma_send_data_buffer, void* rdma_recv_data_buffer,
             void* cuda_counter_buffer, void* cuda_data_buffer, void* raddrs,
             void* rkeys, void* qp_devctxs, const int32_t* nvlink_available,
             void* const* ipc_peer_ptrs, const void* x, const int64_t* topk_idx,
             const float* topk_weights, const int* src_info,
             const int64_t* layout_range, int* next_clean_buffer,
             int num_combined_tokens, int hidden,
             int num_max_dispatch_tokens_per_rank, int num_topk,
             int num_experts, int rank, int num_ranks, void* workspace,
             cudaStream_t stream, int64_t timeout_ticks, int phases,
             bool zero_copy);

void nvlink_only_combine_bf16(
    void* combined_x, float* combined_accum, void* local_buffer,
    void* const* ipc_peer_ptrs, const void* x, const int64_t* topk_idx,
    const float* topk_weights, const int* src_info,
    const int64_t* layout_range, int num_combined_tokens, int hidden,
    int num_max_dispatch_tokens_per_rank, int num_topk, int num_experts,
    int rank, int num_ranks, void* workspace, cudaStream_t stream,
    int buffer_idx, int ready_seq, size_t num_ep_buffer_bytes);

}  // namespace mooncake
