import torch
import torch.distributed as dist
import os
import tempfile
import time
from typing import Any, Callable, List, Tuple, Optional, Union


class EventOverlap:
    """
    A wrapper class to manage CUDA events, also for better overlapping convenience.

    Attributes:
        event: the CUDA event captured.
        extra_tensors: an easier way to simulate PyTorch tensor `record_stream`, may be useful with CUDA graph.
    """

    def __init__(
        self,
        event: Optional["ep.EventHandle"] = None,
        extra_tensors: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> None:
        """
        Initialize the class.

        Arguments:
            event: the CUDA event captured.
            extra_tensors: an easier way to simulate PyTorch tensor `record_stream`, may be useful with CUDA graph.
        """
        self.event = event

        # NOTES: we use extra tensors to achieve stream recording, otherwise,
        # stream recording will be incompatible with CUDA graph.
        self.extra_tensors = extra_tensors

    def current_stream_wait(self) -> None:
        """
        The current stream `torch.cuda.current_stream()` waits for the event to be finished.
        """
        assert self.event is not None
        self.event.current_stream_wait()

    def __enter__(self) -> Any:
        """
        Utility for overlapping and Python `with` syntax.

        You can overlap the kernels on the current stream with the following example:
        ```python
        event_overlap = event_after_all_to_all_kernels()
        with event_overlap():
            do_something_on_current_stream()
        # After exiting the `with` scope, the current stream with wait the event to be finished.
        ```
        """
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """
        Utility for overlapping and Python `with` syntax.

        Please follow the example in the `__enter__` function.
        """
        if self.event is not None:
            self.event.current_stream_wait()


class Buffer:
    def __init__(self, group: dist.ProcessGroup, num_ep_buffer_bytes: int = 0):
        from mooncake import ep, pg

        # Initialize the CPP runtime
        self.rank = group.rank()
        self.group_size = group.size()
        self.group = group
        self.num_ep_buffer_bytes = num_ep_buffer_bytes
        self._nvlink_only = os.getenv("MC_EP_TRANSPORT") == "nvlink_only"
        # Get the index of the closest NIC
        self.backend = self.group._get_backend(torch.device("cuda"))
        preferred_hca = pg.get_preferred_hca(
            self.backend, f"cuda:{torch.cuda.current_device()}"
        )
        self.runtime = ep.Buffer(
            self.rank, self.group_size, num_ep_buffer_bytes, preferred_hca
        )
        # Fallback flag and buffers.
        # Note: `sync_nvlink_ipc_handles()` can mutate C++ `ibgda_disabled_` (True->False when
        # P2P+IPC succeeds for all ranks). We re-evaluate after IPC sync below.
        self._use_fallback = bool(self.runtime.ibgda_disabled())
        self._fallback_next_combine_buffer: Optional[torch.Tensor] = None
        self.connect()
    
    def connect(self, is_update: bool = False):
        from mooncake import ep

        if self._nvlink_only:
            self._sync_nvlink_ipc_handles_file_rendezvous()
            use_fast_path = bool(self.runtime.use_fast_path())
            if not use_fast_path:
                raise RuntimeError(
                    "MC_EP_TRANSPORT=nvlink_only requires full CUDA P2P/IPC "
                    "connectivity, but runtime.use_fast_path() is false"
                )
            self._use_fallback = False
            return

        if not self._use_fallback:
            (raddr, rkey) = self.runtime.get_mr_info()

            raddr = torch.tensor([raddr], dtype=torch.int64, device="cuda")
            raddrs = [
                torch.empty(1, dtype=torch.int64, device="cuda")
                for _ in range(self.group_size)
            ]
            dist.all_gather(raddrs, raddr, self.group)
            raddrs = torch.cat(raddrs).tolist()

            rkey = torch.tensor([rkey], dtype=torch.int32, device="cuda")
            rkeys = [
                torch.empty(1, dtype=torch.int32, device="cuda")
                for _ in range(self.group_size)
            ]
            dist.all_gather(rkeys, rkey, self.group)
            rkeys = torch.cat(rkeys).tolist()

            all_to_all_size = ep.MAX_QP_COUNT // self.group_size

            if is_update:
                self.runtime.update_local_qpns()

            local_qpns = self.runtime.get_local_qpns()
            local_qpns = list(
                torch.unbind(
                    torch.tensor(local_qpns, dtype=torch.int32, device="cuda").view(
                        -1, all_to_all_size
                    )
                )
            )
            remote_qpns = [
                torch.empty(all_to_all_size, dtype=torch.int32, device="cuda")
                for _ in range(self.group_size)
            ]
            dist.all_to_all(remote_qpns, local_qpns, self.group)
            remote_qpns = torch.cat(remote_qpns).tolist()

            if self.runtime.is_roce():
                (subnet_prefix, interface_id) = self.runtime.get_gid()

                subnet_prefix = torch.tensor(
                    [subnet_prefix], dtype=torch.int64, device="cuda"
                )
                subnet_prefixes = [
                    torch.empty(1, dtype=torch.int64, device="cuda")
                    for _ in range(self.group_size)
                ]
                dist.all_gather(subnet_prefixes, subnet_prefix, self.group)
                subnet_prefixes = torch.cat(subnet_prefixes).tolist()

                interface_id = torch.tensor(
                    [interface_id], dtype=torch.int64, device="cuda"
                )
                interface_ids = [
                    torch.empty(1, dtype=torch.int64, device="cuda")
                    for _ in range(self.group_size)
                ]
                dist.all_gather(interface_ids, interface_id, self.group)
                interface_ids = torch.cat(interface_ids).tolist()

                from mooncake.ep import get_active_ranks
                active_ranks_mask = get_active_ranks(self.backend).tolist()
                self.runtime.sync_roce(
                    raddrs, rkeys, remote_qpns, subnet_prefixes, interface_ids,
                    active_ranks_mask
                )
            else:
                local_lids = self.runtime.get_local_lids()
                local_lids = list(
                    torch.unbind(
                        torch.tensor(local_lids, dtype=torch.int32, device="cuda").view(
                            -1, all_to_all_size
                        )
                    )
                )
                remote_lids = [
                    torch.empty(all_to_all_size, dtype=torch.int32, device="cuda")
                    for _ in range(self.group_size)
                ]
                dist.all_to_all(remote_lids, local_lids, self.group)
                remote_lids = torch.cat(remote_lids).tolist()

                from mooncake.ep import get_active_ranks
                active_ranks_mask = get_active_ranks(self.backend).tolist()
                self.runtime.sync_ib(raddrs, rkeys, remote_qpns, remote_lids,
                                     active_ranks_mask)

        if os.getenv("MC_FORCE_TCP") and not os.getenv("MC_EP_ALLOW_TCP_PG_FAST_PATH"):
            self._use_fallback = True
            return

        try:
            local_handle_ints = self.runtime.get_ipc_handle()
            # pybind11 converts std::vector<int32_t> to a list of integers
            local_handle_tensor = torch.tensor(
                local_handle_ints, dtype=torch.int32, device="cuda"
            )
            handles = [
                torch.empty(len(local_handle_ints), dtype=torch.int32, device="cuda")
                for _ in range(self.group_size)
            ]
            dist.all_gather(handles, local_handle_tensor, self.group)
            remote_handles = [h.tolist() for h in handles]
            from mooncake.ep import get_active_ranks
            active_ranks_mask = get_active_ranks(self.backend).tolist()
            self.runtime.sync_nvlink_ipc_handles(remote_handles,
                                                 active_ranks_mask)
        except Exception as e:
            import warnings

            warnings.warn(
                f"[Rank {self.rank}] Failed to exchange IPC handles: {e}. Falling back.",
                RuntimeWarning,
                stacklevel=2,
            )

        use_fast_path = False
        try:
            use_fast_path = bool(self.runtime.use_fast_path())
        except Exception:
            ibgda_disabled = bool(self.runtime.ibgda_disabled())
            use_fast_path = not ibgda_disabled

        self._use_fallback = not use_fast_path

    def _sync_nvlink_ipc_handles_file_rendezvous(self) -> None:
        local_handle_ints = self.runtime.get_ipc_handle()
        if len(local_handle_ints) == 0:
            raise RuntimeError("nvlink_only requires a CUDA IPC handle")

        rendezvous_root = os.getenv(
            "MC_EP_IPC_RENDEZVOUS_DIR",
            os.path.join(tempfile.gettempdir(), "mooncake_ep_ipc"),
        )
        master_port = os.getenv("MASTER_PORT", "default")
        rendezvous_dir = os.path.join(
            rendezvous_root, f"port_{master_port}_size_{self.group_size}"
        )
        if self.rank == 0:
            os.makedirs(rendezvous_dir, exist_ok=True)
            for name in os.listdir(rendezvous_dir):
                path = os.path.join(rendezvous_dir, name)
                if name.startswith("rank_") or name.startswith("opened_") or name == "ready":
                    try:
                        os.unlink(path)
                    except FileNotFoundError:
                        pass
            ready_tmp = os.path.join(rendezvous_dir, "ready.tmp")
            with open(ready_tmp, "w") as f:
                f.write("ready\n")
            os.replace(ready_tmp, os.path.join(rendezvous_dir, "ready"))

        os.makedirs(rendezvous_dir, exist_ok=True)
        ready_path = os.path.join(rendezvous_dir, "ready")
        deadline = time.time() + float(os.getenv("MC_EP_IPC_TIMEOUT_SECS", "60"))
        while not os.path.exists(ready_path):
            if time.time() > deadline:
                raise TimeoutError("Timed out waiting for IPC rendezvous ready file")
            time.sleep(0.01)

        rank_path = os.path.join(rendezvous_dir, f"rank_{self.rank}.txt")
        tmp_path = f"{rank_path}.tmp"
        with open(tmp_path, "w") as f:
            f.write(" ".join(str(int(x)) for x in local_handle_ints))
            f.write("\n")
        os.replace(tmp_path, rank_path)

        expected = [os.path.join(rendezvous_dir, f"rank_{i}.txt")
                    for i in range(self.group_size)]
        while any(not os.path.exists(path) for path in expected):
            if time.time() > deadline:
                missing = [str(i) for i, path in enumerate(expected)
                           if not os.path.exists(path)]
                raise TimeoutError(
                    f"Timed out waiting for IPC handles from ranks: {','.join(missing)}"
                )
            time.sleep(0.01)

        remote_handles: List[List[int]] = []
        for path in expected:
            with open(path) as f:
                content = f.read().strip()
            remote_handles.append([int(x) for x in content.split()] if content else [])

        active_ranks_mask = [1] * self.group_size
        self.runtime.sync_nvlink_ipc_handles(remote_handles, active_ranks_mask)
        opened_path = os.path.join(rendezvous_dir, f"opened_{self.rank}.txt")
        opened_tmp_path = f"{opened_path}.tmp"
        with open(opened_tmp_path, "w") as f:
            f.write("opened\n")
        os.replace(opened_tmp_path, opened_path)

        opened_expected = [
            os.path.join(rendezvous_dir, f"opened_{i}.txt")
            for i in range(self.group_size)
        ]
        while any(not os.path.exists(path) for path in opened_expected):
            if time.time() > deadline:
                missing = [
                    str(i) for i, path in enumerate(opened_expected)
                    if not os.path.exists(path)
                ]
                raise TimeoutError(
                    f"Timed out waiting for IPC open from ranks: {','.join(missing)}"
                )
            time.sleep(0.01)


    def update_ep_member(self):
        if self._nvlink_only:
            return
        self.connect(True)

    @staticmethod
    def get_ep_buffer_size_hint(
        num_max_dispatch_tokens_per_rank: int,
        hidden: int,
        num_ranks: int,
        num_experts: int,
    ) -> int:
        from mooncake.ep import get_ep_buffer_size_hint

        return get_ep_buffer_size_hint(
            num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts
        )

    # noinspection PyTypeChecker
    def dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        active_ranks: torch.Tensor,
        num_max_dispatch_tokens_per_rank: int,
        num_experts: int,
        timeout_us: int,
        use_fp8: bool = True,
        async_finish: bool = False,
        return_recv_hook: bool = False,
    ) -> Tuple[
        Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor],
        torch.Tensor,
        Tuple,
        EventOverlap,
        Callable,
    ]:
        if self._use_fallback:
            from mooncake.ep import get_active_ranks

            dispatch_result = self._fallback_dispatch(
                x,
                topk_idx,
                num_max_dispatch_tokens_per_rank,
                num_experts,
                use_fp8,
                return_recv_hook,
            )
            (
                packed_recv_x,
                packed_recv_x_scales,
                packed_recv_count,
                packed_recv_src_info,
                packed_recv_layout_range,
                event,
                hook,
            ) = dispatch_result
            backend_active_ranks = get_active_ranks(self.backend).to(
                device=active_ranks.device, dtype=active_ranks.dtype
            )
            if active_ranks.numel() == backend_active_ranks.numel():
                active_ranks.copy_(backend_active_ranks)
        else:
            (
                packed_recv_x,
                packed_recv_x_scales,
                packed_recv_count,
                packed_recv_src_info,
                packed_recv_layout_range,
                event,
                hook,
            ) = self.runtime.dispatch(
                x,
                topk_idx,
                active_ranks,
                num_max_dispatch_tokens_per_rank,
                num_experts,
                timeout_us,
                use_fp8,
                async_finish,
                return_recv_hook,
            )
        handle = (
            packed_recv_src_info,
            packed_recv_layout_range,
            num_max_dispatch_tokens_per_rank,
            x.size(1),
            num_experts,
        )
        tensors_to_record = (
            x,
            topk_idx,
            packed_recv_x,
            packed_recv_x_scales,
            packed_recv_count,
            packed_recv_src_info,
            packed_recv_layout_range,
        )
        return (
            (packed_recv_x, packed_recv_x_scales) if use_fp8 else packed_recv_x,
            packed_recv_count,
            handle,
            EventOverlap(event, tensors_to_record if async_finish else None),
            hook,
        )

    def compact_dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        active_ranks: torch.Tensor,
        num_max_dispatch_tokens_per_rank: int,
        num_experts: int,
        async_finish: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple, EventOverlap]:
        if self._use_fallback or not self._nvlink_only:
            raise RuntimeError("compact_dispatch requires MC_EP_TRANSPORT=nvlink_only fast path")
        (
            recv_x,
            src_rank,
            src_token,
            expert,
            recv_count,
            src_count,
            dispatch_buffer_idx,
            dispatch_done_seq,
            event,
        ) = self.runtime.compact_dispatch(
            x,
            topk_idx,
            active_ranks,
            num_max_dispatch_tokens_per_rank,
            num_experts,
            async_finish,
        )
        tensors_to_record = (x, topk_idx, recv_x, src_rank, src_token, expert, recv_count, src_count)
        return (
            recv_x,
            src_rank,
            src_token,
            expert,
            recv_count,
            src_count,
            (dispatch_buffer_idx, dispatch_done_seq, num_max_dispatch_tokens_per_rank, x.size(1), num_experts),
            EventOverlap(event, tensors_to_record if async_finish else None),
        )

    def compact_combine(
        self,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        active_ranks: torch.Tensor,
        handle: tuple,
        async_finish: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, EventOverlap]:
        if self._use_fallback or not self._nvlink_only:
            raise RuntimeError("compact_combine requires MC_EP_TRANSPORT=nvlink_only fast path")
        dispatch_buffer_idx, dispatch_done_seq, num_max_dispatch_tokens_per_rank, hidden, num_experts = handle
        if out is None:
            out = torch.empty((topk_idx.size(0), hidden), dtype=torch.bfloat16, device=topk_idx.device)
        combined_x, event = self.runtime.compact_combine(
            topk_idx,
            topk_weights,
            active_ranks,
            num_max_dispatch_tokens_per_rank,
            num_experts,
            dispatch_buffer_idx,
            dispatch_done_seq,
            async_finish,
            out,
        )
        tensors_to_record = (topk_idx, topk_weights, active_ranks, combined_x)
        return combined_x, EventOverlap(event, tensors_to_record if async_finish else None)

    # noinspection PyTypeChecker
    def combine(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        active_ranks: torch.Tensor,
        timeout_us: int,
        handle: tuple,
        zero_copy: bool = False,
        async_finish: bool = False,
        return_recv_hook: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, EventOverlap, Callable]:
        if len(handle) != 5:
            raise ValueError(f"Unexpected EP handle length: {len(handle)}")
        (
            src_info,
            layout_range,
            num_max_dispatch_tokens_per_rank,
            hidden,
            num_experts,
        ) = handle
        if self._use_fallback:
            from mooncake.ep import get_active_ranks

            combined_x, event, hook = self._fallback_combine(
                x,
                topk_idx,
                topk_weights,
                src_info,
                layout_range,
                num_max_dispatch_tokens_per_rank,
                num_experts,
                zero_copy,
                return_recv_hook,
                out,
            )
            backend_active_ranks = get_active_ranks(self.backend).to(
                device=active_ranks.device, dtype=active_ranks.dtype
            )
            if active_ranks.numel() == backend_active_ranks.numel():
                active_ranks.copy_(backend_active_ranks)
        else:
            combined_x, event, hook = self.runtime.combine(
                x,
                topk_idx,
                topk_weights,
                src_info,
                layout_range,
                active_ranks,
                num_max_dispatch_tokens_per_rank,
                num_experts,
                timeout_us,
                zero_copy,
                async_finish,
                return_recv_hook,
                out,
            )
        tensors_to_record = (
            x,
            topk_idx,
            topk_weights,
            src_info,
            layout_range,
            combined_x,
        )
        return (
            combined_x,
            EventOverlap(event, tensors_to_record if async_finish else None),
            hook,
        )

    def get_next_combine_buffer(self, handle: object):
        if len(handle) != 5:
            raise ValueError(f"Unexpected EP handle length: {len(handle)}")
        (
            src_info,
            layout_range,
            num_max_dispatch_tokens_per_rank,
            hidden,
            num_experts,
        ) = handle
        if self._use_fallback:
            if (
                self._fallback_next_combine_buffer is None
                or self._fallback_next_combine_buffer.shape
                != (
                    num_experts // self.group_size,
                    num_max_dispatch_tokens_per_rank * self.group_size,
                    hidden,
                )
            ):
                self._fallback_next_combine_buffer = torch.empty(
                    (
                        num_experts // self.group_size,
                        num_max_dispatch_tokens_per_rank * self.group_size,
                        hidden,
                    ),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
            return self._fallback_next_combine_buffer
        return self.runtime.get_next_combine_buffer(
            num_max_dispatch_tokens_per_rank, hidden, num_experts
        )

    # -----------------
    # Fallback helpers
    # -----------------
    class _DummyEvent:
        def current_stream_wait(self):
            torch.cuda.synchronize()

    @staticmethod
    def _fp8_cast(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert x.dim() == 2 and x.size(1) % 128 == 0
        m, n = x.shape
        x_view = x.view(m, -1, 128)
        x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
        x_fp8 = (
            (x_view * (448.0 / x_amax.unsqueeze(2))).to(torch.float8_e4m3fn).view(m, n)
        )
        x_scales = (x_amax / 448.0).view(m, -1)
        return x_fp8, x_scales

    def _fallback_dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        num_max_dispatch_tokens_per_rank: int,
        num_experts: int,
        use_fp8: bool,
        return_recv_hook: bool,
    ):
        from mooncake.ep import get_active_ranks

        with torch.profiler.record_function("dispatch"):
            num_tokens, hidden = x.shape
            k = topk_idx.size(1)
            num_ranks = self.group_size
            num_local_experts = num_experts // num_ranks

            # Gather sizes first to handle variable num_tokens per rank
            num_tokens_tensor = torch.tensor(
                [num_tokens], dtype=torch.int64, device=x.device
            )
            num_tokens_list = [
                torch.empty(1, dtype=torch.int64, device=x.device)
                for _ in range(num_ranks)
            ]
            dist.all_gather(num_tokens_list, num_tokens_tensor, group=self.group)
            num_tokens_per_rank = [t.item() for t in num_tokens_list]
            backend_active_ranks = get_active_ranks(self.backend).tolist()
            for i in range(num_ranks):
                if backend_active_ranks[i] == 0:
                    num_tokens_per_rank[i] = 0
            max_num_tokens = max(num_tokens_per_rank)

            # Pad inputs to max_num_tokens for all_gather (all ranks must have same shape)
            if num_tokens < max_num_tokens:
                pad_size = max_num_tokens - num_tokens
                x_padded = torch.cat(
                    [
                        x,
                        torch.zeros((pad_size, hidden), dtype=x.dtype, device=x.device),
                    ],
                    dim=0,
                )
                topk_padded = torch.cat(
                    [
                        topk_idx,
                        torch.full(
                            (pad_size, k), -1, dtype=topk_idx.dtype, device=x.device
                        ),
                    ],
                    dim=0,
                )
            else:
                x_padded = x
                topk_padded = topk_idx

            num_max_dispatch_tokens = num_ranks * num_max_dispatch_tokens_per_rank

            # Gather inputs from all ranks (all have same shape after padding)
            all_x = torch.empty(
                (num_ranks, max_num_tokens, hidden), dtype=x.dtype, device=x.device
            )
            dist.all_gather_into_tensor(all_x, x_padded, group=self.group)
            all_topk = torch.empty(
                (num_ranks, max_num_tokens, k), dtype=topk_idx.dtype, device=x.device
            )
            dist.all_gather_into_tensor(all_topk, topk_padded, group=self.group)

            # Prepare outputs per local expert
            recv_x_list: List[torch.Tensor] = []
            recv_x_scales_list: List[torch.Tensor] = []
            recv_count = torch.zeros(
                (num_local_experts,), dtype=torch.int32, device=x.device
            )
            recv_src_info = torch.full(
                (num_local_experts, num_max_dispatch_tokens),
                -1,
                dtype=torch.int32,
                device=x.device,
            )
            layout_range = torch.zeros(
                (num_local_experts, num_ranks), dtype=torch.int64, device=x.device
            )

            for le in range(num_local_experts):
                expert_id = self.rank * num_local_experts + le
                # Collect tokens from all ranks that route to this expert
                tokens_per_rank_tensors: List[torch.Tensor] = []
                for src_rank in range(num_ranks):
                    src_num_tokens = num_tokens_per_rank[src_rank]
                    src_topk = all_topk[
                        src_rank, :src_num_tokens
                    ]  # Only consider valid tokens
                    # Find tokens that route to this expert
                    pos = (
                        (src_topk == expert_id)
                        .any(dim=1)
                        .nonzero(as_tuple=False)
                        .view(-1)
                    )
                    tokens_per_rank_tensors.append(pos)

                # Build ordered list grouped by src_rank (matching CUDA kernel behavior)
                begin = 0
                ordered_src_ranks_list: List[torch.Tensor] = []
                ordered_token_indices_list: List[torch.Tensor] = []
                for src_rank, tokens in enumerate(tokens_per_rank_tensors):
                    count = tokens.numel()
                    if count > 0:
                        layout_range[le, src_rank] = (begin << 32) | count
                        ordered_src_ranks_list.append(torch.full_like(tokens, src_rank))
                        ordered_token_indices_list.append(tokens)
                        begin += count
                    else:
                        layout_range[le, src_rank] = 0

                if ordered_src_ranks_list:
                    ordered_src_ranks = torch.cat(ordered_src_ranks_list)
                    ordered_token_indices = torch.cat(ordered_token_indices_list)
                else:
                    ordered_src_ranks = torch.empty(
                        0, dtype=topk_idx.dtype, device=x.device
                    )
                    ordered_token_indices = torch.empty(
                        0, dtype=topk_idx.dtype, device=x.device
                    )

                num_valid = min(ordered_src_ranks.numel(), num_max_dispatch_tokens)
                recv_count[le] = num_valid

                # Materialize data
                if num_valid > 0:
                    gathered = all_x[
                        ordered_src_ranks[:num_valid], ordered_token_indices[:num_valid]
                    ]
                    src_meta = ordered_token_indices[:num_valid].to(dtype=torch.int32)
                else:
                    gathered = torch.empty(
                        (num_valid, hidden), dtype=torch.bfloat16, device=x.device
                    )
                    src_meta = torch.empty(
                        (num_valid,), dtype=torch.int32, device=x.device
                    )

                # Pad to full size
                if use_fp8:
                    pad = num_max_dispatch_tokens - num_valid
                    if pad > 0:
                        pad_tensor = torch.zeros(
                            (pad, hidden), dtype=torch.bfloat16, device=x.device
                        )
                        gathered = torch.cat([gathered, pad_tensor], dim=0)
                    fp8, scales = self._fp8_cast(gathered)
                    recv_x_list.append(fp8)
                    recv_x_scales_list.append(scales)
                else:
                    pad = num_max_dispatch_tokens - num_valid
                    if pad > 0:
                        pad_tensor = torch.zeros(
                            (pad, hidden), dtype=torch.bfloat16, device=x.device
                        )
                        gathered = torch.cat([gathered, pad_tensor], dim=0)
                    recv_x_list.append(gathered)

                # src info padded
                if num_valid > 0:
                    recv_src_info[le, :num_valid] = src_meta

            if use_fp8:
                packed_recv_x = (
                    torch.stack(recv_x_list, dim=0)
                    if len(recv_x_list) > 0
                    else torch.empty(
                        (0, num_max_dispatch_tokens, hidden),
                        dtype=torch.float8_e4m3fn,
                        device=x.device,
                    )
                )
                # Calculate scales shape correctly
                num_scales_per_token = hidden // 128
                packed_recv_x_scales = (
                    torch.stack(recv_x_scales_list, dim=0)
                    if len(recv_x_scales_list) > 0
                    else torch.empty(
                        (0, num_max_dispatch_tokens, num_scales_per_token),
                        dtype=torch.float32,
                        device=x.device,
                    )
                )
            else:
                packed_recv_x = (
                    torch.stack(recv_x_list, dim=0)
                    if len(recv_x_list) > 0
                    else torch.empty(
                        (0, num_max_dispatch_tokens, hidden),
                        dtype=torch.bfloat16,
                        device=x.device,
                    )
                )
                packed_recv_x_scales = None

            # Allocate zero-copy buffer for next combine
            self._fallback_next_combine_buffer = torch.empty(
                (num_local_experts, num_max_dispatch_tokens, hidden),
                dtype=torch.bfloat16,
                device=x.device,
            )

            hook = (lambda: None) if return_recv_hook else (lambda: None)
            event = Buffer._DummyEvent()
            return (
                packed_recv_x,
                packed_recv_x_scales,
                recv_count,
                recv_src_info,
                layout_range,
                event,
                hook,
            )

    def _fallback_combine(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        src_info: torch.Tensor,
        layout_range: torch.Tensor,
        num_max_dispatch_tokens_per_rank: int,
        num_experts: int,
        zero_copy: bool,
        return_recv_hook: bool,
        out: Optional[torch.Tensor],
    ):
        from mooncake.ep import get_active_ranks

        with torch.profiler.record_function("combine"):
            num_tokens = topk_idx.size(0)
            hidden = (x if not zero_copy else self._fallback_next_combine_buffer).size(
                -1
            )
            num_ranks = self.group_size
            num_local_experts = num_experts // num_ranks

            # Gather sizes first to handle variable num_tokens per rank
            num_tokens_tensor = torch.tensor(
                [num_tokens], dtype=torch.int64, device=topk_idx.device
            )
            num_tokens_list = [
                torch.empty(1, dtype=torch.int64, device=topk_idx.device)
                for _ in range(num_ranks)
            ]
            dist.all_gather(num_tokens_list, num_tokens_tensor, group=self.group)
            num_tokens_per_rank = [t.item() for t in num_tokens_list]
            backend_active_ranks = get_active_ranks(self.backend).tolist()
            for i in range(num_ranks):
                if backend_active_ranks[i] == 0:
                    num_tokens_per_rank[i] = 0
            max_num_tokens = max(num_tokens_per_rank)

            # Gather routing info across ranks to fetch per-token weights
            k = topk_idx.size(1)
            # Pad to max_num_tokens for all_gather
            if num_tokens < max_num_tokens:
                pad_size = max_num_tokens - num_tokens
                topk_padded = torch.cat(
                    [
                        topk_idx,
                        torch.full(
                            (pad_size, k),
                            -1,
                            dtype=topk_idx.dtype,
                            device=topk_idx.device,
                        ),
                    ],
                    dim=0,
                )
                topk_w_padded = torch.cat(
                    [
                        topk_weights,
                        torch.zeros(
                            (pad_size, k),
                            dtype=topk_weights.dtype,
                            device=topk_weights.device,
                        ),
                    ],
                    dim=0,
                )
            else:
                topk_padded = topk_idx
                topk_w_padded = topk_weights

            all_topk_idx = torch.empty(
                (num_ranks, max_num_tokens, k),
                dtype=topk_idx.dtype,
                device=topk_idx.device,
            )
            dist.all_gather_into_tensor(all_topk_idx, topk_padded, group=self.group)
            all_topk_w = torch.empty(
                (num_ranks, max_num_tokens, k),
                dtype=topk_weights.dtype,
                device=topk_weights.device,
            )
            dist.all_gather_into_tensor(all_topk_w, topk_w_padded, group=self.group)

            expert_buffers = self._fallback_next_combine_buffer if zero_copy else x
            # Ensure bf16 input for accumulation
            if expert_buffers.dtype != torch.bfloat16:
                # FP8 path should already have been cast back by caller before combine in tests
                expert_buffers = expert_buffers.to(torch.bfloat16)

            # Build send buffer [num_ranks, max_num_tokens, hidden]
            send_buf = torch.zeros(
                (num_ranks, max_num_tokens, hidden),
                dtype=torch.bfloat16,
                device=expert_buffers.device,
            )

            for le in range(num_local_experts):
                expert_id = self.rank * num_local_experts + le
                # layout_range[le, j]: upper 32 begin, lower 32 count
                for src_rank in range(num_ranks):
                    entry = layout_range[le, src_rank]
                    begin = (entry >> 32).item() & 0xFFFFFFFF
                    count = (entry & ((1 << 32) - 1)).item()
                    if count == 0:
                        continue
                    tokens = src_info[le, begin : begin + count].to(torch.long)
                    contrib = expert_buffers[le, begin : begin + count]

                    # Get source rank's actual token count and validate tokens
                    src_num_tokens = num_tokens_per_rank[src_rank]
                    valid_mask = tokens < src_num_tokens

                    if valid_mask.any():
                        tokens_valid = tokens[valid_mask]
                        contrib_valid = contrib[valid_mask]

                        # Find the per-token weight for this expert on src_rank
                        idx_rows = all_topk_idx[
                            src_rank, tokens_valid
                        ]  # [count_valid, k]
                        w_rows = all_topk_w[src_rank, tokens_valid]  # [count_valid, k]
                        mask = idx_rows == expert_id
                        weights = (w_rows * mask).sum(dim=1).view(-1, 1)
                        send_buf[src_rank, tokens_valid] += contrib_valid * weights

            # All-reduce then take local slice (only valid tokens)
            dist.all_reduce(send_buf, group=self.group)
            combined_x = send_buf[self.rank, :num_tokens]

            # Write to out if provided
            if out is not None:
                out.copy_(combined_x)
                combined = out
            else:
                combined = combined_x

            hook = (lambda: None) if return_recv_hook else (lambda: None)
            event = Buffer._DummyEvent()
            return combined, event, hook
