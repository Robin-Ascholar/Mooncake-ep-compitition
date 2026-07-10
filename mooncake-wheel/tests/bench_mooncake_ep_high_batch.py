import argparse
import os
import random
import tempfile
import time
from functools import partial

import torch
import torch.distributed as dist

from mooncake.mooncake_ep_buffer import Buffer
from ep_test_utils import init_dist, bench, bench_kineto, calc_diff


def build_inputs(num_tokens, hidden, num_experts, num_topk, rank, seed):
    torch.manual_seed(seed + rank)
    random.seed(seed + rank)

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device="cuda")
    topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=True)[1]
    topk_weights = torch.randn((num_tokens, num_topk), dtype=torch.float32, device="cuda").abs()
    active_ranks = torch.ones((num_tokens,), dtype=torch.int32, device="cuda")
    return x, topk_idx, topk_weights, active_ranks


def calc_payload_bytes(topk_idx, hidden, num_experts, num_ranks):
    bf16_bytes = hidden * 2
    selection_count = int((topk_idx != -1).sum().item())
    selection_payload_bytes = bf16_bytes * selection_count

    experts_per_rank = num_experts // num_ranks
    valid = topk_idx >= 0
    rank_idx = torch.div(
        topk_idx.masked_fill(~valid, 0),
        experts_per_rank,
        rounding_mode="floor",
    ).to(torch.long)
    token_rank_mask = torch.zeros(
        (topk_idx.size(0), num_ranks), dtype=torch.bool, device=topk_idx.device
    )
    token_rank_mask.scatter_(1, rank_idx, valid)
    rank_unique_count = int(token_rank_mask.sum().item())
    rank_unique_payload_bytes = bf16_bytes * rank_unique_count

    return (
        selection_payload_bytes,
        rank_unique_payload_bytes,
        selection_count,
        rank_unique_count,
    )


def _wait_for_files(paths, timeout_secs=60):
    deadline = time.time() + timeout_secs
    while any(not os.path.exists(path) for path in paths):
        if time.time() > deadline:
            missing = [path for path in paths if not os.path.exists(path)]
            raise TimeoutError(f"Timed out waiting for files: {missing[:4]}")
        time.sleep(0.02)


def _wait_event_or_sync(event):
    if getattr(event, "event", None) is not None:
        event.current_stream_wait()
    else:
        torch.cuda.synchronize()


def _elapsed_secs(start_event, end_event):
    return start_event.elapsed_time(end_event) / 1e3


def bench_dispatch_combine_phases(dispatch_fn, combine_fn, num_warmups, num_tests):
    torch.cuda.synchronize()
    for _ in range(num_warmups):
        recv_x, handle = dispatch_fn()
        combine_fn(recv_x, handle)

    cache = torch.empty(int(256e6 // 4), dtype=torch.int, device="cuda")
    cache.zero_()
    torch.cuda.synchronize()

    dispatch_times = []
    combine_times = []
    total_times = []
    for i in range(num_tests):
        total_start = torch.cuda.Event(enable_timing=True)
        dispatch_start = torch.cuda.Event(enable_timing=True)
        dispatch_end = torch.cuda.Event(enable_timing=True)
        combine_end = torch.cuda.Event(enable_timing=True)

        total_start.record()
        dispatch_start.record()
        recv_x, handle = dispatch_fn()
        dispatch_end.record()
        combine_fn(recv_x, handle)
        combine_end.record()
        torch.cuda.synchronize()

        if i == 0:
            continue
        dispatch_times.append(_elapsed_secs(dispatch_start, dispatch_end))
        combine_times.append(_elapsed_secs(dispatch_end, combine_end))
        total_times.append(_elapsed_secs(total_start, combine_end))

    return (
        sum(dispatch_times) / len(dispatch_times),
        sum(combine_times) / len(combine_times),
        sum(total_times) / len(total_times),
    )


def check_dispatch_with_file_oracle(
    args, rank, num_ranks, x, topk_idx, recv_x, recv_count, handle
):
    src_info, layout_range, num_max_dispatch_tokens_per_rank, hidden, num_experts = handle
    num_local_experts = num_experts // num_ranks
    assert recv_x.dtype == torch.bfloat16
    assert recv_x.shape == (
        num_local_experts,
        num_ranks * num_max_dispatch_tokens_per_rank,
        hidden,
    )

    root = os.getenv(
        "MC_EP_CHECK_RENDEZVOUS_DIR",
        os.path.join(tempfile.gettempdir(), "mooncake_ep_dispatch_check"),
    )
    master_port = os.getenv("MASTER_PORT", "default")
    case_dir = os.path.join(
        root,
        f"port_{master_port}_size_{num_ranks}_tokens_{args.num_tokens}_seed_{args.seed}",
    )
    if rank == 0:
        os.makedirs(case_dir, exist_ok=True)
        for name in os.listdir(case_dir):
            if name.startswith("rank_") or name == "ready":
                try:
                    os.unlink(os.path.join(case_dir, name))
                except FileNotFoundError:
                    pass
        with open(os.path.join(case_dir, "ready.tmp"), "w") as f:
            f.write("ready\n")
        os.replace(os.path.join(case_dir, "ready.tmp"), os.path.join(case_dir, "ready"))

    os.makedirs(case_dir, exist_ok=True)
    _wait_for_files([os.path.join(case_dir, "ready")])

    rank_path = os.path.join(case_dir, f"rank_{rank}.pt")
    torch.save(
        {
            "x": x.detach().cpu(),
            "topk_idx": topk_idx.detach().cpu(),
        },
        f"{rank_path}.tmp",
    )
    os.replace(f"{rank_path}.tmp", rank_path)

    rank_paths = [os.path.join(case_dir, f"rank_{i}.pt") for i in range(num_ranks)]
    _wait_for_files(rank_paths)

    all_inputs = [torch.load(path, map_location="cpu", weights_only=False) for path in rank_paths]
    recv_x_cpu = recv_x.detach().cpu()
    recv_count_cpu = recv_count.detach().cpu()
    src_info_cpu = src_info.detach().cpu()
    layout_range_cpu = layout_range.detach().cpu()

    for le in range(num_local_experts):
        expert_id = rank * num_local_experts + le
        expected_rows = []
        expected_src = []
        offset = 0
        for src_rank, item in enumerate(all_inputs):
            src_topk = item["topk_idx"]
            src_x = item["x"]
            token_indices = (src_topk == expert_id).any(dim=1).nonzero(as_tuple=False).view(-1)
            count = int(token_indices.numel())
            entry = int(layout_range_cpu[le, src_rank].item())
            begin = (entry >> 32) & 0xFFFFFFFF
            got_count = entry & 0xFFFFFFFF
            assert begin == offset, (
                f"rank={rank} le={le} src_rank={src_rank} begin={begin} expected={offset}"
            )
            assert got_count == count, (
                f"rank={rank} le={le} src_rank={src_rank} count={got_count} expected={count}"
            )
            if count:
                expected_rows.append(src_x[token_indices])
                expected_src.append(token_indices.to(torch.int32))
            offset += count

        assert int(recv_count_cpu[le].item()) == offset, (
            f"rank={rank} le={le} recv_count={int(recv_count_cpu[le].item())} expected={offset}"
        )
        if offset == 0:
            continue

        expected_x = torch.cat(expected_rows, dim=0)
        expected_src_info = torch.cat(expected_src, dim=0)
        actual_x = recv_x_cpu[le, :offset]
        actual_src_info = src_info_cpu[le, :offset]
        actual_order = torch.argsort(actual_src_info.to(torch.long), stable=True)
        expected_order = torch.argsort(expected_src_info.to(torch.long), stable=True)
        assert torch.equal(
            actual_src_info[actual_order], expected_src_info[expected_order]
        ), f"rank={rank} le={le} src_info mismatch"
        assert torch.equal(
            actual_x[actual_order], expected_x[expected_order]
        ), f"rank={rank} le={le} recv_x mismatch"

    print(f"[rank {rank}] dispatch correctness ok", flush=True)


def check_compact_dispatch_with_file_oracle(
    args, rank, num_ranks, x, topk_idx, recv_x, src_rank, src_token, expert, recv_count, src_count=None
):
    root = os.getenv(
        "MC_EP_CHECK_RENDEZVOUS_DIR",
        os.path.join(tempfile.gettempdir(), "mooncake_ep_compact_dispatch_check"),
    )
    master_port = os.getenv("MASTER_PORT", "default")
    case_dir = os.path.join(
        root,
        f"port_{master_port}_size_{num_ranks}_tokens_{args.num_tokens}_seed_{args.seed}",
    )
    if rank == 0:
        os.makedirs(case_dir, exist_ok=True)
        for name in os.listdir(case_dir):
            if name.startswith("rank_") or name == "ready":
                try:
                    os.unlink(os.path.join(case_dir, name))
                except FileNotFoundError:
                    pass
        with open(os.path.join(case_dir, "ready.tmp"), "w") as f:
            f.write("ready\n")
        os.replace(os.path.join(case_dir, "ready.tmp"), os.path.join(case_dir, "ready"))

    os.makedirs(case_dir, exist_ok=True)
    _wait_for_files([os.path.join(case_dir, "ready")])

    rank_path = os.path.join(case_dir, f"rank_{rank}.pt")
    torch.save(
        {
            "x": x.detach().cpu(),
            "topk_idx": topk_idx.detach().cpu(),
        },
        f"{rank_path}.tmp",
    )
    os.replace(f"{rank_path}.tmp", rank_path)

    rank_paths = [os.path.join(case_dir, f"rank_{i}.pt") for i in range(num_ranks)]
    _wait_for_files(rank_paths)

    all_inputs = [torch.load(path, map_location="cpu", weights_only=False) for path in rank_paths]
    count = int(recv_count.detach().cpu()[0].item())
    unique_mode = os.getenv("MC_EP_TOKEN_RANK_UNIQUE") not in (None, "", "0")
    max_messages_per_src = args.num_tokens if unique_mode else args.num_tokens * args.num_topk
    if src_count is None:
        recv_x_cpu = recv_x[:count].detach().cpu()
        src_rank_cpu = src_rank[:count].detach().cpu()
        src_token_cpu = src_token[:count].detach().cpu()
        expert_cpu = expert[:count].detach().cpu()
    else:
        src_count_cpu = src_count.detach().cpu()
        row_indices = []
        for src_rank_id in range(num_ranks):
            src_n = int(src_count_cpu[src_rank_id].item())
            row_indices.extend(
                range(
                    src_rank_id * max_messages_per_src,
                    src_rank_id * max_messages_per_src + src_n,
                )
            )
        assert len(row_indices) == count, (
            f"rank={rank} compact recv_count={count} src_count_sum={len(row_indices)}"
        )
        row_indices = torch.tensor(row_indices, dtype=torch.long, device="cuda")
        recv_x_cpu = recv_x.index_select(0, row_indices).detach().cpu()
        src_rank_cpu = src_rank.index_select(0, row_indices).detach().cpu()
        src_token_cpu = src_token.index_select(0, row_indices).detach().cpu()
        expert_cpu = expert.index_select(0, row_indices).detach().cpu()

    num_local_experts = args.num_experts // num_ranks
    min_expert = rank * num_local_experts
    max_expert = min_expert + num_local_experts

    expected_rows = []
    expected_meta = []
    for src_rank_id, item in enumerate(all_inputs):
        src_topk = item["topk_idx"]
        src_x = item["x"]
        for token_idx in range(src_topk.size(0)):
            if unique_mode:
                send_to_rank = False
                for topk_pos in range(src_topk.size(1)):
                    expert_id = int(src_topk[token_idx, topk_pos].item())
                    if min_expert <= expert_id < max_expert:
                        send_to_rank = True
                        break
                if send_to_rank:
                    expected_rows.append(src_x[token_idx])
                    expected_meta.append((src_rank_id, token_idx, -1))
            else:
                for topk_pos in range(src_topk.size(1)):
                    expert_id = int(src_topk[token_idx, topk_pos].item())
                    if min_expert <= expert_id < max_expert:
                        expected_rows.append(src_x[token_idx])
                        expected_meta.append((src_rank_id, token_idx, expert_id))

    assert count == len(expected_meta), (
        f"rank={rank} compact recv_count={count} expected={len(expected_meta)}"
    )
    if count:
        expected_x = torch.stack(expected_rows, dim=0)
        actual_meta = torch.stack((src_rank_cpu, src_token_cpu, expert_cpu), dim=1)
        expected_meta_tensor = torch.tensor(expected_meta, dtype=torch.int32, device="cpu")
        actual_key = (
            actual_meta[:, 0].to(torch.long) * args.num_tokens * args.num_experts
            + actual_meta[:, 1].to(torch.long) * args.num_experts
            + actual_meta[:, 2].to(torch.long)
        )
        expected_key = (
            expected_meta_tensor[:, 0].to(torch.long) * args.num_tokens * args.num_experts
            + expected_meta_tensor[:, 1].to(torch.long) * args.num_experts
            + expected_meta_tensor[:, 2].to(torch.long)
        )
        actual_order = torch.argsort(actual_key, stable=True)
        expected_order = torch.argsort(expected_key, stable=True)
        assert torch.equal(
            actual_meta[actual_order], expected_meta_tensor[expected_order]
        ), f"rank={rank} compact metadata mismatch"
        assert torch.equal(
            recv_x_cpu[actual_order], expected_x[expected_order]
        ), f"rank={rank} compact recv_x mismatch"

    print(f"[rank {rank}] compact dispatch correctness ok, recv_count={count}", flush=True)


def run_compact_dispatch_case(args, rank, num_ranks, cpu_group, buffer):
    x, topk_idx, topk_weights, active_ranks = build_inputs(
        args.num_tokens, args.hidden, args.num_experts, args.num_topk, rank, args.seed
    )

    def compact_once():
        recv_x, src_rank, src_token, expert, recv_count, src_count, handle, event = buffer.compact_dispatch(
            x,
            topk_idx,
            active_ranks,
            args.num_tokens,
            args.num_experts,
            async_finish=False,
        )
        _wait_event_or_sync(event)
        return recv_x, src_rank, src_token, expert, recv_count, src_count

    recv_x, src_rank, src_token, expert, recv_count, src_count = compact_once()
    if args.check or args.check_dispatch:
        check_compact_dispatch_with_file_oracle(
            args, rank, num_ranks, x, topk_idx, recv_x, src_rank, src_token, expert, recv_count, src_count
        )

    dispatch_comm_bytes, dispatch_rank_unique_bytes, num_selections, rank_unique_count = (
        calc_payload_bytes(topk_idx, args.hidden, args.num_experts, num_ranks)
    )
    cpu_group.barrier()
    avg_t, min_t, max_t = bench(
        compact_once,
        num_warmups=args.num_warmups,
        num_tests=args.num_tests,
    )
    print(
        f"[rank {rank}] Compact dispatch legacy_selection_bw: "
        f"{dispatch_comm_bytes / 1e9 / avg_t:.2f} GB/s, "
        f"avg_t={avg_t * 1e6:.2f} us, min_t={min_t * 1e6:.2f} us, max_t={max_t * 1e6:.2f} us, "
        f"deepep_style_rank_unique_bw={dispatch_rank_unique_bytes / 1e9 / avg_t:.2f} GB/s, "
        f"selection_count={num_selections}, rank_unique_count={rank_unique_count}",
        flush=True,
    )


def run_compact_case(args, rank, num_ranks, cpu_group, buffer):
    x, topk_idx, topk_weights, active_ranks = build_inputs(
        args.num_tokens, args.hidden, args.num_experts, args.num_topk, rank, args.seed
    )

    def dispatch_once():
        recv_x, src_rank, src_token, expert, recv_count, src_count, handle, event = buffer.compact_dispatch(
            x,
            topk_idx,
            active_ranks,
            args.num_tokens,
            args.num_experts,
            async_finish=False,
        )
        _wait_event_or_sync(event)
        return recv_x, src_rank, src_token, expert, recv_count, src_count, handle

    recv_x, src_rank, src_token, expert, recv_count, src_count, handle = dispatch_once()
    if args.check_dispatch:
        check_compact_dispatch_with_file_oracle(
            args, rank, num_ranks, x, topk_idx, recv_x, src_rank, src_token, expert, recv_count, src_count
        )
        if args.dispatch_only:
            return

    if args.check:
        combined_x, event = buffer.compact_combine(
            topk_idx,
            topk_weights,
            active_ranks,
            handle,
            async_finish=False,
        )
        _wait_event_or_sync(event)
        expected = x * topk_weights.sum(dim=1).view(-1, 1)
        diff = calc_diff(expected, combined_x)
        assert torch.isnan(combined_x).sum().item() == 0
        assert diff < args.check_tol, f"rank={rank} compact diff={diff}"
        print(f"[rank {rank}] compact combine correctness ok, diff={diff}", flush=True)

    def dispatch_combine_once():
        recv_x, src_rank, src_token, expert, recv_count, src_count, handle, event = buffer.compact_dispatch(
            x,
            topk_idx,
            active_ranks,
            args.num_tokens,
            args.num_experts,
            async_finish=False,
        )
        _wait_event_or_sync(event)
        combined_x, event = buffer.compact_combine(
            topk_idx,
            topk_weights,
            active_ranks,
            handle,
            async_finish=False,
        )
        _wait_event_or_sync(event)

    def compact_dispatch_timed_once():
        recv_x, src_rank, src_token, expert, recv_count, src_count, handle, event = buffer.compact_dispatch(
            x,
            topk_idx,
            active_ranks,
            args.num_tokens,
            args.num_experts,
            async_finish=False,
        )
        _wait_event_or_sync(event)
        return recv_x, handle

    def compact_combine_timed_once(recv_x, handle):
        combined_x, event = buffer.compact_combine(
            topk_idx,
            topk_weights,
            active_ranks,
            handle,
            async_finish=False,
        )
        _wait_event_or_sync(event)
        return combined_x

    dispatch_comm_bytes, dispatch_rank_unique_bytes, num_selections, rank_unique_count = (
        calc_payload_bytes(topk_idx, args.hidden, args.num_experts, num_ranks)
    )
    combine_comm_bytes = dispatch_comm_bytes
    combine_rank_unique_bytes = dispatch_rank_unique_bytes

    cpu_group.barrier()
    avg_t, min_t, max_t = bench(
        dispatch_combine_once,
        num_warmups=args.num_warmups,
        num_tests=args.num_tests,
    )
    print(
        f"[rank {rank}] Compact dispatch + combine legacy_selection_bw: "
        f"{(dispatch_comm_bytes + combine_comm_bytes) / 1e9 / avg_t:.2f} GB/s, "
        f"avg_t={avg_t * 1e6:.2f} us, min_t={min_t * 1e6:.2f} us, max_t={max_t * 1e6:.2f} us, "
        f"deepep_style_rank_unique_bw={(dispatch_rank_unique_bytes + combine_rank_unique_bytes) / 1e9 / avg_t:.2f} GB/s, "
        f"selection_count={num_selections}, rank_unique_count={rank_unique_count}",
        flush=True,
    )

    if args.phase_timing:
        cpu_group.barrier()
        dispatch_t, combine_t, total_t = bench_dispatch_combine_phases(
            compact_dispatch_timed_once,
            compact_combine_timed_once,
            num_warmups=args.num_warmups,
            num_tests=args.num_tests,
        )
        print(
            f"[rank {rank}] Compact phase timing: "
            f"dispatch={dispatch_t * 1e6:.2f} us "
            f"({dispatch_comm_bytes / 1e9 / dispatch_t:.2f} GB/s), "
            f"combine={combine_t * 1e6:.2f} us "
            f"({combine_comm_bytes / 1e9 / combine_t:.2f} GB/s), "
            f"total={total_t * 1e6:.2f} us "
            f"({(dispatch_comm_bytes + combine_comm_bytes) / 1e9 / total_t:.2f} GB/s), "
            f"deepep_style_rank_unique_total={(dispatch_rank_unique_bytes + combine_rank_unique_bytes) / 1e9 / total_t:.2f} GB/s",
            flush=True,
        )


def run_case(args, rank, num_ranks, group, cpu_group, buffer):
    x, topk_idx, topk_weights, active_ranks = build_inputs(
        args.num_tokens, args.hidden, args.num_experts, args.num_topk, rank, args.seed
    )

    def dispatch_once():
        recv_x, recv_count, handle, event, hook = buffer.dispatch(
            x,
            topk_idx,
            active_ranks,
            args.num_tokens,
            args.num_experts,
            args.timeout_us,
            use_fp8=False,
            async_finish=False,
            return_recv_hook=False,
        )
        _wait_event_or_sync(event)
        return recv_x, recv_count, handle

    recv_x, recv_count, handle = dispatch_once()

    if args.check_dispatch:
        check_dispatch_with_file_oracle(
            args, rank, num_ranks, x, topk_idx, recv_x, recv_count, handle
        )
        if args.dispatch_only:
            return

    if args.check:
        combined_x, event, hook = buffer.combine(
            recv_x,
            topk_idx,
            topk_weights,
            active_ranks,
            args.timeout_us,
            handle,
            zero_copy=True,
            async_finish=False,
            return_recv_hook=False,
        )
        _wait_event_or_sync(event)
        expected = x * topk_weights.sum(dim=1).view(-1, 1)
        diff = calc_diff(expected, combined_x)
        assert torch.isnan(combined_x).sum().item() == 0
        assert diff < args.check_tol, f"rank={rank} diff={diff}"

    def dispatch_combine_once():
        recv_x, recv_count, handle, event, hook = buffer.dispatch(
            x,
            topk_idx,
            active_ranks,
            args.num_tokens,
            args.num_experts,
            args.timeout_us,
            use_fp8=False,
            async_finish=False,
            return_recv_hook=False,
        )
        _wait_event_or_sync(event)
        combined_x, event, hook = buffer.combine(
            recv_x,
            topk_idx,
            topk_weights,
            active_ranks,
            args.timeout_us,
            handle,
            zero_copy=True,
            async_finish=False,
            return_recv_hook=False,
        )
        _wait_event_or_sync(event)

    def dispatch_timed_once():
        recv_x, recv_count, handle, event, hook = buffer.dispatch(
            x,
            topk_idx,
            active_ranks,
            args.num_tokens,
            args.num_experts,
            args.timeout_us,
            use_fp8=False,
            async_finish=False,
            return_recv_hook=False,
        )
        _wait_event_or_sync(event)
        return recv_x, handle

    def combine_timed_once(recv_x, handle):
        combined_x, event, hook = buffer.combine(
            recv_x,
            topk_idx,
            topk_weights,
            active_ranks,
            args.timeout_us,
            handle,
            zero_copy=True,
            async_finish=False,
            return_recv_hook=False,
        )
        _wait_event_or_sync(event)
        return combined_x

    dispatch_comm_bytes, dispatch_rank_unique_bytes, num_selections, rank_unique_count = (
        calc_payload_bytes(topk_idx, args.hidden, args.num_experts, num_ranks)
    )
    combine_comm_bytes = dispatch_comm_bytes
    combine_rank_unique_bytes = dispatch_rank_unique_bytes

    cpu_group.barrier()
    avg_t, min_t, max_t = bench(
        dispatch_combine_once,
        num_warmups=args.num_warmups,
        num_tests=args.num_tests,
    )
    print(
        f"[rank {rank}] Dispatch + combine legacy_selection_bw: "
        f"{(dispatch_comm_bytes + combine_comm_bytes) / 1e9 / avg_t:.2f} GB/s, "
        f"avg_t={avg_t * 1e6:.2f} us, min_t={min_t * 1e6:.2f} us, max_t={max_t * 1e6:.2f} us, "
        f"deepep_style_rank_unique_bw={(dispatch_rank_unique_bytes + combine_rank_unique_bytes) / 1e9 / avg_t:.2f} GB/s, "
        f"selection_count={num_selections}, rank_unique_count={rank_unique_count}",
        flush=True,
    )

    if not buffer._use_fallback and args.phase_timing:
        cpu_group.barrier()
        dispatch_t, combine_t, total_t = bench_dispatch_combine_phases(
            dispatch_timed_once,
            combine_timed_once,
            num_warmups=args.num_warmups,
            num_tests=args.num_tests,
        )
        print(
            f"[rank {rank}] Phase timing: "
            f"dispatch={dispatch_t * 1e6:.2f} us "
            f"({dispatch_comm_bytes / 1e9 / dispatch_t:.2f} GB/s), "
            f"combine={combine_t * 1e6:.2f} us "
            f"({combine_comm_bytes / 1e9 / combine_t:.2f} GB/s), "
            f"total={total_t * 1e6:.2f} us "
            f"({(dispatch_comm_bytes + combine_comm_bytes) / 1e9 / total_t:.2f} GB/s), "
            f"deepep_style_rank_unique_total={(dispatch_rank_unique_bytes + combine_rank_unique_bytes) / 1e9 / total_t:.2f} GB/s",
            flush=True,
        )

    if not buffer._use_fallback and args.profile:
        cpu_group.barrier()
        dispatch_t, combine_t = bench_kineto(
            dispatch_combine_once,
            kernel_names=("dispatch", "combine"),
            num_tests=args.profile_tests,
            barrier_comm_profiling=True,
            suppress_kineto_output=True,
        )
        if dispatch_t > 0 and combine_t > 0:
            print(
                f"[rank {rank}] Dispatch bandwidth: {dispatch_comm_bytes / 1e9 / dispatch_t:.2f} GB/s, "
                f"avg_t={dispatch_t * 1e6:.2f} us | "
                f"Combine bandwidth: {combine_comm_bytes / 1e9 / combine_t:.2f} GB/s, "
                f"avg_t={combine_t * 1e6:.2f} us",
                flush=True,
            )
        else:
            print(f"[rank {rank}] Profiling skipped (kernels not found)", flush=True)

    if rank == 0:
        print(
            f"[rank {rank}] fast_path={not buffer._use_fallback}, "
            f"tokens={args.num_tokens}, hidden={args.hidden}, topk={args.num_topk}, "
            f"experts={args.num_experts}, ranks={num_ranks}",
            flush=True,
        )


def worker(local_rank, num_local_ranks, args):
    rank, num_ranks, group, cpu_group = init_dist(local_rank, num_local_ranks)
    assert args.num_experts % num_ranks == 0

    transport = os.getenv("MC_EP_TRANSPORT", "")
    num_ep_buffer_bytes = Buffer.get_ep_buffer_size_hint(
        args.num_tokens, args.hidden, num_ranks, args.num_experts
    )
    if rank == 0:
        print(
            f"Allocating buffer size: {num_ep_buffer_bytes / 1e6:.2f} MB, "
            f"MC_EP_TRANSPORT={transport or '<unset>'}",
            flush=True,
        )
    buffer = Buffer(group, num_ep_buffer_bytes=num_ep_buffer_bytes)
    buffer.update_ep_member()
    runtime_nvlink_only = bool(
        getattr(buffer.runtime, "is_nvlink_only", lambda: False)()
    )
    runtime_fast_path = bool(buffer.runtime.use_fast_path())
    print(
        f"[rank {rank}] init ok: wrapper_nvlink_only={buffer._nvlink_only}, "
        f"runtime_nvlink_only={runtime_nvlink_only}, fast_path={runtime_fast_path}, "
        f"fallback={buffer._use_fallback}",
        flush=True,
    )

    if args.init_only:
        if transport != "nvlink_only":
            raise RuntimeError("--init-only is intended for MC_EP_TRANSPORT=nvlink_only")
        if not runtime_nvlink_only or not runtime_fast_path or buffer._use_fallback:
            raise RuntimeError(f"rank {rank} failed nvlink_only fast-path init")
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        return

    try:
        if args.compact_dispatch_only:
            run_compact_dispatch_case(args, rank, num_ranks, cpu_group, buffer)
            return
        if args.compact:
            run_compact_case(args, rank, num_ranks, cpu_group, buffer)
            return
        run_case(args, rank, num_ranks, group, cpu_group, buffer)
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-processes", type=int, default=8)
    parser.add_argument("--num-tokens", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--num-topk", type=int, default=8)
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout-us", type=int, default=-1)
    parser.add_argument("--num-warmups", type=int, default=10)
    parser.add_argument("--num-tests", type=int, default=20)
    parser.add_argument("--profile-tests", type=int, default=10)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--phase-timing", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--check-dispatch", action="store_true")
    parser.add_argument("--dispatch-only", action="store_true")
    parser.add_argument("--compact-dispatch-only", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--check-tol", type=float, default=1e-5)
    parser.add_argument("--init-only", action="store_true")
    args = parser.parse_args()
    if args.num_tests < 2:
        parser.error("--num-tests must be >= 2 because bench() drops the first timing sample")
    return args


if __name__ == "__main__":
    args = parse_args()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    torch.multiprocessing.spawn(
        worker, args=(args.num_processes, args), nprocs=args.num_processes
    )
