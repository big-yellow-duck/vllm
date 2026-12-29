# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from cachetools import LRUCache

from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from .common import (
    _launch_activation_table_impl,
    _launch_palette_impl,
    _output_coordinates,
)
from .config import (
    BF16_VALUES,
    BLOCK_M,
    DOWN,
    TAIL_ROWS,
    THREADS,
    Activation,
    situ_config_error,
)
from .cooperative import _launch_cooperative_impl
from .dot import (
    _launch_direct_impl,
    _launch_direct_reduce_impl,
    _launch_grouped_dot_impl,
)
from .grouped import _launch_wave_impl
from .schedule import _launch_schedule_impl, _launch_worklist_impl
from .types import Schedule
from .workspace import workspace_plan

_compiled: LRUCache[tuple, Callable] = LRUCache(maxsize=4096)


def _launch(kernel, *args, fixed_strides=False):
    # Each launcher takes tensors, constexpr arguments and a runtime stream.
    # Keep only specialization metadata so graphs can use fresh workspaces.
    # The wave grid can reuse code across tile counts. Direct kernels
    # already specialize on the number of routes, so keep all extents.
    dynamic_leading = fixed_strides and kernel is _launch_wave_impl
    signature = tuple(
        (arg.dtype, arg.shape[1:] if dynamic_leading else arg.shape, arg.stride())
        if isinstance(arg, torch.Tensor)
        else arg
        for arg in args[:-1]
    )
    key = kernel, args[0].device, signature, fixed_strides
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*args)
        return
    # FlyDSL executes the first launch as part of compilation.
    if fixed_strides:

        def describe(value):
            if not isinstance(value, torch.Tensor):
                return value
            view = flyc.from_torch_tensor(value)
            return view.mark_shape_dynamic(0) if dynamic_leading else view

        args = tuple(describe(a) for a in args)
    compiled = flyc.compile(kernel, *args)
    if compiled is not None:
        _compiled[key] = compiled


def moe_nvfp4(
    x,
    w1,
    w2,
    s1,
    s2,
    g1,
    g2,
    topk_weights,
    topk_ids,
    out,
    activated,
    workspace,
    *,
    activation: MoEActivation = MoEActivation.SILU,
    situ_beta: float | None = None,
    situ_linear_beta: float | None = None,
):
    if activation == MoEActivation.SITU:
        reason = situ_config_error(situ_beta, situ_linear_beta)
        if reason:
            raise ValueError(reason)
    T, H = x.shape
    E, intermediate, TOP_K = w1.size(0), w1.size(1) // 2, topk_ids.size(1)
    if not T:
        return
    shape = H, E, intermediate, TOP_K
    plan = workspace_plan(T, TOP_K, E, H, intermediate)
    gate_act = Activation(
        activation.value,
        situ_beta or 0.0,
        situ_linear_beta or 0.0,
        plan.activation_table,
    )
    R, schedule = plan.routes, plan.schedule
    s1, s2 = s1.view(torch.uint8), s2.view(torch.uint8)
    storage = plan.views(activated, workspace)
    act = storage["activated"]
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.accelerator.device_index(x.device.index):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        if schedule is Schedule.STRIPS:
            if plan.fused_direct:
                gate_table, down_table, parts = g1, g2, out
            else:
                table, parts = storage["palette"], storage["parts"]
                banks = min(E, R)
                _launch(
                    _launch_palette_impl, g1, g2, table, ids, E, banks, False, stream
                )
                gate_table, down_table = table[:banks], table[banks:]
            _launch(
                _launch_direct_impl,
                x,
                w1,
                s1,
                gate_table,
                weights,
                ids,
                R,
                E,
                act,
                intermediate,
                H,
                TOP_K,
                gate_act,
                plan.gate_dot,
                _aligned(x, w1, s1, 4),
                plan.strip_panels,
                plan.fused_direct,
                plan.direct.compact_levels,
                stream,
                fixed_strides=plan.direct.fixed_strides,
            )
            _launch(
                _launch_direct_impl,
                act,
                w2,
                s2,
                down_table,
                weights,
                ids,
                R,
                E,
                parts,
                H,
                intermediate,
                TOP_K,
                DOWN,
                plan.down_dot,
                _aligned(act, w2, s2, 4),
                plan.strip_panels,
                plan.fused_direct,
                plan.direct.compact_levels,
                stream,
                fixed_strides=plan.direct.fixed_strides,
            )
            if not plan.fused_direct:
                _launch(
                    _launch_direct_reduce_impl, parts, ids, out, T, H, E, TOP_K, stream
                )
        else:
            parts = storage["parts"]
            _schedule(ids, storage, R, E, plan, g1, g2, stream)
            _gate(x, w1, s1, weights, storage, shape, plan, gate_act, stream)
            _down(w2, s2, weights, storage, shape, plan, stream)
            wide = schedule is Schedule.LONG and H == 2048 and TOP_K == 8
            workers = 768 if wide else THREADS
            _launch(
                _launch_moe_nvfp4,
                parts,
                ids,
                out,
                storage["total"],
                T,
                H,
                E,
                TOP_K,
                workers,
                stream,
            )


def _aligned(a, w, scales, width):
    return (
        a.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and scales.data_ptr() % width == 0
    )


def _schedule(ids, storage, routes, experts, plan, g1, g2, stream):
    table = storage["palette"]
    rows = plan.rows
    sorted_ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    # The JIT removes unused lists. Pass an existing rank-two
    # tensor for each absent argument, without allocating extra descriptors.
    gate_tiles = storage.get("light", storage.get("gate_tiles", tiles))
    if plan.local_threads:
        _launch(
            _launch_schedule_impl,
            g1,
            g2,
            table,
            ids,
            sorted_ids,
            tiles,
            gate_tiles,
            total,
            routes,
            experts,
            rows,
            plan.gate_rows,
            plan.light_limit,
            plan.balance_waves,
            plan.local_threads,
            stream,
        )
        if not plan.gate_rows:
            return
    else:
        _launch(
            _launch_worklist_impl,
            ids,
            storage["counts"],
            storage["offsets"],
            storage["cursors"],
            sorted_ids,
            tiles,
            gate_tiles,
            storage.get("short_down", tiles),
            total,
            routes,
            experts,
            rows,
            plan.gate_rows,
            plan.light_limit,
            plan.balance_waves,
            plan.gate_prefix or (0, 0),
            stream,
        )

    # A sparse global worklist already has per-expert counts.
    sparse = routes < experts and "counts" in storage
    _launch(
        _launch_palette_impl,
        g1,
        g2,
        table,
        storage["counts"] if sparse else ids,
        experts,
        experts,
        sparse,
        stream,
    )


def _gate(x, w1, s1, weights, storage, shape, plan, activation, stream):
    H, E, intermediate, TOP_K = shape
    if activation.lookup:
        # Only down needs routing weights. Gate/up reuses that kernel argument
        # for a table in the contribution buffer, consumed before down runs.
        capped = (
            activation.name == MoEActivation.SITU.value and activation.linear_beta > 0
        )
        count = 2 * BF16_VALUES if capped else BF16_VALUES
        weights = storage["parts"].view(torch.float32).view(-1).narrow(0, 0, count)
        _launch(_launch_activation_table_impl, weights, activation, stream)
    rows, schedule = plan.rows, plan.schedule
    act, table = storage["activated"], storage["palette"]
    ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    if schedule is Schedule.LONG and not plan.shared_gate:
        rows, tiles, total = plan.gate_rows, storage["gate_tiles"], total[2:]
    if schedule is Schedule.LONG and rows != BLOCK_M:
        _launch(
            _launch_cooperative_impl,
            x,
            w1,
            s1,
            table[:E],
            weights,
            ids,
            tiles,
            total[4:] if plan.gate_prefix else total,
            act,
            intermediate,
            H,
            TOP_K,
            activation,
            rows,
            _aligned(x, w1, s1, 2)
            and (not plan.stream_weights or act.data_ptr() % 16 == 0),
            plan.stream_weights,
            tiles.shape[0],
            stream,
        )
        if not plan.shared_gate:
            return
        rows, tiles, total = plan.gate_rows, storage["gate_tiles"], total[2:]
    if schedule is not Schedule.BATCHED:
        _launch(
            _launch_wave_impl,
            x,
            w1,
            s1,
            table[:E],
            weights,
            ids,
            tiles,
            tiles,
            total,
            act,
            intermediate,
            H,
            TOP_K,
            activation,
            _aligned(x, w1, s1, 16 if plan.gate_wave.paired else 8),
            rows,
            False,
            w1.numel() >= 2**31,
            plan.gate_wave,
            stream,
            fixed_strides=plan.gate_wave.paired,
        )
    if schedule is Schedule.BATCHED or (schedule is Schedule.MIXED and plan.gate_rows):
        if plan.shared_dots:
            dots, dot_rows = tiles, rows
        else:
            key = "light" if schedule is Schedule.MIXED else "gate_tiles"
            dots, dot_rows, total = storage[key], plan.gate_rows, total[2:]
        _launch(
            _launch_grouped_dot_impl,
            x,
            w1,
            s1,
            table[:E],
            ids,
            weights,
            dots,
            total,
            act,
            intermediate,
            H,
            TOP_K,
            activation,
            plan.gate_dot,
            _aligned(x, w1, s1, 4),
            dot_rows,
            dots.shape[0],
            plan.gate_stride,
            stream,
        )


def _down(w2, s2, weights, storage, shape, plan, stream):
    H, E, intermediate, TOP_K = shape
    act, parts, table = storage["activated"], storage["parts"], storage["palette"]
    ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    if plan.shared_dots or plan.light_down:
        dots, count, rows = tiles, total, plan.rows
        if plan.light_down:
            dots, count, rows = storage["light"], total[2:], plan.gate_rows
        _launch(
            _launch_grouped_dot_impl,
            act,
            w2,
            s2,
            table[E:],
            ids,
            weights,
            dots,
            count,
            parts,
            H,
            intermediate,
            TOP_K,
            DOWN,
            plan.down_dot,
            _aligned(act, w2, s2, 4),
            rows,
            dots.shape[0],
            0,
            stream,
        )
        if plan.shared_dots:
            return

    def wave(tiles, total, rows):
        _launch(
            _launch_wave_impl,
            act,
            w2,
            s2,
            table[E:],
            weights,
            ids,
            tiles,
            storage.get("light", tiles),
            total,
            parts,
            H,
            intermediate,
            TOP_K,
            DOWN,
            _aligned(act, w2, s2, 16 if plan.down_wave.paired else 8)
            and (not plan.down_wave.transpose or parts.data_ptr() % 8 == 0),
            rows,
            plan.schedule is Schedule.MIXED
            and bool(plan.gate_rows)
            and not plan.light_down,
            w2.numel() >= 2**31,
            plan.down_wave,
            stream,
            fixed_strides=plan.down_wave.paired,
        )

    if plan.schedule is not Schedule.LONG:
        wave(tiles, total, plan.rows)
        return

    def cooperative(work, count, height):
        _launch(
            _launch_cooperative_impl,
            act,
            w2,
            s2,
            table[E:],
            weights,
            ids,
            work,
            count,
            parts,
            H,
            intermediate,
            TOP_K,
            DOWN,
            height,
            _aligned(act, w2, s2, 2)
            and (not plan.stream_weights or parts.data_ptr() % 16 == 0),
            plan.stream_weights,
            work.shape[0],
            stream,
        )

    if plan.gate_prefix:
        # Each list writes independent routes. In early LONG run the
        # short down tiles first, before the larger cooperative grid.
        wave(storage["short_down"], total[3:], plan.gate_rows)
    cooperative(tiles, total, plan.rows)
    if plan.shared_tail:
        wave(storage["gate_tiles"], total[2:], plan.gate_rows)
    elif not plan.gate_prefix:
        cooperative(storage["short_down"], total[3:], TAIL_ROWS)


@flyc.kernel
def _moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    tile_count: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    WORKERS: fx.Constexpr,
):
    token, channel = _output_coordinates(T, H, WORKERS)
    if channel < H:
        total = fx.Float32(0)
        # A full worklist proves that down wrote every route. This test
        # is uniform for the whole grid and uses the current replay's count.
        all_valid = tile_count[1] == T * TOP_K
        if all_valid:
            for slot in fx.range_constexpr(TOP_K):
                route = token * TOP_K + slot
                contribution = contributions[route, channel].to(fx.Float32)
                total = total + contribution
        else:
            # Invalid routes have no initialized contribution. Skip them
            # even when the caller reuses a buffer from a previous replay.
            for slot in fx.range_constexpr(TOP_K):
                route = token * TOP_K + slot
                expert = ids[route]
                if (expert >= 0) & (expert < E):
                    contribution = contributions[route, channel].to(fx.Float32)
                    total = total + contribution
        out[token, channel] = total.to(fx.BFloat16)


@flyc.jit
def _launch_moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    tile_count: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    WORKERS: fx.Constexpr,
    stream: fx.Stream,
):
    _moe_nvfp4(contributions, ids, out, tile_count, T, H, E, TOP_K, WORKERS).launch(
        grid=(fx.ceildiv(H, WORKERS), T, 1),
        block=(WORKERS, 1, 1),
        stream=stream,
    )
