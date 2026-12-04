# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Redistribution execution that builds fresh buffers with concatenation.

``_BucketedRedistributionRuntime`` packs into reserved, fixed-capacity
buffers with one region copy per span. A backend whose buffers are immutable
turns each such write into a rebuild of the whole buffer. This runtime
instead builds each all-to-all input, compute tensor and storage update as
one fresh tensor with ``torch.cat``, and runs the buckets one after another
on the caller stream.

Every exchange is a ragged all-to-all with static offsets on ``[rows, 128]``
buffers: planning rounds each (source, destination) payload up to whole
``(8, 128)`` tiles (``ragged_alignment``) and derives every rank's send and
receive offsets from the global pair sizes, with no communication.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Generic

import torch
from torch import Tensor

from ._optimizer_reshard_runtime import _batched_copy_, _tensor_region_view
from ._optimizer_reshard_schedule import (
    _BucketPlan,
    _ItemT,
    _LocalBucketPlan,
    _PackedAllToAllSchedule,
    _PackedSpan,
    _RedistributionBucketPlan,
    _TensorRegion,
)


__all__: list[str] = []


_ROW_WIDTH = 128


class _ConcatRedistributionRuntime(Generic[_ItemT]):
    """Execute bucket plans with fresh, concatenated buffers.

    Same interface and callback contract as ``_BucketedRedistributionRuntime``;
    ``reserve_buffers`` and ``release_buffers`` have nothing to do. Every
    bucket runs storage-to-compute, compute and compute-to-storage before the
    next one starts.

    Plans must be built with ``ragged_alignment`` from this class: each
    (source, destination) payload is rounded up to whole alignment units, and
    the exchange is a ragged all-to-all with static offsets
    (``torch.tpu.ops.ragged_all_to_all`` on TPU process groups, uneven
    ``all_to_all_single`` elsewhere).
    """

    # (alignment, row width): ragged segments in whole (8, 128) tiles.
    ragged_alignment = (1024, _ROW_WIDTH)

    def __init__(self, device: torch.device) -> None:
        self._device = device
        # Device int32 copies of each ragged layout, built on first use.
        self._ragged_metadata: dict[int, tuple[object, tuple[Tensor, ...]]] = {}
        # Materialized ragged output buffers by (rows, row width, dtype). The
        # op is functional (its result is a new buffer), so the same initial
        # contents serve every call of that shape.
        self._ragged_outputs: dict[tuple[int, int, torch.dtype], Tensor] = {}

    def reserve_buffers(
        self,
        plans: Sequence[_BucketPlan[_ItemT]],
        *,
        local_tensor_spec: Callable[
            [_ItemT], tuple[torch.Size, torch.dtype, torch.device]
        ],
    ) -> None:
        pass

    def release_buffers(self) -> None:
        pass

    def run(
        self,
        plans: Sequence[_BucketPlan[_ItemT]],
        *,
        local_tensor_spec: Callable[
            [_ItemT], tuple[torch.Size, torch.dtype, torch.device]
        ],
        prepare: Callable[[_ItemT, Tensor], None],
        compute: Callable[[_ItemT, Tensor], None],
        finalize: Callable[[_ItemT, Tensor], None],
    ) -> None:
        for plan in plans:
            for item in _local_items(plan):
                shape, dtype, device = local_tensor_spec(item)
                prepared = torch.empty(shape, dtype=dtype, device=device)
                prepare(item, prepared)
                compute(item, prepared)
                finalize(item, prepared)
            if isinstance(plan, _RedistributionBucketPlan):
                self._run_redistributed(plan, prepare, compute, finalize)

    def _run_redistributed(
        self,
        plan: _RedistributionBucketPlan[_ItemT],
        prepare: Callable[[_ItemT, Tensor], None],
        compute: Callable[[_ItemT, Tensor], None],
        finalize: Callable[[_ItemT, Tensor], None],
    ) -> None:
        participant = plan.group.local_participant
        to_compute = plan.storage_to_compute_schedule
        to_storage = plan.compute_to_storage_schedule
        items = plan.redistributed_items
        redistribution_plans = plan.redistribution_plans

        # Storage to compute.
        prepared_by_item = []
        for item, redistribution_plan in zip(items, redistribution_plans, strict=True):
            prepared = torch.empty(
                redistribution_plan.storage_partition(participant).tensor_shape,
                dtype=plan.dtype,
                device=plan.device,
            )
            prepare(item, prepared)
            prepared_by_item.append(prepared.to(plan.compute_dtype))
        received = self._all_to_all(
            to_compute,
            _pack(to_compute, prepared_by_item, plan.compute_dtype, plan.device),
        )
        del prepared_by_item

        # Compute.
        computed_by_item: list[Tensor | None] = []
        for index, (item, redistribution_plan) in enumerate(
            zip(items, redistribution_plans, strict=True)
        ):
            shape = redistribution_plan.compute_partition(participant).tensor_shape
            if not math.prod(shape):
                computed_by_item.append(None)
                continue
            compute_tensor = _unpack(
                received,
                to_compute.output_spans_by_parameter[index],
                shape,
                plan.compute_dtype,
            )
            compute(item, compute_tensor)
            computed_by_item.append(compute_tensor)
        del received

        # Compute to storage.
        returned = self._all_to_all(
            to_storage,
            _pack(to_storage, computed_by_item, plan.compute_dtype, plan.device),
        )
        del computed_by_item
        for index, (item, redistribution_plan) in enumerate(
            zip(items, redistribution_plans, strict=True)
        ):
            update = _unpack(
                returned,
                to_storage.output_spans_by_parameter[index],
                redistribution_plan.storage_partition(participant).tensor_shape,
                plan.compute_dtype,
            )
            finalize(item, update.to(plan.dtype))

    def _all_to_all(self, schedule: _PackedAllToAllSchedule, input: Tensor) -> Tensor:
        """Ragged all-to-all with the schedule's static layout; flat output of
        ``schedule.output_buffer_numel`` elements."""
        if not schedule.has_remote_transfers:
            return input.reshape(-1)
        layout = schedule.ragged
        assert layout is not None
        width = layout.row_width
        group = schedule.process_group
        if "tpu" not in str(torch.distributed.get_backend(group)):
            # Same packed layout through uneven all_to_all_single.
            output = input.new_empty(schedule.output_buffer_numel)
            send = [rows * width for rows in layout.send_sizes]
            recv = [rows * width for rows in layout.recv_sizes]
            torch.distributed.all_to_all_single(
                output[: sum(recv)],
                input.reshape(-1)[: sum(send)],
                recv,
                send,
                group=group,
            )
            return output
        cached = self._ragged_metadata.get(id(schedule))
        if cached is None or cached[0] is not schedule:
            cached = (
                schedule,
                tuple(
                    torch.tensor(values, dtype=torch.int32, device=input.device)
                    for values in (
                        layout.input_offsets,
                        layout.send_sizes,
                        layout.output_offsets,
                        layout.recv_sizes,
                    )
                ),
            )
            self._ragged_metadata[id(schedule)] = cached
        operand = input.reshape(-1, width)
        # TODO: Works around a race in TorchTPU's eager ragged all-to-all
        # (upstream fix pending): TorchTPU fuses neighbouring eager ops into
        # the op's program, and the inlined fill of a fresh output buffer can
        # overwrite incoming transfers. Fence each call instead: the output is
        # a persistent buffer, zero-filled and materialized once, and the
        # operand and output are materialized before the call (without
        # waiting for the device). Drop this once TorchTPU runs the ragged
        # all-to-all in its own program with materialized buffers, as it does
        # for c10d collectives.
        from torch_tpu._internal.sync import (  # pyre-ignore[21]
            synchronize as materialize,
        )

        key = (layout.output_rows, width, input.dtype)
        output = self._ragged_outputs.get(key)
        if output is None:
            output = input.new_zeros((layout.output_rows, width))
            materialize([output], wait=True)
            self._ragged_outputs[key] = output
        materialize([operand, output], wait=False)
        received = torch.tpu.ops.ragged_all_to_all(  # type: ignore[attr-defined]
            operand,
            output,
            *cached[1],
            group.group_name,
        )
        return received.reshape(-1)


def _local_items(plan: _BucketPlan[_ItemT]) -> Sequence[_ItemT]:
    return plan.items if isinstance(plan, _LocalBucketPlan) else plan.unredistributed_items


def _pack(
    schedule: _PackedAllToAllSchedule,
    sources: Sequence[Tensor | None],
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Concatenate every input span, and zeros for the gaps, in buffer order.

    Returns ``[rows, 128]`` when every piece is a multiple of 128 elements,
    else a flat buffer.
    """
    spans = sorted(
        (
            (span.buffer_offset, index, span.region)
            for index, parameter_spans in enumerate(schedule.input_spans_by_parameter)
            for span in parameter_spans
        ),
        key=lambda entry: entry[0],
    )
    gaps = []
    cursor = 0
    for buffer_offset, _, region in spans:
        gaps.append(buffer_offset - cursor)
        cursor = buffer_offset + region.numel
    gaps.append(schedule.input_buffer_numel - cursor)
    # One zeros tensor sliced for every gap: an owner gathering a matrix from
    # every rank can have a gap per piece, and on TPU eager each separate
    # torch.zeros is its own program (launch-bound at ~1024 per bucket).
    zeros = torch.zeros(max(gaps, default=0), dtype=dtype, device=device)
    pieces = []
    for gap, (_, index, region) in zip(gaps, spans):
        if gap > 0:
            pieces.append(zeros[:gap])
        source = sources[index]
        assert source is not None
        pieces.append(_tensor_region_view(source, region).reshape(-1))
    if gaps[-1] > 0:
        pieces.append(zeros[: gaps[-1]])
    if not pieces:
        return torch.empty(0, dtype=dtype, device=device)
    if all(piece.numel() % _ROW_WIDTH == 0 for piece in pieces):
        # Concatenate along the tiled row dim, so a [rows, 128] all-to-all
        # input needs no relayout.
        return torch.cat([piece.view(-1, _ROW_WIDTH) for piece in pieces])
    return torch.cat(pieces)


def _unpack(
    buffer: Tensor,
    spans: Sequence[_PackedSpan],
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> Tensor:
    """Build one tensor of ``shape`` from the spans of a flat buffer.

    Spans that stack along dim 0 with full trailing extents become one
    ``cat``; anything else is copied into a fresh tensor.
    """
    spans = sorted(spans, key=lambda span: span.region.offsets)
    views = [
        buffer[span.buffer_offset : span.buffer_offset + span.numel].view(
            span.region.shape
        )
        for span in spans
    ]
    if _stacks_along_dim0([span.region for span in spans], shape):
        return views[0] if len(views) == 1 else torch.cat(views)
    result = torch.empty(shape, dtype=dtype, device=buffer.device)
    _batched_copy_(
        tuple(_tensor_region_view(result, span.region) for span in spans),
        tuple(views),
    )
    return result


def _stacks_along_dim0(regions: Sequence[_TensorRegion], shape: tuple[int, ...]) -> bool:
    if not regions or not shape:
        return False
    row = 0
    for region in regions:
        if region.offsets[0] != row or any(region.offsets[1:]):
            return False
        if tuple(region.shape[1:]) != tuple(shape[1:]):
            return False
        row += region.shape[0]
    return row == shape[0]
