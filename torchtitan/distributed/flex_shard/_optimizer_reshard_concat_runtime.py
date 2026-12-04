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

With ``compile_regions``, each bucket's work between its exchanges runs as
one ``torch.compile`` program per region instead of one eager program per
op; the exchanges stay eager between the regions.
"""

from __future__ import annotations

import math
import types
import warnings
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeAlias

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

_TensorSpec: TypeAlias = tuple[torch.Size, torch.dtype, torch.device]


class _RegionKernels(Protocol[_ItemT]):
    """A bucket's per-phase work for compiled regions: eager input gathering
    plus pure functions of a static spec and explicit tensors.

    ``prepare_inputs`` / ``finalize_inputs`` run eagerly every step and
    return the tensors (a pytree) that the phase reads or updates in place,
    e.g. gradients and momentum buffers, or parameters and per-step scalars.

    ``*_spec(items)`` returns a hashable description of everything the phase
    bakes into a program for these items besides its tensor arguments (item
    count, matrix views, constants, indices into per-step scalars, ...) and
    the shapes and dtypes of the tensors its ``*_inputs`` return. Regions
    with equal specs share one compiled program, so a spec must determine the
    phase's computation completely: ``prepare(spec, inputs)`` returns the
    prepared tensors (storage dtype and local shape), ``compute(spec,
    tensors)`` updates every compute tensor in place and ``finalize(spec,
    inputs, updates)`` consumes the storage updates without writing to them
    (they can be views of the region's received buffer). Anything that
    changes between steps (e.g. a learning rate) must arrive as a tensor.
    """

    def prepare_inputs(self, items: Sequence[_ItemT]) -> Any:
        ...

    def finalize_inputs(self, items: Sequence[_ItemT]) -> Any:
        ...

    def prepare_spec(self, items: Sequence[_ItemT]) -> Hashable:
        ...

    def compute_spec(self, items: Sequence[_ItemT]) -> Hashable:
        ...

    def finalize_spec(self, items: Sequence[_ItemT]) -> Hashable:
        ...

    def prepare(self, spec: Any, inputs: Any) -> Sequence[Tensor]:
        ...

    def compute(self, spec: Any, tensors: Sequence[Tensor]) -> None:
        ...

    def finalize(self, spec: Any, inputs: Any, updates: Sequence[Tensor]) -> None:
        ...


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

    ``compile_regions`` runs each bucket as compiled regions around its
    eager exchanges: (a) prepare + cast + pack, (b) unpack + compute + pack,
    (c) unpack + cast + finalize, and one region (prepare + compute +
    finalize) for the bucket's local items. ``run`` then needs
    ``region_kernels`` (see ``_RegionKernels``) in place of the callbacks.
    Kernel work runs in regions of at most ``max_items_per_region`` items.
    Regions are keyed by their signature (region kind, the kernels' specs,
    pack / unpack layouts, dtypes and shapes); regions with equal signatures
    share one program, across chunks and buckets. Each signature is compiled
    on first use with static shapes (``dynamic=False``) into its own Dynamo
    cache, keeping guards on tensor arguments and global state only; a later
    recompile emits a warning. In-place updates of region arguments
    (parameters, momentum) are functionalized by AOTAutograd and copied back
    into the argument tensors after the program. ``compile_backend`` is the
    ``torch.compile`` backend (e.g. ``"tpu"``); ``None`` picks ``"tpu"`` on
    TPU devices and the default backend elsewhere.
    """

    # (alignment, row width): ragged segments in whole (8, 128) tiles.
    ragged_alignment = (1024, _ROW_WIDTH)

    def __init__(
        self,
        device: torch.device,
        *,
        compile_regions: bool = False,
        compile_backend: str | None = None,
        max_items_per_region: int = 8,
    ) -> None:
        if compile_backend is not None and not compile_regions:
            raise ValueError("compile_backend requires compile_regions")
        if max_items_per_region < 1:
            raise ValueError("max_items_per_region must be positive")
        self._device = device
        # Device int32 copies of each ragged layout, built on first use.
        self._ragged_metadata: dict[int, tuple[object, tuple[Tensor, ...]]] = {}
        # Materialized ragged output buffers by (rows, row width, dtype). The
        # op is functional (its result is a new buffer), so the same initial
        # contents serve every call of that shape.
        self._ragged_outputs: dict[tuple[int, int, torch.dtype], Tensor] = {}
        self._compile_regions = compile_regions
        if compile_backend is None:
            compile_backend = "tpu" if device.type == "tpu" else "inductor"
        self._compile_backend = compile_backend
        self._max_items_per_region = max_items_per_region
        # Compiled program calls by plan id, with the plan.
        self._bucket_regions: dict[int, tuple[object, _BucketRegions]] = {}
        # Compiled program by region key: the raw function (whose code object
        # holds the Dynamo cache) and the compiled callable.
        self._compiled: dict[Hashable, tuple[Callable[..., Any], Callable[..., Any]]] = {}
        self._kernels: _RegionKernels[_ItemT] | None = None
        self._warned_recompiles: set[Hashable] = set()

    def reserve_buffers(
        self,
        plans: Sequence[_BucketPlan[_ItemT]],
        *,
        local_tensor_spec: Callable[
            [_ItemT], tuple[torch.Size, torch.dtype, torch.device]
        ],
    ) -> None:
        # New plans (construction, checkpoint load): region signatures are
        # per plan; compiled programs stay valid for equal signatures.
        self._bucket_regions.clear()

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
        region_kernels: _RegionKernels[_ItemT] | None = None,
    ) -> None:
        if self._compile_regions:
            if region_kernels is None:
                raise ValueError("compile_regions requires region_kernels")
            self._run_compiled(plans, region_kernels)
            return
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

    def _run_compiled(
        self,
        plans: Sequence[_BucketPlan[_ItemT]],
        kernels: _RegionKernels[_ItemT],
    ) -> None:
        """``run`` with each bucket's non-exchange work in compiled regions."""
        if kernels is not self._kernels:
            # Compiled regions call the kernels they were built with.
            self._kernels = kernels
            self._bucket_regions.clear()
            self._compiled.clear()
        for plan in plans:
            regions = self._regions_of(plan)
            for key, items in regions.local:
                self._call(
                    key, kernels.prepare_inputs(items), kernels.finalize_inputs(items)
                )
            if not isinstance(plan, _RedistributionBucketPlan):
                continue
            prepared: list[Tensor] = []
            for key, items in regions.prepare:
                prepared.extend(self._call(key, kernels.prepare_inputs(items)))
            received = self._all_to_all(
                plan.storage_to_compute_schedule,
                self._call(regions.pack_to_compute, prepared),
            )
            del prepared
            computed = list(self._call(regions.unpack_compute, received))
            del received
            for key, (start, stop) in regions.compute:
                self._call(key, computed[start:stop])
            packed = self._call(regions.pack_to_storage, computed)
            del computed
            returned = self._all_to_all(plan.compute_to_storage_schedule, packed)
            del packed
            updates = list(self._call(regions.unpack_storage, returned))
            del returned
            for key, items, (start, stop) in regions.finalize:
                self._call(key, updates[start:stop], kernels.finalize_inputs(items))

    def _regions_of(self, plan: _BucketPlan[_ItemT]) -> _BucketRegions:
        """``plan``'s regions, built on first use."""
        entry = self._bucket_regions.get(id(plan))
        if entry is None or entry[0] is not plan:
            assert self._kernels is not None
            entry = (
                plan,
                _bucket_regions(self._kernels, plan, self._max_items_per_region),
            )
            self._bucket_regions[id(plan)] = entry
        return entry[1]

    def _call(self, key: Hashable, *args: Any) -> Any:
        entry = self._compiled.get(key)
        if entry is None:
            entry = self._compile(key)
        else:
            self._check_recompiles(key, entry[0])
        return entry[1](*args)

    def _compile(self, key: Hashable) -> tuple[Callable[..., Any], Callable[..., Any]]:
        assert self._kernels is not None
        function = _with_own_code(_region_function(self._kernels, key))
        compiled = torch.compile(
            function,
            backend=self._compile_backend,
            fullgraph=True,
            dynamic=False,
            # Everything but the tensor arguments is in the key.
            options={"guard_filter_fn": torch.compiler.keep_portable_guards_unsafe},
        )
        entry = (function, compiled)
        self._compiled[key] = entry
        return entry

    def _check_recompiles(self, key: Hashable, function: Callable) -> None:
        if key in self._warned_recompiles:
            return
        num_entries = len(
            torch._dynamo.eval_frame._debug_get_cache_entry_list(function.__code__)
        )
        if num_entries > 1:
            self._warned_recompiles.add(key)
            warnings.warn(
                f"compiled optimizer region {key[0]!r} recompiled "
                f"({num_entries} programs): its tensor arguments changed "
                "shape, dtype, stride or device between calls",
                stacklevel=3,
            )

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


def _with_own_code(function: Callable[..., Any]) -> Callable[..., Any]:
    """``function`` with a copy of its code object.

    Dynamo keeps compiled programs per code object, so every signature built
    from the same nested function would share one cache, its recompile limit
    and a guard walk across all of them on each call. With a copy each
    signature has one cache entry, so no recompile limit needs raising.
    """
    return types.FunctionType(
        function.__code__.replace(),
        function.__globals__,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )


def _local_items(plan: _BucketPlan[_ItemT]) -> Sequence[_ItemT]:
    return plan.items if isinstance(plan, _LocalBucketPlan) else plan.unredistributed_items


def _chunks(num_items: int, max_items: int) -> list[tuple[int, int]]:
    return [
        (start, min(start + max_items, num_items))
        for start in range(0, num_items, max_items)
    ]


def _received_numel(schedule: _PackedAllToAllSchedule) -> int:
    """Elements of the flat buffer ``_all_to_all`` returns for ``schedule``."""
    if not schedule.has_remote_transfers:
        return schedule.input_buffer_numel
    return schedule.output_buffer_numel


# A compiled program call's key: the region kind, everything the program
# bakes in, and its argument metadata.
_RegionKey: TypeAlias = tuple[Any, ...]


@dataclass(frozen=True)
class _BucketRegions:
    """A bucket's compiled program calls, in order, by region key.

    Kernel work runs in chunks of at most ``max_items_per_region`` items whose
    keys hold no buffer offsets, so chunks with equal item layouts share one
    program across chunks and buckets; the pack / unpack programs hold the
    bucket's exchange layouts and only slice and concatenate.
    """

    local: list[tuple[_RegionKey, Sequence[Any]]]
    prepare: list[tuple[_RegionKey, Sequence[Any]]]
    pack_to_compute: _RegionKey | None
    unpack_compute: _RegionKey | None
    compute: list[tuple[_RegionKey, tuple[int, int]]]
    pack_to_storage: _RegionKey | None
    unpack_storage: _RegionKey | None
    finalize: list[tuple[_RegionKey, Sequence[Any], tuple[int, int]]]

    def all(self) -> list[_RegionKey]:
        keys = [key for key, _ in self.local]
        keys += [key for key, _ in self.prepare]
        keys += [
            key
            for key in (self.pack_to_compute, self.unpack_compute)
            if key is not None
        ]
        keys += [key for key, _ in self.compute]
        keys += [
            key
            for key in (self.pack_to_storage, self.unpack_storage)
            if key is not None
        ]
        keys += [key for key, _, _ in self.finalize]
        return keys


def _bucket_regions(
    kernels: _RegionKernels[_ItemT], plan: _BucketPlan[_ItemT], max_items: int
) -> _BucketRegions:
    local_items = list(_local_items(plan))
    local = []
    for start, stop in _chunks(len(local_items), max_items):
        items = local_items[start:stop]
        key = (
            "local",
            kernels.prepare_spec(items),
            kernels.compute_spec(items),
            kernels.finalize_spec(items),
        )
        local.append((key, items))
    if not isinstance(plan, _RedistributionBucketPlan):
        return _BucketRegions(local, [], None, None, [], None, None, [])

    items_all = list(plan.redistributed_items)
    participant = plan.group.local_participant
    to_compute = plan.storage_to_compute_schedule
    to_storage = plan.compute_to_storage_schedule
    compute_dtype, dtype, device = plan.compute_dtype, plan.dtype, plan.device
    storage_shapes = [
        tuple(rp.storage_partition(participant).tensor_shape)
        for rp in plan.redistribution_plans
    ]
    compute_shapes = [
        tuple(rp.compute_partition(participant).tensor_shape)
        for rp in plan.redistribution_plans
    ]
    owned = [index for index, shape in enumerate(compute_shapes) if math.prod(shape)]
    owned_shapes = [compute_shapes[index] for index in owned]

    prepare = [
        (
            ("prepare", kernels.prepare_spec(items_all[start:stop]), compute_dtype),
            items_all[start:stop],
        )
        for start, stop in _chunks(len(items_all), max_items)
    ]

    def pack_key(schedule, source_indices, shapes):
        position = {index: i for i, index in enumerate(source_indices)}
        spans, numel = _pack_layout(schedule)
        layout = (
            tuple((offset, position[index], region) for offset, index, region in spans),
            numel,
        )
        return ("pack", layout, compute_dtype, device, tuple(shapes))

    def unpack_key(schedule, indices, shapes, out_dtype):
        layout = tuple(
            (_unpack_layout(schedule.output_spans_by_parameter[index]), shapes[i])
            for i, index in enumerate(indices)
        )
        return ("unpack", layout, compute_dtype, out_dtype, _received_numel(schedule))

    compute = [
        (
            (
                "compute",
                kernels.compute_spec([items_all[index] for index in owned[start:stop]]),
                tuple(owned_shapes[start:stop]),
                compute_dtype,
                device,
            ),
            (start, stop),
        )
        for start, stop in _chunks(len(owned), max_items)
    ]

    finalize = [
        (
            (
                "finalize",
                kernels.finalize_spec(items_all[start:stop]),
                tuple(storage_shapes[start:stop]),
                dtype,
            ),
            items_all[start:stop],
            (start, stop),
        )
        for start, stop in _chunks(len(items_all), max_items)
    ]

    return _BucketRegions(
        local=local,
        prepare=prepare,
        pack_to_compute=pack_key(to_compute, range(len(items_all)), storage_shapes),
        unpack_compute=unpack_key(to_compute, owned, owned_shapes, compute_dtype),
        compute=compute,
        pack_to_storage=pack_key(to_storage, owned, owned_shapes),
        unpack_storage=unpack_key(
            to_storage, range(len(items_all)), storage_shapes, dtype
        ),
        finalize=finalize,
    )


def _region_function(kernels: _RegionKernels[_ItemT], key: Any) -> Callable[..., Any]:
    """The program for a region key; it reads nothing but the key and its
    arguments."""
    kind = key[0]
    if kind == "local":
        _, prepare_spec, compute_spec, finalize_spec = key

        def local_region(prepare_inputs: Any, finalize_inputs: Any) -> None:
            prepared = list(kernels.prepare(prepare_spec, prepare_inputs))
            kernels.compute(compute_spec, prepared)
            kernels.finalize(finalize_spec, finalize_inputs, prepared)

        return local_region
    if kind == "prepare":
        _, prepare_spec, compute_dtype = key

        def prepare_region(inputs: Any) -> list[Tensor]:
            return [
                tensor.to(compute_dtype)
                for tensor in kernels.prepare(prepare_spec, inputs)
            ]

        return prepare_region
    if kind == "pack":
        _, layout, dtype, device, _ = key

        def pack_region(sources: list[Tensor]) -> Tensor:
            return _pack_with_layout(layout, sources, dtype, device)

        return pack_region
    if kind == "unpack":
        _, layout, compute_dtype, out_dtype, _ = key

        def unpack_region(received: Tensor) -> list[Tensor]:
            # Fresh tensors: later programs update them in place, and views
            # of one buffer as arguments would make AOTAutograd merge them.
            return [
                _unpack(
                    received, spans, shape, compute_dtype, tile_with_cat=True
                )
                .to(out_dtype)
                .clone()
                for spans, shape in layout
            ]

        return unpack_region
    if kind == "compute":
        compute_spec = key[1]

        def compute_region(tensors: list[Tensor]) -> None:
            kernels.compute(compute_spec, tensors)

        return compute_region
    assert kind == "finalize"
    finalize_spec = key[1]

    def finalize_region(updates: list[Tensor], inputs: Any) -> None:
        kernels.finalize(finalize_spec, inputs, updates)

    return finalize_region


_PackLayout: TypeAlias = tuple[tuple[tuple[int, int, _TensorRegion], ...], int]


def _pack_layout(schedule: _PackedAllToAllSchedule) -> _PackLayout:
    """``schedule``'s input spans as ``(buffer offset, source index, region)``
    in buffer order, and the input buffer size."""
    spans = sorted(
        (
            (span.buffer_offset, index, span.region)
            for index, parameter_spans in enumerate(schedule.input_spans_by_parameter)
            for span in parameter_spans
        ),
        key=lambda entry: entry[0],
    )
    return tuple(spans), schedule.input_buffer_numel


def _unpack_layout(spans: Sequence[_PackedSpan]) -> tuple[_PackedSpan, ...]:
    return tuple(sorted(spans, key=lambda span: span.region.offsets))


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
    return _pack_with_layout(_pack_layout(schedule), sources, dtype, device)


def _pack_with_layout(
    layout: _PackLayout,
    sources: Sequence[Tensor | None],
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    spans, input_buffer_numel = layout
    gaps = []
    cursor = 0
    for buffer_offset, _, region in spans:
        gaps.append(buffer_offset - cursor)
        cursor = buffer_offset + region.numel
    gaps.append(input_buffer_numel - cursor)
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
    *,
    tile_with_cat: bool = False,
) -> Tensor:
    """Build one tensor of ``shape`` from the spans of a flat buffer.

    Spans that stack along dim 0 with full trailing extents become one
    ``cat``; anything else is copied into a fresh tensor. With
    ``tile_with_cat`` (compiled regions), spans that tile ``shape`` as a grid
    become nested ``cat``s instead: functionalized region copies rewrite the
    whole result once per span.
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
    if tile_with_cat:
        tiled = _cat_tiles(
            [(span.region, view) for span, view in zip(spans, views, strict=True)],
            shape,
            0,
        )
        if tiled is not None:
            return tiled
    result = torch.empty(shape, dtype=dtype, device=buffer.device)
    _batched_copy_(
        tuple(_tensor_region_view(result, span.region) for span in spans),
        tuple(views),
    )
    return result


def _cat_tiles(
    entries: Sequence[tuple[_TensorRegion, Tensor]],
    shape: tuple[int, ...],
    dim: int,
) -> Tensor | None:
    """The tensor of ``shape`` (from ``dim`` on) whose blocks are ``entries``
    (region, view), as nested ``cat``s; None unless the regions tile it as a
    grid. Every entry has the same offsets and extents in dims before ``dim``."""
    if len(entries) == 1:
        region, view = entries[0]
        if all(
            offset == 0 and size == full
            for offset, size, full in zip(
                region.offsets[dim:], region.shape[dim:], shape[dim:], strict=True
            )
        ):
            return view
    if dim == len(shape):
        return None
    groups: dict[tuple[int, int], list[tuple[_TensorRegion, Tensor]]] = {}
    for entry in entries:
        region = entry[0]
        groups.setdefault((region.offsets[dim], region.shape[dim]), []).append(entry)
    blocks = []
    cursor = 0
    for offset, size in sorted(groups):
        if offset != cursor:
            return None
        block = _cat_tiles(groups[(offset, size)], shape, dim + 1)
        if block is None:
            return None
        blocks.append(block)
        cursor = offset + size
    if cursor != shape[dim]:
        return None
    return blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=dim)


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
