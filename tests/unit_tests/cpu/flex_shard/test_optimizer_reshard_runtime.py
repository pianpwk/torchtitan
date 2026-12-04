# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import patch

import torch

from torchtitan.distributed.flex_shard._optimizer_reshard_runtime import (
    _batched_copy_,
    _BufferRequirements,
    _BufferSlot,
)


class TestBufferSlot(unittest.TestCase):
    def test_host_storage_survives_release_and_reallocation(self):
        slot = _BufferSlot()
        slot.reserve(
            {
                (torch.device("cpu"), torch.bfloat16): _BufferRequirements(
                    storage_exchange_numel=4,
                    compute_exchange_numel=8,
                    compute_scratch_numel=16,
                    storage_scratch_numel=32,
                )
            }
        )
        slot.allocate()
        pointers = tuple(tensor.data_ptr() for tensor in slot._tensors)
        capacities = tuple(
            tensor.numel() * tensor.element_size() for tensor in slot._tensors
        )
        for step in range(10):
            for tensor in slot._tensors:
                tensor.fill_(step)
            slot.release()
            sizes = tuple(tensor.untyped_storage().nbytes() for tensor in slot._tensors)
            slot.allocate()
            self.assertEqual(sizes, capacities)
            self.assertEqual(
                tuple(tensor.data_ptr() for tensor in slot._tensors), pointers
            )
            for tensor in slot._tensors:
                torch.testing.assert_close(
                    tensor, torch.full_like(tensor, step), rtol=0, atol=0
                )


class TestBatchedCopy(unittest.TestCase):
    def test_rejects_mismatched_lists(self):
        with self.assertRaisesRegex(ValueError, "equal length"):
            _batched_copy_((torch.empty(1),), ())

    def test_empty_and_single_copy_bypass_foreach(self):
        _batched_copy_((), ())

        source = torch.arange(6).reshape(2, 3)
        destination = torch.empty_like(source)
        with patch.object(torch, "_foreach_copy_") as foreach_copy:
            _batched_copy_((destination,), (source,))
        foreach_copy.assert_not_called()
        torch.testing.assert_close(destination, source)

    def test_foreach_copy_supports_mixed_sizes(self):
        sources = (
            torch.arange(6).reshape(2, 3),
            torch.arange(8).reshape(2, 4),
        )
        destinations = tuple(torch.empty_like(source) for source in sources)
        original_foreach_copy = torch._foreach_copy_
        with patch.object(
            torch,
            "_foreach_copy_",
            wraps=original_foreach_copy,
        ) as foreach_copy:
            _batched_copy_(destinations, sources)
        foreach_copy.assert_called_once()
        for destination, source in zip(destinations, sources, strict=True):
            torch.testing.assert_close(destination, source)

    def test_foreach_copy_supports_noncontiguous_views(self):
        source_base = torch.arange(24).reshape(4, 6)
        destination_base = torch.zeros_like(source_base)
        sources = (source_base[:, ::2], source_base[:, 1::2])
        destinations = (destination_base[:, ::2], destination_base[:, 1::2])

        _batched_copy_(destinations, sources)

        torch.testing.assert_close(destination_base, source_base)

    def test_foreach_copy_casts_between_dtypes(self):
        sources = (torch.arange(3), torch.arange(4))
        destinations = (
            torch.empty(3, dtype=torch.float32),
            torch.empty(4, dtype=torch.float32),
        )
        original = torch._foreach_copy_
        with patch.object(torch, "_foreach_copy_", wraps=original) as foreach_copy:
            _batched_copy_(destinations, sources)
        foreach_copy.assert_called_once()
        for destination, source in zip(destinations, sources, strict=True):
            torch.testing.assert_close(destination, source.to(destination.dtype))

    def test_rejects_mismatched_shapes(self):
        with self.assertRaises(RuntimeError):
            _batched_copy_(
                (torch.empty(3), torch.empty(4)),
                (torch.empty(9), torch.empty(4)),
            )


if __name__ == "__main__":
    unittest.main()


def _spans_for_grid(shape, row_cuts, column_cuts, *, skip=()):
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _PackedSpan,
        _TensorRegion,
    )

    spans = []
    offset = 0
    rows = list(zip(row_cuts[:-1], row_cuts[1:]))
    columns = list(zip(column_cuts[:-1], column_cuts[1:]))
    # Buffer order differs from region order on purpose.
    for column_start, column_stop in reversed(columns):
        for row_start, row_stop in rows:
            region = _TensorRegion(
                offsets=(0, row_start, column_start),
                shape=(shape[0], row_stop - row_start, column_stop - column_start),
            )
            if (row_start, column_start) in skip:
                continue
            spans.append(_PackedSpan(region=region, buffer_offset=offset))
            offset += region.numel
    return spans, offset


def test_unpack_tile_with_cat_matches_region_copies():
    from torchtitan.distributed.flex_shard._optimizer_reshard_concat_runtime import (
        _unpack,
    )

    shape = (3, 8, 12)
    spans, numel = _spans_for_grid(shape, [0, 2, 8], [0, 4, 5, 12])
    buffer = torch.randn(numel)
    expected = _unpack(buffer, spans, shape, torch.float32)
    tiled = _unpack(buffer, spans, shape, torch.float32, tile_with_cat=True)
    assert torch.equal(tiled, expected)


def test_unpack_tile_with_cat_falls_back_for_non_grid():
    from torchtitan.distributed.flex_shard._optimizer_reshard_concat_runtime import (
        _cat_tiles,
    )
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _TensorRegion,
    )

    shape = (3, 8, 12)
    spans, numel = _spans_for_grid(shape, [0, 2, 8], [0, 4, 12], skip={(2, 4)})
    buffer = torch.randn(numel)
    entries = [
        (
            span.region,
            buffer[span.buffer_offset : span.buffer_offset + span.numel].view(
                span.region.shape
            ),
        )
        for span in spans
    ]
    assert _cat_tiles(entries, shape, 0) is None
    # Row cuts that differ between column blocks are not a grid either.
    ragged = [
        (_TensorRegion((0, 0, 0), (3, 2, 4)), torch.zeros(3, 2, 4)),
        (_TensorRegion((0, 2, 0), (3, 6, 4)), torch.zeros(3, 6, 4)),
        (_TensorRegion((0, 0, 4), (3, 3, 8)), torch.zeros(3, 3, 8)),
        (_TensorRegion((0, 3, 4), (3, 5, 8)), torch.zeros(3, 5, 8)),
    ]
    assert _cat_tiles(ragged, shape, 0) is None


def test_unpack_tile_with_cat_non_grid_uses_region_copies():
    from torchtitan.distributed.flex_shard._optimizer_reshard_concat_runtime import (
        _unpack,
    )
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _PackedSpan,
        _TensorRegion,
    )

    shape = (3, 8, 12)
    regions = [
        _TensorRegion((0, 0, 0), (3, 2, 4)),
        _TensorRegion((0, 2, 0), (3, 6, 4)),
        _TensorRegion((0, 0, 4), (3, 3, 8)),
        _TensorRegion((0, 3, 4), (3, 5, 8)),
    ]
    spans = []
    offset = 0
    for region in regions:
        spans.append(_PackedSpan(region=region, buffer_offset=offset))
        offset += region.numel
    buffer = torch.randn(offset)
    expected = _unpack(buffer, spans, shape, torch.float32)
    tiled = _unpack(buffer, spans, shape, torch.float32, tile_with_cat=True)
    assert torch.equal(tiled, expected)
