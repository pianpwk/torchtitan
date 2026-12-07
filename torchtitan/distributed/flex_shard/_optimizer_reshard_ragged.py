# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Ragged all-to-all with static offsets for packed redistribution schedules.

Owner-based redistribution is uneven by construction: an owner receives a
whole matrix, the other ranks receive nothing. Planning with
``RAGGED_ALIGNMENT`` rounds each (source, destination) payload up to whole
``(8, 128)`` tiles and derives every rank's send and receive offsets from the
global pair sizes, with no communication (``_RaggedAllToAllLayout``). The
exchange then sends each pair only its own bytes on ``[rows, 128]`` buffers.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ._optimizer_reshard_schedule import _PackedAllToAllSchedule


__all__: list[str] = []


_ROW_WIDTH = 128

# (alignment, row width): ragged segments in whole (8, 128) tiles.
RAGGED_ALIGNMENT = (8 * _ROW_WIDTH, _ROW_WIDTH)


class _RaggedAllToAll:
    """Run a schedule's ragged all-to-all; flat output of
    ``schedule.output_buffer_numel`` elements.

    ``torch.tpu.ops.ragged_all_to_all`` on TPU process groups; elsewhere the
    same packed layout goes through an uneven ``all_to_all_single``.
    """

    def __init__(self) -> None:
        # Device int32 copies of each ragged layout, built on first use.
        self._metadata: dict[int, tuple[object, tuple[Tensor, ...]]] = {}
        # Materialized output buffers by (rows, row width, dtype). The op is
        # functional (its result is a new buffer), so the same initial
        # contents serve every call of that shape.
        self._outputs: dict[tuple[int, int, torch.dtype], Tensor] = {}

    def __call__(self, schedule: _PackedAllToAllSchedule, input: Tensor) -> Tensor:
        if not schedule.has_remote_transfers:
            return input.reshape(-1)
        layout = schedule.ragged
        assert layout is not None
        width = layout.row_width
        group = schedule.process_group
        if "tpu" not in str(torch.distributed.get_backend(group)):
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
        cached = self._metadata.get(id(schedule))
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
            self._metadata[id(schedule)] = cached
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
        output = self._outputs.get(key)
        if output is None:
            output = input.new_zeros((layout.output_rows, width))
            materialize([output], wait=True)
            self._outputs[key] = output
        materialize([operand, output], wait=False)
        received = torch.tpu.ops.ragged_all_to_all(  # type: ignore[attr-defined]
            operand,
            output,
            *cached[1],
            group.group_name,
        )
        return received.reshape(-1)
