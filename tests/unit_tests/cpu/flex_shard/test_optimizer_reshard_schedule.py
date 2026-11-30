# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import distribute_tensor, DTensor, Shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.components.optimizer.optimizer import build_dist_muon
from torchtitan.distributed.flex_shard import (
    _optimizer_reshard_schedule,
    BlockShard,
    BucketConfig,
    ComputeLayout,
    dist_muon,
    Owned,
)
from torchtitan.distributed.flex_shard._optimizer_reshard_runtime import (
    _BucketedRedistributionRuntime,
)


class TestMuonPlanConstruction(unittest.TestCase):
    def test_identical_layers_build_one_plan(self):
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
        self.addCleanup(dist.destroy_process_group)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp_shard",))
        num_layers = 3
        num_matrices = 3
        matrix_rows = matrix_cols = 4
        names = [f"layers.{layer}.weight" for layer in range(num_layers)]
        # Six-row storage shards split the middle four-row matrix, requiring
        # the same redistribution plan for each layer.
        params = [
            torch.nn.Parameter(
                DTensor.from_local(
                    torch.empty(num_matrices * matrix_rows // 2, matrix_cols),
                    mesh,
                    (Shard(0),),
                    shape=torch.Size((num_matrices * matrix_rows, matrix_cols)),
                    stride=(matrix_cols, 1),
                )
            )
            for _ in names
        ]

        with (
            # CPU stream setup does not support the runtime's device argument.
            patch.object(_BucketedRedistributionRuntime, "reserve_buffers"),
            patch.object(
                dist_muon,
                "_build_region_redistribution_plan",
                wraps=dist_muon._build_region_redistribution_plan,
            ) as build_plan,
        ):
            build_dist_muon(
                [{"params": params, "param_names": names}],
                compute_sharding_by_fqn={
                    name: ComputeLayout(
                        {"dp_shard": BlockShard(dim=0, block_sizes=(matrix_rows,))},
                        compute_dtype=torch.bfloat16,
                    )
                    for name in names
                },
                bucket_configs=[BucketConfig(patterns=(name,)) for name in names],
            )
        build_plan.assert_called_once()


_all_to_all_single = dist.all_to_all_single


def _emulated_ragged_all_to_all(
    operand, output, input_offsets, send_sizes, output_offsets, recv_sizes, group_name
):
    """CPU stand-in for ``torch.tpu.ops.ragged_all_to_all`` (sender-side offsets).

    Exchanges the segments with ``all_to_all_single`` and each sender's
    ``output_offsets`` with a second one, then writes every received segment
    where its sender said it lands.
    """
    group = dist.distributed_c10d._resolve_process_group(group_name)
    send, recv = send_sizes.tolist(), recv_sizes.tolist()
    starts = input_offsets.tolist()
    segments = [operand[start : start + size] for start, size in zip(starts, send)]
    received = operand.new_empty((sum(recv), *operand.shape[1:]))
    _all_to_all_single(received, torch.cat(segments), recv, send, group=group)
    landing = torch.empty_like(output_offsets)
    _all_to_all_single(landing, output_offsets.contiguous(), group=group)
    result = output.clone()
    for segment, offset in zip(received.split(recv), landing.tolist()):
        result[offset : offset + segment.shape[0]] = segment
    return result


class TestEqualAllToAllSplits(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 4

    @property
    def device_type(self) -> str:
        return "cpu"

    @with_comms
    def test_equal_and_ragged_splits_match_packed_updates(self):
        # Owned matrices of different sizes: each owner receives a whole
        # matrix, so packed splits differ per (source, destination) pair. The
        # mesh order is not the rank order, so the ragged layout must index
        # peers by process-group position, not by global rank.
        mesh = DeviceMesh(
            "cpu",
            torch.tensor([2, 0, 3, 1]),
            mesh_dim_names=("dp_shard",),
            preserve_rank_order=True,
        )
        self.assertEqual(dist.get_process_group_ranks(mesh.get_group()), [2, 0, 3, 1])
        shapes = {"layers.0.a": (8, 6), "layers.0.b": (12, 5), "layers.1.c": (4, 7)}
        torch.manual_seed(0)
        values = {name: torch.randn(shape) for name, shape in shapes.items()}
        grads = {name: torch.randn(shape) for name, shape in shapes.items()}
        layout = ComputeLayout({"dp_shard": Owned()}, compute_dtype=torch.bfloat16)

        def step(
            transport: str,
        ) -> tuple[list[torch.Tensor], list[list[int]], int]:
            params = [
                torch.nn.Parameter(distribute_tensor(values[name], mesh, (Shard(0),)))
                for name in shapes
            ]
            split_sizes = []
            ragged_calls = []

            def record(output, input, output_split_sizes, input_split_sizes, **kw):
                split_sizes.append(list(input_split_sizes))
                return _all_to_all_single(
                    output, input, output_split_sizes, input_split_sizes, **kw
                )

            def ragged(*args):
                ragged_calls.append(args[3].tolist())
                return _emulated_ragged_all_to_all(*args)

            tpu = transport != "packed"
            patches = (
                patch.object(
                    _optimizer_reshard_schedule,
                    "_requires_equal_all_to_all_splits",
                    return_value=tpu,
                ),
                patch.object(
                    dist_muon, "_requires_equal_all_to_all_splits", return_value=tpu
                ),
                patch.object(
                    _optimizer_reshard_schedule,
                    "_MAX_EQUAL_SPLIT_PADDING",
                    0 if transport == "ragged" else float("inf"),
                ),
                patch.object(
                    torch,
                    "tpu",
                    SimpleNamespace(ops=SimpleNamespace(ragged_all_to_all=ragged)),
                    create=True,
                ),
                patch.object(torch.accelerator, "synchronize", lambda: None),
                patch.object(dist, "all_to_all_single", record),
            )
            with ExitStack() as stack:
                for context in patches:
                    stack.enter_context(context)
                optimizer = build_dist_muon(
                    [{"params": params, "param_names": list(shapes)}],
                    compute_sharding_by_fqn=dict.fromkeys(shapes, layout),
                    bucket_configs=[BucketConfig(patterns=tuple(shapes))],
                    lr=0.1,
                )
                for param, name in zip(params, shapes, strict=True):
                    param.grad = distribute_tensor(grads[name], mesh, (Shard(0),))
                optimizer.step()
            return (
                [param.full_tensor() for param in params],
                split_sizes,
                len(ragged_calls),
            )

        packed, packed_splits, _ = step("packed")
        padded, padded_splits, _ = step("equal")
        ragged, _, num_ragged = step("ragged")
        self.assertTrue(any(len(set(s)) > 1 for s in packed_splits))
        self.assertTrue(padded_splits)
        self.assertTrue(all(len(set(s)) == 1 for s in padded_splits))
        self.assertEqual(num_ragged, 2)  # storage -> compute and back
        for expected, equal, actual in zip(packed, padded, ragged, strict=True):
            torch.testing.assert_close(equal, expected, rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
