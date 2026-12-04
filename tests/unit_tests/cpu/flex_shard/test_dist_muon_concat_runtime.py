# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Shard
from torch.testing._internal.common_utils import run_tests
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.components.optimizer.optimizer import build_dist_muon
from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    Owned,
)
from torchtitan.distributed.flex_shard._optimizer_reshard_concat_runtime import (
    _ConcatRedistributionRuntime,
)
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
    _RedistributionBucketPlan,
)


class TestDistMuonConcatRuntime(DTensorTestBase):
    """runtime="concat" (ragged all-to-alls) matches the default runtime
    bitwise, with balanced and contiguous owners.

    Four ranks: dense matrices on a 4-rank FSDP mesh (``Owned`` and per-head
    ``BlockShard``, row counts that do not divide by 4) and routed experts
    stored row-split on a (efsdp 2, ep 2) mesh, computed per expert.
    """

    @property
    def world_size(self):
        return 4

    @property
    def device_type(self):
        return "cpu"

    @with_comms
    def test_matches_default_runtime(self):
        dense_mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("dp_shard",))
        expert_mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("efsdp", "ep"))
        expert_placements = (Shard(1), Shard(0))
        generator = torch.Generator().manual_seed(0)
        dense_shapes = {
            "layers.0.attention.wo.weight": ((10, 6), Owned()),
            "layers.0.attention.wq_a.weight": ((7, 5), Owned()),
            "layers.0.attention.wkv_b.weight": ((12, 6), BlockShard(dim=0, block_sizes=(4,))),
            # [4, 6] matrices in three more parameters.
            "layers.0.attention.gate.weight": ((8, 6), BlockShard(dim=0, block_sizes=(4,))),
            "layers.0.feed_forward.w1.weight": ((4, 6), Owned()),
            "layers.0.feed_forward.w3.weight": ((4, 6), Owned()),
        }
        expert_shapes = {
            "layers.0.moe.routed_experts.inner_experts.w1_EDF": (6, 5, 3),
            "layers.0.moe.routed_experts.inner_experts.w2_EFD": (6, 3, 5),
        }
        values = {
            fqn: torch.randn(shape, generator=generator)
            for fqn, (shape, _layout) in dense_shapes.items()
        } | {
            fqn: torch.randn(shape, generator=generator)
            for fqn, shape in expert_shapes.items()
        }
        grads = [
            {fqn: torch.randn(v.shape, generator=generator) for fqn, v in values.items()}
            for _step in range(3)
        ]

        def placement_of(fqn):
            if fqn in expert_shapes:
                return expert_mesh, expert_placements
            return dense_mesh, (Shard(0),)

        compute_sharding_by_fqn = {
            fqn: ComputeLayout(
                shardings_by_mesh_axis={"dp_shard": layout},
                compute_dtype=torch.bfloat16,
            )
            for fqn, (_shape, layout) in dense_shapes.items()
        } | {
            fqn: ComputeLayout(
                shardings_by_mesh_axis={"efsdp": Shard(0), "ep": Shard(0)},
                shard_order_by_tensor_dim={0: ("ep", "efsdp")},
                compute_dtype=torch.bfloat16,
            )
            for fqn in expert_shapes
        }

        def run(runtime, owner_assignment):
            params = {
                fqn: torch.nn.Parameter(
                    distribute_tensor(value.clone(), *placement_of(fqn))
                )
                for fqn, value in values.items()
            }
            optimizer = build_dist_muon(
                [{"params": list(params.values()), "param_names": list(params)}],
                compute_sharding_by_fqn=compute_sharding_by_fqn,
                bucket_configs=[
                    BucketConfig(
                        patterns=tuple(dense_shapes),
                        name="dense",
                        owner_assignment=owner_assignment,
                    ),
                    BucketConfig(
                        patterns=tuple(expert_shapes),
                        name="experts",
                        owner_assignment=owner_assignment,
                    ),
                ],
                lr=0.03,
                weight_decay=0.1,
                momentum=0.9,
                ns_steps=3,
                runtime=runtime,
            )
            for step_grads in grads:
                for fqn, param in params.items():
                    param.grad = distribute_tensor(
                        step_grads[fqn].clone(), *placement_of(fqn)
                    )
                optimizer.step()
            return optimizer, {
                fqn: param.to_local().clone() for fqn, param in params.items()
            }

        for owner_assignment in ("balanced", "contiguous"):
            _default_optimizer, expected = run("default", owner_assignment)
            optimizer, actual = run("concat", owner_assignment)
            self.assertIsInstance(
                optimizer._redistribution_runtime, _ConcatRedistributionRuntime
            )
            redistributed_plans = [
                plan
                for plan in optimizer._bucket_plans
                if isinstance(plan, _RedistributionBucketPlan)
            ]
            self.assertEqual(len(redistributed_plans), 2)
            for plan in redistributed_plans:
                for schedule in (
                    plan.storage_to_compute_schedule,
                    plan.compute_to_storage_schedule,
                ):
                    # Ragged segments in whole (8, 128) tiles.
                    layout = schedule.ragged
                    self.assertIsNotNone(layout)
                    self.assertTrue(
                        all(
                            rows % 8 == 0
                            for rows in layout.send_sizes + layout.recv_sizes
                        )
                    )
            for fqn in values:
                torch.testing.assert_close(
                    actual[fqn],
                    expected[fqn],
                    rtol=0,
                    atol=0,
                    msg=lambda m, fqn=fqn: f"{owner_assignment} {fqn}: {m}",
                )


if __name__ == "__main__":
    run_tests()
