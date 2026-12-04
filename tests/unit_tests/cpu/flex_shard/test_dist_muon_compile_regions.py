# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import warnings

import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Replicate, Shard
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
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
    _LocalBucketPlan,
    _RedistributionBucketPlan,
)


_NUM_LAYERS = 2
_DENSE = {
    "attention.wo.weight": ((10, 6), Owned()),
    "attention.wkv_b.weight": ((12, 6), BlockShard(dim=0, block_sizes=(4,))),
    # Two block sizes: interleaved [4, 6] and [2, 6] matrix views.
    "attention.wq_b.weight": ((18, 6), BlockShard(dim=0, block_sizes=(4, 2))),
    "feed_forward.w1.weight": ((4, 6), Owned()),
}
# Stored and computed replicated: local items, no exchange.
_LOCAL = {"attention.norm_proj.weight": (8, 6)}
_EXPERTS = {
    "moe.routed_experts.inner_experts.w1_EDF": (6, 5, 3),
    "moe.routed_experts.inner_experts.w2_EFD": (6, 3, 5),
}


def _fqns(names):
    return [
        f"layers.{layer}.{name}" for layer in range(_NUM_LAYERS) for name in names
    ]


class TestDistMuonCompileRegions(DTensorTestBase):
    """``compile_regions`` matches eager DistMuon (``runtime="concat"``).

    Four ranks; dense matrices (``Owned`` and per-head ``BlockShard``) on a
    4-rank FSDP mesh, replicated matrices updated locally, and routed experts
    row-split on a (efsdp 2, ep 2) mesh. By-layer buckets (local items mixed
    into exchanged buckets) and by-shape buckets (one all-local bucket). The
    learning rate changes every step and must not recompile.

    With the ``aot_eager`` backend (AOTAutograd functionalization like the TPU
    backend, then eager ATen kernels) the result is bitwise equal. Inductor
    fuses and reorders the BF16 Newton-Schulz arithmetic, so it only matches
    to a tolerance; the max relative difference is printed.
    """

    @property
    def world_size(self):
        return 4

    @property
    def device_type(self):
        return "cpu"

    @with_comms
    def test_matches_eager(self):
        dense_mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("dp_shard",))
        expert_mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("efsdp", "ep"))
        generator = torch.Generator().manual_seed(0)
        shapes = (
            {f: _DENSE[f.split(".", 2)[2]][0] for f in _fqns(_DENSE)}
            | {f: _LOCAL[f.split(".", 2)[2]] for f in _fqns(_LOCAL)}
            | {f: _EXPERTS[f.split(".", 2)[2]] for f in _fqns(_EXPERTS)}
        )
        values = {f: torch.randn(s, generator=generator) for f, s in shapes.items()}
        num_steps = 3
        grads = [
            {f: torch.randn(v.shape, generator=generator) for f, v in values.items()}
            for _ in range(num_steps)
        ]

        def placement_of(fqn):
            name = fqn.split(".", 2)[2]
            if name in _EXPERTS:
                return expert_mesh, (Shard(1), Shard(0))
            if name in _LOCAL:
                return dense_mesh, (Replicate(),)
            return dense_mesh, (Shard(0),)

        def layout_of(fqn):
            name = fqn.split(".", 2)[2]
            if name in _EXPERTS:
                return ComputeLayout(
                    shardings_by_mesh_axis={"efsdp": Shard(0), "ep": Shard(0)},
                    shard_order_by_tensor_dim={0: ("ep", "efsdp")},
                    compute_dtype=torch.bfloat16,
                )
            sharding = Replicate() if name in _LOCAL else _DENSE[name][1]
            return ComputeLayout(
                shardings_by_mesh_axis={"dp_shard": sharding},
                compute_dtype=torch.bfloat16,
            )

        compute_sharding_by_fqn = {f: layout_of(f) for f in values}
        # Small chunks, so buckets split into several kernel programs.
        max_items = 2
        experts = _fqns(_EXPERTS)
        bucketings = {
            "by_layer": [
                BucketConfig(
                    patterns=tuple(
                        f"layers.{layer}.{name}" for name in (*_DENSE, *_LOCAL)
                    ),
                    name=f"layers.{layer}",
                )
                for layer in range(_NUM_LAYERS)
            ]
            + [BucketConfig(patterns=tuple(experts), name="experts")],
            "by_shape": [
                BucketConfig(
                    patterns=tuple(
                        f"layers.{layer}.{name}" for layer in range(_NUM_LAYERS)
                    ),
                    name=name,
                )
                for name in (*_DENSE, *_LOCAL)
            ]
            + [BucketConfig(patterns=tuple(experts), name="experts")],
        }

        def run(bucketing, compile_backend=None):
            params = {
                fqn: torch.nn.Parameter(
                    distribute_tensor(value.clone(), *placement_of(fqn))
                )
                for fqn, value in values.items()
            }
            optimizer = build_dist_muon(
                [{"params": list(params.values()), "param_names": list(params)}],
                compute_sharding_by_fqn=compute_sharding_by_fqn,
                bucket_configs=bucketings[bucketing],
                lr=0.03,
                weight_decay=0.1,
                momentum=0.9,
                ns_steps=3,
                runtime="concat",
                **(
                    {
                        "compile_regions": True,
                        "compile_backend": compile_backend,
                        "max_items_per_region": max_items,
                    }
                    if compile_backend is not None
                    else {}
                ),
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message=".*recompiled.*")
                for step, step_grads in enumerate(grads):
                    optimizer.param_groups[0]["lr"] = 0.03 * (1 + step) / num_steps
                    for fqn, param in params.items():
                        param.grad = distribute_tensor(
                            step_grads[fqn].clone(), *placement_of(fqn)
                        )
                    optimizer.step()
            return optimizer, {f: p.to_local().clone() for f, p in params.items()}

        max_inductor_diff = 0.0
        num_shared = 0
        for bucketing in bucketings:
            case = bucketing
            _, expected = run(bucketing)
            # Every distinct region compiles on first use; later steps must
            # reuse them without recompiling.
            optimizer, actual = run(bucketing, "aot_eager")

            plans = optimizer._bucket_plans
            self.assertTrue(
                any(isinstance(p, _RedistributionBucketPlan) for p in plans)
            )
            if bucketing == "by_shape":
                self.assertTrue(any(isinstance(p, _LocalBucketPlan) for p in plans))
            else:
                self.assertTrue(
                    any(
                        isinstance(p, _RedistributionBucketPlan)
                        and p.unredistributed_items
                        for p in plans
                    )
                )
            runtime = optimizer._redistribution_runtime
            region_keys = [key for p in plans for key in runtime._regions_of(p).all()]
            # Kernel programs hold at most max_items_per_region parameters.
            for p in plans:
                regions = runtime._regions_of(p)
                for _region, items in regions.local + regions.prepare:
                    self.assertLessEqual(len(items), max_items, case)
            # One program per distinct signature, each compiled once.
            self.assertEqual(set(runtime._compiled), set(region_keys), case)
            num_shared += len(region_keys) - len(set(region_keys))
            for function, _compiled in runtime._compiled.values():
                entries = torch._dynamo.eval_frame._debug_get_cache_entry_list(
                    function.__code__
                )
                self.assertEqual(len(entries), 1, case)
            for fqn in values:
                torch.testing.assert_close(
                    actual[fqn],
                    expected[fqn],
                    rtol=0,
                    atol=0,
                    msg=lambda m, fqn=fqn: f"aot_eager {case} {fqn}: {m}",
                )

            _, inductor = run(bucketing, "inductor")
            for fqn in values:
                diff = (inductor[fqn] - expected[fqn]).abs().max() / expected[
                    fqn
                ].abs().max()
                max_inductor_diff = max(max_inductor_diff, diff.item())
        # Chunks with equal layouts (e.g. layers 0 and 1) share programs on
        # every rank.
        self.assertGreater(num_shared, 0)
        if self.rank == 0:
            print(f"inductor vs eager: max relative difference {max_inductor_diff:.3g}")
            print(f"regions sharing another region's program: {num_shared}")
        self.assertLess(max_inductor_diff, 1e-2)


    @with_comms
    def test_same_signature_compiles_once(self):
        """Two buckets with the same layouts (same shapes and owners on every
        rank, different parameters) run one program per region kind."""
        mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("dp_shard",))
        generator = torch.Generator().manual_seed(0)
        fqns = ("a.weight", "b.weight")
        values = {f: torch.randn(10, 6, generator=generator) for f in fqns}
        grads = {f: torch.randn(10, 6, generator=generator) for f in fqns}
        outputs = {}
        for compile_backend in (None, "aot_eager"):
            params = {
                f: torch.nn.Parameter(distribute_tensor(v.clone(), mesh, (Shard(0),)))
                for f, v in values.items()
            }
            optimizer = build_dist_muon(
                [{"params": list(params.values()), "param_names": list(params)}],
                compute_sharding_by_fqn={
                    f: ComputeLayout({"dp_shard": Owned()}, compute_dtype=torch.bfloat16)
                    for f in fqns
                },
                bucket_configs=[
                    BucketConfig(patterns=(f,), name=f, owner_assignment="contiguous")
                    for f in fqns
                ],
                lr=0.03,
                ns_steps=3,
                runtime="concat",
                **(
                    {"compile_regions": True, "compile_backend": compile_backend}
                    if compile_backend is not None
                    else {}
                ),
            )
            for step in range(2):
                for f, param in params.items():
                    param.grad = distribute_tensor(
                        grads[f] * (step + 1), mesh, (Shard(0),)
                    )
                optimizer.step()
            outputs[compile_backend] = {f: p.to_local().clone() for f, p in params.items()}
        runtime = optimizer._redistribution_runtime
        plans = optimizer._bucket_plans
        self.assertEqual(len(plans), 2)
        keys = [key for p in plans for key in runtime._regions_of(p).all()]
        # Every program call of the second bucket reuses the first's program.
        self.assertEqual(len(keys), 2 * len(set(keys)))
        self.assertEqual(len(runtime._compiled), len(set(keys)))
        for function, _compiled in runtime._compiled.values():
            self.assertEqual(
                len(torch._dynamo.eval_frame._debug_get_cache_entry_list(function.__code__)),
                1,
            )
        for f in fqns:
            torch.testing.assert_close(
                outputs["aot_eager"][f], outputs[None][f], rtol=0, atol=0
            )


if __name__ == "__main__":
    run_tests()
