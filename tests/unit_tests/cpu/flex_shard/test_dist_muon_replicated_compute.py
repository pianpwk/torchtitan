# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Replicate
from torch.testing._internal.common_utils import run_tests
from torch.testing._internal.distributed._tensor.common_dtensor import DTensorTestBase, with_comms
from torchtitan.components.optimizer.optimizer import build_dist_muon
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, Owned

class TestReplicatedCompute(DTensorTestBase):
    """Replicate compute on replicated storage: local update, same result as Owned."""

    @property
    def world_size(self): return 4
    @property
    def device_type(self): return "cpu"
    @with_comms
    def test_matches_owned(self):
        mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("dp_shard",))
        g = torch.Generator().manual_seed(0)
        v = torch.randn(8, 6, generator=g); grads = [torch.randn(8, 6, generator=g) for _ in range(3)]
        out = {}
        for comp in (Owned(), Replicate()):
            p = torch.nn.Parameter(distribute_tensor(v.clone(), mesh, (Replicate(),)))
            opt = build_dist_muon([{"params": [p], "param_names": ["a.weight"]}],
                compute_sharding_by_fqn={"a.weight": ComputeLayout({"dp_shard": comp}, compute_dtype=torch.bfloat16)},
                bucket_configs=[BucketConfig(patterns=("a.weight",), name="a")], lr=0.03, ns_steps=3, runtime="concat")
            for gr in grads:
                p.grad = distribute_tensor(gr.clone(), mesh, (Replicate(),)); opt.step()
            out[type(comp).__name__] = p.to_local().clone()
            if type(comp) is Replicate:
                from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import _RedistributionBucketPlan
                assert not any(isinstance(b, _RedistributionBucketPlan) for b in opt._bucket_plans)
        torch.testing.assert_close(out["Replicate"], out["Owned"], rtol=0, atol=0)

if __name__ == "__main__":
    run_tests()
