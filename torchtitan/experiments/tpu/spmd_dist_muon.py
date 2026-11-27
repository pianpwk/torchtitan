# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DistMuon captured as one TPU program per rank (``SpmdDistMuon``).

``SpmdCompiledDistMuon`` runs DistMuon's bucket runtime (pack -> all-to-all ->
Newton-Schulz -> all-to-all -> update, for every bucket) as a single
``torch.compile`` program under ``torch.tpu.distributed.spmd_safe``. TorchTPU
otherwise cuts a program at every collective; inside ``spmd_safe`` the
all-to-alls are fused into the program, and with
``--xla_tpu_enable_async_all_to_all=true`` XLA overlaps one bucket's
all-to-all with another bucket's Newton-Schulz.

``spmd_safe`` is only valid when every rank issues the same collectives in the
same order. Use it for buckets whose per-rank program is identical (e.g.
routed experts whose compute chunks divide evenly over the transport group);
keep owner-balanced buckets (dense ``Owned`` matrices) in an eager DistMuon.
TODO: XLA schedules each rank's program on its own; nothing here checks that
the compiled collective order matches across ranks (a mismatch hangs). That
guarantee belongs in ``spmd_safe``.

    Example (one MoE layer, experts sharded on dim 1 over 4 ranks)::

        bucket w1: pack -> a2a(s2c) -> NS[w1] -> a2a(c2s) -> update w1
        bucket w2:         pack -> a2a(s2c) -> NS[w2] -> a2a(c2s) -> update
        timeline:  | a2a w1 | NS w1          | NS w2         | ...
                            | a2a w2 (async) | a2a w1 back   |
"""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch

from torchtitan.components.optimizer.optimizer import (
    build_dist_muon,
    OptimizersContainer,
)
from torchtitan.distributed.flex_shard import DistMuon
from torchtitan.tools.logging import logger

__all__ = ["SpmdCompiledDistMuon", "TpuOptimizersContainer"]


def _is_rank_symmetric(plan: Any) -> bool:
    """Whether every transport participant stores and computes the same shapes.

    Local buckets issue no collectives. A redistributed bucket is captured
    only when each participant's set of storage partitions and of non-empty
    compute partitions has the same shapes (e.g. participant 0 computes
    experts 0-6 of tensor A and participant 8 experts 0-6 of tensor B), i.e.
    its program differs only in offsets and in which tensor feeds a batch.
    """
    if getattr(plan, "group", None) is None:
        return True
    signatures = set()
    for participant in plan.group.participants:
        storage = sorted(
            tuple(r.storage_partition(participant).tensor_shape)
            for r in plan.redistribution_plans
        )
        compute = sorted(
            shape
            for r in plan.redistribution_plans
            if math.prod(shape := tuple(r.compute_partition(participant).tensor_shape))
        )
        signatures.add((tuple(storage), tuple(compute)))
    return len(signatures) == 1


def _plan_items(plan: Any) -> tuple[Any, ...]:
    if hasattr(plan, "redistributed_items"):
        return plan.unredistributed_items + plan.redistributed_items
    return plan.items


def _run_buckets(
    optimizer: "SpmdCompiledDistMuon",
    program: int,
    local_tensors: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> None:
    # Every tensor enters as an explicit input keyed by the traced program's
    # parameter names: tracing an optimizer makes Dynamo guard on the identity
    # of every ``param.grad`` it reads (the trainer allocates new gradients
    # each step), and explicit inputs let a structurally identical program
    # reuse this trace with another program's tensors.
    optimizer._step_local_tensors = local_tensors
    optimizer._redistribution_runtime.run(
        optimizer._program_plans[program],
        local_tensor_spec=optimizer._local_tensor_spec,
        prepare=optimizer._prepare_local,
        compute=optimizer._compute_update,
        finalize=optimizer._apply_updates,
    )
    optimizer._step_local_tensors = None


class SpmdCompiledDistMuon(DistMuon):
    """DistMuon whose bucket runtime runs as one ``spmd_safe`` TPU program.

    Validation and state creation (``_preflight_step``) stay eager. The
    scheduled LR enters the program as a 0-d tensor, so LR warmup and decay do
    not recompile it.

    ``max_buckets_per_program`` splits the captured buckets into consecutive
    programs of at most that many buckets. One program keeps every bucket's
    exchange buffers and Newton-Schulz temporaries live at once (so the
    all-to-alls can overlap) and returns new parameters and momenta without
    aliasing the inputs, so its HBM grows with the number of buckets; several
    programs bound it, overlapping only within each. A program whose buckets
    match an earlier program's in every shape, layout and schedule (e.g. the
    same-shape w1 / w3 buckets of different layers) reuses that program's
    trace with its own tensors instead of tracing again.
    """

    def __init__(
        self,
        *args: Any,
        max_buckets_per_program: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        # Buckets whose per-rank program would differ (e.g. a remainder bucket
        # whose experts do not split evenly over the transport group) run
        # eagerly after the captured program.
        self._captured_plans = tuple(
            p for p in self._bucket_plans if _is_rank_symmetric(p)
        )
        self._eager_plans = tuple(
            p for p in self._bucket_plans if not _is_rank_symmetric(p)
        )
        if self._eager_plans:
            logger.warning(
                f"SpmdDistMuon: {len(self._eager_plans)} of "
                f"{len(self._bucket_plans)} buckets are not rank-symmetric "
                "and run eagerly"
            )
            # The eager runtime picks pipeline slots by position among the plans
            # it runs (only the eager ones here); DistMuon reserved them by
            # position among all buckets, so an eager bucket could land in a
            # slot sized for another bucket.
            self._redistribution_runtime.reserve_buffers(
                self._eager_plans, local_tensor_spec=self._local_tensor_spec
            )
        size = max_buckets_per_program or max(len(self._captured_plans), 1)
        if size < 1:
            raise ValueError(f"max_buckets_per_program must be >= 1, got {size}")
        self._program_plans = tuple(
            self._captured_plans[i : i + size]
            for i in range(0, len(self._captured_plans), size)
        )
        # Index of the first program each program reuses the trace of.
        representatives: list[int] = []
        for i, plans in enumerate(self._program_plans):
            representatives.append(
                next(
                    (
                        j
                        for j in range(i)
                        if representatives[j] == j
                        and self._same_program(self._program_plans[j], plans)
                    ),
                    i,
                )
            )
        self._program_representatives = tuple(representatives)
        if len(set(representatives)) < len(representatives):
            logger.info(
                f"SpmdDistMuon: {len(representatives)} programs, "
                f"{len(set(representatives))} traces (program -> trace: "
                f"{representatives})"
            )
        self._compiled_runs: tuple[Callable[..., None] | None, ...] | None = None
        self._step_local_tensors: (
            dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None
        ) = None

    def _reuse_item_signature(self, compute_layout: Any) -> tuple[Any, ...]:
        """Everything about an item a traced program depends on, except which
        parameter it is."""
        local = compute_layout.param.to_local()
        row_scale = self._direction_row_scale_by_fqn.get(compute_layout.fqn)
        return (
            self._plan_item_signature(compute_layout)[1:],
            tuple(local.shape),
            tuple(local.stride()),
            self._matrix_views_by_fqn[compute_layout.fqn],
            None if row_scale is None else tuple(row_scale.flatten().tolist()),
        )

    def _same_program(self, plans: tuple[Any, ...], other: tuple[Any, ...]) -> bool:
        if len(plans) != len(other):
            return False
        for plan, other_plan in zip(plans, other):
            if type(plan) is not type(other_plan):
                return False
            items, other_items = _plan_items(plan), _plan_items(other_plan)
            if len(items) != len(other_items) or any(
                self._reuse_item_signature(a) != self._reuse_item_signature(b)
                for a, b in zip(items, other_items)
            ):
                return False
            if hasattr(plan, "redistributed_items") and (
                len(plan.redistributed_items) != len(other_plan.redistributed_items)
                or any(
                    getattr(plan, name) != getattr(other_plan, name)
                    for name in (
                        "redistribution_plans",
                        "group",
                        "storage_to_compute_schedule",
                        "compute_to_storage_schedule",
                        "compute_to_storage_offset",
                        "dtype",
                        "compute_dtype",
                        "device",
                    )
                )
            ):
                return False
        return True

    def _local_parameter(self, compute_layout: Any) -> torch.Tensor:
        if self._step_local_tensors is None:
            return super()._local_parameter(compute_layout)
        return self._step_local_tensors[compute_layout.fqn][0]

    def _local_gradient_and_momentum(self, compute_layout: Any) -> Any:
        if self._step_local_tensors is None:
            return super()._local_gradient_and_momentum(compute_layout)
        param, momentum, grad = self._step_local_tensors[compute_layout.fqn]
        return (
            grad.view_as(param),
            momentum.view_as(param),
            momentum,
            self._group(compute_layout),
        )

    @torch.no_grad()
    def step(self, closure: None = None) -> None:  # type: ignore[override]
        if closure is not None:
            raise ValueError("SpmdCompiledDistMuon does not support a closure")
        self._preflight_step()
        if self._compiled_runs is None:
            # One torch.compile per traced program: each has its own Dynamo
            # guards and cache.
            self._compiled_runs = tuple(
                torch.compile(
                    torch.tpu.distributed.spmd_safe(_run_buckets),
                    backend="tpu",
                    fullgraph=True,
                    dynamic=False,
                    options={"serializable": False},
                )
                if self._program_representatives[i] == i
                else None
                for i in range(len(self._program_plans))
            )
        group = self.param_groups[0]
        lr = group["lr"]
        device = self._parameter_compute_layouts[0].param.device
        group["lr"] = torch.tensor(lr, dtype=torch.float32, device=device)
        local_tensors = {
            layout.fqn: (
                DistMuon._local_parameter(self, layout),
                self.state[layout.param]["momentum_buffer"].to_local(),
                layout.param.grad.to_local(),
            )
            for layout in self._parameter_compute_layouts
        }
        try:
            for program, plans in enumerate(self._program_plans):
                traced = self._program_representatives[program]
                program_tensors = {
                    traced_item.fqn: local_tensors[item.fqn]
                    for traced_item, item in zip(
                        (
                            item
                            for plan in self._program_plans[traced]
                            for item in _plan_items(plan)
                        ),
                        (item for plan in plans for item in _plan_items(plan)),
                        strict=True,
                    )
                }
                run = self._compiled_runs[traced]
                assert run is not None
                run(self, traced, program_tensors)
        finally:
            group["lr"] = lr
            self._step_local_tensors = None
        for layout in self._parameter_compute_layouts:
            torch.autograd.graph.increment_version(layout.param)
            torch.autograd.graph.increment_version(
                self.state[layout.param]["momentum_buffer"]
            )
        if self._eager_plans:
            self._redistribution_runtime.run(
                self._eager_plans,
                local_tensor_spec=self._local_tensor_spec,
                prepare=self._prepare_local,
                compute=self._compute_update,
                finalize=self._apply_updates,
            )
            self._redistribution_runtime.release_buffers()


def build_spmd_dist_muon(
    params: Iterable[dict[str, Any]], **kwargs: Any
) -> SpmdCompiledDistMuon:
    return build_dist_muon(params, optimizer_cls=SpmdCompiledDistMuon, **kwargs)


class TpuOptimizersContainer(OptimizersContainer):
    """``OptimizersContainer`` that also builds ``SpmdDistMuon``."""

    @dataclass(kw_only=True, slots=True)
    class Config(OptimizersContainer.Config):
        pass

    @staticmethod
    def _resolve_optimizer_factory(name: str) -> Callable[..., torch.optim.Optimizer]:
        if name == "SpmdDistMuon":
            return build_spmd_dist_muon
        return OptimizersContainer._resolve_optimizer_factory(name)
