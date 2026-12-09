"""TPU recipes for Kimi K3 (text only) on the TPU GraphTrainer."""

import dataclasses
import os

import torch
from torch.distributed.tensor import Shard
from torchtitan.components.checkpointer.dcp import CheckpointManager
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optimizer.optimizer import (
    default_adamw,
    OptimizersContainer,
    ParamGroupConfig,
)
from torchtitan.components.validate import Validator
from torchtitan.config.configs import ParallelismConfig, TrainingConfig
from torchtitan.config.override import derive
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    Owned,
)
from torchtitan.experiments.tpu.components.datasets import c4_test_dataloader
from torchtitan.experiments.tpu.components.loss import PallasCrossEntropyLoss
from torchtitan.experiments.tpu.graph_trainer.config import (
    GraphSplitterConfig,
    TpuGraphTrainerCompileConfig,
)
from torchtitan.experiments.tpu.graph_trainer.kimi_k3 import (
    GraphTrainerTpuKimiK3Model,
    model_registry as graph_trainer_model_registry,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
    TpuGraphTrainer,
)
from torchtitan.experiments.tpu.kimi_k3 import _quantile_balanced
from torchtitan.experiments.tpu.kimi_k3 import model_registry
from torchtitan.experiments.tpu.kimi_k3.attention_residual import (
    use_tpu_attention_residual,
)
from torchtitan.experiments.tpu.tpu_job_config import (
    SplashAttentionKernelConfig,
    TPUConfig,
    TPUTrainerConfig,
)
from torchtitan.models.common.moe import TokenChoiceTopKRouter
from torchtitan.models.kimi_k3.moe import KimiLatentMoE

_OVERRIDES = "torchtitan.experiments.tpu.kimi_k3"
_FUSED_LOSS_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.fused_loss.fused_loss_lm_head"
)


def graph_trainer_kimi_k3_tiny() -> TpuGraphTrainer.Config:
  """The ``tiny`` K3 on one TPU core with the three TPU layer overrides.

  One packed 4096-token row per step (``c4_test``, documents kept apart in
  KDA and MLA), AdamW with FP32 master weights and BF16 compute, full
  rematerialization, the whole step (forward, loss, backward) as one compiled
  executable. With ``--parallelism.expert_parallel_degree`` > 1 the routed
  experts use Ring-of-Experts at capacity factor 1.0.
  """
  seq_len = 4096
  base = TPUTrainerConfig(
      loss=CrossEntropyLoss.Config(),
      hf_assets_path="./tests/assets/tokenizer",
      metrics=MetricsProcessor.Config(log_freq=1),
      model_spec=model_registry("tiny", seq_len=seq_len),
      dataloader=c4_test_dataloader(),
      optimizer=default_adamw(lr=8e-4, implementation="foreach"),
      lr_scheduler=LRSchedulersContainer.Config(
          warmup_steps=5,
          decay_ratio=0.8,
          decay_type="linear",
          min_lr_factor=0.1,
      ),
      training=TrainingConfig(
          num_tokens_per_microbatch_per_dp_rank=seq_len,
          max_context_length=seq_len,
          steps=40,
          mixed_precision_param="bfloat16",
          mixed_precision_reduce="float32",
      ),
      parallelism=ParallelismConfig(use_simple_fsdp=True),
      checkpoint=CheckpointManager.Config(interval=1000),
      activation_checkpoint=FullAC.Config(preserve_rng_state=False),
      validator=Validator.Config(enable=False),
      tpu_config=TPUConfig(enable_amp=False),
      # Tokamax Splash tiling for MLA (tokamax_mla), K3's only Splash
      # attention. Tuned on TPU7x at 4 x 4096 tokens, 48 heads: 1024-token
      # blocks and a vmapped backward take fwd+bwd from 30.1 to 19.4 ms
      # without documents and from 19.3 to 17.4 ms with 5 per row (vs 512
      # blocks and a scanned backward). At F3's per-core shape (one row of
      # 16,384 tokens, 96 heads) no block_q / block_kv in {512, 1024, 2048}
      # or block_kv_compute in {256, 512, 1024} is >5% faster.
      splash_attention_kernel=SplashAttentionKernelConfig(
          use_tokamax_splash_attention_kernel=True,
          sa_block_q=1024,
          sa_block_kv=1024,
          sa_block_kv_compute=512,
          sa_block_q_dkv=1024,
          sa_block_kv_dkv=1024,
          sa_block_kv_dkv_compute=1024,
          # None keeps TokamaxConfig's default: the fused backward has no
          # separate dq kernel.
          sa_block_q_dq=None,
          sa_block_kv_dq=None,
          use_vmap_bwd=True,
          # A Python loop over rows in the forward: with more than one row
          # per rank, the vmapped segmented forward fails to compile inside
          # the GraphTrainer step (XLA: "reshape should have supported layout
          # before reaching the emitter" on the segment ids).
          use_batch_loop_fwd=True,
      ),
  )
  base.override.imports = [
      # Tokamax lays every document out from a 64-token chunk boundary, so a
      # 4096-token row costs 4096 + 63 * max_num_segments kernel tokens: 8
      # gives 4600 (32 gave 6112, ~8% slower K3-width KDA layers). The first
      # 40 c4_test rows hold at most 7 documents; documents past the 8th in a
      # row share the 8th's sequence (rare in c4: one 9-document row in the
      # k3_slice benchmark's first 96 rows).
      (f"{_OVERRIDES}.tokamax_kda.tokamax_kda_attention",
       {"max_num_segments": 8}),
      f"{_OVERRIDES}.tokamax_mla.tokamax_mla_attention",
      (f"{_OVERRIDES}.latent_moe.tpu_latent_moe", {"ep_capacity_factor": 1.0}),
  ]
  cfg = TpuGraphTrainer.Config.from_tpu_trainer_config(
      base, graph_trainer_model_registry
  )
  cfg.compile = TpuGraphTrainerCompileConfig(
      enable=True,
      components=["model"],
      mode="aot_fx_trace",
      memory_policy="full",
  )
  return cfg


def _graph_trainer_kimi_k3_slice(flavor: str) -> TpuGraphTrainer.Config:
  """A K3-width ``k3_slice_*`` flavor for comm / memory benchmarks.

  Eight packed 4096-token rows (32,768 tokens) per data-parallel rank and
  microbatch; pass ``--training.num_tokens_per_microbatch_per_dp_rank
  16384`` for half of that. Balanced forced routing (see the flavor)
  and Ring-of-Experts at capacity factor 1.0; full rematerialization, the
  whole step as one compiled executable, AdamW eager. The tiny recipe's
  layer overrides (Tokamax KDA, Splash MLA, LatentMoE on gmm_v2).
  """
  cfg = graph_trainer_kimi_k3_tiny()
  seq_len = 4096
  tokens = 8 * seq_len
  cfg.model_spec = dataclasses.replace(
      graph_trainer_model_registry(flavor), max_context_length=seq_len
  )
  cfg.training.num_tokens_per_microbatch_per_dp_rank = tokens
  cfg.training.steps = 8
  # Balanced round-robin routing. The trainer sets every router's
  # ``_debug_force_load_balance`` from this field when it finalizes the model
  # config, so a flag set in the flavor alone is overwritten with False.
  cfg.debug.moe_force_load_balance = True
  return cfg


def graph_trainer_kimi_k3_slice_e448() -> TpuGraphTrainer.Config:
  """``k3_slice_e448``: 56 experts per core on EP8."""
  return _graph_trainer_kimi_k3_slice("k3_slice_e448")


def graph_trainer_kimi_k3_slice_e896() -> TpuGraphTrainer.Config:
  """``k3_slice_e896``: 56 experts per core on EP16."""
  return _graph_trainer_kimi_k3_slice("k3_slice_e896")


def graph_trainer_kimi_k3_deep8_e448() -> TpuGraphTrainer.Config:
  """``k3_deep8_e448``: eight layers in K3's KDA:MLA mix, EP8."""
  return _graph_trainer_kimi_k3_slice("k3_deep8_e448")


def graph_trainer_kimi_k3_deep8_e896() -> TpuGraphTrainer.Config:
  """``k3_deep8_e896``: eight layers in K3's KDA:MLA mix, EP16."""
  return _graph_trainer_kimi_k3_slice("k3_deep8_e896")


def graph_trainer_kimi_k3_slice_e64() -> TpuGraphTrainer.Config:
  """``k3_slice_e64``: small expert count for debugging on 2x2x1."""
  return _graph_trainer_kimi_k3_slice("k3_slice_e64")


def graph_trainer_kimi_k3_half47_e896() -> TpuGraphTrainer.Config:
  """``k3_half47_e896`` (half-depth K3, full widths, 56 experts per core on
  EP16) with host offload of the saved layer boundaries (full recompute +
  ``full_and_offload``)."""
  cfg = _graph_trainer_kimi_k3_slice("k3_half47_e896")
  cfg.compile.memory_policy = "full_and_offload"
  return cfg


def graph_trainer_kimi_k3_full93_e896() -> TpuGraphTrainer.Config:
  """``Kimi-K3`` (full-depth K3, 56 experts per core on EP16) with host
  offload of the saved layer boundaries, EP token chunking, the fused TPU
  attention residual, bf16 AdamW moments and a per-layer graph split."""
  cfg = _graph_trainer_kimi_k3_slice("Kimi-K3")
  # The fused attention residual is needed to fit full93 in HBM.
  cfg.model_spec.model = use_tpu_attention_residual(
      cfg.model_spec.model, config_cls=GraphTrainerTpuKimiK3Model.Config
  )
  # Two token chunks pipeline each layer's EP dispatch / experts / combine.
  cfg.override.imports[-1] = (
      f"{_OVERRIDES}.latent_moe.tpu_latent_moe",
      {"ep_capacity_factor": 1.0, "num_token_chunks": 2},
  )
  # Throughput recipes force round-robin routing and measure throughput, not
  # learned routing: the plain router in place of the flavor's quantile one.
  for layer in cfg.model_spec.model.layers:
    if layer.moe is not None:
      layer.moe = derive(
          layer.moe,
          KimiLatentMoE.Config,
          load_balance_coeff=None,
          router=derive(layer.moe.router, TokenChoiceTopKRouter.Config),
      )
  cfg.compile.memory_policy = "full_and_offload"
  # bf16 Adam moments: 8 B / parameter of optimizer state (fp32 master + two
  # bf16 moments), the same budget as Muon's fp32 master + momentum. With
  # fp32 moments the step stalls on HBM allocation (44.35 -> 38.49 s).
  cfg.optimizer.implementation = "fused_opt_states_bf16"
  # One layer per executable; the backward fsdp_pipeline moves parameter
  # all-gathers and gradient reductions to the neighbouring executables
  # (pipeline_kinds None: both).
  cfg.compile.graph_split = GraphSplitterConfig(
      enabled=True,
      forward_layers_per_executable=1,
      forward_isolate_prefix=True,
      backward_partition_mode="fsdp_pipeline",
      backward_layers_per_executable=1,
      cpu_offload_prefetch_executables=1,
  )
  return cfg


def _with_pallas_cross_entropy(
    cfg: TpuGraphTrainer.Config,
) -> TpuGraphTrainer.Config:
  """Fused Pallas linear + cross entropy: never materializes the logits or
  the fp32 log-softmax (``f32[16384, 163840]``, 10 GiB per core at 16,384
  tokens). The loss and its pre-construction LM-head override go together.

  Measured on the deep8_e896 proxy (4x4x4, 16,384 tokens per core): allocator
  and live-buffer peak -7.81 GiB, step time +0.22 s (+6.5% there; the loss
  cost does not grow with depth, ~+0.6% of a full93 step).
  """
  cfg.loss = PallasCrossEntropyLoss.Config()
  cfg.override.imports.append(_FUSED_LOSS_OVERRIDE)
  return cfg


def graph_trainer_kimi_k3_deep8_e896_pallas_ce() -> TpuGraphTrainer.Config:
  """``graph_trainer_kimi_k3_deep8_e896`` with the fused Pallas loss."""
  return _with_pallas_cross_entropy(graph_trainer_kimi_k3_deep8_e896())


def graph_trainer_kimi_k3_full93_e896_pallas_ce() -> TpuGraphTrainer.Config:
  """``graph_trainer_kimi_k3_full93_e896`` with the fused Pallas loss."""
  return _with_pallas_cross_entropy(graph_trainer_kimi_k3_full93_e896())


# Mesh axes a dense K3 parameter can be stored on: SimpleFSDP's ``fsdp`` (FSDP2
# names it ``dp_shard``) and ``tp``. Layout axes absent from a parameter's mesh
# are ignored, so one layout covers FSDP and FSDP x TP.
_DENSE_AXES = ("fsdp", "dp_shard", "tp")

# Muon matrices by raw parameter name; every other parameter goes to AdamW:
# embedding, LM head, norms, KDA's A_log / dt_bias / short convolutions, the
# per-head scalar matrices of KDA's ``beta`` and the single-row attention
# residual projections (Newton-Schulz would only rescale those).
_K3_MUON_PATTERN = (
    r"(?:^|\.)(?:"
    r"delta_attention\.(?:q_proj|k_proj|v_proj|forget_a|forget_b|output_gate"
    r"|output_proj)\.weight"
    r"|attention\.(?:wq_a|wq_b|wkv_a|wkv_b|gate|wo)\.weight"
    r"|feed_forward\.w[123]\.weight"
    r"|moe\.(?:router\.gate|shared_experts\.w[123]|routed_down|routed_up)"
    r"\.weight"
    r"|moe\.routed_experts\.inner_experts\.w[123]_E[DF][DF]"
    r")$"
)


def _k3_muon_layouts(model_config) -> list[dict[str, ComputeLayout]]:
  """DistMuon compute layout of every K3 Muon matrix, per layer.

  Upstream K3's split in this fork's parameter names, extended to FSDP x TP
  (each dense layout lists the TP axis next to the FSDP axis, so one
  transport group spans ``fsdp x tp``):

  * Per head (``BlockShard`` rows): KDA q / k / v, ``forget_b``,
    ``output_gate``; MLA ``wq_b`` ([q_nope; q_rope] per head), ``wkv_b``
    ([k_nope; v] per head) and ``gate``.
  * Whole matrix (``Owned``): KDA ``forget_a`` / ``output_proj``, MLA
    ``wq_a`` / ``wkv_a`` / ``wo``, the dense FFN and shared experts, the
    router gate and the latent ``routed_down`` / ``routed_up``.
  * Routed experts ``[E, ., .]``: one matrix per expert, ``Shard(0)`` over
    the expert dim on the FSDP / expert-FSDP / EP axes (EP first, as
    stored); TP as stored.
  """

  def dense(sharding) -> ComputeLayout:
    return ComputeLayout(
        shardings_by_mesh_axis={axis: sharding for axis in _DENSE_AXES},
        compute_dtype=torch.bfloat16,
    )

  owned = dense(Owned())

  def blocks_of(*num_rows: int) -> ComputeLayout:
    return dense(BlockShard(dim=0, block_sizes=num_rows))

  per_expert = ComputeLayout(
      shardings_by_mesh_axis={
          axis: Shard(0) for axis in ("fsdp", "dp_shard", "efsdp", "ep")
      },
      shard_order_by_tensor_dim={0: ("ep", "efsdp")},
      compute_dtype=torch.bfloat16,
  )
  layer_fqns: list[dict[str, ComputeLayout]] = []
  for layer_id, layer in enumerate(model_config.layers):
    prefix = f"layers.{layer_id}"
    shardings: dict[str, ComputeLayout] = {}
    if layer.delta_attention is not None:
      per_head = blocks_of(layer.delta_attention.head_dim)
      for name, layout in (
          ("q_proj", per_head), ("k_proj", per_head), ("v_proj", per_head),
          ("forget_a", owned), ("forget_b", per_head),
          ("output_gate", per_head), ("output_proj", owned),
      ):
        shardings[f"{prefix}.delta_attention.{name}.weight"] = layout
    if layer.attention is not None:
      mla = layer.attention
      for name, layout in (
          ("wq_a", owned),
          ("wq_b", blocks_of(mla.qk_nope_head_dim, mla.qk_rope_head_dim)),
          # Owned, not per block: it is stored Shard(1) (dim-1 FSDP) at K3
          # widths, and Owned needs no Shard(1) -> BlockShard transition.
          ("wkv_a", owned),
          ("wkv_b", blocks_of(mla.qk_nope_head_dim, mla.v_head_dim)),
          ("gate", blocks_of(mla.v_head_dim)),
          ("wo", owned),
      ):
        shardings[f"{prefix}.attention.{name}.weight"] = layout
    if layer.feed_forward is not None:
      for name in ("w1", "w2", "w3"):
        shardings[f"{prefix}.feed_forward.{name}.weight"] = owned
    if layer.moe is not None:
      for name in ("router.gate", "routed_down", "routed_up") + tuple(
          f"shared_experts.{w}" for w in ("w1", "w2", "w3")
      ):
        shardings[f"{prefix}.moe.{name}.weight"] = owned
      # TpuGroupedExperts' kernel-native (transposed) names.
      for name in ("w1_EDF", "w2_EFD", "w3_EDF"):
        shardings[f"{prefix}.moe.routed_experts.inner_experts.{name}"] = (
            per_expert
        )
    layer_fqns.append(shardings)
  return layer_fqns


def _k3_layer_buckets(
    layer_fqns: list[dict[str, ComputeLayout]],
) -> list[BucketConfig]:
  """Upstream's grouping: layer 0 alone, then layer pairs; each group's
  routed experts in a bucket of their own.

  Contiguous owners for routed experts: participant ``i`` computes the
  ``i``-th expert range of every expert weight in the bucket, so a rank's
  experts come from few parameters.
  """
  num_layers = len(layer_fqns)
  buckets = []
  for first in (0, *range(1, num_layers, 2)):
    layer_ids = range(first, 1 if first == 0 else min(first + 2, num_layers))
    name = "layers." + "-".join(map(str, layer_ids))
    fqns = [fqn for i in layer_ids for fqn in layer_fqns[i]]
    routed = tuple(f for f in fqns if ".routed_experts." in f)
    buckets.append(
        BucketConfig(name=name, patterns=tuple(f for f in fqns if f not in routed))
    )
    if routed:
      buckets.append(BucketConfig(
          name=f"{name}.routed-experts",
          patterns=routed,
          owner_assignment="contiguous",
      ))
  return buckets


# Muon matrix families that share one dense bucket across all layers (same
# matrix shape or same per-head block shape). Parameters not listed get a
# bucket of their own name (e.g. ``feed_forward.w1`` of layer 0).
_K3_SHAPE_FAMILIES = {
    "delta_attention.output_proj": "o_proj",
    "attention.wo": "o_proj",
    "moe.shared_experts.w1": "shared_w13",
    "moe.shared_experts.w3": "shared_w13",
    "moe.shared_experts.w2": "shared_w2",
    "moe.routed_down": "latent",
    "moe.routed_up": "latent",
    "moe.router.gate": "router",
    "delta_attention.forget_a": "lora_down",
    "attention.wq_a": "lora_down",
    "attention.wkv_a": "lora_down",
    # Per-head [head_dim, dim] blocks.
    "delta_attention.q_proj": "head_q",
    "delta_attention.k_proj": "head_k",
    "delta_attention.v_proj": "head_v",
    "delta_attention.output_gate": "head_gate",
    "attention.gate": "head_gate",
    # Small per-head blocks.
    "delta_attention.forget_b": "head_small",
    "attention.wq_b": "head_small",
    "attention.wkv_b": "head_small",
    "feed_forward.w1": "dense_ffn",
    "feed_forward.w2": "dense_ffn",
    "feed_forward.w3": "dense_ffn",
}


def _k3_shape_buckets(
    layer_fqns: list[dict[str, ComputeLayout]],
) -> list[BucketConfig]:
  """One dense bucket per matrix family (``_K3_SHAPE_FAMILIES``) across all
  layers, routed experts excluded.

  A dozen family buckets instead of ~47 layer-pair buckets at 93 layers:
  fewer, larger all-to-alls, and each bucket's owners balance many
  same-shape matrices instead of one large and many small ones.
  """
  families: dict[str, list[str]] = {}
  for shardings in layer_fqns:
    for fqn in shardings:
      if ".routed_experts." in fqn:
        continue
      suffix = fqn.split(".", 2)[2].removesuffix(".weight")
      families.setdefault(_K3_SHAPE_FAMILIES.get(suffix, suffix), []).append(fqn)
  return [
      BucketConfig(name=family, patterns=tuple(fqns))
      for family, fqns in families.items()
  ]


def _k3_adamw_rest(lr: float) -> ParamGroupConfig:
  """AdamW on the parameters DistMuon does not take (norms, biases, embeddings).

  DistMuon needs ``implementation="for-loop"``, which would also give this
  group the per-parameter AdamW: ~8 eager programs for each of ~1,200
  parameters at full93, host-dispatch bound on TPU. The group asks for the
  foreach implementation itself.
  """
  return ParamGroupConfig(
      pattern=r".*",
      optimizer_name="AdamW",
      optimizer_kwargs={
          "lr": lr,
          "betas": (0.9, 0.95),
          "eps": 1e-8,
          "weight_decay": 0.1,
          "foreach": True,
      },
  )


def _k3_dist_muon_optimizer(
    model_config, *, lr: float = 8e-4
) -> OptimizersContainer.Config:
  """DistMuon on every K3 matrix (``_k3_muon_layouts``), AdamW on the rest.
  lr 8e-4, weight decay 0.1, AdamW-RMS matched Muon LR.

  Dense matrices in one bucket per matrix family across all layers
  (``_k3_shape_buckets``), then the routed experts per layer pair
  (``_k3_layer_buckets``' routed-expert buckets, contiguous owners).
  """
  layer_fqns = _k3_muon_layouts(model_config)
  buckets = _k3_shape_buckets(layer_fqns) + [
      bucket
      for bucket in _k3_layer_buckets(layer_fqns)
      if bucket.name.endswith(".routed-experts")
  ]
  return OptimizersContainer.Config(
      implementation="for-loop",
      param_groups=[
          ParamGroupConfig(
              pattern=_K3_MUON_PATTERN,
              optimizer_name="DistMuon",
              optimizer_kwargs={
                  "lr": lr,
                  "weight_decay": 0.1,
                  "adjust_lr_fn": "match_rms_adamw",
              },
          ),
          _k3_adamw_rest(lr),
      ],
      optimizer_factory_kwargs_by_name={
          "DistMuon": {
              "compute_sharding_by_fqn": {
                  fqn: layout for d in layer_fqns for fqn, layout in d.items()
              },
              "bucket_configs": tuple(buckets),
              # Each (source, destination) pair sends only its own bytes.
              "all_to_all": "ragged",
              # Fresh concatenated buffers, [rows, 128] exchanges.
              "runtime": "concat",
          }
      },
  )


def graph_trainer_kimi_k3_dist_muon() -> TpuGraphTrainer.Config:
  """``graph_trainer_kimi_k3_full93_e896`` (full depth, 8x8x8: FSDP 1024, 56
  experts per core on EP16) with DistMuon on every matrix
  (``_k3_dist_muon_optimizer``) and AdamW on the rest, in place of the
  recipe's bf16-moment AdamW. Throughput recipe: forced round-robin routing,
  as full93.
  """
  cfg = graph_trainer_kimi_k3_full93_e896()
  cfg.optimizer = _k3_dist_muon_optimizer(cfg.model_spec.model)
  return cfg


def graph_trainer_kimi_k3_dist_muon_routed() -> TpuGraphTrainer.Config:
  """``graph_trainer_kimi_k3_dist_muon`` with learned routing: a training
  recipe rather than a throughput one.

  Every LatentMoE layer keeps the flavor's quantile-balanced sigmoid router,
  whose expert bias the K3 model spec updates before each optimizer step
  (``register_moe_quantile_balancing_hook`` hangs off the optimizer
  container, so it runs the same under DistMuon as under AdamW). Routing is
  not forced. Ring-of-Experts keeps a capacity factor, from the environment
  variable ``K3_EP_CF`` (default 1.25; ``none`` is drop-free); the trainer
  logs dropped routes per step whenever the capacity is bounded.
  """
  cfg = graph_trainer_kimi_k3_full93_e896()
  # full93 swaps in the plain router for forced routing; restore the
  # flavor's quantile-balanced one.
  cfg.model_spec.model = _quantile_balanced(cfg.model_spec.model)
  cf = os.environ.get("K3_EP_CF", "1.25")
  cf = None if cf == "none" else float(cf)
  cfg.override.imports = [
      (imp[0], {**imp[1], "ep_capacity_factor": cf})
      if isinstance(imp, tuple) and imp[0].endswith(".tpu_latent_moe")
      else imp
      for imp in cfg.override.imports
  ]
  cfg.debug.moe_force_load_balance = False
  cfg.optimizer = _k3_dist_muon_optimizer(cfg.model_spec.model)
  return cfg
