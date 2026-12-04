"""TPU recipes for Kimi K3 (text only) on the TPU GraphTrainer."""

import dataclasses

from torchtitan.components.checkpointer.dcp import CheckpointManager
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optimizer.optimizer import default_adamw
from torchtitan.components.validate import Validator
from torchtitan.config.configs import ParallelismConfig, TrainingConfig
from torchtitan.config.override import derive
from torchtitan.distributed.activation_checkpoint import FullAC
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
