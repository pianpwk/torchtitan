"""Kimi K3's block attention residual, written for XLA on TPU.

Upstream ``_apply_attention_residual`` (``torchtitan/models/kimi_k3/model.py``)
concatenates the block values into ``[T, N, D]``, copies them to fp32 and mixes
them with ``matmul(probs[T, 1, N], values[T, N, D])``. On TPU that matmul is a
batched dot with M = 1 and K = N (2..10), which runs at a fraction of HBM
bandwidth and, at the default fp32 matmul precision, rounds the probabilities
to bf16.

``attention_residual`` computes the same function as elementwise passes that
XLA fuses into reductions over the bf16 values: per value an RMS-normalized
fp32 score, a softmax over the N + 1 values, and the mix as an unrolled fp32
multiply-add. Nothing is concatenated, copied to fp32 or lowered to a dot. It
is opt-in (``use_tpu_attention_residual``) and not bitwise equal to upstream.

Shape suffixes: T = tokens, N = earlier block values, V = N + 1 values mixed,
D = model dim.
"""

from dataclasses import dataclass

import torch
from torchtitan.models.common import Linear
from torchtitan.models.common.nn_modules import RMSNorm

# Before `torchtitan.models.kimi_k3`, which imports the CUDA-only `attn_gym`.
from torchtitan.experiments.tpu import attn_gym_stub  # pylint: disable=unused-import
from torchtitan.config.override import derive
from torchtitan.models.kimi_k3.model import KimiK3TransformerBlock


class _AttentionResidual(torch.autograd.Function):
  """The mix with a hand-written backward.

  Saves the bf16 values and three ``[T, V]`` fp32 tensors: probabilities,
  1 / rms and scores. Every reduction reads the values one by one; a stacked
  fp32 ``[T, N, D]`` operand read by two reductions is materialized by XLA
  (2 x 3 GiB at full93, N = 7). Autograd's backward builds the block value
  gradients from N ``select`` gradients and was 1.5x slower at N = 8.
  """

  @staticmethod
  def forward(ctx, prefix_sum_TD, score_weight_D, eps, *block_values_TD):
    values = list(block_values_TD) + [prefix_sum_TD]
    inv_rms, scores = [], []
    for value_TD in values:
      value_float = value_TD.float()
      inv_rms_T = torch.rsqrt(value_float.pow(2).mean(dim=-1) + eps)
      inv_rms.append(inv_rms_T)
      scores.append(
          (value_float * inv_rms_T.unsqueeze(-1) * score_weight_D).sum(dim=-1)
      )
    inv_rms_TV = torch.stack(inv_rms, dim=-1)
    scores_TV = torch.stack(scores, dim=-1)
    probs_TV = torch.softmax(scores_TV, dim=-1)
    output_TD = probs_TV[:, 0:1] * values[0].float()
    for i in range(1, len(values)):
      output_TD = output_TD + probs_TV[:, i : i + 1] * values[i].float()
    ctx.save_for_backward(
        prefix_sum_TD, score_weight_D, probs_TV, inv_rms_TV, scores_TV,
        *block_values_TD,
    )
    return output_TD.to(prefix_sum_TD.dtype)

  @staticmethod
  def backward(ctx, grad_TD):
    (prefix_sum_TD, score_weight_D, probs_TV, inv_rms_TV, scores_TV,
     *block_values_TD) = ctx.saved_tensors
    n = len(block_values_TD)
    dim = prefix_sum_TD.shape[-1]
    grad_float_TD = grad_TD.float()
    prefix_float_TD = prefix_sum_TD.float()
    # d out / d probs (one reduction per value), then through the softmax.
    grad_prefix_probs_T1 = (prefix_float_TD * grad_float_TD).sum(
        dim=-1, keepdim=True
    )
    grad_probs_TV = torch.cat(
        [
            (v.float() * grad_float_TD).sum(dim=-1, keepdim=True)
            for v in block_values_TD
        ]
        + [grad_prefix_probs_T1],
        dim=-1,
    )
    grad_scores_TV = probs_TV * (
        grad_probs_TV - (probs_TV * grad_probs_TV).sum(dim=-1, keepdim=True)
    )
    # score = inv_rms * <value, w>: d score / d value
    #   = inv_rms * (w - score * inv_rms * value / D).
    a_TV = grad_scores_TV * inv_rms_TV
    c_TV = scores_TV * inv_rms_TV / dim
    grad_block_values_TD = tuple(
        (
            probs_TV[:, i : i + 1] * grad_float_TD
            + a_TV[:, i : i + 1]
            * (score_weight_D - c_TV[:, i : i + 1] * value_TD.float())
        ).to(value_TD.dtype)
        for i, value_TD in enumerate(block_values_TD)
    )
    grad_prefix_TD = (
        probs_TV[:, n:] * grad_float_TD
        + a_TV[:, n:] * (score_weight_D - c_TV[:, n:] * prefix_float_TD)
    ).to(prefix_sum_TD.dtype)
    # d score / d w = inv_rms * value, summed over tokens and values.
    weighted_TD = a_TV[:, n:] * prefix_float_TD
    for i, value_TD in enumerate(block_values_TD):
      weighted_TD = weighted_TD + a_TV[:, i : i + 1] * value_TD.float()
    grad_weight_D = weighted_TD.sum(dim=0)
    return grad_prefix_TD, grad_weight_D, None, *grad_block_values_TD


def attention_residual(
    prefix_sum_TD: torch.Tensor,
    block_values_TD: tuple[torch.Tensor, ...],
    projection: Linear,
    norm: RMSNorm,
) -> torch.Tensor:
  """Upstream ``_apply_attention_residual`` with ``block_residual_TND``
  passed as its N ``[T, D]`` values."""
  score_weight_D = norm.weight.float() * projection.weight.squeeze(0).float()
  return _AttentionResidual.apply(
      prefix_sum_TD, score_weight_D, norm.eps, *block_values_TD
  )


class TpuKimiK3TransformerBlock(KimiK3TransformerBlock):
  """Upstream's block with ``attention_residual`` in place of
  ``_apply_attention_residual``.

  A subclass because upstream's forward calls that module-level function
  directly. TODO: drop it and ``use_tpu_attention_residual`` once upstream
  adopts this form or makes the residual pluggable.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(KimiK3TransformerBlock.Config):
    pass

  def forward(
      self,
      x_TD: torch.Tensor,
      block_residual_TND: torch.Tensor,
      attention_masks=None,
      positions: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    prefix_sum_TD = x_TD

    if block_residual_TND.shape[1] > 0:
      assert self.attention_res_proj is not None
      assert self.attention_res_norm is not None
      x_TD = attention_residual(
          prefix_sum_TD,
          block_residual_TND.unbind(1),
          self.attention_res_proj,
          self.attention_res_norm,
      )

    opens_block = self.layer_id % self.attn_res_block_size == 0
    if opens_block:
      block_residual_TND = torch.cat(
          (block_residual_TND, prefix_sum_TD.unsqueeze(1)), dim=1
      )

    h_TD = self.attention_norm(x_TD)
    layer_mask = (
        attention_masks[self.attn_mask_key]
        if attention_masks is not None
        else None
    )
    if self.attention is not None:
      h_TD = self.attention(h_TD, layer_mask, positions)
    else:
      assert self.delta_attention is not None
      h_TD = self.delta_attention(h_TD, layer_mask, positions)
    prefix_sum_TD = h_TD if opens_block else prefix_sum_TD + h_TD

    h_TD = attention_residual(
        prefix_sum_TD,
        block_residual_TND.unbind(1),
        self.ffn_res_proj,
        self.ffn_res_norm,
    )
    h_TD = self.ffn_norm(h_TD)
    if self.moe is not None:
      h_TD = self.moe(h_TD)
    else:
      assert self.feed_forward is not None
      h_TD = self.feed_forward(h_TD)
    return prefix_sum_TD + h_TD, block_residual_TND


def use_tpu_attention_residual(model_cfg):
  """``model_cfg`` with every layer built as ``TpuKimiK3TransformerBlock``.

  Called by recipes at config build time rather than as an override: the
  block config is the parent of the KDA / MLA / MoE configs that the layer
  overrides replace, and nested overrides are rejected.
  """
  return derive(
      model_cfg,
      type(model_cfg),
      layers=[
          derive(layer, TpuKimiK3TransformerBlock.Config)
          for layer in model_cfg.layers
      ],
  )
