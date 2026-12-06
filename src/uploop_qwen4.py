"""
Track B: Surgical UpLoop for Qwen4-35B-A3B-FP8.

Wraps ONLY selected full-attention (Qwen Sparse Attention + MoE + 4-stream Hyper-Connections)
decoder layers (indices in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}) with zero-initialized
channel-wise UpLoop residual gates and strict 1x KV + 1x QSA indexer cache sharing.

All 30 Gated DeltaNet (`linear_attention`) layers and the Layer-2 PLE / N-gram embedding table
stay strictly untouched at R = 1 so recurrent states S_t and causal conv buffers are never
corrupted.

Exact invariants verified by `verify_step0_parity`:
  1. Step-0 bit-exact (0-ULP) parity: UpLoop(R=1, 2, 3) == untouched Qwen4-35B-A3B.
  2. Strict 1x KV cache and 1x QSA compressed-key cache across all loop counts R >= 1.
  3. Exact parity between uncached training forward (`cache=None`) and cached autoregressive
     generation (`cache=DynamicCache`) even with non-zero gates.
  4. Zero-VRAM reference policy: `with reference_policy_context(model):` disables LoRA
     adapters and sets R=1 to recover untouched Qwen4-35B-A3B logits for KL anchoring / GRPO.
"""

from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers.modeling_layers import GradientCheckpointingLayer
except ImportError:  # pragma: no cover - local mock environments without transformers 5.x
    class GradientCheckpointingLayer(nn.Module):
        gradient_checkpointing: bool = False


# Qwen4-35B-A3B has 40 layers: 10 x (3 Gated DeltaNet + 1 Qwen Sparse Attention).
DEFAULT_FULL_ATTENTION_LAYERS: list[int] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]


@dataclass
class UpLoopConfig:
    """Configuration for surgical layer-wise UpLoop on Qwen4-35B-A3B."""

    loop_layers: list[int] = field(default_factory=lambda: list(DEFAULT_FULL_ATTENTION_LAYERS))
    max_trained_r: int = 3
    gate_type: str = "tanh_zero"  # "tanh_zero" (exact 0.0 at init, grad=1.0) or "shifted_sigmoid"
    gate_init_value: float = 0.0
    gate_per_stream: bool = True  # True -> (hc_count, hidden_size); False -> (1, hidden_size)
    loop_mlp: bool = True  # Also loop MoE MLP on r >= 2 (enables dynamic multi-pass expert routing!)
    recompute_indexer_q: bool = False  # False = reuse r=1 QSA topk_indices; True = fresh q_index vs cached k
    detach_prev_loops: bool = False  # LoopUS Random Deep Supervision toggle
    checkpoint_loops: bool = False  # Optional per-loop activation checkpointing for long contexts
    # LoRA settings for surgical adaptation of looped full-attention layers only
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    lora_include_hyper_connections: bool = True
    lora_include_shared_expert: bool = True
    # Track B v2: if True, PEFT LoRA adapters are bypassed on r=1 and active ONLY on r>=2!
    # Guarantees R=1 is mathematically 0-ULP identical to untouched Qwen4 (0.00% one-loop tax)
    # while dedicating 100% of all 25.4M LoRA params exclusively to multi-pass refinement!
    lora_only_on_loops: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UpLoopConfig":
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def _get_qwen4_helpers() -> tuple[Any, Any, Any, Any, Any, Any]:
    """Lazily resolve Qwen4 modeling helpers from installed `transformers`."""
    from transformers.masking_utils import build_attention_mask_from_topk
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_rotary_pos_emb,
        eager_attention_forward,
        prepare_compression_groups,
        select_compression_indices,
    )

    return (
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb,
        build_attention_mask_from_topk,
        eager_attention_forward,
        prepare_compression_groups,
        select_compression_indices,
    )


def _eval_gate(param: torch.Tensor, gate_type: str) -> torch.Tensor:
    """Compute UpLoop gate multiplier in float32; exact 0.0 when param == 0."""
    if gate_type == "tanh_zero":
        # tanh(0) == 0.0 exactly, d/ds tanh(0) == 1.0 (full gradient flow at step 0!)
        return torch.tanh(param)
    if gate_type == "shifted_sigmoid":
        # 2*sigmoid(0) - 1 == 0.0 exactly, range (-1, 1), d/ds at 0 == 0.5
        return 2.0 * torch.sigmoid(param) - 1.0
    raise ValueError(f"Unsupported gate_type={gate_type!r}. Use 'tanh_zero' or 'shifted_sigmoid'.")


@contextmanager
def _layer_lora_disabled(layer: nn.Module):
    """
    Temporarily bypass PEFT LoRA adapters inside `layer` ONLY (used for pass r=1 when
    `lora_only_on_loops=True`), restoring their exact prior state on exit so outer
    `reference_policy_context` / `disable_adapter()` is always respected.
    Compatible with gradient checkpointing recomputation because it runs inside `forward()`.
    """
    toggled: list[nn.Module] = []
    for mod in layer.modules():
        if hasattr(mod, "enable_adapters") and hasattr(mod, "disable_adapters"):
            if not mod.disable_adapters:
                mod.enable_adapters(False)
                toggled.append(mod)
    try:
        yield
    finally:
        for mod in toggled:
            mod.enable_adapters(True)


def _attention_r1_with_cache_capture(
    attn_mod: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    cache: Any | None,
    capture_compressed_k: bool,
    helpers: tuple[Any, ...],
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """
    Execute Qwen4MoeTextAttention loop r=1 identically to upstream `transformers`,
    while returning (attn_output, key_states, value_states, topk_indices, sparse_mask, compressed_k)
    so loops r >= 2 can reuse K, V and QSA compressed keys with ZERO cache mutation.
    """
    (
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb,
        build_attention_mask_from_topk,
        eager_attention_forward,
        prepare_compression_groups,
        select_compression_indices,
    ) = helpers

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn_mod.head_dim)

    query_states, gate = torch.chunk(
        attn_mod.q_proj(hidden_states).view(*input_shape, -1, attn_mod.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)

    query_states = attn_mod.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = attn_mod.k_norm(attn_mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = attn_mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, attn_mod.layer_idx, kwargs=kwargs)

    compressed_k: torch.Tensor | None = None
    if capture_compressed_k:
        # Mirror Qwen4MoeTextQSAIndexer.forward exactly while also exposing compressed keys `k`
        idx_mod = attn_mod.indexer
        batch_size, seq_length, _ = hidden_states.shape
        idx_hidden_shape = (batch_size, seq_length, -1, idx_mod.index_head_dim)
        group_size = idx_mod.compress_ratio
        tail = cache.get_compression_tail(idx_mod.layer_idx) if cache is not None else None

        qk = idx_mod.index_qk_proj(hidden_states)
        q_idx, k_idx = torch.split(
            qk, [idx_mod.index_n_heads * idx_mod.index_head_dim, idx_mod.index_kv_heads * idx_mod.index_head_dim], dim=-1
        )
        q_idx = idx_mod.q_layernorm(q_idx.reshape(*idx_hidden_shape))
        q_idx = apply_rotary_pos_emb(q_idx, cos=cos, sin=sin, unsqueeze_dim=2)
        k_idx = k_idx.reshape(*idx_hidden_shape).squeeze(2)

        rope_dim = cos.shape[-1]
        states = torch.cat((k_idx, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
        groups, tail = prepare_compression_groups(states, attention_mask, group_size=group_size, tail=tail)
        keys, cos_groups, sin_groups = groups.split([idx_mod.index_head_dim, rope_dim, rope_dim], dim=-1)
        k_idx = idx_mod.k_layernorm(keys.float().mean(dim=2).to(k_idx.dtype))
        k_idx = apply_rotary_pos_emb(
            k_idx.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
        ).squeeze(2)

        if cache is not None:
            k_idx = cache.update_compressed_states(
                k_idx, idx_mod.layer_idx, attention_mask, seq_length, group_size=group_size, tail=tail, groups=groups
            )
        compressed_k = k_idx

        scores = torch.matmul(q_idx.float(), k_idx.transpose(-1, -2).float().unsqueeze(1))
        scores = scores.relu().sum(dim=-2) / math.sqrt(idx_mod.index_head_dim)
        topk_indices = select_compression_indices(scores, attention_mask, idx_mod.token_budget, group_size=group_size)
    else:
        topk_indices = attn_mod.indexer(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )

    sparse_mask = build_attention_mask_from_topk(
        attn_mod.config,
        topk_indices=topk_indices,
        query_states=query_states,
        kv_length=key_states.shape[-2],
    )

    attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
        attn_mod.config._attn_implementation, eager_attention_forward
    )

    attn_output, _ = attention_interface(
        attn_mod,
        query_states,
        key_states,
        value_states,
        sparse_mask,
        dropout=0.0 if not attn_mod.training else attn_mod.attention_dropout,
        scaling=attn_mod.scaling,
        indices=topk_indices,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = attn_mod.o_proj(attn_output)
    return attn_output, key_states, value_states, topk_indices, sparse_mask, compressed_k


def _attention_loop_reuse(
    attn_mod: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    cached_key_states: torch.Tensor,
    cached_value_states: torch.Tensor,
    cached_topk_indices: torch.Tensor,
    cached_sparse_mask: torch.Tensor | None,
    cached_compressed_k: torch.Tensor | None,
    recompute_indexer_q: bool,
    helpers: tuple[Any, ...],
    **kwargs: Any,
) -> torch.Tensor:
    """
    Execute Qwen4MoeTextAttention for loop r >= 2 with 1x KV cache reuse:
    computes fresh Q & output gate from refined `hidden_states`, and attends over
    loop-1 `(cached_key_states, cached_value_states)` with ZERO cache writes.
    """
    (
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb,
        build_attention_mask_from_topk,
        eager_attention_forward,
        _,
        select_compression_indices,
    ) = helpers

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn_mod.head_dim)

    query_states, gate = torch.chunk(
        attn_mod.q_proj(hidden_states).view(*input_shape, -1, attn_mod.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)

    query_states = attn_mod.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    cos, sin = position_embeddings
    query_states = apply_rotary_pos_emb(query_states, k=None, cos=cos, sin=sin)

    topk_indices = cached_topk_indices
    sparse_mask = cached_sparse_mask

    if recompute_indexer_q and cached_compressed_k is not None:
        idx_mod = attn_mod.indexer
        batch_size, seq_length, _ = hidden_states.shape
        q_dim = idx_mod.index_n_heads * idx_mod.index_head_dim
        qk = idx_mod.index_qk_proj(hidden_states)
        q_idx = qk[..., :q_dim].reshape(batch_size, seq_length, idx_mod.index_n_heads, idx_mod.index_head_dim)
        q_idx = idx_mod.q_layernorm(q_idx)
        q_idx = apply_rotary_pos_emb(q_idx, k=None, cos=cos, sin=sin, unsqueeze_dim=2)
        scores = torch.matmul(q_idx.float(), cached_compressed_k.transpose(-1, -2).float().unsqueeze(1))
        scores = scores.relu().sum(dim=-2) / math.sqrt(idx_mod.index_head_dim)
        topk_indices = select_compression_indices(scores, attention_mask, idx_mod.token_budget, group_size=idx_mod.compress_ratio)
        sparse_mask = build_attention_mask_from_topk(
            attn_mod.config,
            topk_indices=topk_indices,
            query_states=query_states,
            kv_length=cached_key_states.shape[-2],
        )

    attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
        attn_mod.config._attn_implementation, eager_attention_forward
    )

    attn_output, _ = attention_interface(
        attn_mod,
        query_states,
        cached_key_states,
        cached_value_states,
        sparse_mask,
        dropout=0.0 if not attn_mod.training else attn_mod.attention_dropout,
        scaling=attn_mod.scaling,
        indices=topk_indices,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = attn_mod.o_proj(attn_output)
    return attn_output


class UpLoopQwen4DecoderLayer(GradientCheckpointingLayer):
    """
    Wraps a single full-attention `Qwen4MoeTextDecoderLayer` to execute R local gated loops.

    - Loop r = 1: completely standard Qwen4 full-attention + 4-stream Hyper-Connection + MoE.
    - Loops r = 2..R: gated refinement writes into the 4-stream Hyper-Connection residual
      using shared loop-1 KV cache (strict 1x KV memory) and zero-initialized channel gates.
    """

    def __init__(
        self,
        layer: nn.Module,
        layer_idx: int,
        config: UpLoopConfig,
        hc_count: int,
        hidden_size: int,
        helpers_provider: Callable[[], tuple[Any, ...]] | None = None,
    ):
        super().__init__()
        layer_type = getattr(layer, "layer_type", None)
        if layer_type not in ("full_attention", "indexed_attention") or not hasattr(layer, "self_attn"):
            raise ValueError(
                f"Refusing to wrap layer {layer_idx} with layer_type={layer_type!r}! "
                "Track B UpLoop must ONLY wrap full/indexed QSA attention layers (never Gated DeltaNet)."
            )
        if getattr(layer, "ple", None) is not None:
            raise ValueError(f"Refusing to wrap layer {layer_idx} because it owns a PLE n-gram module.")

        # Avoid double gradient checkpointing; outer wrapper handles checkpointing when enabled.
        if hasattr(layer, "gradient_checkpointing"):
            layer.gradient_checkpointing = False

        self.layer = layer
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.uploop_config = config
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self._helpers_provider = helpers_provider or _get_qwen4_helpers

        # Runtime execution controls (mutated via `set_loop_depth` / `loop_depth_context`)
        self.active_r: int = 1
        self.detach_prev_loops: bool = config.detach_prev_loops

        # Create per-loop gate vectors for r = 2 .. max_trained_r (stored in fp32 for crisp AdamW)
        num_extra_loops = max(1, config.max_trained_r - 1)
        gate_shape = (hc_count, hidden_size) if config.gate_per_stream else (1, hidden_size)

        # Match the wrapped layer's device so device_map placement is preserved automatically
        ref_param = next(layer.parameters(), None)
        gate_device = ref_param.device if ref_param is not None else torch.device("cpu")

        self.uploop_gate_attn = nn.ParameterList(
            [
                nn.Parameter(torch.full(gate_shape, config.gate_init_value, dtype=torch.float32, device=gate_device))
                for _ in range(num_extra_loops)
            ]
        )
        self.uploop_gate_mlp = nn.ParameterList(
            [
                nn.Parameter(torch.full(gate_shape, config.gate_init_value, dtype=torch.float32, device=gate_device))
                for _ in range(num_extra_loops)
            ]
        )

    def _get_gate_idx(self, loop_r: int) -> int:
        # loop_r >= 2 -> index 0..max_trained_r-2; extrapolate r > max_trained_r using last trained gate
        return min(loop_r - 2, len(self.uploop_gate_attn) - 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        cache: Any | None = None,
        ple_input_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        r_total = self.active_r
        loop_exclusive = bool(self.uploop_config.lora_only_on_loops)

        # Fast path for R = 1: invoke untouched wrapped layer directly (guaranteed 0-ULP parity!)
        if r_total <= 1:
            if getattr(self.layer, "gradient_checkpointing", False):
                self.layer.gradient_checkpointing = False
            if loop_exclusive:
                with _layer_lora_disabled(self.layer):
                    return self.layer(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=attention_mask,
                        conv_mask=conv_mask,
                        cache=cache,
                        ple_input_ids=ple_input_ids,
                        **kwargs,
                    )
            return self.layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                conv_mask=conv_mask,
                cache=cache,
                ple_input_ids=ple_input_ids,
                **kwargs,
            )

        helpers = self._helpers_provider()
        layer = self.layer

        # ---- Loop r = 1: standard Qwen4 full-attention + MoE, capturing KV & QSA mask ----
        # When `lora_only_on_loops=True`, LoRA is bypassed on r=1 so r=1 produces exact untouched
        # Qwen4 hidden states and 1x KV cache, while ALL 25.4M LoRA params engage ONLY on r >= 2!
        if loop_exclusive:
            with _layer_lora_disabled(layer):
                mixed_attn_in, hyper_input, injection_weights = layer.attn_hyper_connection(hidden_states)
                (
                    attn_out,
                    cached_k,
                    cached_v,
                    cached_topk,
                    cached_sparse_mask,
                    cached_compressed_k,
                ) = _attention_r1_with_cache_capture(
                    layer.self_attn,
                    mixed_attn_in,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    cache=cache,
                    capture_compressed_k=self.uploop_config.recompute_indexer_q,
                    helpers=helpers,
                    **kwargs,
                )
                injection = attn_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
                hidden_states = hyper_input + injection.flatten(-2)

                mixed_mlp_in, hyper_input, injection_weights = layer.mlp_hyper_connection(hidden_states)
                mlp_out = layer.mlp(mixed_mlp_in)
                injection = mlp_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
                hidden_states = hyper_input + injection.flatten(-2)
        else:
            mixed_attn_in, hyper_input, injection_weights = layer.attn_hyper_connection(hidden_states)
            (
                attn_out,
                cached_k,
                cached_v,
                cached_topk,
                cached_sparse_mask,
                cached_compressed_k,
            ) = _attention_r1_with_cache_capture(
                layer.self_attn,
                mixed_attn_in,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                capture_compressed_k=self.uploop_config.recompute_indexer_q,
                helpers=helpers,
                **kwargs,
            )
            injection = attn_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
            hidden_states = hyper_input + injection.flatten(-2)

            mixed_mlp_in, hyper_input, injection_weights = layer.mlp_hyper_connection(hidden_states)
            mlp_out = layer.mlp(mixed_mlp_in)
            injection = mlp_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
            hidden_states = hyper_input + injection.flatten(-2)

        # ---- Loops r = 2..R: gated refinement with strict 1x shared KV cache ----
        gate_type = self.uploop_config.gate_type
        loop_mlp = self.uploop_config.loop_mlp
        recompute_q = self.uploop_config.recompute_indexer_q

        for loop_r in range(2, r_total + 1):
            if self.detach_prev_loops and self.training:
                # LoopUS Random Deep Supervision: truncate gradient flow across earlier loops
                hidden_states = hidden_states.detach()

            g_idx = self._get_gate_idx(loop_r)

            # Gated Attention refinement (reuses r=1 KV cache with zero cache mutation)
            mixed_attn_in, hyper_input, injection_weights = layer.attn_hyper_connection(hidden_states)
            attn_out_r = _attention_loop_reuse(
                layer.self_attn,
                mixed_attn_in,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cached_key_states=cached_k,
                cached_value_states=cached_v,
                cached_topk_indices=cached_topk,
                cached_sparse_mask=cached_sparse_mask,
                cached_compressed_k=cached_compressed_k,
                recompute_indexer_q=recompute_q,
                helpers=helpers,
                **kwargs,
            )
            gate_attn = _eval_gate(self.uploop_gate_attn[g_idx], gate_type).to(dtype=hidden_states.dtype)
            injection = (attn_out_r.unsqueeze(-2) * injection_weights.unsqueeze(-1)) * gate_attn
            hidden_states = hyper_input + injection.flatten(-2)

            if loop_mlp:
                # Gated MoE MLP refinement (allows fresh top-8 routing from refined hidden state!)
                mixed_mlp_in, hyper_input, injection_weights = layer.mlp_hyper_connection(hidden_states)
                mlp_out_r = layer.mlp(mixed_mlp_in)
                gate_mlp = _eval_gate(self.uploop_gate_mlp[g_idx], gate_type).to(dtype=hidden_states.dtype)
                injection = (mlp_out_r.unsqueeze(-2) * injection_weights.unsqueeze(-1)) * gate_mlp
                hidden_states = hyper_input + injection.flatten(-2)

        return hidden_states


# ---------------------------------------------------------------------------
# Model introspection, loading, wrapping, PEFT LoRA, parity & checkpoint I/O
# ---------------------------------------------------------------------------


def get_text_model(model: nn.Module) -> nn.Module:
    """Resolve `Qwen4MoeTextModel` across ConditionalGeneration, CausalLM, or PeftModel wrappers."""
    cur = model
    # Unwrap PeftModel / LoraModel
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    # Qwen4MoeForConditionalGeneration -> model.language_model
    if hasattr(cur, "model") and hasattr(cur.model, "language_model"):
        return cur.model.language_model
    # Qwen4MoeModel -> language_model
    if hasattr(cur, "language_model"):
        return cur.language_model
    # Qwen4MoeForCausalLM -> model (which has .layers)
    if hasattr(cur, "model") and hasattr(cur.model, "layers"):
        return cur.model
    # Already Qwen4MoeTextModel
    if hasattr(cur, "layers"):
        return cur
    raise AttributeError(f"Could not locate Qwen4MoeTextModel inside {type(model).__name__}.")


def get_looped_layers(model: nn.Module) -> list[UpLoopQwen4DecoderLayer]:
    text_model = get_text_model(model)
    return [layer for layer in text_model.layers if isinstance(layer, UpLoopQwen4DecoderLayer)]


def set_loop_depth(model: nn.Module, r: int) -> None:
    if r < 1:
        raise ValueError(f"Loop depth r must be >= 1, got {r}.")
    for layer in get_looped_layers(model):
        layer.active_r = int(r)


def set_detach_prev_loops(model: nn.Module, detach: bool) -> None:
    for layer in get_looped_layers(model):
        layer.detach_prev_loops = bool(detach)


@contextmanager
def loop_depth_context(model: nn.Module, r: int):
    layers = get_looped_layers(model)
    prev = [layer.active_r for layer in layers]
    try:
        for layer in layers:
            layer.active_r = int(r)
        yield
    finally:
        for layer, old_r in zip(layers, prev):
            layer.active_r = old_r


@contextmanager
def reference_policy_context(model: nn.Module):
    """
    Zero-VRAM untouched Qwen4-35B-A3B reference policy context!
    Temporarily disables PEFT LoRA adapters (if attached) AND forces R = 1.
    """
    has_peft = hasattr(model, "disable_adapter")
    with loop_depth_context(model, 1):
        if has_peft:
            with model.disable_adapter():
                yield
        else:
            yield


_SM80_FP8_COMPAT_INSTALLED: bool = False


def _dequantize_fp8_blockwise(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: list[int] | tuple[int, int] | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Dequantize `(..., N, K)` FP8 weights with per-block (or per-tensor) `weight_scale_inv`
    into `dtype` (e.g. `torch.bfloat16`). Pure PyTorch; works on any GPU (including A100 SM80) & CPU.
    """
    scale = weight_scale_inv.to(dtype)
    w = weight.to(dtype)
    if block_size is None:
        return w.mul_(scale)
    rows, cols = w.shape[-2:]
    bm, bn = int(block_size[0]), int(block_size[1])
    full, rem = divmod(cols, bn)
    scale = scale.repeat_interleave(bm, dim=-2)[..., :rows, :]
    w[..., : full * bn].unflatten(-1, (full, bn)).mul_(scale[..., :full, None])
    if rem:
        w[..., full * bn :].mul_(scale[..., full:])
    return w


def _grouped_mm_pure(
    x_2d: torch.Tensor,
    w_3d: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """
    Pure PyTorch grouped matmul fallback (`x_2d @ w_3d[i]` per active group).
    `x_2d`: `(S, K)`, `w_3d`: `(E, K, N)`, `offs`: `(E,)` int32 cumulative token offsets.
    """
    out = x_2d.new_zeros((x_2d.size(0), w_3d.size(2)))
    start = 0
    for i, end in enumerate(offs.tolist()):
        if end > start:
            torch.mm(x_2d[start:end], w_3d[i], out=out[start:end])
        start = end
    return out


def sm80_fp8_grouped_matmul(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offsets: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    block_size: list[int] | tuple[int, int] | None,
    grouped_mm_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    budget_bytes: int = 256 * 1024 * 1024,
) -> torch.Tensor:
    """
    SM80-safe FP8-storage / BF16-compute grouped matmul for MoE experts (`FP8Experts`).

    - Keeps all 256 experts stored in 1-byte `float8_e4m3fn` (~38.8 GB total VRAM for Qwen4-35B-A3B).
    - Slices ONLY active experts (`tokens_per_expert > 0`), skipping ~75-90% of weights during decode!
    - Dequantizes active experts in `<= budget_bytes` (default 256 MiB) transient chunks into `input.dtype`
      and dispatches to native BF16 `grouped_mm` (or cuBLAS `torch.mm` fallback) on A100 Tensor Cores.
    """
    x = input.contiguous()
    counts = tokens_per_expert.to(torch.int32)
    active_ids = (counts > 0).nonzero(as_tuple=False).squeeze(-1)
    n_active = int(active_ids.numel())
    if n_active == 0:
        return x.new_zeros((x.size(0), weight.size(1)))

    use_mm = grouped_mm_fn
    if use_mm is None or x.device.type != "cuda" or x.dtype != torch.bfloat16:
        use_mm = _grouped_mm_pure

    expert_bytes = max(1, int(weight[0].numel()) * x.element_size())
    chunk = max(1, int(budget_bytes) // expert_bytes)

    active_offs = torch.cumsum(counts.index_select(0, active_ids), dim=0, dtype=torch.int32)

    if n_active <= chunk:
        w = _dequantize_fp8_blockwise(
            weight.index_select(0, active_ids),
            weight_scale_inv.index_select(0, active_ids),
            block_size,
            x.dtype,
        )
        return use_mm(x, w.transpose(-2, -1), active_offs)

    ends = active_offs.tolist()
    output = x.new_zeros((x.size(0), weight.size(1)))
    for start in range(0, n_active, chunk):
        end = min(start + chunk, n_active)
        lo = ends[start - 1] if start > 0 else 0
        hi = ends[end - 1]
        if lo == hi:
            continue
        ids_chunk = active_ids[start:end]
        w = _dequantize_fp8_blockwise(
            weight.index_select(0, ids_chunk),
            weight_scale_inv.index_select(0, ids_chunk),
            block_size,
            x.dtype,
        )
        offs_chunk = active_offs[start:end] - lo
        output[lo:hi] = use_mm(x[lo:hi], w.transpose(-2, -1), offs_chunk)
        del w
    return output


def _needs_sm80_fp8_fallback() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return (major < 8) or (major == 8 and minor < 9)


def install_sm80_fp8_compat(budget_bytes: int = 256 * 1024 * 1024) -> bool:
    """
    Enable 1-byte FP8 weight storage (~38.8 GB VRAM instead of ~72 GB BF16 OOM!) with
    chunked on-the-fly BF16 Tensor Core compute on pre-Ada CUDA GPUs (e.g. A100 80 GB SM80).

    No-op on GPUs with native FP8 support (compute capability >= 8.9: L4/4090/H100/Blackwell).
    Returns True if the SM80 compatibility layer was activated.
    """
    global _SM80_FP8_COMPAT_INSTALLED
    if not _needs_sm80_fp8_fallback():
        return False
    if _SM80_FP8_COMPAT_INSTALLED:
        return True

    import transformers.integrations.finegrained_fp8 as fg_fp8
    import transformers.integrations.moe as moe_mod
    import transformers.quantizers.quantizer_finegrained_fp8 as q_fp8

    major, minor = torch.cuda.get_device_capability()

    # 1. Prevent FineGrainedFP8HfQuantizer from silently setting dequantize=True (which explodes 38.8 GB -> 72 GB!)
    orig_validate_env = q_fp8.FineGrainedFP8HfQuantizer.validate_environment

    def _validate_env_sm80(self, *args, **kwargs):
        if getattr(self, "pre_quantized", False) and torch.cuda.is_available():
            cc_maj, cc_min = torch.cuda.get_device_capability()
            if (cc_maj < 8) or (cc_maj == 8 and cc_min < 9):
                return
        return orig_validate_env(self, *args, **kwargs)

    q_fp8.FineGrainedFP8HfQuantizer.validate_environment = _validate_env_sm80

    # 2. 1-ms CUDA self-test of transformers._grouped_mm on this exact PyTorch/SM80 build
    #    (checks BOTH NT forward and NN backward shapes, including zero-token experts in offs!)
    grouped_mm_ok = False
    try:
        dev = torch.device("cuda:0")
        test_x = torch.randn(6, 256, device=dev, dtype=torch.bfloat16)
        test_w = torch.randn(4, 128, 256, device=dev, dtype=torch.bfloat16) * 0.05
        test_g = torch.randn(6, 128, device=dev, dtype=torch.bfloat16)
        test_offs = torch.tensor([0, 2, 2, 6], device=dev, dtype=torch.int32)
        fwd_fast = moe_mod._grouped_mm(test_x, test_w.transpose(-2, -1), offs=test_offs)
        fwd_ref = _grouped_mm_pure(test_x, test_w.transpose(-2, -1), test_offs)
        bwd_fast = moe_mod._grouped_mm(test_g, test_w, offs=test_offs)
        bwd_ref = _grouped_mm_pure(test_g, test_w, test_offs)
        if (
            torch.isfinite(fwd_fast).all()
            and torch.isfinite(bwd_fast).all()
            and float((fwd_fast - fwd_ref).abs().max().item()) < 0.1
            and float((bwd_fast - bwd_ref).abs().max().item()) < 0.1
        ):
            grouped_mm_ok = True
    except Exception as exc:
        print(f"[uploop-sm80] Native _grouped_mm self-test declined ({exc}); using cuBLAS torch.mm fallback.")

    def _dispatch_grouped_mm(x_2d: torch.Tensor, w_3d: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        if grouped_mm_ok and x_2d.device.type == "cuda" and w_3d.dtype == torch.bfloat16:
            return moe_mod._grouped_mm(x_2d.to(w_3d.dtype), w_3d, offs=offs)
        return _grouped_mm_pure(x_2d.to(w_3d.dtype), w_3d, offs)

    # Always route FP8GroupedMatmulFunction.backward through our dtype/device-safe dispatcher
    fg_fp8._grouped_mm = lambda inp, wt, offs: _dispatch_grouped_mm(inp, wt, offs)

    # 3. Patch FP8 forward ops to chunked on-the-fly BF16 dequant + Tensor Core compute
    def _sm80_fp8_linear(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        block_size: list[int] | None = None,
        bias: torch.Tensor | None = None,
        activation_scale: torch.Tensor | None = None,
        allow_deepgemm: bool = True,
    ) -> torch.Tensor:
        w = _dequantize_fp8_blockwise(weight, weight_scale_inv, block_size, input.dtype)
        return F.linear(input, w, bias)

    def _sm80_fp8_grouped_matmul(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        offsets: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        block_size: list[int] | None,
    ) -> torch.Tensor:
        return sm80_fp8_grouped_matmul(
            input=input,
            weight=weight,
            weight_scale_inv=weight_scale_inv,
            offsets=offsets,
            tokens_per_expert=tokens_per_expert,
            block_size=block_size,
            grouped_mm_fn=_dispatch_grouped_mm,
            budget_bytes=budget_bytes,
        )

    fg_fp8.fp8_linear = _sm80_fp8_linear
    fg_fp8.fp8_grouped_matmul = _sm80_fp8_grouped_matmul
    fg_fp8.FP8GroupedMatmulFunction.dequant_budget_bytes = budget_bytes

    # Route any non-grouped FP8 experts implementation safely to grouped_mm on SM80
    for key in ("batched_mm", "deepgemm", "deepgemm_megamoe"):
        if key in fg_fp8.ALL_FP8_EXPERTS_FUNCTIONS._global_mapping:
            fg_fp8.ALL_FP8_EXPERTS_FUNCTIONS._global_mapping[key] = fg_fp8.fp8_grouped_mm_experts_forward

    _SM80_FP8_COMPAT_INSTALLED = True
    backend_str = "native BF16 _grouped_mm" if grouped_mm_ok else "cuBLAS BF16 torch.mm fallback"
    print(
        f"[uploop-sm80] Activated SM{major}{minor} FP8-storage + BF16-compute mode "
        f"(backend={backend_str}, chunk_budget={budget_bytes // (1024 * 1024)} MiB) — "
        "keeps 35B MoE in ~38.8 GB VRAM on 80 GB A100!"
    )
    return True


def load_qwen4_fp8(
    model_id: str = "Qwen/Qwen4-35B-A3B-FP8",
    offload_visual_to_cpu: bool = False,
    attn_implementation: str = "sdpa",
    use_kernels: bool = False,
) -> tuple[nn.Module, Any]:
    """
    Load Qwen4-35B-A3B-FP8 cleanly on 1x 80GB+ GPU (A100 80GB / H100 80GB / RTX PRO 6000 96GB).

    - Uses `attn_implementation="sdpa"` (upstream Qwen4 sets `_supports_flash_attn = False`).
    - On A100 SM80 (`compute_capability < 8.9`), automatically installs `install_sm80_fp8_compat()`
      so experts remain in 1-byte FP8 (~38.8 GB VRAM instead of exploding to ~72 GB BF16 OOM!)
      with fast chunked active-expert BF16 Tensor Core compute.
    - Defaults `use_kernels=False` to avoid `kernels-community/fla` Triton version mismatches
      while keeping `FineGrainedFP8` kernels active on SM89+ GPUs.
    - Upstream `_no_placement_params` keeps the 20.5B FP8 N-gram PLE table on CPU RAM (~21 GB)
      automatically so the 35B MoE backbone occupies ~38.8 GB VRAM.
    - Loads the official Qwen4 `tiktoken`-based tokenizer (`trust_remote_code=True`).
    """
    from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sm80_active = install_sm80_fp8_compat()

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    max_memory: dict[Any, str] | None = None
    if torch.cuda.is_available():
        total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        gpu_cap = max(16, int(total_gib - 8))
        max_memory = {0: f"{gpu_cap}GiB", "cpu": "140GiB"}

    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        model_id,
        device_map="auto",
        max_memory=max_memory,
        dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
        use_kernels=use_kernels,
    )

    text_model = get_text_model(model)

    # On SM80 FP8-storage mode, force fast chunked active-expert `grouped_mm` dispatch
    if sm80_active:
        if hasattr(model, "set_experts_implementation"):
            try:
                model.set_experts_implementation("grouped_mm")
            except Exception:
                pass
        model.config._experts_implementation = "grouped_mm"
        text_model.config._experts_implementation = "grouped_mm"

    # Confirm PLE N-gram table stayed off GPU; move to CPU explicitly if somehow placed on CUDA
    for idx, layer in enumerate(text_model.layers):
        ple = getattr(layer, "ple", None)
        if ple is not None:
            ngram_emb = ple.ple_embedding.ngram_embedding
            if ngram_emb.weight.device.type == "cuda":
                ngram_emb.to("cpu")
                print(f"[load_qwen4_fp8] Moved layer {idx} PLE N-gram embedding to CPU RAM to save VRAM.")

    # Offload unused vision encoder to CPU RAM if explicitly requested
    if offload_visual_to_cpu and hasattr(model, "model") and hasattr(model.model, "visual"):
        model.model.visual.to("cpu")
        for p in model.model.visual.parameters():
            p.requires_grad_(False)

    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        alloc_gb = torch.cuda.memory_allocated() / 1e9
        resv_gb = torch.cuda.memory_reserved() / 1e9
        exp0 = getattr(getattr(text_model.layers[0], "mlp", None), "experts", None)
        exp_w = getattr(exp0, "gate_up_proj", None) if exp0 is not None else None
        exp_dtype = str(exp_w.dtype) if exp_w is not None else "unknown"
        exp_impl = getattr(text_model.config, "_experts_implementation", "default")
        print(
            f"[load_qwen4_fp8] Loaded {model_id} | experts={exp_dtype} ({exp_impl}) "
            f"| CUDA allocated: {alloc_gb:.2f} GB, reserved: {resv_gb:.2f} GB"
        )

    return model, tokenizer


def apply_uploop(
    model: nn.Module,
    config: UpLoopConfig,
    helpers_provider: Callable[[], tuple[Any, ...]] | None = None,
) -> nn.Module:
    """Wrap the selected full-attention decoder layers with `UpLoopQwen4DecoderLayer`."""
    text_model = get_text_model(model)
    text_cfg = text_model.config
    hc_count = int(getattr(text_cfg, "hc_count", 4))
    hidden_size = int(text_cfg.hidden_size)

    wrapped_indices: list[int] = []
    for idx in config.loop_layers:
        layer = text_model.layers[idx]
        if isinstance(layer, UpLoopQwen4DecoderLayer):
            raise RuntimeError(f"Layer {idx} is already wrapped with UpLoopQwen4DecoderLayer.")
        text_model.layers[idx] = UpLoopQwen4DecoderLayer(
            layer=layer,
            layer_idx=idx,
            config=config,
            hc_count=hc_count,
            hidden_size=hidden_size,
            helpers_provider=helpers_provider,
        )
        wrapped_indices.append(idx)

    model.uploop_config = config
    total_gate_params = sum(
        p.numel()
        for lyr in get_looped_layers(model)
        for p in list(lyr.uploop_gate_attn) + list(lyr.uploop_gate_mlp)
    )
    print(
        f"[apply_uploop] Wrapped {len(wrapped_indices)} full-attention layers {wrapped_indices} "
        f"| max_trained_r={config.max_trained_r} | gate_params={total_gate_params:,}"
    )
    return model


def _build_lora_target_regex(loop_layers: Iterable[int], cfg: UpLoopConfig) -> str:
    """Match ONLY BF16 linear projections inside the looped full-attention layers (never DeltaNet/FP8 experts)."""
    layer_pattern = "|".join(str(i) for i in sorted(set(loop_layers)))
    submodules = [
        r"self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    ]
    if cfg.lora_include_hyper_connections:
        submodules.append(
            r"(attn_hyper_connection|mlp_hyper_connection)\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight)"
        )
    if cfg.lora_include_shared_expert:
        submodules.append(r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj)")
    sub_pattern = "|".join(submodules)
    return rf".*\.layers\.({layer_pattern})\.layer\.({sub_pattern})$"


def attach_uploop_lora(model: nn.Module, config: UpLoopConfig) -> nn.Module:
    """
    Attach surgical BF16 LoRA ONLY to the looped full-attention layers, leaving all
    30 Gated DeltaNet layers, all 256 FP8 routed experts, and the 20.5B PLE table frozen.
    Explicitly keeps UpLoop gate parameters trainable in float32.
    """
    from peft import LoraConfig, get_peft_model

    if not get_looped_layers(model):
        raise RuntimeError("Call `apply_uploop(model, config)` before `attach_uploop_lora(model, config)`.")

    # Freeze base parameters first
    for p in model.parameters():
        p.requires_grad_(False)

    target_regex = _build_lora_target_regex(config.loop_layers, config)
    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        target_modules=target_regex,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.uploop_config = config

    # Re-enable gradients strictly on UpLoop gate parameters
    gate_count = 0
    for lyr in get_looped_layers(model):
        for p in list(lyr.uploop_gate_attn) + list(lyr.uploop_gate_mlp):
            p.requires_grad_(True)
            gate_count += p.numel()

    lora_count = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "uploop_gate" not in n)
    print(
        f"[attach_uploop_lora] Trainable params -> LoRA: {lora_count:,} | UpLoop gates: {gate_count:,} "
        f"| Total trainable: {lora_count + gate_count:,}"
    )
    return model


def get_gate_stats(model: nn.Module) -> dict[str, Any]:
    """Return per-layer and global statistics of UpLoop gate magnitudes `|tanh(s)|`."""
    per_layer: dict[str, dict[str, float]] = {}
    all_attn_vals: list[torch.Tensor] = []
    all_mlp_vals: list[torch.Tensor] = []

    for lyr in get_looped_layers(model):
        gtype = lyr.uploop_config.gate_type
        layer_stats: dict[str, float] = {}
        for idx, p in enumerate(lyr.uploop_gate_attn):
            r = idx + 2
            g = _eval_gate(p.detach().float(), gtype)
            all_attn_vals.append(g.abs().flatten())
            layer_stats[f"r{r}_attn_abs_mean"] = float(g.abs().mean().item())
            layer_stats[f"r{r}_attn_abs_max"] = float(g.abs().max().item())
        for idx, p in enumerate(lyr.uploop_gate_mlp):
            r = idx + 2
            g = _eval_gate(p.detach().float(), gtype)
            all_mlp_vals.append(g.abs().flatten())
            layer_stats[f"r{r}_mlp_abs_mean"] = float(g.abs().mean().item())
            layer_stats[f"r{r}_mlp_abs_max"] = float(g.abs().max().item())
        per_layer[str(lyr.layer_idx)] = layer_stats

    attn_cat = torch.cat(all_attn_vals) if all_attn_vals else torch.zeros(1)
    mlp_cat = torch.cat(all_mlp_vals) if all_mlp_vals else torch.zeros(1)
    return {
        "global_attn_abs_mean": float(attn_cat.mean().item()),
        "global_attn_abs_max": float(attn_cat.max().item()),
        "global_mlp_abs_mean": float(mlp_cat.mean().item()),
        "global_mlp_abs_max": float(mlp_cat.max().item()),
        "per_layer": per_layer,
    }


def save_uploop_checkpoint(
    model: nn.Module,
    save_dir: str | os.PathLike[str],
    extra_state: dict[str, Any] | None = None,
) -> Path:
    """
    Save ONLY the lightweight UpLoop gates + LoRA adapters + config + optional metadata.
    Typical size: ~60-180 MB (safe & fast on Google Drive!).
    """
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg: UpLoopConfig = getattr(model, "uploop_config")
    (out / "uploop_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    gates_state: dict[str, torch.Tensor] = {}
    for lyr in get_looped_layers(model):
        for i, p in enumerate(lyr.uploop_gate_attn):
            gates_state[f"layer_{lyr.layer_idx}.gate_attn.{i}"] = p.detach().cpu()
        for i, p in enumerate(lyr.uploop_gate_mlp):
            gates_state[f"layer_{lyr.layer_idx}.gate_mlp.{i}"] = p.detach().cpu()
    torch.save(gates_state, out / "uploop_gates.pt")

    if hasattr(model, "save_pretrained") and hasattr(model, "peft_config"):
        model.save_pretrained(str(out / "lora_adapter"))

    if extra_state is not None:
        (out / "meta.json").write_text(json.dumps(extra_state, indent=2), encoding="utf-8")

    return out


def load_uploop_checkpoint(
    model: nn.Module,
    load_dir: str | os.PathLike[str],
    strict_gates: bool = True,
) -> dict[str, Any]:
    """
    Load UpLoop gates (and LoRA adapter weights if present) into a model that already has
    `apply_uploop` (and `attach_uploop_lora` if using LoRA) applied.
    """
    src = Path(load_dir)
    gates_state = torch.load(src / "uploop_gates.pt", map_location="cpu", weights_only=True)

    loaded_keys = set()
    for lyr in get_looped_layers(model):
        for i, p in enumerate(lyr.uploop_gate_attn):
            k = f"layer_{lyr.layer_idx}.gate_attn.{i}"
            if k in gates_state:
                with torch.no_grad():
                    p.copy_(gates_state[k].to(device=p.device, dtype=p.dtype))
                loaded_keys.add(k)
            elif strict_gates:
                raise KeyError(f"Missing gate tensor {k} in {src / 'uploop_gates.pt'}")
        for i, p in enumerate(lyr.uploop_gate_mlp):
            k = f"layer_{lyr.layer_idx}.gate_mlp.{i}"
            if k in gates_state:
                with torch.no_grad():
                    p.copy_(gates_state[k].to(device=p.device, dtype=p.dtype))
                loaded_keys.add(k)
            elif strict_gates:
                raise KeyError(f"Missing gate tensor {k} in {src / 'uploop_gates.pt'}")

    lora_dir = src / "lora_adapter"
    if lora_dir.exists() and hasattr(model, "load_adapter"):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file as load_safetensors

        st_path = lora_dir / "adapter_model.safetensors"
        bin_path = lora_dir / "adapter_model.bin"
        if st_path.exists():
            adapter_weights = load_safetensors(str(st_path))
        elif bin_path.exists():
            adapter_weights = torch.load(bin_path, map_location="cpu", weights_only=True)
        else:
            adapter_weights = None
        if adapter_weights is not None:
            set_peft_model_state_dict(model, adapter_weights)

    meta: dict[str, Any] = {}
    if (src / "meta.json").exists():
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    return meta


@torch.no_grad()
def verify_step0_parity(
    model: nn.Module,
    tokenizer: Any,
    prompt: str = "Solve step by step: what is the sum of the first 20 prime numbers?",
    test_nonzero_cache_parity: bool = True,
) -> dict[str, Any]:
    """
    Run strict mathematical sanity checks BEFORE spending real training compute units:
      1. Step-0 0-ULP parity between baseline (R=1, adapters off) and UpLoop(R=1, 2, 3).
      2. Strict 1x KV cache length check under autoregressive decode at R=3.
      3. Exact train-vs-cached-decode parity at R=3 with temporarily perturbed non-zero gates
         (guarantees no train/inference KV or QSA indexer mismatch!).
    """
    model.eval()
    device = next(
        (p.device for p in get_text_model(model).embed_tokens.parameters() if p.device.type != "meta"),
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )

    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids)).to(device)

    # 1. Baseline untouched logits
    with reference_policy_context(model):
        base_logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits.float()

    report: dict[str, Any] = {"seq_len": int(input_ids.shape[1]), "step0_max_abs_diff": {}}
    for r in (1, 2, 3):
        with loop_depth_context(model, r):
            logits_r = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits.float()
        diff = float((logits_r - base_logits).abs().max().item())
        report["step0_max_abs_diff"][f"R={r}"] = diff

    # 2 & 3. Perturb gates temporarily to non-zero, test cached prefill + 1-token decode vs full uncached forward at R=3
    if test_nonzero_cache_parity:
        looped = get_looped_layers(model)
        saved_gates = [
            ([p.detach().clone() for p in lyr.uploop_gate_attn], [p.detach().clone() for p in lyr.uploop_gate_mlp])
            for lyr in looped
        ]
        try:
            gen = torch.Generator(device="cpu").manual_seed(42)
            for lyr in looped:
                for p in list(lyr.uploop_gate_attn) + list(lyr.uploop_gate_mlp):
                    noise = torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.device) * 0.15
                    p.copy_(noise)

            # Split sequence into prefix (T-1) + last token (1)
            prefix_ids = input_ids[:, :-1]
            last_id = input_ids[:, -1:]
            full_len = int(input_ids.shape[1])

            with loop_depth_context(model, 3):
                # Uncached full pass
                uncached_out = model(input_ids=input_ids, use_cache=False).logits[:, -1, :].float()

                # Cached prefill on prefix, then 1-token cached decode on last_id
                prefill_out = model(input_ids=prefix_ids, use_cache=True)
                cache = getattr(prefill_out, "cache", None) or getattr(prefill_out, "past_key_values", None)
                prefill_kv_len = int(cache.get_seq_length())

                decode_out = model(input_ids=last_id, cache=cache, use_cache=True)
                cached_logits = decode_out.logits[:, -1, :].float()
                final_cache = getattr(decode_out, "cache", None) or getattr(decode_out, "past_key_values", None)
                final_kv_len = int(final_cache.get_seq_length())

            cache_diff = float((cached_logits - uncached_out).abs().max().item())
            report["nonzero_gate_R3_cache_vs_uncached_max_abs_diff"] = cache_diff
            report["kv_cache_len_after_prefill"] = prefill_kv_len
            report["kv_cache_len_after_decode"] = final_kv_len
            report["kv_cache_is_strict_1x"] = (prefill_kv_len == full_len - 1) and (final_kv_len == full_len)
        finally:
            for lyr, (a_saved, m_saved) in zip(looped, saved_gates):
                for p, s in zip(lyr.uploop_gate_attn, a_saved):
                    p.copy_(s)
                for p, s in zip(lyr.uploop_gate_mlp, m_saved):
                    p.copy_(s)

    report["step0_parity_passed"] = all(v == 0.0 for v in report["step0_max_abs_diff"].values())
    return report
