"""Track B: Surgical UpLoop for Qwen4-35B-A3B (10 Full-Attention / QSA + MoE Layers)."""

from .uploop_qwen4 import (
    DEFAULT_FULL_ATTENTION_LAYERS,
    UpLoopConfig,
    UpLoopQwen4DecoderLayer,
    apply_uploop,
    attach_uploop_lora,
    get_gate_stats,
    get_looped_layers,
    get_text_model,
    load_qwen4_fp8,
    load_uploop_checkpoint,
    loop_depth_context,
    reference_policy_context,
    save_uploop_checkpoint,
    set_detach_prev_loops,
    set_loop_depth,
    verify_step0_parity,
)

__all__ = [
    "DEFAULT_FULL_ATTENTION_LAYERS",
    "UpLoopConfig",
    "UpLoopQwen4DecoderLayer",
    "apply_uploop",
    "attach_uploop_lora",
    "get_gate_stats",
    "get_looped_layers",
    "get_text_model",
    "load_qwen4_fp8",
    "load_uploop_checkpoint",
    "loop_depth_context",
    "reference_policy_context",
    "save_uploop_checkpoint",
    "set_detach_prev_loops",
    "set_loop_depth",
    "verify_step0_parity",
]
