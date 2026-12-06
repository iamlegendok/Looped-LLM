"""
Stage 4 Exporter: Convert a Track B v2 Loop-Exclusive UpLoop checkpoint
(`uploop_config.json`, `uploop_gates.pt`, `lora_adapter/adapter_model.safetensors`)
into a compact, self-contained GGUF v3 sidecar file (`qwen4_uploop_v2.gguf`, ~48 MB).

Zero external `gguf` dependency — writes spec-compliant GGUF v3 (32-byte aligned) directly!
  - Pre-evaluates `tanh(gate)` in FP32 so `llama.cpp` only needs a single `ggml_mul` per branch.
  - Pre-multiplies `lora_B` by `lora_alpha / lora_r` and saves active LoRA A/B in FP16.
  - Drops `k_proj` / `v_proj` LoRA pairs when `lora_only_on_loops=True` (strictly unused on r >= 2
    because loop r >= 2 reuses r=1's exact KV cache!).
  - Preserves exact row-major C-order so PyTorch `(out, in)` == ggml `(ne0=in, ne1=out)` with
    ZERO transposes required in `ggml_mul_mat(lora_b, ggml_mul_mat(lora_a, x))`.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

# GGUF v3 constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

# Exact mapping from HF/PEFT submodule suffix inside `layers.{L}.layer.*` -> clean gguf tensor key
SUBMODULE_TO_GGUF: dict[str, str] = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "attn_hyper_connection.input_mix_weight_down": "attn_hc_down",
    "attn_hyper_connection.input_mix_weight_up": "attn_hc_up",
    "attn_hyper_connection.block_inject_weight": "attn_hc_inject",
    "mlp_hyper_connection.input_mix_weight_down": "mlp_hc_down",
    "mlp_hyper_connection.input_mix_weight_up": "mlp_hc_up",
    "mlp_hyper_connection.block_inject_weight": "mlp_hc_inject",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
}


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, val: Any) -> bytes:
    out = _pack_str(key)
    if isinstance(val, bool):
        return out + struct.pack("<IB", GGUF_TYPE_BOOL, 1 if val else 0)
    if isinstance(val, int):
        return out + struct.pack("<II", GGUF_TYPE_UINT32, val)
    if isinstance(val, float):
        return out + struct.pack("<If", GGUF_TYPE_FLOAT32, val)
    if isinstance(val, str):
        return out + struct.pack("<I", GGUF_TYPE_STRING) + _pack_str(val)
    if isinstance(val, (list, tuple)):
        if all(isinstance(x, int) for x in val):
            body = b"".join(struct.pack("<I", int(x)) for x in val)
            return out + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_UINT32, len(val)) + body
        if all(isinstance(x, str) for x in val):
            body = b"".join(_pack_str(x) for x in val)
            return out + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(val)) + body
    raise TypeError(f"Unsupported GGUF metadata type for {key!r}: {type(val)}")


def write_gguf_v3(
    out_path: str | Path,
    metadata: dict[str, Any],
    tensors: list[tuple[str, np.ndarray, int]],
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> Path:
    """
    Write a valid GGUF v3 binary file.
    `tensors`: list of `(name, c_contiguous_numpy_array, ggml_type)`.
    Note: GGUF stores `ne0 = shape[-1], ne1 = shape[-2], ...` (reversed numpy shape).
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = dict(metadata)
    meta["general.alignment"] = int(alignment)

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(meta))
    for k, v in meta.items():
        header += _pack_kv(k, v)

    # Compute aligned tensor offsets relative to start of data section
    cur_offset = 0
    tensor_blobs: list[bytes] = []
    for name, arr, ggml_type in tensors:
        arr_c = np.ascontiguousarray(arr)
        blob = arr_c.tobytes()
        pad = (alignment - (cur_offset % alignment)) % alignment
        cur_offset += pad
        # GGUF dimensions are reversed from C-order numpy/PyTorch shape: ne[0] = inner dim
        ggml_dims = list(reversed(arr_c.shape))
        header += _pack_str(name)
        header += struct.pack("<I", len(ggml_dims))
        for d in ggml_dims:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", int(ggml_type), int(cur_offset))
        tensor_blobs.append((pad, blob))
        cur_offset += len(blob)

    header_pad = (alignment - (len(header) % alignment)) % alignment
    with out.open("wb") as fh:
        fh.write(header)
        if header_pad:
            fh.write(b"\x00" * header_pad)
        for pad, blob in tensor_blobs:
            if pad:
                fh.write(b"\x00" * pad)
            fh.write(blob)
    return out


def read_gguf_v3_summary(path: str | Path) -> dict[str, Any]:
    """Minimal pure-Python GGUF v3 reader to verify exported sidecars end-to-end."""
    data = Path(path).read_bytes()
    pos = 0
    magic = data[pos : pos + 4]
    pos += 4
    assert magic == GGUF_MAGIC, f"Bad magic: {magic!r}"
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", data, pos)
    pos += 20
    assert version == GGUF_VERSION

    def _read_str() -> str:
        nonlocal pos
        (ln,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        s = data[pos : pos + ln].decode("utf-8")
        pos += ln
        return s

    def _read_val(vtype: int) -> Any:
        nonlocal pos
        if vtype == GGUF_TYPE_BOOL:
            v = data[pos] != 0
            pos += 1
            return v
        if vtype == GGUF_TYPE_UINT32:
            (v,) = struct.unpack_from("<I", data, pos)
            pos += 4
            return v
        if vtype == GGUF_TYPE_FLOAT32:
            (v,) = struct.unpack_from("<f", data, pos)
            pos += 4
            return v
        if vtype == GGUF_TYPE_STRING:
            return _read_str()
        if vtype == GGUF_TYPE_ARRAY:
            etype, count = struct.unpack_from("<IQ", data, pos)
            pos += 12
            return [_read_val(etype) for _ in range(count)]
        raise ValueError(f"Unsupported GGUF type {vtype}")

    meta: dict[str, Any] = {}
    for _ in range(n_kv):
        k = _read_str()
        (vtype,) = struct.unpack_from("<I", data, pos)
        pos += 4
        meta[k] = _read_val(vtype)

    tensors: dict[str, dict[str, Any]] = {}
    for _ in range(n_tensors):
        name = _read_str()
        (ndims,) = struct.unpack_from("<I", data, pos)
        pos += 4
        dims = list(struct.unpack_from(f"<{ndims}Q", data, pos))
        pos += 8 * ndims
        gtype, offset = struct.unpack_from("<IQ", data, pos)
        pos += 12
        tensors[name] = {"ggml_dims": dims, "ggml_type": gtype, "offset": offset}

    align = int(meta.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
    data_start = pos + ((align - (pos % align)) % align)
    return {"version": version, "metadata": meta, "tensors": tensors, "data_start": data_start, "file_bytes": len(data)}


def _eval_gate_np(t: torch.Tensor, gate_type: str) -> np.ndarray:
    f = t.detach().float().cpu()
    if gate_type == "tanh_zero":
        return torch.tanh(f).numpy().astype(np.float32)
    if gate_type == "shifted_sigmoid":
        return (2.0 * torch.sigmoid(f) - 1.0).numpy().astype(np.float32)
    raise ValueError(f"Unsupported gate_type={gate_type!r}")


def export_uploop_checkpoint_to_gguf(
    checkpoint_dir: str | Path,
    out_path: str | Path,
    lora_dtype: str = "f16",
    drop_unused_kv_lora: bool = True,
) -> dict[str, Any]:
    """Convert a Track B checkpoint directory into a single GGUF v3 sidecar."""
    src = Path(checkpoint_dir)
    cfg = json.loads((src / "uploop_config.json").read_text(encoding="utf-8"))
    gates = torch.load(src / "uploop_gates.pt", map_location="cpu", weights_only=True)

    loop_layers = [int(x) for x in cfg["loop_layers"]]
    max_trained_r = int(cfg.get("max_trained_r", 3))
    gate_type = str(cfg.get("gate_type", "tanh_zero"))
    lora_only_on_loops = bool(cfg.get("lora_only_on_loops", False))
    lora_r = int(cfg.get("lora_r", 32))
    lora_alpha = float(cfg.get("lora_alpha", 64.0))
    lora_scale = lora_alpha / float(lora_r)

    tensors: list[tuple[str, np.ndarray, int]] = []

    # 1. Pack pre-evaluated UpLoop residual gates (FP32, exact 0.0 if untrained)
    hc_count = 4
    hidden_size = 2048
    for layer_idx in loop_layers:
        for i in range(max(1, max_trained_r - 1)):
            r_num = i + 2
            ka = f"layer_{layer_idx}.gate_attn.{i}"
            km = f"layer_{layer_idx}.gate_mlp.{i}"
            ga = _eval_gate_np(gates[ka], gate_type)
            gm = _eval_gate_np(gates[km], gate_type)
            hc_count, hidden_size = int(ga.shape[0]), int(ga.shape[1])
            tensors.append((f"blk.{layer_idx}.uploop_gate_attn.r{r_num}", ga, GGML_TYPE_F32))
            tensors.append((f"blk.{layer_idx}.uploop_gate_mlp.r{r_num}", gm, GGML_TYPE_F32))

    # 2. Pack Loop-Exclusive QSA LoRA weights (with alpha/r pre-baked into lora_b!)
    lora_dir = src / "lora_adapter"
    lora_pairs_exported = 0
    lora_pairs_skipped_kv = 0
    if lora_dir.exists():
        st_path = lora_dir / "adapter_model.safetensors"
        bin_path = lora_dir / "adapter_model.bin"
        if st_path.exists():
            from safetensors.torch import load_file

            sd = load_file(str(st_path))
        elif bin_path.exists():
            sd = torch.load(bin_path, map_location="cpu", weights_only=True)
        else:
            sd = {}

        # Group keys by (layer_idx, submodule)
        pat = re.compile(r"\.layers\.(\d+)\.layer\.(.+?)\.(lora_[AB])(?:\.[^.]+)?\.weight$")
        grouped: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        for k, v in sd.items():
            m = pat.search(k)
            if not m:
                continue
            lidx = int(m.group(1))
            sub = m.group(2)
            ab = m.group(3)
            grouped.setdefault((lidx, sub), {})[ab] = v

        np_dtype = np.float16 if lora_dtype == "f16" else np.float32
        ggml_t = GGML_TYPE_F16 if lora_dtype == "f16" else GGML_TYPE_F32

        for (lidx, sub), pair in sorted(grouped.items()):
            if lidx not in loop_layers:
                continue
            if drop_unused_kv_lora and lora_only_on_loops and sub in ("self_attn.k_proj", "self_attn.v_proj"):
                lora_pairs_skipped_kv += 1
                continue
            if sub not in SUBMODULE_TO_GGUF:
                raise KeyError(f"Unmapped LoRA submodule {sub!r} at layer {lidx}")
            gguf_sub = SUBMODULE_TO_GGUF[sub]
            a_t = pair["lora_A"].detach().float().cpu().numpy().astype(np_dtype)
            b_t = (pair["lora_B"].detach().float().cpu() * lora_scale).numpy().astype(np_dtype)
            tensors.append((f"blk.{lidx}.uploop.{gguf_sub}.lora_a", a_t, ggml_t))
            tensors.append((f"blk.{lidx}.uploop.{gguf_sub}.lora_b", b_t, ggml_t))
            lora_pairs_exported += 1

    metadata: dict[str, Any] = {
        "general.type": "uploop_adapter",
        "general.architecture": "qwen4moe",
        "general.name": "Qwen4-35B-A3B-TrackB-v2-UpLoop",
        "uploop.version": 2,
        "uploop.lora_only_on_loops": lora_only_on_loops,
        "uploop.max_trained_r": max_trained_r,
        "uploop.hc_count": hc_count,
        "uploop.hidden_size": hidden_size,
        "uploop.loop_layers": loop_layers,
        "uploop.gate_type": gate_type,
        "uploop.gate_pre_tanh": True,
        "uploop.lora_r": lora_r,
        "uploop.lora_alpha": float(lora_alpha),
        "uploop.lora_scale_prebaked": True,
        "uploop.kv_mode": "shared_r1_strict_1x",
    }

    written = write_gguf_v3(out_path, metadata, tensors)
    verify = read_gguf_v3_summary(written)
    summary = {
        "output_path": str(written),
        "file_mb": round(verify["file_bytes"] / (1024 * 1024), 2),
        "num_tensors": len(verify["tensors"]),
        "lora_pairs_exported": lora_pairs_exported,
        "lora_pairs_skipped_unused_kv": lora_pairs_skipped_kv,
        "loop_layers": loop_layers,
        "lora_only_on_loops": lora_only_on_loops,
    }
    print(f"[export_uploop_gguf] Wrote {written} ({summary['file_mb']} MB, {summary['num_tensors']} tensors)")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Track B UpLoop checkpoint to GGUF v3 sidecar")
    ap.add_argument("--checkpoint_dir", type=str, required=True, help="Path to checkpoint (e.g. v2_grpo_loop_exclusive/latest)")
    ap.add_argument("--out", type=str, required=True, help="Output .gguf sidecar path")
    ap.add_argument("--lora_dtype", choices=["f16", "f32"], default="f16")
    ap.add_argument("--keep_unused_kv_lora", action="store_true")
    args = ap.parse_args()
    export_uploop_checkpoint_to_gguf(
        checkpoint_dir=args.checkpoint_dir,
        out_path=args.out,
        lora_dtype=args.lora_dtype,
        drop_unused_kv_lora=not args.keep_unused_kv_lora,
    )


if __name__ == "__main__":
    main()
