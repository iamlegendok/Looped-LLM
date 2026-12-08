"""
Zero-Training GGUF v3 UpLoop Weight Soup (WiSE-FT / Linear Interpolation).

Blends 2+ Track B UpLoop GGUF v3 sidecars (~46.6 MB each) in pure Python + NumPy
(< 0.5 seconds on CPU, zero PyTorch/GPU required!):
  - Gates (`GGML_TYPE_F32`) are pre-tanh'd effective residual scales -> averaged in FP32.
  - LoRA A/B (`GGML_TYPE_F16`) share the same Stage-1 initialization & basin -> averaged in FP32,
    cast cleanly back to their exact original ggml dtype (`F16` / `F32`).
  - Verifies exact schema/shape/dtype match across all inputs, 0 NaN/Inf, SHA-256, and
    max-abs-diff vs each parent sidecar.

Example:
  python3 scripts/soup_uploop_gguf.py \
      --inputs exports/qwen4_uploop_v2.gguf exports/qwen4_uploop_v4.gguf \
      --weights 0.5 0.5 \
      --out exports/qwen4_uploop_soup_v2_v4_50_50.gguf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.export_uploop_gguf_sidecar import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    read_gguf_v3_summary,
    write_gguf_v3,
)

_GGML_TO_NP = {
    GGML_TYPE_F32: np.float32,
    GGML_TYPE_F16: np.float16,
}


def load_gguf_v3_tensors(path: str | Path) -> tuple[dict[str, Any], list[tuple[str, np.ndarray, int]]]:
    """Load metadata + all F32/F16 tensors in C-order numpy arrays from a GGUF v3 sidecar."""
    p = Path(path)
    summary = read_gguf_v3_summary(p)
    raw = p.read_bytes()
    data_start = int(summary["data_start"])

    loaded: list[tuple[str, np.ndarray, int]] = []
    for name, info in summary["tensors"].items():
        gtype = int(info["ggml_type"])
        if gtype not in _GGML_TO_NP:
            raise ValueError(f"Unsupported ggml_type={gtype} for tensor {name!r} in {p}")
        np_dt = _GGML_TO_NP[gtype]
        # GGUF dims are reversed from C-order shape (ne0 = innermost dim)
        c_shape = tuple(int(d) for d in reversed(info["ggml_dims"]))
        numel = int(np.prod(c_shape)) if c_shape else 1
        nbytes = numel * np.dtype(np_dt).itemsize
        off = data_start + int(info["offset"])
        arr = np.frombuffer(raw, dtype=np_dt, count=numel, offset=off).reshape(c_shape).copy()
        loaded.append((name, arr, gtype))
    return summary["metadata"], loaded


def soup_uploop_ggufs(
    input_paths: list[str | Path],
    weights: list[float],
    out_path: str | Path,
    name: str | None = None,
) -> dict[str, Any]:
    """Linearly interpolate 2+ UpLoop GGUF v3 sidecars into a verified output GGUF."""
    if len(input_paths) < 2:
        raise ValueError("Provide at least 2 input GGUF sidecars to soup.")
    if len(input_paths) != len(weights):
        raise ValueError(f"Mismatch: {len(input_paths)} inputs vs {len(weights)} weights.")
    w_sum = sum(float(w) for w in weights)
    if w_sum <= 0.0:
        raise ValueError(f"Weights must sum to > 0, got {weights}")
    norm_w = [float(w) / w_sum for w in weights]

    metas: list[dict[str, Any]] = []
    tensor_lists: list[list[tuple[str, np.ndarray, int]]] = []
    for ip in input_paths:
        m, tl = load_gguf_v3_tensors(ip)
        metas.append(m)
        tensor_lists.append(tl)

    ref_names = [t[0] for t in tensor_lists[0]]
    ref_maps = [{n: (arr, gt) for n, arr, gt in tl} for tl in tensor_lists]

    for idx in range(1, len(tensor_lists)):
        other_names = [t[0] for t in tensor_lists[idx]]
        if set(other_names) != set(ref_names):
            raise ValueError(f"Tensor name mismatch between {input_paths[0]} and {input_paths[idx]}")

    blended: list[tuple[str, np.ndarray, int]] = []
    max_diff_vs_parent = [0.0 for _ in input_paths]
    gate_abs_means: list[float] = []

    for tname in ref_names:
        ref_arr, ref_gt = ref_maps[0][tname]
        acc = np.zeros(ref_arr.shape, dtype=np.float32)
        for idx, w in enumerate(norm_w):
            arr, gt = ref_maps[idx][tname]
            if arr.shape != ref_arr.shape or gt != ref_gt:
                raise ValueError(
                    f"Shape/dtype mismatch for {tname!r}: {arr.shape}/{gt} vs {ref_arr.shape}/{ref_gt}"
                )
            arr_f32 = arr.astype(np.float32)
            if not np.isfinite(arr_f32).all():
                raise ValueError(f"Non-finite values in parent {input_paths[idx]} tensor {tname!r}")
            acc += float(w) * arr_f32

        if not np.isfinite(acc).all():
            raise ValueError(f"Non-finite values in souped tensor {tname!r}")

        out_dt = _GGML_TO_NP[ref_gt]
        out_arr = acc.astype(out_dt)
        blended.append((tname, out_arr, ref_gt))

        out_f32 = out_arr.astype(np.float32)
        for idx in range(len(input_paths)):
            diff = float(np.max(np.abs(out_f32 - ref_maps[idx][tname][0].astype(np.float32))))
            if diff > max_diff_vs_parent[idx]:
                max_diff_vs_parent[idx] = diff
        if "uploop_gate_" in tname:
            gate_abs_means.append(float(np.mean(np.abs(out_f32))))

    out_meta = dict(metas[0])
    recipe_parts = [f"{w:.3f}*{Path(p).name}" for p, w in zip(input_paths, norm_w)]
    out_meta["general.name"] = name or f"Qwen4-35B-A3B-UpLoop-Soup({'+'.join(recipe_parts)})"
    out_meta["uploop.soup_recipe"] = " + ".join(recipe_parts)

    written = write_gguf_v3(out_path, out_meta, blended)
    verify = read_gguf_v3_summary(written)
    sha16 = hashlib.sha256(written.read_bytes()).hexdigest()[:16]

    report = {
        "output_path": str(written),
        "recipe": out_meta["uploop.soup_recipe"],
        "file_mb": round(verify["file_bytes"] / (1024 * 1024), 2),
        "num_tensors": len(verify["tensors"]),
        "sha256_16": sha16,
        "nonfinite_tensors": 0,
        "gate_abs_mean": round(float(np.mean(gate_abs_means)), 6) if gate_abs_means else 0.0,
        "max_abs_diff_vs_parents": {
            Path(p).name: round(d, 6) for p, d in zip(input_paths, max_diff_vs_parent)
        },
    }
    print(f"[soup_uploop_gguf] Wrote {written} ({report['file_mb']} MB, {report['num_tensors']} tensors, sha256={sha16})")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Linearly soup 2+ UpLoop GGUF v3 sidecars (zero training!)")
    ap.add_argument("--inputs", nargs="+", required=True, help="Paths to parent .gguf sidecars")
    ap.add_argument("--weights", nargs="+", type=float, required=True, help="Blend weights (auto-normalized)")
    ap.add_argument("--out", type=str, required=True, help="Output souped .gguf path")
    ap.add_argument("--name", type=str, default=None, help="Optional GGUF general.name override")
    args = ap.parse_args()
    soup_uploop_ggufs(args.inputs, args.weights, args.out, name=args.name)


if __name__ == "__main__":
    main()
