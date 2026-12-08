"""
Zero-Cost Accuracy vs. Token Budget / Active-FLOPs / Wall-Clock Curve Slicer.

Reads already-saved `bench_llama_server.py` `*_samples.jsonl` files (e.g. Base R=1 high @ 32k
vs Looped R=2 v2/v4 high @ 32k) and computes:
  1. Exact cumulative solved count at hard token caps [512..32768] (0 GPU seconds — deterministic
     decoding is prefix-identical for any problem that hit EOS cleanly inside `cap`!).
  2. Equal-Compute (Active FLOPs) scaling curve (`eff_tok = gen_tokens * flops_mult`, where
     R=1 = 1.00x and R=2 = 1.25x for 10/40 looped layers with strict 1x KV cache).
  3. Equal-Wall-Clock scaling curve (`passed and wall_sec <= T`).
  4. Automatic empirical crossover position `K*` where R=2 stops outperforming Base, to feed
     directly into `--uploop-max-pos K*`!

Example:
  python3 scripts/slice_compute_curve.py \
      --runs Base:1.0:results/z840_bench/z840_base_R1_lcb_high_samples.jsonl \
             v2:1.25:results/z840_bench/z840_uploop_R2_lcb_high_samples.jsonl \
             v4:1.25:results/z840_bench_v4/z840_v4_R2_lcb_high_samples.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_TOKEN_CAPS = (512, 1024, 2048, 4096, 6144, 8192, 12288, 16384, 24576, 32768)
DEFAULT_WALL_CAPS = (15, 30, 60, 120, 180, 240, 360, 600)


def load_jsonl_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def slice_by_budget(
    rows: list[dict[str, Any]],
    caps: tuple[int, ...],
    key: str = "gen_tokens",
    multiplier: float = 1.0,
) -> list[tuple[int, int, float]]:
    """Return list of `(cap, n_solved_within_cap, acc_pct)`."""
    n = max(1, len(rows))
    out: list[tuple[int, int, float]] = []
    for cap in caps:
        hits = sum(
            1
            for r in rows
            if bool(r.get("passed")) and (float(r.get(key, 0)) * multiplier) <= float(cap)
        )
        out.append((cap, hits, 100.0 * hits / n))
    return out


def find_crossover_cap(
    base_curve: list[tuple[int, int, float]],
    loop_curve: list[tuple[int, int, float]],
) -> int | None:
    """Return the highest cap where loop >= base before falling behind (or None if never ahead)."""
    last_good: int | None = None
    for (cap, b_hits, _), (_, l_hits, _) in zip(base_curve, loop_curve):
        if l_hits >= b_hits and (l_hits > 0 or b_hits > 0):
            last_good = cap
    return last_good


def parse_run_spec(spec: str) -> tuple[str, float, Path]:
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Expected LABEL:FLOPS_MULT:PATH, got {spec!r}")
    return parts[0], float(parts[1]), Path(parts[2])


def main() -> None:
    ap = argparse.ArgumentParser(description="Slice saved benchmark JSONLs into compute-scaling curves")
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="List of LABEL:FLOPS_MULT:JSONL_PATH (first entry treated as Base reference)",
    )
    ap.add_argument(
        "--caps",
        nargs="+",
        type=int,
        default=list(DEFAULT_TOKEN_CAPS),
        help="Token / FLOP-equivalent caps to evaluate",
    )
    ap.add_argument("--item_ids", type=str, default=None, help="Optional newline-separated item_id filter (e.g. LCB Hard IDs)")
    args = ap.parse_args()

    filter_ids: set[str] | None = None
    if args.item_ids:
        filter_ids = {ln.strip() for ln in Path(args.item_ids).read_text(encoding="utf-8").splitlines() if ln.strip()}

    parsed: list[tuple[str, float, list[dict[str, Any]]]] = []
    for spec in args.runs:
        label, mult, p = parse_run_spec(spec)
        rows = load_jsonl_rows(p)
        if filter_ids is not None:
            rows = [r for r in rows if r.get("item_id") in filter_ids]
        parsed.append((label, mult, rows))

    caps = tuple(args.caps)
    n_ref = len(parsed[0][2])
    print(f"Loaded {len(parsed)} runs (n={n_ref} items in reference {parsed[0][0]!r})\n")

    # 1. Raw Token Budget Curve (exact deterministic cap truncation)
    print("=== 1. ACCURACY VS. RAW TOKEN CAP (exact deterministic truncation) ===")
    hdr = f"{'Token Cap':>10s} | " + " | ".join(f"{lbl:>15s}" for lbl, _, _ in parsed)
    print(hdr)
    print("-" * len(hdr))
    raw_curves = [slice_by_budget(rows, caps, key="gen_tokens", multiplier=1.0) for _, _, rows in parsed]
    for i, cap in enumerate(caps):
        cells = [f"{c[i][2]:5.1f}% ({c[i][1]:3d})" for c in raw_curves]
        print(f"{cap:10d} | " + " | ".join(f"{s:>15s}" for s in cells))

    # 2. Equal Active-FLOPs Curve (R=1 -> 1.00x, R=2 -> 1.25x)
    print("\n=== 2. ACCURACY VS. EQUAL ACTIVE FLOPs (Base-Equiv Tokens = tokens * flops_mult) ===")
    hdr2 = f"{'Eqv Toks':>10s} | " + " | ".join(f"{f'{lbl}({m:.2f}x)':>15s}" for lbl, m, _ in parsed)
    print(hdr2)
    print("-" * len(hdr2))
    flop_curves = [slice_by_budget(rows, caps, key="gen_tokens", multiplier=m) for _, m, rows in parsed]
    for i, cap in enumerate(caps):
        cells = [f"{c[i][2]:5.1f}% ({c[i][1]:3d})" for c in flop_curves]
        print(f"{cap:10d} | " + " | ".join(f"{s:>15s}" for s in cells))

    # 3. Equal Wall-Clock Curve (seconds per problem)
    print("\n=== 3. ACCURACY VS. EQUAL WALL-CLOCK TIME (seconds / problem) ===")
    hdr3 = f"{'Wall (s)':>10s} | " + " | ".join(f"{lbl:>15s}" for lbl, _, _ in parsed)
    print(hdr3)
    print("-" * len(hdr3))
    wall_curves = [slice_by_budget(rows, DEFAULT_WALL_CAPS, key="wall_sec", multiplier=1.0) for _, _, rows in parsed]
    for i, wcap in enumerate(DEFAULT_WALL_CAPS):
        cells = [f"{c[i][2]:5.1f}% ({c[i][1]:3d})" for c in wall_curves]
        print(f"{wcap:9d}s | " + " | ".join(f"{s:>15s}" for s in cells))

    # 4. Per-run stats + suggested `--uploop-max-pos K*` crossover
    print("\n=== 4. SUMMARY & SUGGESTED `--uploop-max-pos K*` ===")
    for idx, (lbl, m, rows) in enumerate(parsed):
        solved = [r for r in rows if r.get("passed")]
        avg_all = sum(r.get("gen_tokens", 0) for r in rows) / max(1, len(rows))
        avg_sol = sum(r.get("gen_tokens", 0) for r in solved) / max(1, len(solved))
        avg_sec = sum(r.get("wall_sec", 0.0) for r in rows) / max(1, len(rows))
        line = (
            f"  {lbl:10s} ({m:.2f}x): solved={len(solved):3d}/{len(rows)} ({100.0*len(solved)/max(1,len(rows)):5.1f}%) "
            f"| avg_tok={avg_all:7.1f} | solved_tok={avg_sol:7.1f} | avg_wall={avg_sec:6.1f}s"
        )
        if idx > 0:
            k_raw = find_crossover_cap(raw_curves[0], raw_curves[idx])
            k_flop = find_crossover_cap(flop_curves[0], flop_curves[idx])
            line += f" | crossover_tok={k_raw} | crossover_flops={k_flop}"
        print(line)


if __name__ == "__main__":
    main()
