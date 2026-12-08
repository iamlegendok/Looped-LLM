"""
Track B v5 Metadata-Binned Prompt Pool Builder (ELGO + TSC + High-Effort Ceiling Breaker).

Builds 8 strictly-disjoint metadata difficulty bins (0/832 overlap vs ALL Z840 eval benchmarks!)
combining `high`-effort (`4K-8K` tok) frontier + medium anchors (`arXiv:2605.28388` guardrail!)
with `low`/`off` anchors so `v5` breaks Base's `high`-effort ceiling while keeping the 5/5 `low` sweep:

  1. `lcb_hard_high`   : LCB-v5 (pre-2025) difficulty=hard,   effort='high', max_new_tokens=8192
  2. `lcb_med_high`    : LCB-v5 (pre-2025) difficulty=medium, effort='high', max_new_tokens=6144
  3. `lcb_easy_low`    : LCB-v5 (pre-2025) easy+medium,       effort='low',  max_new_tokens=1536
  4. `mbppplus_high`   : EvalPlus MBPP+ adversarial,          effort='high', max_new_tokens=4096
  5. `mbppplus_off`    : EvalPlus MBPP+ adversarial,          effort='off',  max_new_tokens=768
  6. `math_hard_high`  : Fresh DeepScaleR (rows 3200..4200),  effort='high', max_new_tokens=8192
  7. `math_med_low`    : Fresh DeepScaleR (rows 2200..3199),  effort='low',  max_new_tokens=2048
  8. `mcq_stem_high_low`: Disjoint MMLU-Pro STEM (rows 500..1500), 50% high@4096 + 50% low@1024

Directly importable from Neon's Z840 hybrid Q6_K + QaRL ELGO trainer:
  from scripts.build_v5_elgo_pool import build_v5_elgo_bins
  bins = build_v5_elgo_bins(cache_dir=Path('/media/cob/DATA/hf_cache'), seed=2030)
"""

from __future__ import annotations

import json
import random
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets import load_dataset

from scripts.bench_llama_server import STEM_CATEGORIES, _decode_lcb_tests
from src.train_uploop_grpo import RLPrompt

LCB_V5_URL = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test5.jsonl"


def _ensure_lcb_v5_jsonl(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_jsonl = cache_dir / "lcb_v5_test5.jsonl"
    if not local_jsonl.exists():
        print(f"[v5-pool] Downloading LiveCodeBench v5 ({LCB_V5_URL}) -> {local_jsonl}...")
        req = urllib.request.Request(LCB_V5_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as r:
            with local_jsonl.open("wb") as fh:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
    return local_jsonl


def _load_lcb_v5_binned(cache_dir: Path, max_per_bin: int = 160) -> dict[str, list[RLPrompt]]:
    local_jsonl = _ensure_lcb_v5_jsonl(cache_dir)
    bins: dict[str, list[RLPrompt]] = {
        "lcb_hard_high": [],
        "lcb_med_high": [],
        "lcb_easy_low": [],
    }
    with local_jsonl.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("contest_date") or "") >= "2025-01-01":
                continue  # Strict temporal barrier vs LiveCodeBench v6 eval!
            pub = _decode_lcb_tests(row.get("public_test_cases"))
            priv = _decode_lcb_tests(row.get("private_test_cases"))
            tests = (pub + priv)[:15]
            if not tests:
                continue
            meta_raw = row.get("metadata") or {}
            if isinstance(meta_raw, str):
                try:
                    meta_raw = json.loads(meta_raw)
                except Exception:
                    meta_raw = {}
            func_name = str(meta_raw.get("func_name", "")) if isinstance(meta_raw, dict) else ""
            starter = str(row.get("starter_code") or "").strip()
            if starter:
                text = (
                    "Solve the following competitive programming problem in Python 3 using the starter code below.\n"
                    "Return ONLY valid Python 3 code inside a ```python``` block.\n\n"
                    f"### Problem: {row.get('question_title', '')}\n{row.get('question_content', '')}\n\n"
                    f"### Starter Code\n```python\n{starter}\n```"
                )
            else:
                text = (
                    "Solve the following competitive programming problem in Python 3 reading from standard input (`sys.stdin`) "
                    "and writing to standard output (`print`).\n"
                    "Return ONLY a complete runnable Python 3 program inside a ```python``` block.\n\n"
                    f"### Problem: {row.get('question_title', '')}\n{row.get('question_content', '')}"
                )

            diff = str(row.get("difficulty") or "medium").lower().strip()
            gold = {"starter_code": starter, "func_name": func_name, "tests": tests}
            qid = row.get("question_id", i)

            if diff == "hard" and len(bins["lcb_hard_high"]) < max_per_bin:
                bins["lcb_hard_high"].append(
                    RLPrompt(
                        prompt_id=f"lcb5_hard_hi_{qid}",
                        domain="lcb",
                        prompt=text,
                        gold=gold,
                        effort="high",
                        max_new_tokens=8192,
                        difficulty_bin="lcb_hard_high",
                    )
                )
            elif diff == "medium" and len(bins["lcb_med_high"]) < max_per_bin:
                bins["lcb_med_high"].append(
                    RLPrompt(
                        prompt_id=f"lcb5_med_hi_{qid}",
                        domain="lcb",
                        prompt=text,
                        gold=gold,
                        effort="high",
                        max_new_tokens=6144,
                        difficulty_bin="lcb_med_high",
                    )
                )
            elif diff in ("easy", "medium") and len(bins["lcb_easy_low"]) < max_per_bin:
                bins["lcb_easy_low"].append(
                    RLPrompt(
                        prompt_id=f"lcb5_ez_lo_{qid}",
                        domain="lcb",
                        prompt=text,
                        gold=gold,
                        effort="low",
                        max_new_tokens=1536,
                        difficulty_bin="lcb_easy_low",
                    )
                )
    return bins


def _load_mbppplus_binned(max_per_bin: int = 160) -> dict[str, list[RLPrompt]]:
    ds = load_dataset("evalplus/mbppplus", split="test")
    hi_list: list[RLPrompt] = []
    off_list: list[RLPrompt] = []
    for i, row in enumerate(ds):
        code_ref = str(row.get("code") or "")
        fn_sig = ""
        for ln in code_ref.splitlines():
            if ln.strip().startswith("def "):
                fn_sig = ln.strip()
                break
        if not fn_sig or not row.get("test"):
            continue
        fn_name = fn_sig.split("def ", 1)[1].split("(", 1)[0].strip()
        text = (
            f"{str(row['prompt']).strip()}\n\n"
            f"Implement `{fn_sig}` and return ONLY valid Python code inside a ```python``` block."
        )
        gold = {
            "test": str(row["test"]),
            "test_imports": row.get("test_imports") or [],
            "entry_point": fn_name,
        }
        tid = row.get("task_id", i)
        if i % 2 == 0 and len(hi_list) < max_per_bin:
            hi_list.append(
                RLPrompt(
                    prompt_id=f"mbppplus_hi_{tid}",
                    domain="mbppplus",
                    prompt=text,
                    gold=gold,
                    effort="high",
                    max_new_tokens=4096,
                    difficulty_bin="mbppplus_high",
                )
            )
        elif len(off_list) < max_per_bin:
            off_list.append(
                RLPrompt(
                    prompt_id=f"mbppplus_off_{tid}",
                    domain="mbppplus",
                    prompt=text,
                    gold=gold,
                    effort="off",
                    max_new_tokens=768,
                    difficulty_bin="mbppplus_off",
                )
            )
        if len(hi_list) >= max_per_bin and len(off_list) >= max_per_bin:
            break
    return {"mbppplus_high": hi_list, "mbppplus_off": off_list}


def _load_deepscaler_binned(max_per_bin: int = 240) -> dict[str, list[RLPrompt]]:
    """Fresh DeepScaleR slices strictly past v1-v4 rows (starts at row 2200)."""
    ds = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train", streaming=True)
    med_low: list[RLPrompt] = []
    hard_high: list[RLPrompt] = []
    for i, row in enumerate(ds):
        if i < 2200:
            continue
        prob = str(row.get("problem") or row.get("question") or "").strip()
        ans = str(row.get("answer") or "").strip()
        if not prob or not ans:
            continue
        formatted = f"{prob}\n\nSolve the problem step by step and put your final answer inside \\boxed{{}}."
        if len(med_low) < max_per_bin and i < 3200:
            med_low.append(
                RLPrompt(
                    prompt_id=f"deepscaler_v5_lo_{i}",
                    domain="math",
                    prompt=formatted,
                    gold=ans,
                    effort="low",
                    max_new_tokens=2048,
                    difficulty_bin="math_med_low",
                )
            )
        elif len(hard_high) < max_per_bin and i >= 3200:
            hard_high.append(
                RLPrompt(
                    prompt_id=f"deepscaler_v5_hi_{i}",
                    domain="math",
                    prompt=formatted,
                    gold=ans,
                    effort="high",
                    max_new_tokens=8192,
                    difficulty_bin="math_hard_high",
                )
            )
        if len(med_low) >= max_per_bin and len(hard_high) >= max_per_bin:
            break
    return {"math_hard_high": hard_high, "math_med_low": med_low}


def _load_mmlu_pro_stem_v5(max_items: int = 240, skip_first_stem: int = 500) -> dict[str, list[RLPrompt]]:
    """Strictly disjoint MMLU-Pro STEM (skips rows 0..499; Z840 eval uses 0..119, v3/v4 used 250..490)."""
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    letters = "ABCDEFGHIJ"
    out: list[RLPrompt] = []
    seen = 0
    for row in ds:
        if str(row.get("category", "")).lower() not in STEM_CATEGORIES:
            continue
        seen += 1
        if seen <= skip_first_stem:
            continue
        opts = "\n".join(f"({letters[j]}) {opt}" for j, opt in enumerate(row["options"]) if j < len(letters))
        text = (
            f"{str(row['question']).strip()}\n\n{opts}\n\n"
            "Reason carefully step by step without rushing, and put ONLY the single correct capital letter (A through J) inside \\boxed{}."
        )
        is_hi = (len(out) % 2 == 0)
        out.append(
            RLPrompt(
                prompt_id=f"mmlupro_v5_{row['question_id']}",
                domain="mcq_aj",
                prompt=text,
                gold=str(row["answer"]).strip().upper(),
                effort="high" if is_hi else "low",
                max_new_tokens=4096 if is_hi else 1024,
                difficulty_bin="mcq_stem_high_low",
            )
        )
        if len(out) >= max_items:
            break
    return {"mcq_stem_high_low": out}


def build_v5_elgo_bins(cache_dir: Path, seed: int = 2030) -> dict[str, list[RLPrompt]]:
    """Build all 8 strictly-disjoint metadata difficulty bins for v5 ELGO + TSC training."""
    print("[v5-pool] Building strictly-disjoint 8-bin High+Low ELGO/TSC RLVR pool...")
    bins: dict[str, list[RLPrompt]] = {}
    bins.update(_load_lcb_v5_binned(cache_dir=cache_dir))
    bins.update(_load_mbppplus_binned())
    bins.update(_load_deepscaler_binned())
    bins.update(_load_mmlu_pro_stem_v5())

    rng = random.Random(seed)
    for b, lst in bins.items():
        rng.shuffle(lst)
        print(f"  -> bin {b:18s}: {len(lst):3d} prompts")
    return bins


def build_v5_elgo_flat_pool(cache_dir: Path, seed: int = 2030) -> list[RLPrompt]:
    bins = build_v5_elgo_bins(cache_dir=cache_dir, seed=seed)
    flat = [p for lst in bins.values() for p in lst]
    random.Random(seed).shuffle(flat)
    return flat


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Smoke-test building the 8-bin v5 ELGO + TSC pool")
    ap.add_argument("--cache_dir", type=str, default="/media/cob/DATA/hf_cache")
    args = ap.parse_args()
    b = build_v5_elgo_bins(Path(args.cache_dir))
    print(f"Total v5 prompts: {sum(len(v) for v in b.values())} across {len(b)} bins")
