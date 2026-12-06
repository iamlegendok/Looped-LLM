"""
Fast Local OpenAI-Compatible Benchmark Harness for HP Z840 (`llama-server` at ~75-105 tok/s!).

Evaluates ANY OpenAI-compatible `/v1/chat/completions` server (such as Z840's `llama-server`
running untouched Base/`R=1` vs UpLoop `R=2` vs `R=3`) using our EXACT fixed graders from
`src/eval_harness.py` and `src/lego_benchmark.py`:
  - `aime`          : ALL 60 AIME 2024 + 2025 competition math problems!
  - `math500_l5`    : ALL 134 Level-5 MATH-500 problems!
  - `humaneval`     : ALL 164 HumanEval Python unit-test problems!
  - `lego`          : Held-out 24-to-86-part LEGO Sequential Manual Assembly DAGs!

Features:
  - Resumable per-item JSONL logging (zero wasted work across restarts).
  - Exact wall-clock latency + token throughput tracking for "Accuracy vs. Time" video charts!
  - Zero GPU/PyTorch dependency on the client side (only `urllib` + `datasets` + `sympy`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval_harness import (
    EvalItem,
    check_math_equivalence,
    check_python_unit_tests,
    load_eval_suite,
)
from src.lego_benchmark import build_lego_eval_suite, verify_assembly_order


def query_llama_server(
    base_url: str,
    prompt: str,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
    timeout_sec: int = 600,
) -> tuple[str, str, int, float]:
    """Call OpenAI-compatible `/v1/chat/completions` on `llama-server`."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_k": 1 if temperature == 0.0 else 20,
        "stream": False,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.time() - t0
    msg = body["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = body.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens", 0))
    return reasoning, content, comp_toks, elapsed


def grade_item(it: EvalItem, reasoning: str, content: str) -> tuple[bool, str]:
    full = content if content.strip() else reasoning
    if it.task in ("math500", "aime", "gsm8k"):
        ok, ext = check_math_equivalence(full, str(it.gold))
        return ok, str(ext)
    if it.task == "humaneval":
        ok, ext = check_python_unit_tests(full, it.gold["prompt"], it.gold["test"], it.gold["entry_point"])
        return ok, str(ext)
    if it.task == "lego_assembly":
        ok, _, ext = verify_assembly_order(
            full,
            num_parts=int(it.gold["num_parts"]),
            edges=it.gold["edges"],
            require_lex_smallest=bool(it.gold.get("require_lex_smallest", True)),
            canonical_order=it.gold.get("canonical_order"),
        )
        return ok, str(ext)
    return False, ""


def load_items_for_task(task: str, max_items: int | None) -> list[EvalItem]:
    if task == "math500_l5":
        all_m = load_eval_suite(["math500"], max_per_task=None)
        lvl5 = [x for x in all_m if x.meta.get("level") == 5]
        return lvl5[:max_items] if max_items else lvl5
    if task == "lego":
        return build_lego_eval_suite(num_items=max_items or 16, seed_offset=90000)
    return load_eval_suite([task], max_per_task=max_items)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Z840 llama-server across AIME / MATH-L5 / HumanEval / LEGO")
    ap.add_argument("--base_url", type=str, default="http://127.0.0.1:8080")
    ap.add_argument("--run_name", type=str, required=True, help="e.g. z840_base_R1 or z840_uploop_R2")
    ap.add_argument("--task", choices=["aime", "math500_l5", "humaneval", "lego"], required=True)
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--reasoning_effort", type=str, default="low")
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--concurrency", type=int, default=1, help="Parallel slots (match llama-server -np)")
    ap.add_argument("--out_dir", type=str, default="results/z840_bench")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{args.run_name}_{args.task}_samples.jsonl"
    summary_path = out_dir / f"{args.run_name}_{args.task}_summary.json"

    items = load_items_for_task(args.task, args.max_items)
    completed: dict[str, dict[str, Any]] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed[rec["item_id"]] = rec
    pending = [it for it in items if it.item_id not in completed]
    print(f"[z840-bench] {args.run_name} | task={args.task} | total={len(items)} | resume_done={len(completed)} | pending={len(pending)}")

    t_start = time.time()

    def _run_one(it: EvalItem) -> dict[str, Any]:
        reasoning, content, toks, dt = query_llama_server(
            args.base_url,
            it.prompt,
            max_tokens=args.max_tokens,
            temperature=0.0,
            reasoning_effort=args.reasoning_effort,
        )
        passed, ext = grade_item(it, reasoning, content)
        return {
            "item_id": it.item_id,
            "task": it.task,
            "passed": bool(passed),
            "extracted": ext,
            "gen_tokens": toks,
            "wall_sec": round(dt, 2),
            "tok_per_sec": round(toks / max(dt, 1e-6), 1),
            "content_preview": (content or reasoning)[:300],
        }

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = {pool.submit(_run_one, it): it for it in pending}
        for fut in as_completed(futs):
            rec = fut.result()
            completed[rec["item_id"]] = rec
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            done = len(completed)
            hits = sum(1 for r in completed.values() if r["passed"])
            print(
                f"  [{args.run_name}/{args.task}] {done:3d}/{len(items)} | "
                f"acc={100.0*hits/done:5.1f}% ({hits}/{done}) | "
                f"last={rec['item_id']} {'PASS' if rec['passed'] else 'FAIL'} "
                f"{rec['gen_tokens']}tok in {rec['wall_sec']:.1f}s ({rec['tok_per_sec']:.1f} tok/s)"
            )

    recs = [completed[it.item_id] for it in items]
    n_pass = sum(1 for r in recs if r["passed"])
    total_toks = sum(r["gen_tokens"] for r in recs)
    total_sec = sum(r["wall_sec"] for r in recs)
    summary = {
        "run_name": args.run_name,
        "task": args.task,
        "reasoning_effort": args.reasoning_effort,
        "accuracy": round(100.0 * n_pass / max(1, len(recs)), 2),
        "passed": n_pass,
        "total": len(recs),
        "total_gen_tokens": total_toks,
        "avg_gen_tokens": round(total_toks / max(1, len(recs)), 1),
        "sum_item_wall_sec": round(total_sec, 1),
        "wall_clock_sec": round(time.time() - t_start, 1),
        "avg_tok_per_sec": round(total_toks / max(total_sec, 1e-6), 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
