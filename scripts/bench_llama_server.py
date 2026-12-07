"""
Fast Local OpenAI-Compatible Benchmark Harness for HP Z840 (`llama-server` at ~75-105 tok/s!).

Evaluates ANY OpenAI-compatible `/v1/chat/completions` server (such as Z840's `llama-server`
running untouched Base/`R=1` vs UpLoop `R=2` vs `R=3`) using exact, deterministic graders:
  - `aime`          : ALL 60 AIME 2024 + 2025 competition math problems (with zero-padded int fix!)
  - `math500_l5`    : ALL 134 Level-5 MATH-500 problems
  - `gpqa_diamond`  : ALL 198 GPQA-Diamond PhD science MCQs (ungated Wanfq/gpqa + fingertap fallback!)
  - `livecodebench` : Official LiveCodeBench v6 (`test6.jsonl`) with public + private stdin/functional tests!
  - `mmlu_pro_stem` : TIGER-Lab/MMLU-Pro hard STEM 10-choice MCQs (A-J)
  - `humaneval`     : ALL 164 HumanEval Python unit-test problems
  - `lego`          : Held-out 24-to-86-part LEGO Sequential Manual Assembly DAGs

Also includes `--compare <results_dir>` to print a complete side-by-side table with exact
win/loss flip counts, token deltas, effective tok/s, and wall-clock time ratios!
"""

from __future__ import annotations

import argparse
import base64
import json
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval_harness import (
    EvalItem,
    check_math_equivalence,
    check_mcq_answer,
    check_python_unit_tests,
    extract_boxed,
    extract_python_code,
    load_eval_suite,
)
from src.lego_benchmark import build_lego_eval_suite, verify_assembly_order

LCB_V6_URL = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"
STEM_CATEGORIES = {"math", "physics", "chemistry", "computer science", "engineering"}


# ---------------------------------------------------------------------------
# Extra Ungated Benchmark Loaders & Deterministic Graders
# ---------------------------------------------------------------------------


def check_mcq_aj_answer(pred_text: str, gold_letter: str, valid_letters: str = "ABCDEFGHIJ") -> tuple[bool, str]:
    """Extract A..J answer choice robustly for 4-choice (GPQA) and 10-choice (MMLU-Pro) MCQs."""
    gold = gold_letter.strip().upper()
    if valid_letters == "ABCD":
        return check_mcq_answer(pred_text, gold)

    cls = f"[{valid_letters}]"
    boxed = extract_boxed(pred_text)
    if boxed:
        m = re.search(rf"\b({cls})\b", boxed.upper())
        if m:
            return m.group(1) == gold, m.group(1)

    patterns = [
        rf"(?:final answer|answer|choice|option)\s*(?:is|:)?\s*\(?({cls})\)?",
        rf"\*\*({cls})\*\*",
        rf"\b({cls})\b\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, pred_text, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            pick = matches[-1].upper()
            return pick == gold, pick
    return False, ""


def _decode_lcb_tests(raw_field: Any) -> list[dict[str, Any]]:
    """Decode LiveCodeBench public (plain JSON) or private (base64+zlib JSON/pickle) test cases."""
    if not raw_field:
        return []
    if isinstance(raw_field, list):
        return raw_field
    s = str(raw_field).strip()
    if not s:
        return []
    if s.startswith("["):
        return json.loads(s)
    raw = zlib.decompress(base64.b64decode(s))
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except Exception:
        parsed = pickle.loads(raw)
    if isinstance(parsed, str):
        parsed = json.loads(parsed)
    return parsed if isinstance(parsed, list) else []


def check_livecodebench_tests(
    response_text: str,
    starter_code: str,
    test_cases: list[dict[str, Any]],
    func_name: str = "",
    timeout_sec: float = 4.0,
) -> tuple[bool, str]:
    """Execute extracted Python code against LiveCodeBench stdin or functional test cases."""
    code = extract_python_code(response_text)
    if not code.strip():
        return False, "no_code"
    if not test_cases:
        return False, "no_tests"

    # Prepend standard typing/collections imports for LeetCode functional problems
    preamble = (
        "from typing import *\n"
        "from collections import *\n"
        "from itertools import *\n"
        "from functools import *\n"
        "from heapq import *\n"
        "from bisect import *\n"
        "import math, sys, re\n"
        "sys.setrecursionlimit(100000)\n\n"
    )
    is_functional = any(tc.get("testtype") == "functional" for tc in test_cases) or bool(func_name)

    with tempfile.TemporaryDirectory() as tmpdir:
        sol_path = Path(tmpdir) / "sol.py"

        if not is_functional:
            sol_path.write_text(preamble + code + "\n", encoding="utf-8")
            for idx, tc in enumerate(test_cases):
                inp = str(tc.get("input", ""))
                exp_lines = [ln.strip() for ln in str(tc.get("output", "")).strip().splitlines() if ln.strip()]
                try:
                    proc = subprocess.run(
                        [sys.executable, str(sol_path)],
                        input=inp,
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                    )
                except subprocess.TimeoutExpired:
                    return False, f"TIMEOUT@{idx}"
                if proc.returncode != 0:
                    err = (proc.stderr or "").strip().splitlines()
                    return False, f"RE@{idx}:{err[-1][:60] if err else proc.returncode}"
                got_lines = [ln.strip() for ln in (proc.stdout or "").strip().splitlines() if ln.strip()]
                if got_lines != exp_lines:
                    return False, f"WA@{idx}"
            return True, f"PASS({len(test_cases)})"

        # Functional (LeetCode-style) runner executing all tests in one clean subprocess
        runner_path = Path(tmpdir) / "run_func.py"
        tests_json_path = Path(tmpdir) / "tests.json"
        tests_json_path.write_text(json.dumps(test_cases), encoding="utf-8")
        full_sol = preamble + (starter_code + "\n" if starter_code and f"def {func_name}" not in code else "") + code + "\n"
        sol_path.write_text(full_sol, encoding="utf-8")
        runner = (
            "import json, sys, sol\n"
            f"tests = json.loads(open({str(tests_json_path)!r}, encoding='utf-8').read())\n"
            f"fn_name = {func_name!r}\n"
            "fn = getattr(sol.Solution(), fn_name) if hasattr(sol, 'Solution') and hasattr(sol.Solution(), fn_name) else getattr(sol, fn_name)\n"
            "for i, tc in enumerate(tests):\n"
            "    raw_in = str(tc['input']).strip().splitlines()\n"
            "    args = [json.loads(ln) for ln in raw_in if ln.strip()]\n"
            "    exp = json.loads(str(tc['output']).strip())\n"
            "    got = fn(*args)\n"
            "    if got != exp:\n"
            "        print(f'WA@{i}: got={got!r} exp={exp!r}', file=sys.stderr)\n"
            "        sys.exit(2)\n"
        )
        runner_path.write_text(runner, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(runner_path)],
                capture_output=True,
                text=True,
                timeout=max(timeout_sec * 3, 12.0),
            )
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        if proc.returncode == 0:
            return True, f"PASS({len(test_cases)})"
        err = (proc.stderr or "").strip().splitlines()
        return False, (err[-1][:80] if err else f"EXIT_{proc.returncode}")


def _load_gpqa_diamond_ungated(max_items: int | None) -> list[EvalItem]:
    """Load all 198 GPQA-Diamond problems from ungated HF mirrors (no gated token needed)."""
    from datasets import load_dataset

    items: list[EvalItem] = []
    # 1) Primary ungated full schema: Wanfq/gpqa (gpqa_diamond)
    try:
        ds = load_dataset("Wanfq/gpqa", "gpqa_diamond", split="train")
        rng = random.Random(2026)
        for i, row in enumerate(ds):
            choices = [
                (str(row["Correct Answer"]).strip(), True),
                (str(row["Incorrect Answer 1"]).strip(), False),
                (str(row["Incorrect Answer 2"]).strip(), False),
                (str(row["Incorrect Answer 3"]).strip(), False),
            ]
            rng.shuffle(choices)
            letters = ["A", "B", "C", "D"]
            gold_letter = letters[[c[1] for c in choices].index(True)]
            opts = "\n".join(f"({ltr}) {txt}" for ltr, (txt, _) in zip(letters, choices))
            prompt = (
                f"{str(row['Question']).strip()}\n\n{opts}\n\n"
                "Reason carefully and put ONLY the correct letter (A, B, C, or D) inside \\boxed{}."
            )
            items.append(
                EvalItem(
                    task="gpqa_diamond",
                    item_id=f"gpqa_diamond_{i}",
                    prompt=prompt,
                    gold=gold_letter,
                    meta={"domain": row.get("High-level domain", "")},
                )
            )
        return items[:max_items] if max_items else items
    except Exception as exc:
        print(f"[z840-bench] Wanfq/gpqa unavailable ({exc}); trying fingertap/GPQA-Diamond...")

    # 2) Fallback ungated mirror: fingertap/GPQA-Diamond
    ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    for i, row in enumerate(ds):
        prompt = (
            f"{str(row['question']).strip()}\n\n"
            "Reason carefully and put ONLY the correct letter (A, B, C, or D) inside \\boxed{}."
        )
        items.append(
            EvalItem(
                task="gpqa_diamond",
                item_id=f"gpqa_diamond_{i}",
                prompt=prompt,
                gold=str(row["answer"]).strip().upper(),
                meta={},
            )
        )
    return items[:max_items] if max_items else items


def _load_livecodebench_v6(max_items: int | None, cache_dir: Path, max_tests: int = 30) -> list[EvalItem]:
    """Download & parse official LiveCodeBench v6 (`test6.jsonl`) cleanly without HF dataset scripts."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_jsonl = cache_dir / "lcb_v6_test6.jsonl"
    if not local_jsonl.exists():
        print(f"[z840-bench] Downloading LiveCodeBench v6 ({LCB_V6_URL}) -> {local_jsonl}...")
        req = urllib.request.Request(LCB_V6_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            local_jsonl.write_bytes(r.read())

    items: list[EvalItem] = []
    for i, line in enumerate(local_jsonl.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        pub = _decode_lcb_tests(row.get("public_test_cases"))
        priv = _decode_lcb_tests(row.get("private_test_cases"))
        all_tests = (pub + priv)[:max_tests] if max_tests > 0 else (pub + priv)
        if not all_tests:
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
            instr = (
                "Solve the following competitive programming problem in Python 3 using the starter code below.\n"
                "Return ONLY valid Python 3 code inside a ```python``` block.\n\n"
                f"### Problem: {row.get('question_title', '')}\n{row.get('question_content', '')}\n\n"
                f"### Starter Code\n```python\n{starter}\n```"
            )
        else:
            instr = (
                "Solve the following competitive programming problem in Python 3 reading from standard input (`sys.stdin`) "
                "and writing to standard output (`print`).\n"
                "Return ONLY a complete runnable Python 3 program inside a ```python``` block.\n\n"
                f"### Problem: {row.get('question_title', '')}\n{row.get('question_content', '')}"
            )
        items.append(
            EvalItem(
                task="livecodebench",
                item_id=f"lcb6_{row.get('question_id', i)}",
                prompt=instr,
                gold={
                    "starter_code": starter,
                    "func_name": func_name,
                    "tests": all_tests,
                },
                meta={"difficulty": row.get("difficulty", ""), "platform": row.get("platform", "")},
            )
        )
        if max_items and len(items) >= max_items:
            break
    return items


def _load_mmlu_pro_stem(max_items: int | None) -> list[EvalItem]:
    """Load hard STEM 10-choice MCQs from ungated TIGER-Lab/MMLU-Pro."""
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    letters = "ABCDEFGHIJ"
    items: list[EvalItem] = []
    for row in ds:
        cat = str(row.get("category", "")).lower()
        if cat not in STEM_CATEGORIES:
            continue
        opts = "\n".join(f"({letters[j]}) {opt}" for j, opt in enumerate(row["options"]) if j < len(letters))
        prompt = (
            f"{str(row['question']).strip()}\n\n{opts}\n\n"
            "Reason step by step and put ONLY the single correct capital letter (A through J) inside \\boxed{}."
        )
        items.append(
            EvalItem(
                task="mmlu_pro_stem",
                item_id=f"mmlupro_{row['question_id']}",
                prompt=prompt,
                gold=str(row["answer"]).strip().upper(),
                meta={"category": cat},
            )
        )
        if max_items and len(items) >= max_items:
            break
    return items


# ---------------------------------------------------------------------------
# Server Client & Grading Dispatch
# ---------------------------------------------------------------------------


def query_llama_server(
    base_url: str,
    prompt: str,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
    no_template_kwargs: bool = False,
    timeout_sec: int = 900,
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
    }
    if not no_template_kwargs:
        if reasoning_effort == "off":
            payload["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
        else:
            payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}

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
    if it.task == "gpqa_diamond":
        return check_mcq_aj_answer(full, str(it.gold), valid_letters="ABCD")
    if it.task == "mmlu_pro_stem":
        return check_mcq_aj_answer(full, str(it.gold), valid_letters="ABCDEFGHIJ")
    if it.task == "humaneval":
        ok, ext = check_python_unit_tests(full, it.gold["prompt"], it.gold["test"], it.gold["entry_point"])
        return ok, str(ext)
    if it.task == "livecodebench":
        return check_livecodebench_tests(
            full,
            starter_code=it.gold["starter_code"],
            test_cases=it.gold["tests"],
            func_name=it.gold["func_name"],
        )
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


def load_items_for_task(task: str, max_items: int | None, cache_dir: Path, lcb_max_tests: int = 30) -> list[EvalItem]:
    if task == "math500_l5":
        all_m = load_eval_suite(["math500"], max_per_task=None)
        lvl5 = [x for x in all_m if x.meta.get("level") == 5]
        return lvl5[:max_items] if max_items else lvl5
    if task == "gpqa_diamond":
        return _load_gpqa_diamond_ungated(max_items)
    if task == "livecodebench":
        return _load_livecodebench_v6(max_items, cache_dir=cache_dir, max_tests=lcb_max_tests)
    if task == "mmlu_pro_stem":
        return _load_mmlu_pro_stem(max_items)
    if task == "lego":
        return build_lego_eval_suite(num_items=max_items or 16, seed_offset=90000)
    return load_eval_suite([task], max_per_task=max_items)


def compare_results_dir(results_dir: Path, base_prefix: str = "z840_base_R1", loop_prefix: str = "z840_uploop_R2") -> None:
    """Print side-by-side comparison table across all matching summary/sample files in `results_dir`."""
    base_files = sorted(results_dir.glob(f"{base_prefix}_*_summary.json"))
    if not base_files:
        print(f"No {base_prefix}_*_summary.json files found in {results_dir}")
        return

    print(f"\n{'Task':22s} | {'Base R=1':15s} | {'Looped R=2':15s} | {'Delta (Flips)':18s} | {'Tokens (Δ%)':18s} | {'Wall Ratio':10s}")
    print("-" * 112)
    for bf in base_files:
        task_tag = bf.name[len(base_prefix) + 1 : -len("_summary.json")]
        lf = results_dir / f"{loop_prefix}_{task_tag}_summary.json"
        if not lf.exists():
            continue
        bs = json.loads(bf.read_text(encoding="utf-8"))
        ls = json.loads(lf.read_text(encoding="utf-8"))

        # Compute exact item-level flips if sample JSONLs exist
        flip_str = ""
        bs_j = results_dir / f"{base_prefix}_{task_tag}_samples.jsonl"
        ls_j = results_dir / f"{loop_prefix}_{task_tag}_samples.jsonl"
        if bs_j.exists() and ls_j.exists():
            bm = {r["item_id"]: r["passed"] for r in (json.loads(x) for x in bs_j.read_text(encoding="utf-8").splitlines() if x.strip())}
            lm = {r["item_id"]: r["passed"] for r in (json.loads(x) for x in ls_j.read_text(encoding="utf-8").splitlines() if x.strip())}
            shared = [k for k in bm if k in lm]
            fx = sum(1 for k in shared if (not bm[k]) and lm[k])
            br = sum(1 for k in shared if bm[k] and (not lm[k]))
            flip_str = f" (+{fx}/-{br})"

        d_acc = ls["accuracy"] - bs["accuracy"]
        tok_pct = 100.0 * (ls["avg_gen_tokens"] - bs["avg_gen_tokens"]) / max(bs["avg_gen_tokens"], 1e-6)
        b_s = bs["avg_gen_tokens"] / max(bs["avg_tok_per_sec"], 1e-6)
        l_s = ls["avg_gen_tokens"] / max(ls["avg_tok_per_sec"], 1e-6)
        wall_ratio = l_s / max(b_s, 1e-6)
        print(
            f"{task_tag:22s} | {bs['accuracy']:5.2f}% ({bs['passed']:3d}/{bs['total']:3d}) "
            f"| {ls['accuracy']:5.2f}% ({ls['passed']:3d}/{ls['total']:3d}) "
            f"| {d_acc:+6.2f}%{flip_str:10s} "
            f"| {bs['avg_gen_tokens']:5.0f}->{ls['avg_gen_tokens']:5.0f} ({tok_pct:+4.1f}%) "
            f"| {wall_ratio:5.2f}x"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Z840 llama-server across AIME / MATH-L5 / GPQA / LiveCodeBench / MMLU-Pro / HumanEval / LEGO")
    ap.add_argument("--compare", type=str, default=None, help="Directory of results to compare Base vs Looped")
    ap.add_argument("--base_prefix", type=str, default="z840_base_R1")
    ap.add_argument("--loop_prefix", type=str, default="z840_uploop_R2")
    ap.add_argument("--base_url", type=str, default="http://127.0.0.1:8080")
    ap.add_argument("--run_name", type=str, default=None, help="e.g. z840_base_R1 or z840_uploop_R2")
    ap.add_argument(
        "--task",
        choices=["aime", "math500_l5", "gpqa_diamond", "livecodebench", "mmlu_pro_stem", "humaneval", "lego"],
        default=None,
    )
    ap.add_argument("--task_tag", type=str, default=None, help="Optional filename suffix (e.g. aime_med8k)")
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--lcb_max_tests", type=int, default=30, help="Max public+private tests per LiveCodeBench problem")
    ap.add_argument("--reasoning_effort", type=str, default="low")
    ap.add_argument("--no_template_kwargs", action="store_true", help="Omit chat_template_kwargs from request payload")
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--concurrency", type=int, default=1, help="Parallel slots (match llama-server -np)")
    ap.add_argument("--out_dir", type=str, default="results/z840_bench")
    args = ap.parse_args()

    if args.compare:
        compare_results_dir(Path(args.compare), base_prefix=args.base_prefix, loop_prefix=args.loop_prefix)
        return

    if not args.run_name or not args.task:
        ap.error("--run_name and --task are required unless --compare is specified.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.task_tag or args.task
    jsonl_path = out_dir / f"{args.run_name}_{tag}_samples.jsonl"
    summary_path = out_dir / f"{args.run_name}_{tag}_summary.json"

    items = load_items_for_task(args.task, args.max_items, cache_dir=out_dir / "_cache", lcb_max_tests=args.lcb_max_tests)
    completed: dict[str, dict[str, Any]] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed[rec["item_id"]] = rec
    pending = [it for it in items if it.item_id not in completed]
    print(
        f"[z840-bench] {args.run_name} | task={args.task} ({tag}) | effort={args.reasoning_effort} "
        f"| max_tok={args.max_tokens} | total={len(items)} | resume_done={len(completed)} | pending={len(pending)}"
    )

    t_start = time.time()

    def _run_one(it: EvalItem) -> dict[str, Any]:
        reasoning, content, toks, dt = query_llama_server(
            args.base_url,
            it.prompt,
            max_tokens=args.max_tokens,
            temperature=0.0,
            reasoning_effort=args.reasoning_effort,
            no_template_kwargs=args.no_template_kwargs,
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
                f"  [{args.run_name}/{tag}] {done:3d}/{len(items)} | "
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
        "task_tag": tag,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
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
