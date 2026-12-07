"""
Stage 0 & Stage 3 Apples-to-Apples Benchmark Eval Harness for Track B (Qwen4-35B-A3B-FP8).

Evaluates untouched baseline AND UpLoop(R=1, 2, 3, 4) under identical prompts, tokenizer,
chat template (`reasoning_effort` = "low" or "high"), sampling params, and deterministic
verifiers, with per-sample JSONL checkpointing to Google Drive so Colab timeouts never lose work.

Supported suites:
  - math500       : HuggingFaceH4/MATH-500 (overall + Level-5 breakdown, exact math verifier)
  - aime          : AIME 2024 + AIME 2025 competition math (exact integer match)
  - gpqa_diamond  : GPQA-Diamond 198 PhD-level science MCQ (exact A/B/C/D match)
  - humaneval     : OpenAI HumanEval Python coding (sandboxed subprocess unit-test execution)
  - gsm8k         : GSM8K sanity check (subset or full)

Also implements the strict Go/No-Go Ship Gate comparison table:
  1. R=1 matches baseline within <= 0.5% (no one-loop tax)
  2. R=2/3 cleanly beats baseline across reasoning, math, and coding benchmarks
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .uploop_qwen4 import (
    UpLoopConfig,
    apply_uploop,
    attach_uploop_lora,
    get_text_model,
    load_qwen4_fp8,
    load_uploop_checkpoint,
    loop_depth_context,
    reference_policy_context,
)


# ---------------------------------------------------------------------------
# Deterministic Verifiers (Math, MCQ, Sandboxed Python Code)
# ---------------------------------------------------------------------------


def extract_boxed(text: str) -> str | None:
    """Extract the last `\\boxed{...}` content handling nested braces cleanly."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def normalize_math_answer(ans: str | None) -> str:
    if ans is None:
        return ""
    s = ans.strip()
    s = s.replace("\\$", "").replace("$", "")
    # Strip leading variable assignment like "C = 4" or "x = 7"
    s = re.sub(r"^[A-Za-z](?:_[A-Za-z0-9{}]+)?\s*=\s*", "", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\text{", "").replace("\\mathrm{", "")
    s = re.sub(r"\\[,;! ]", "", s)
    s = re.sub(r"\s+", "", s)
    # Strip thousands commas only when between digits (e.g. 1,024) — preserve list commas (e.g. 1,-2)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s = s.rstrip(".")
    return s


def check_math_equivalence(pred_text: str, gold_answer: str) -> tuple[bool, str]:
    """Check mathematical answer equivalence (boxed extraction, multi-root set matching, sympy fallback)."""
    pred = extract_boxed(pred_text)
    if pred is None:
        m = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*([^\n.]+)", pred_text, flags=re.IGNORECASE)
        if m:
            pred = m[-1].strip()
        else:
            nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", pred_text)
            pred = nums[-1] if nums else ""

    norm_p = normalize_math_answer(pred)
    norm_g = normalize_math_answer(gold_answer)
    if not norm_p:
        return False, ""
    if norm_p == norm_g:
        return True, pred

    # Handle zero-padded integer answers (e.g. AIME-24 gold "025" vs predicted "25")
    if re.fullmatch(r"[-+]?\d+", norm_p) and re.fullmatch(r"[-+]?\d+", norm_g):
        if int(norm_p) == int(norm_g):
            return True, pred

    # Handle order-independent comma-separated root lists (e.g. "-2, 1" vs "1, -2")
    if "," in norm_g and "," in norm_p and not (norm_g.startswith("(") or norm_g.startswith("[")):
        p_parts = sorted(x.strip() for x in norm_p.split(",") if x.strip())
        g_parts = sorted(x.strip() for x in norm_g.split(",") if x.strip())
        if p_parts == g_parts:
            return True, pred

    # Try exact symbolic equivalence via sympy if installed
    try:
        import sympy
        from sympy.parsing.latex import parse_latex

        def _parse(expr: str):
            cleaned = re.sub(r"^[A-Za-z](?:_[A-Za-z0-9{}]+)?\s*=\s*", "", expr.strip())
            try:
                return sympy.simplify(parse_latex(cleaned))
            except Exception:
                return sympy.simplify(cleaned)

        ep = _parse(pred)
        eg = _parse(gold_answer)
        if sympy.simplify(ep - eg) == 0:
            return True, pred
    except Exception:
        pass

    # Numeric float tolerance fallback for simple fractions/decimals
    try:
        fp = float(eval(norm_p, {"__builtins__": {}}, {})) if re.fullmatch(r"[-+0-9./]+", norm_p) else None
        fg = float(eval(norm_g, {"__builtins__": {}}, {})) if re.fullmatch(r"[-+0-9./]+", norm_g) else None
        if fp is not None and fg is not None and abs(fp - fg) <= 1e-6:
            return True, pred
    except Exception:
        pass

    return False, pred


def check_mcq_answer(pred_text: str, gold_letter: str) -> tuple[bool, str]:
    """Extract A/B/C/D answer choice robustly."""
    boxed = extract_boxed(pred_text)
    if boxed:
        m = re.search(r"\b([A-D])\b", boxed.upper())
        if m:
            return m.group(1) == gold_letter.upper(), m.group(1)

    patterns = [
        r"(?:final answer|answer|choice|option)\s*(?:is|:)?\s*\(?([A-D])\)?",
        r"\*\*([A-D])\*\*",
        r"\b([A-D])\b\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, pred_text, flags=re.IGNORECASE)
        if matches:
            choice = matches[-1].upper()
            return choice == gold_letter.upper(), choice
    return False, ""


def extract_python_code(text: str) -> str:
    """Extract Python code block from model completion."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1]
    return text


def check_python_unit_tests(
    completion_text: str,
    prompt_code: str,
    test_code: str,
    entry_point: str,
    timeout_sec: float = 8.0,
) -> tuple[bool, str]:
    """Run unit tests in an isolated subprocess with hard wall-clock timeout."""
    code = extract_python_code(completion_text)
    # Always preserve imports & helper functions that precede `def {entry_point}` in prompt_code
    # (e.g. `from typing import List`, `def is_palindrome(...)`) so model completions that omit
    # repeated imports don't fail with spurious NameError!
    preamble = ""
    if prompt_code and f"def {entry_point}" in prompt_code:
        preamble = prompt_code.split(f"def {entry_point}", 1)[0]
    if f"def {entry_point}" in code:
        full_script = f"from typing import *\n{preamble}\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    else:
        full_script = f"from typing import *\n{prompt_code}\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(full_script)
        tmp_path = tmp.name

    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode == 0:
            return True, "PASS"
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, err[-1] if err else f"exit={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as exc:
        return False, f"ERR:{exc}"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Benchmark Dataset Loaders
# ---------------------------------------------------------------------------


@dataclass
class EvalItem:
    item_id: str
    task: str
    prompt: str
    gold: Any
    meta: dict[str, Any]


def load_eval_suite(
    tasks: list[str],
    max_per_task: int | None = None,
) -> list[EvalItem]:
    """Load deterministic benchmark items from HuggingFace `datasets`."""
    from datasets import load_dataset

    items: list[EvalItem] = []

    for task in tasks:
        task_items: list[EvalItem] = []
        if task == "math500":
            ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
            for i, row in enumerate(ds):
                prompt = (
                    f"{row['problem']}\n\n"
                    "Solve the problem step by step and put your final answer inside \\boxed{}."
                )
                task_items.append(
                    EvalItem(
                        item_id=f"math500_{i}",
                        task="math500",
                        prompt=prompt,
                        gold=str(row["answer"]),
                        meta={"level": int(row.get("level", 0)), "subject": str(row.get("subject", ""))},
                    )
                )

        elif task == "aime":
            # Combine AIME 2024 & 2025 if available
            loaded = 0
            for ds_name, split, tag in [
                ("HuggingFaceH4/aime_2024", "train", "aime24"),
                ("math-ai/aime25", "test", "aime25"),
            ]:
                try:
                    ds = load_dataset(ds_name, split=split)
                    for i, row in enumerate(ds):
                        prob = row.get("problem") or row.get("question") or ""
                        ans = str(row.get("answer") or "").strip()
                        prompt = (
                            f"{prob}\n\n"
                            "Provide a complete solution and put your final integer answer inside \\boxed{}."
                        )
                        task_items.append(
                            EvalItem(item_id=f"{tag}_{i}", task="aime", prompt=prompt, gold=ans, meta={"year": tag})
                        )
                        loaded += 1
                except Exception as exc:
                    print(f"[eval_harness] Warning: could not load {ds_name}: {exc}")
            if loaded == 0:
                print("[eval_harness] Warning: no AIME datasets loaded.")

        elif task == "gpqa_diamond":
            try:
                ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
                import random

                rng = random.Random(2026)
                for i, row in enumerate(ds):
                    choices = [
                        (row["Correct Answer"], True),
                        (row["Incorrect Answer 1"], False),
                        (row["Incorrect Answer 2"], False),
                        (row["Incorrect Answer 3"], False),
                    ]
                    rng.shuffle(choices)
                    letters = ["A", "B", "C", "D"]
                    gold_letter = next(letters[j] for j, (_, ok) in enumerate(choices) if ok)
                    opt_str = "\n".join(f"({letters[j]}) {txt}" for j, (txt, _) in enumerate(choices))
                    prompt = (
                        f"{row['Question']}\n\n{opt_str}\n\n"
                        "Reason carefully and put the single letter of the correct option inside \\boxed{}."
                    )
                    task_items.append(
                        EvalItem(
                            item_id=f"gpqa_{i}",
                            task="gpqa_diamond",
                            prompt=prompt,
                            gold=gold_letter,
                            meta={"subdomain": str(row.get("Subdomain", ""))},
                        )
                    )
            except Exception as exc:
                print(f"[eval_harness] Warning: could not load GPQA-Diamond (may need HF token): {exc}")

        elif task == "humaneval":
            ds = load_dataset("openai/openai_humaneval", split="test")
            for i, row in enumerate(ds):
                prompt = (
                    "Complete the following Python function. Return ONLY valid Python code inside a ```python``` block.\n\n"
                    f"```python\n{row['prompt']}\n```"
                )
                task_items.append(
                    EvalItem(
                        item_id=f"humaneval_{i}",
                        task="humaneval",
                        prompt=prompt,
                        gold={"prompt": row["prompt"], "test": row["test"], "entry_point": row["entry_point"]},
                        meta={"task_id": row["task_id"]},
                    )
                )

        elif task == "gsm8k":
            ds = load_dataset("openai/gsm8k", "main", split="test")
            for i, row in enumerate(ds):
                gold = row["answer"].split("####")[-1].strip()
                prompt = f"{row['question']}\n\nSolve step by step and put your final numeric answer inside \\boxed{{}}."
                task_items.append(
                    EvalItem(item_id=f"gsm8k_{i}", task="gsm8k", prompt=prompt, gold=gold, meta={})
                )
        else:
            raise ValueError(f"Unknown eval task: {task!r}")

        if max_per_task is not None:
            task_items = task_items[:max_per_task]
        items.extend(task_items)

    return items


# ---------------------------------------------------------------------------
# Qwen4 Generation + Response Parsing + Resumable Runner
# ---------------------------------------------------------------------------


def parse_qwen4_output(tokenizer: Any, gen_ids: list[int]) -> tuple[str, str]:
    """
    Split generated token IDs into (reasoning_text, final_content) using Qwen4's native
    protocol when available, with clean `<think>...</think>` fallback.
    """
    # Prefer Qwen4 reference parser if exposed
    if hasattr(tokenizer, "parse_assistant_response_ids"):
        try:
            parsed = tokenizer.parse_assistant_response_ids(gen_ids)
            reasoning = parsed.get("reasoning_content") or ""
            content = parsed.get("content") or ""
            return reasoning, content
        except Exception:
            pass

    raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
    if "</think>" in raw:
        parts = raw.split("</think>", 1)
        reasoning = parts[0].replace("<think>", "").strip()
        content = parts[1].replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
        return reasoning, content
    clean = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return "", clean


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    tokenizer: Any,
    items: list[EvalItem],
    run_name: str,
    loop_r: int | None,
    use_reference_baseline: bool = False,
    reasoning_effort: str = "low",
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    output_dir: str | Path = "results",
) -> dict[str, Any]:
    """
    Evaluate model on `items` with per-sample JSONL checkpointing & auto-resume.
    - `use_reference_baseline=True` forces `reference_policy_context(model)` (untouched Qwen4).
    - Otherwise sets `loop_depth_context(model, loop_r)`.
    - `temperature=0.0` runs greedy decoding for crisp, low-variance apples-to-apples comparisons;
      pass `temperature=1.0` for Qwen's official thinking sampling config.
    """
    model.eval()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{run_name}_samples.jsonl"
    summary_path = out_dir / f"{run_name}.json"

    # Load already-completed items for seamless resume across Colab disconnects
    completed: dict[str, dict[str, Any]] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed[rec["item_id"]] = rec
        print(f"[eval_harness] Resuming {run_name}: {len(completed)}/{len(items)} samples already done.")

    device = next(
        (p.device for p in get_text_model(model).embed_tokens.parameters() if p.device.type != "meta"),
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )

    eos_ids = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    ctx = reference_policy_context(model) if use_reference_baseline else loop_depth_context(model, loop_r or 1)

    with ctx:
        for idx, item in enumerate(items):
            if item.item_id in completed:
                continue

            messages = [{"role": "user", "content": item.prompt}]
            try:
                inputs = tokenizer.apply_chat_template(
                    messages,
                    tools=[],
                    add_generation_prompt=True,
                    tokenize=True,
                    return_tensors="pt",
                    return_dict=True,
                    reasoning_effort=reasoning_effort,
                    preserve_thinking=True,
                )
            except TypeError:
                # Fallback if a mock/standard tokenizer does not support Qwen4 kwargs
                inputs = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True
                )

            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids)).to(device)

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "eos_token_id": eos_ids,
                "pad_token_id": tokenizer.pad_token_id,
                "use_cache": True,
            }
            if temperature > 0.0:
                gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95, "top_k": 20})
            else:
                gen_kwargs.update({"do_sample": False})

            t0 = time.time()
            out_ids = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
            elapsed = time.time() - t0

            gen_only = out_ids[0, input_ids.shape[1] :].tolist()
            reasoning_text, content_text = parse_qwen4_output(tokenizer, gen_only)
            full_text = content_text if content_text else reasoning_text

            if item.task in ("math500", "aime", "gsm8k"):
                passed, extracted = check_math_equivalence(full_text, str(item.gold))
            elif item.task == "gpqa_diamond":
                passed, extracted = check_mcq_answer(full_text, str(item.gold))
            elif item.task == "humaneval":
                passed, extracted = check_python_unit_tests(
                    full_text, item.gold["prompt"], item.gold["test"], item.gold["entry_point"]
                )
            else:
                passed, extracted = False, ""

            rec = {
                "item_id": item.item_id,
                "task": item.task,
                "passed": bool(passed),
                "extracted": extracted,
                "gold": item.gold if item.task != "humaneval" else item.gold["entry_point"],
                "meta": item.meta,
                "gen_tokens": len(gen_only),
                "reasoning_chars": len(reasoning_text),
                "elapsed_sec": round(elapsed, 3),
                "tok_per_sec": round(len(gen_only) / max(elapsed, 1e-6), 2),
                "content_preview": full_text[:500],
            }
            completed[item.item_id] = rec
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

            if (len(completed) % 10 == 0) or (len(completed) == len(items)):
                cur_acc = sum(1 for r in completed.values() if r["passed"]) / len(completed)
                print(
                    f"  [{run_name}] {len(completed):4d}/{len(items)} | running acc={cur_acc*100:5.1f}% "
                    f"| last={item.item_id}({'OK' if passed else 'X'}) {rec['gen_tokens']}tok @ {rec['tok_per_sec']} tok/s"
                )

    # Aggregate task metrics
    by_task: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        rec = completed[item.item_id]
        by_task.setdefault(item.task, []).append(rec)

    task_scores: dict[str, dict[str, Any]] = {}
    for task, recs in by_task.items():
        acc = sum(1 for r in recs if r["passed"]) / max(1, len(recs))
        avg_toks = sum(r["gen_tokens"] for r in recs) / max(1, len(recs))
        avg_tps = sum(r["tok_per_sec"] for r in recs) / max(1, len(recs))
        entry: dict[str, Any] = {
            "accuracy": round(acc * 100.0, 2),
            "passed": sum(1 for r in recs if r["passed"]),
            "total": len(recs),
            "avg_gen_tokens": round(avg_toks, 1),
            "avg_tok_per_sec": round(avg_tps, 2),
        }
        if task == "math500":
            lvl5 = [r for r in recs if r.get("meta", {}).get("level") == 5]
            if lvl5:
                entry["level5_accuracy"] = round(100.0 * sum(1 for r in lvl5 if r["passed"]) / len(lvl5), 2)
                entry["level5_total"] = len(lvl5)
        task_scores[task] = entry

    macro_avg = sum(v["accuracy"] for v in task_scores.values()) / max(1, len(task_scores))
    summary = {
        "run_name": run_name,
        "loop_r": 1 if use_reference_baseline else loop_r,
        "use_reference_baseline": use_reference_baseline,
        "reasoning_effort": reasoning_effort,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "macro_avg_accuracy": round(macro_avg, 2),
        "tasks": task_scores,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[eval_harness] Saved summary to {summary_path} | Macro Avg = {macro_avg:.2f}%")
    return summary


def evaluate_ship_gate(baseline_summary: dict[str, Any], loop_summaries: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """
    Evaluate the strict Go/No-Go Ship Gate from LOOPED_LLM_PLAN.md:
      1. R=1 within <= 0.5% of untouched baseline (no one-loop tax)
      2. R=2 or R=3 cleanly beats untouched baseline across the macro benchmark suite
    """
    base_avg = baseline_summary["macro_avg_accuracy"]
    r1_avg = loop_summaries[1]["macro_avg_accuracy"] if 1 in loop_summaries else None
    r1_delta = (r1_avg - base_avg) if r1_avg is not None else None
    no_one_loop_tax = (r1_delta is not None) and (r1_delta >= -0.5)

    best_deep_r = max((r for r in loop_summaries if r >= 2), key=lambda r: loop_summaries[r]["macro_avg_accuracy"], default=None)
    best_deep_avg = loop_summaries[best_deep_r]["macro_avg_accuracy"] if best_deep_r is not None else None
    deep_gain = (best_deep_avg - base_avg) if best_deep_avg is not None else None
    beats_baseline = (deep_gain is not None) and (deep_gain >= 1.0)

    verdict = {
        "baseline_macro_avg": base_avg,
        "r1_macro_avg": r1_avg,
        "r1_delta": round(r1_delta, 2) if r1_delta is not None else None,
        "no_one_loop_tax_passed": no_one_loop_tax,
        "best_deep_r": best_deep_r,
        "best_deep_macro_avg": best_deep_avg,
        "best_deep_gain": round(deep_gain, 2) if deep_gain is not None else None,
        "beats_baseline_passed": beats_baseline,
        "SHIP_GATE_PASSED": bool(no_one_loop_tax and beats_baseline),
    }
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description="Track B Qwen4-35B-A3B Apples-to-Apples Eval Harness")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to UpLoop checkpoint dir (omit for baseline)")
    parser.add_argument("--tasks", nargs="+", default=["math500", "aime", "gpqa_diamond", "humaneval"])
    parser.add_argument("--max_per_task", type=int, default=None)
    parser.add_argument("--loop_depths", nargs="+", type=int, default=[1])
    parser.add_argument("--reasoning_effort", type=str, default="low", choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--tag", type=str, default="eval")
    args = parser.parse_args()

    model, tokenizer = load_qwen4_fp8(args.model_id)
    if args.checkpoint:
        cfg_data = json.loads((Path(args.checkpoint) / "uploop_config.json").read_text(encoding="utf-8"))
        cfg = UpLoopConfig.from_dict(cfg_data)
        apply_uploop(model, cfg)
        if (Path(args.checkpoint) / "lora_adapter").exists():
            model = attach_uploop_lora(model, cfg)
        load_uploop_checkpoint(model, args.checkpoint)

    items = load_eval_suite(args.tasks, max_per_task=args.max_per_task)
    if not args.checkpoint:
        evaluate_model(
            model,
            tokenizer,
            items,
            run_name=f"{args.tag}_baseline_{args.reasoning_effort}",
            loop_r=1,
            use_reference_baseline=True,
            reasoning_effort=args.reasoning_effort,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            output_dir=args.output_dir,
        )
    else:
        for r in args.loop_depths:
            evaluate_model(
                model,
                tokenizer,
                items,
                run_name=f"{args.tag}_R{r}_{args.reasoning_effort}",
                loop_r=r,
                use_reference_baseline=False,
                reasoning_effort=args.reasoning_effort,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                output_dir=args.output_dir,
            )


if __name__ == "__main__":
    main()
