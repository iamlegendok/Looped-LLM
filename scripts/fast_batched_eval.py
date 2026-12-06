"""
Fast Batched Apples-to-Apples Eval for Track B Qwen4-35B-A3B UpLoop (`ckpt_gates_only/best`).

Runs in ~15-20 min on RTX PRO 6000 (96 GB) by:
  1. Trying native Triton 3.9 `use_kernels=True` (fused FLA Gated DeltaNet + causal_conv1d)
     with clean automatic fallback to `use_kernels=False`.
  2. Computing Out-of-Distribution (OOD) held-out NLL/PPL on MATH-500 canonical solutions
     and HumanEval canonical Python solutions across R = 1, 2, 3, 4 (~45 sec total!).
  3. Running left-padded batched generation (`batch_size=8`) for exact apples-to-apples
     accuracy across R = 1 (untouched baseline) vs R = 2 vs R = 3 (and R = 4 extrapolation) on:
       - Hard MATH-500 Level 4-5 (`reasoning_effort="off"`, pure latent reasoning)
       - Level-5 MATH-500 (`reasoning_effort="low"`, concise CoT + latent depth)
       - HumanEval Python coding (sandboxed unit tests, `reasoning_effort="off"`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from datasets import load_dataset

from src.eval_harness import (
    EvalItem,
    check_math_equivalence,
    check_python_unit_tests,
    load_eval_suite,
    parse_qwen4_output,
)
from src.lego_benchmark import verify_assembly_order
from src.uploop_qwen4 import (
    UpLoopConfig,
    apply_uploop,
    attach_uploop_lora,
    get_gate_stats,
    get_text_model,
    load_qwen4_fp8,
    load_uploop_checkpoint,
    loop_depth_context,
    reference_policy_context,
)


@torch.no_grad()
def eval_ood_nll(
    model: torch.nn.Module,
    tokenizer: Any,
    depths: tuple[int, ...] = (1, 2, 3, 4),
    n_math: int = 32,
    n_code: int = 32,
    max_len: int = 768,
) -> dict[str, Any]:
    """Measure OOD held-out NLL/PPL on MATH-500 solutions & HumanEval code (strictly disjoint from OpenThoughts)."""
    model.eval()
    device = next(p.device for p in get_text_model(model).embed_tokens.parameters() if p.device.type != "meta")

    math_ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))[:n_math]
    code_ds = list(load_dataset("openai/openai_humaneval", split="test"))[:n_code]

    domains = {
        "ood_math500_solutions": [f"Problem: {r['problem']}\n\nSolution:\n{r['solution']}" for r in math_ds],
        "ood_humaneval_code": [f"{r['prompt']}{r['canonical_solution']}" for r in code_ds],
    }

    encoded: dict[str, list[torch.Tensor]] = {}
    for dname, texts in domains.items():
        seqs = []
        for t in texts:
            ids = tokenizer(t, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"]
            if ids.shape[1] >= 16:
                seqs.append(ids.to(device))
        encoded[dname] = seqs

    out: dict[str, Any] = {}
    for dname, seqs in encoded.items():
        dres: dict[str, Any] = {}
        for r in depths:
            total_nll = 0.0
            total_toks = 0
            ctx = reference_policy_context(model) if r == 1 else loop_depth_context(model, r)
            with ctx:
                for ids in seqs:
                    logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
                    targets = ids[:, 1:]
                    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
                    total_nll += float(nll.item())
                    total_toks += int(targets.numel())
            mean_nll = total_nll / max(1, total_toks)
            dres[f"R={r}"] = {"nll": round(mean_nll, 5), "ppl": round(math.exp(mean_nll), 3)}
        r1 = dres["R=1"]["nll"]
        for r in depths:
            if r >= 2:
                dres[f"delta_R{r}_minus_R1"] = round(dres[f"R={r}"]["nll"] - r1, 5)
        out[dname] = dres
        print(f"[OOD NLL] {dname}: {json.dumps(dres)}")
    return out


def _encode_prompt(tokenizer: Any, prompt: str, reasoning_effort: str) -> list[int]:
    messages = [{"role": "user", "content": prompt}]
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
    return inputs["input_ids"][0].tolist()


@torch.no_grad()
def evaluate_batched(
    model: torch.nn.Module,
    tokenizer: Any,
    items: list[EvalItem],
    run_name: str,
    loop_r: int,
    reasoning_effort: str,
    max_new_tokens: int,
    batch_size: int,
    out_dir: Path,
    use_reference_baseline: bool | None = None,
) -> dict[str, Any]:
    """Left-padded batched greedy evaluation with per-batch JSONL checkpointing."""
    model.eval()
    device = next(p.device for p in get_text_model(model).embed_tokens.parameters() if p.device.type != "meta")
    eos_ids = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 248044
    eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple)) else {int(eos_ids)}

    jsonl_path = out_dir / f"{run_name}_samples.jsonl"
    completed: dict[str, dict[str, Any]] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed[rec["item_id"]] = rec

    pending = [it for it in items if it.item_id not in completed]
    is_ref = (loop_r == 1) if use_reference_baseline is None else bool(use_reference_baseline)
    ctx = reference_policy_context(model) if is_ref else loop_depth_context(model, loop_r)

    t_run = time.time()
    with ctx:
        for b_start in range(0, len(pending), batch_size):
            batch_items = pending[b_start : b_start + batch_size]
            prompt_id_lists = [_encode_prompt(tokenizer, it.prompt, reasoning_effort) for it in batch_items]
            max_p = max(len(p) for p in prompt_id_lists)

            # Left-pad so every sequence ends at index max_p - 1
            input_ids = torch.full((len(batch_items), max_p), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(batch_items), max_p), dtype=torch.long, device=device)
            for i, ids in enumerate(prompt_id_lists):
                L = len(ids)
                input_ids[i, max_p - L :] = torch.tensor(ids, dtype=torch.long, device=device)
                attn_mask[i, max_p - L :] = 1

            t0 = time.time()
            gen_out = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
                use_cache=True,
            )
            elapsed = time.time() - t0

            batch_toks = 0
            for i, it in enumerate(batch_items):
                comp = gen_out[i, max_p:].tolist()
                # Trim at first EOS
                cut = len(comp)
                for j, tok in enumerate(comp):
                    if tok in eos_set:
                        cut = j + 1
                        break
                comp = comp[:cut]
                batch_toks += len(comp)
                reasoning_txt, content_txt = parse_qwen4_output(tokenizer, comp)
                full_txt = content_txt if content_txt else reasoning_txt

                if it.task in ("math500", "aime", "gsm8k"):
                    passed, extracted = check_math_equivalence(full_txt, str(it.gold))
                elif it.task == "humaneval":
                    passed, extracted = check_python_unit_tests(
                        full_txt, it.gold["prompt"], it.gold["test"], it.gold["entry_point"]
                    )
                elif it.task == "lego_assembly":
                    passed, _, extracted = verify_assembly_order(
                        full_txt,
                        num_parts=int(it.gold["num_parts"]),
                        edges=it.gold["edges"],
                        require_lex_smallest=bool(it.gold.get("require_lex_smallest", True)),
                        canonical_order=it.gold.get("canonical_order"),
                    )
                else:
                    passed, extracted = False, ""

                rec = {
                    "item_id": it.item_id,
                    "task": it.task,
                    "passed": bool(passed),
                    "extracted": extracted,
                    "gold": (
                        it.gold
                        if it.task not in ("humaneval", "lego_assembly")
                        else (it.gold["entry_point"] if it.task == "humaneval" else f"{it.gold['num_parts']} parts")
                    ),
                    "gen_tokens": len(comp),
                    "content_preview": full_txt[:300],
                }
                completed[it.item_id] = rec
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")

            done = len(completed)
            acc = 100.0 * sum(1 for r in completed.values() if r["passed"]) / max(1, done)
            agg_tps = batch_toks / max(elapsed, 1e-6)
            print(
                f"  [{run_name}] {done:3d}/{len(items)} | acc={acc:5.1f}% | "
                f"batch={len(batch_items)} {batch_toks}tok in {elapsed:.1f}s ({agg_tps:.1f} agg tok/s)"
            )

    recs = [completed[it.item_id] for it in items]
    n_pass = sum(1 for r in recs if r["passed"])
    acc_pct = round(100.0 * n_pass / max(1, len(recs)), 2)
    avg_toks = round(sum(r["gen_tokens"] for r in recs) / max(1, len(recs)), 1)
    summary = {
        "run_name": run_name,
        "loop_r": loop_r,
        "reasoning_effort": reasoning_effort,
        "accuracy": acc_pct,
        "passed": n_pass,
        "total": len(recs),
        "avg_gen_tokens": avg_toks,
        "elapsed_sec": round(time.time() - t_run, 1),
    }
    (out_dir / f"{run_name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="/workspace/poc_results/fast_eval")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--try_kernels", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint)

    cfg = UpLoopConfig.from_dict(json.loads((ckpt / "uploop_config.json").read_text(encoding="utf-8")))

    # Try fused FLA/causal_conv1d kernels first if requested, else clean PyTorch fallback
    model = tokenizer = None
    if args.try_kernels:
        try:
            print("[fast_eval] Attempting load with use_kernels=True (Triton 3.9 fused FLA)...")
            model, tokenizer = load_qwen4_fp8("Qwen/Qwen4-35B-A3B-FP8", offload_visual_to_cpu=False, use_kernels=True)
            print("[fast_eval] SUCCESS loading with fused FLA kernels!")
        except Exception as exc:
            print(f"[fast_eval] use_kernels=True failed ({exc}); falling back to use_kernels=False.")
    if model is None:
        model, tokenizer = load_qwen4_fp8("Qwen/Qwen4-35B-A3B-FP8", offload_visual_to_cpu=False, use_kernels=False)

    apply_uploop(model, cfg)
    if (ckpt / "lora_adapter").exists():
        model = attach_uploop_lora(model, cfg)
    load_uploop_checkpoint(model, ckpt)

    # 1. OOD Held-Out NLL/PPL (MATH-500 solutions + HumanEval code) at R=1, 2, 3, 4 (~45 sec)
    print("\n========== 1. OUT-OF-DISTRIBUTION NLL/PPL (R=1, 2, 3, 4) ==========")
    ood_nll = eval_ood_nll(model, tokenizer, depths=(1, 2, 3, 4), n_math=32, n_code=32, max_len=768)

    # 2. Load hard benchmarks
    all_math = load_eval_suite(["math500"], max_per_task=None)
    hard_math_off = ([x for x in all_math if x.meta.get("level") == 5] + [x for x in all_math if x.meta.get("level") == 4])[:32]
    hard_math_low = [x for x in all_math if x.meta.get("level") == 5][:24]
    humaneval_items = load_eval_suite(["humaneval"], max_per_task=24)

    benchmarks: dict[str, dict[str, Any]] = {}

    # Suite A: Hard MATH-500 Level 4-5 with reasoning_effort="off" (PURE LATENT DEPTH!)
    print("\n========== 2. HARD MATH-500 (32 LVL 4-5, EFFORT=OFF — PURE LATENT DEPTH) ==========")
    benchmarks["math500_hard32_off"] = {}
    for r in (1, 2, 3, 4):
        benchmarks["math500_hard32_off"][f"R={r}"] = evaluate_batched(
            model, tokenizer, hard_math_off,
            run_name=f"math_hard32_off_R{r}", loop_r=r,
            reasoning_effort="off", max_new_tokens=768, batch_size=args.batch_size, out_dir=out_dir,
        )

    # Suite B: HumanEval Python Coding (24 problems, effort="off")
    print("\n========== 3. HUMANEVAL PYTHON (24 PROBLEMS, EFFORT=OFF) ==========")
    benchmarks["humaneval24_off"] = {}
    for r in (1, 2, 3):
        benchmarks["humaneval24_off"][f"R={r}"] = evaluate_batched(
            model, tokenizer, humaneval_items,
            run_name=f"humaneval24_off_R{r}", loop_r=r,
            reasoning_effort="off", max_new_tokens=512, batch_size=args.batch_size, out_dir=out_dir,
        )

    # Suite C: Level-5 MATH-500 (24 problems, effort="low")
    print("\n========== 4. LEVEL-5 MATH-500 (24 PROBLEMS, EFFORT=LOW) ==========")
    benchmarks["math500_lvl5_24_low"] = {}
    for r in (1, 2, 3):
        benchmarks["math500_lvl5_24_low"][f"R={r}"] = evaluate_batched(
            model, tokenizer, hard_math_low,
            run_name=f"math_lvl5_24_low_R{r}", loop_r=r,
            reasoning_effort="low", max_new_tokens=1536, batch_size=args.batch_size, out_dir=out_dir,
        )

    report = {
        "checkpoint": str(ckpt),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "gate_stats": get_gate_stats(model),
        "ood_nll": ood_nll,
        "benchmarks": benchmarks,
    }
    (out_dir / "FAST_EVAL_SUMMARY.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n============================================================")
    print("              FAST BATCHED EVAL SUMMARY")
    print("============================================================")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
