"""
Zero-waste ~100-minute Proof-of-Concept Runner for Track B (Qwen4-35B-A3B-FP8) on RunPod
(RTX PRO 6000 WK 96 GB Blackwell / H100 80 GB / A100 80 GB).

Runs all 4 decisive checks end-to-end and saves every artifact + tiny ~1.3 MB `uploop_gates.pt`
into `poc_results/` so you know cleanly whether surgical 10-layer UpLoop works on Qwen4-35B-A3B
for under ~$5.00 total:

  Step 1 (~5 min):  Load Qwen4-35B-A3B-FP8, 1-prompt Blackwell FP8 coherence sanity check,
                    Step-0 0-ULP parity check (R=1/2/3), and strict 1x KV/QSA cache invariance.
  Step 2 (~12 min): Stage 0 Layer Importance & Zero-Shot 2-Loop Sensitivity Probe across all
                    10 full-attention layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39].
  Step 3 (~45 min): Stage 1A `--gates_only` training (~100 steps on hard reasoning/math traces):
                    R=1 stays mathematically 0-ULP identical to untouched Qwen4-35B-A3B while
                    the 327K UpLoop gates wake up. Logs held-out val NLL(R=1, R=2, R=3) every 25 steps!
  Step 4 (~30 min): Head-to-head 40-problem Hard MATH-500 (Level 4-5) eval at:
                    R=1 (= exact untouched Qwen4-35B-A3B) vs R=2 vs R=3!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Blackwell sm_120 (RTX PRO 6000) safety: force Triton finegrained-fp8 fallback over DeepGEMM
# to avoid float32-scale UE8M0 rounding issues (transformers #47030).
os.environ.setdefault("TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from src.eval_harness import EvalItem, evaluate_model, load_eval_suite, parse_qwen4_output
from src.probe_layers import run_layer_probe
from src.train_uploop_sft import evaluate_loop_monotonicity, load_stage1_dataset, train_stage1
from src.uploop_qwen4 import (
    DEFAULT_FULL_ATTENTION_LAYERS,
    UpLoopConfig,
    apply_uploop,
    get_gate_stats,
    get_looped_layers,
    get_text_model,
    load_qwen4_fp8,
    load_uploop_checkpoint,
    loop_depth_context,
    verify_step0_parity,
)


@torch.no_grad()
def run_coherence_sanity_check(model: torch.nn.Module, tokenizer) -> str:
    """Verify Qwen4-35B-A3B-FP8 generates coherent math output on this GPU architecture."""
    model.eval()
    device = next(p.device for p in get_text_model(model).embed_tokens.parameters() if p.device.type != "meta")
    messages = [{"role": "user", "content": "Compute 17 * 23. Reply concisely with the final integer inside \\boxed{}."}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tools=[],
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
        reasoning_effort="low",
        preserve_thinking=True,
    )
    input_ids = inputs["input_ids"].to(device)
    eos_ids = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    with loop_depth_context(model, 1):
        out = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=128,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
    gen_only = out[0, input_ids.shape[1] :].tolist()
    _, content = parse_qwen4_output(tokenizer, gen_only)
    raw = tokenizer.decode(gen_only, skip_special_tokens=True)
    text = content or raw
    print(f"[poc] Coherence check (17*23 == 391): {text!r}")
    assert "391" in text, f"FP8 coherence sanity check FAILED! Output did not contain 391: {text!r}"
    return text


def select_hard_math500_items(count: int = 40) -> list[EvalItem]:
    """Pick the hardest Level 5 (and Level 4) MATH-500 items so R=2/3 has real room above R=1."""
    all_math = load_eval_suite(["math500"], max_per_task=None)
    lvl5 = [it for it in all_math if it.meta.get("level") == 5]
    lvl4 = [it for it in all_math if it.meta.get("level") == 4]
    hard = (lvl5 + lvl4)[:count]
    print(
        f"[poc] Selected {len(hard)} hard MATH-500 items "
        f"(Level 5: {sum(1 for x in hard if x.meta.get('level') == 5)}, "
        f"Level 4: {sum(1 for x in hard if x.meta.get('level') == 4)})"
    )
    return hard


def main() -> None:
    parser = argparse.ArgumentParser(description="RunPod ~100-min Track B Qwen4-35B-A3B Proof-of-Concept")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--out_dir", type=str, default="poc_results")
    parser.add_argument("--probe_samples", type=int, default=12)
    parser.add_argument("--train_steps", type=int, default=100)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--gate_lr", type=float, default=5e-3)
    parser.add_argument("--eval_count", type=int, default=40)
    parser.add_argument("--eval_max_tokens", type=int, default=1536)
    parser.add_argument("--reasoning_effort", type=str, default="low", choices=["off", "low", "high"])
    parser.add_argument("--skip_probe", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    args = parser.parse_args()

    t_global = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Hard GPU check
    assert torch.cuda.is_available(), "CUDA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[poc] GPU: {gpu_name} ({gpu_gb:.1f} GB VRAM)")
    assert gpu_gb >= 70.0, f"Need >= 70 GB VRAM for Qwen4-35B-A3B-FP8, found {gpu_gb:.1f} GB ({gpu_name})."

    # ---- Step 1: Load Model, FP8 Coherence Sanity Check, 0-ULP Parity & 1x KV Cache ----
    print("\n========== STEP 1: LOAD + COHERENCE + 0-ULP PARITY ==========")
    model, tokenizer = load_qwen4_fp8(args.model_id, offload_visual_to_cpu=False)
    cfg = UpLoopConfig(loop_layers=list(DEFAULT_FULL_ATTENTION_LAYERS), max_trained_r=3)
    apply_uploop(model, cfg)

    coherence = run_coherence_sanity_check(model, tokenizer)
    parity = verify_step0_parity(model, tokenizer, test_nonzero_cache_parity=True)
    print(json.dumps(parity, indent=2))
    (out / "step0_parity.json").write_text(json.dumps({"gpu": gpu_name, "coherence": coherence, **parity}, indent=2))
    assert parity["step0_parity_passed"], "Step-0 0-ULP parity FAILED!"
    assert parity["kv_cache_is_strict_1x"], "Strict 1x KV cache invariant FAILED!"
    print(f"[poc] Step 1 DONE in {(time.time() - t_global)/60:.1f} min")

    # ---- Step 2: Fast 10-Layer Importance & Zero-Shot 2-Loop Probe ----
    probe_report = None
    if not args.skip_probe:
        print("\n========== STEP 2: 10-LAYER PROBE ==========")
        probe_report = run_layer_probe(
            model,
            tokenizer,
            candidate_layers=list(DEFAULT_FULL_ATTENTION_LAYERS),
            num_samples=args.probe_samples,
            max_seq_len=512,
            use_hf_datasets=True,
            output_path=out / "layer_probe.json",
        )
        print(f"[poc] Step 2 DONE in {(time.time() - t_global)/60:.1f} min total")

    # ---- Step 3: Stage 1A Gates-Only Training (R=1 Strictly 0-ULP Untouched Baseline!) ----
    print("\n========== STEP 3: GATES-ONLY TRAINING (100% ZERO 1-LOOP TAX) ==========")
    for p in model.parameters():
        p.requires_grad_(False)
    for lyr in get_looped_layers(model):
        for p in list(lyr.uploop_gate_attn) + list(lyr.uploop_gate_mlp):
            p.requires_grad_(True)

    train_set, val_set = load_stage1_dataset(
        tokenizer,
        dataset_name="open-thoughts/OpenThoughts-114k",
        num_train=1200,
        num_val=32,
        max_seq_len=args.max_seq_len,
    )
    train_summary = train_stage1(
        model=model,
        tokenizer=tokenizer,
        train_examples=train_set,
        val_examples=val_set,
        output_dir=out / "ckpt_gates_only",
        total_steps=args.train_steps,
        grad_accum=args.grad_accum,
        gate_lr=args.gate_lr,
        lora_lr=0.0,
        kl_beta=0.02,
        kl_beta_r1=0.0,
        elastic_probs=(0.0, 0.50, 0.50),
        eval_every=25,
        save_every=50,
    )
    print(f"[poc] Step 3 DONE in {(time.time() - t_global)/60:.1f} min total")
    print("[poc] Final monotonicity metrics:", json.dumps(train_summary["final_val"], indent=2))

    # Load best gates checkpoint for eval
    best_ckpt = out / "ckpt_gates_only" / "best"
    if (best_ckpt / "uploop_gates.pt").exists():
        load_uploop_checkpoint(model, best_ckpt)

    # ---- Step 4: Hard MATH-500 (Level 4-5) Head-to-Head: R=1 (Baseline) vs R=2 vs R=3 ----
    eval_results: dict[str, dict] = {}
    if not args.skip_eval:
        print("\n========== STEP 4: HARD MATH-500 (LVL 4-5) R=1 (BASE) vs R=2 vs R=3 ==========")
        hard_items = select_hard_math500_items(count=args.eval_count)
        for r in (1, 2, 3):
            res = evaluate_model(
                model=model,
                tokenizer=tokenizer,
                items=hard_items,
                run_name=f"poc_hard_math_R{r}_{args.reasoning_effort}",
                loop_r=r,
                use_reference_baseline=(r == 1),
                reasoning_effort=args.reasoning_effort,
                max_new_tokens=args.eval_max_tokens,
                temperature=0.0,
                output_dir=out,
            )
            eval_results[f"R={r}"] = res

    total_min = round((time.time() - t_global) / 60.0, 2)
    final_report = {
        "gpu": gpu_name,
        "total_minutes": total_min,
        "step0_parity_passed": parity["step0_parity_passed"],
        "kv_cache_is_strict_1x": parity["kv_cache_is_strict_1x"],
        "train_val_monotonicity": train_summary["final_val"],
        "gate_stats": get_gate_stats(model),
        "hard_math500_eval": {
            k: {
                "accuracy": v["macro_avg_accuracy"],
                "passed": v["tasks"]["math500"]["passed"],
                "total": v["tasks"]["math500"]["total"],
                "avg_gen_tokens": v["tasks"]["math500"]["avg_gen_tokens"],
                "avg_tok_per_sec": v["tasks"]["math500"]["avg_tok_per_sec"],
            }
            for k, v in eval_results.items()
        },
    }
    (out / "POC_SUMMARY.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")

    print("\n============================================================")
    print("           TRACK B QWEN4-35B-A3B POC SUMMARY")
    print("============================================================")
    print(json.dumps(final_report, indent=2))
    print(f"\nAll artifacts saved to: {out.resolve()}")
    print("DON'T FORGET TO DOWNLOAD poc_results/ AND TERMINATE YOUR RUNPOD POD!")


if __name__ == "__main__":
    main()
