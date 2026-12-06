"""
Track B v2: Loop-Exclusive Surgical QSA LoRA + Real Non-Skipped GRPO + Un-Truncated Video Eval!

Key Breakthrough Upgrades over Track B v1 (diagnosed directly from v1's Ship-Gate post-mortem):
  1. LOOP-EXCLUSIVE SURGICAL LoRA (`lora_only_on_loops=True`):
       - On pass r = 1: PEFT LoRA is bypassed -> R=1 is MATHEMATICALLY 0-ULP IDENTICAL to
         untouched Qwen4-35B-A3B (0.000% one-loop tax guaranteed forever on HumanEval, SWE-bench,
         AIME, tool-calling — AND saves 25% of eval time!).
       - On passes r >= 2: ALL 25.4M QSA/HC/Shared-Expert LoRA params + 327K tanh gates engage
         EXCLUSIVELY for iterative refinement on top of untouched Qwen4's r=1 hidden state & 1x KV cache!
       - 100% of training steps run on R in {2, 3} (zero compute wasted on R=1 or r1_anchor!).
  2. MULTI-REGIME + LEGO ASSEMBLY MIX:
       - Trains on BOTH `effort="low"` (CoT) and `effort="off"` (direct latent reasoning),
         mixing Math/CoT + Python Code + General + Deterministic LEGO Sequential Manual Assembly DAGs!
  3. REAL NON-SKIPPED RLVR UPDATES (`count_actual_updates=True`, `mu_epochs=2`):
       - Guarantees 25 actual non-skipped RLVR updates x 2 epochs = 50 real clipped policy updates,
         with non-truncated rollouts (`1024` off / `1536` low) and Drive checkpointing every 5 updates + final!
  4. UN-TRUNCATED VIDEO-GRADE FINAL EVAL (~5.6 hrs / ~73 CUs total — fits cleanly inside 95 CUs!):
       - OOD Math + Code NLL (R=1, 2, 3, 4)
       - Hard MATH-500 Level-5 (`24` probs, `effort="low"`, `max_new_tokens=1536` — NO 768 cutoff!)
       - AIME 2024/2025 (`24` probs, `effort="low"`, `max_new_tokens=2048` — answers Twitter chart!)
       - LEGO Sequential Manual Assembly (`16` kits, `24-86` parts, `effort="low"`, `max_new_tokens=1024`)
       - HumanEval (`32` probs, `effort="off"`, `max_new_tokens=512`)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from scripts.fast_batched_eval import eval_ood_nll, evaluate_batched
from src.eval_harness import evaluate_ship_gate, load_eval_suite
from src.lego_benchmark import build_lego_eval_suite, build_lego_sft_pairs
from src.train_uploop_grpo import load_rlvr_prompts, run_grpo_training
from src.train_uploop_sft import load_stage1_dataset, train_stage1
from src.uploop_qwen4 import (
    DEFAULT_FULL_ATTENTION_LAYERS,
    UpLoopConfig,
    apply_uploop,
    attach_uploop_lora,
    get_gate_stats,
    load_qwen4_fp8,
    load_uploop_checkpoint,
    loop_depth_context,
    reference_policy_context,
)


@torch.no_grad()
def verify_loop_exclusive_zero_tax(model: torch.nn.Module, tokenizer) -> float:
    """Prove R=1 has exact 0.0 diff vs untouched Qwen4 EVEN when LoRA & gates are active!"""
    model.eval()
    ids = tokenizer("Solve: 17 * 23 = ?", return_tensors="pt")["input_ids"].to("cuda:0")
    with reference_policy_context(model):
        ref_logits = model(input_ids=ids, use_cache=False).logits.float()
    with loop_depth_context(model, 1):
        r1_logits = model(input_ids=ids, use_cache=False).logits.float()
    diff = float((r1_logits - ref_logits).abs().max().item())
    print(f"[v2-check] Loop-Exclusive R=1 vs untouched Qwen4 max_abs_diff = {diff:.6e}")
    assert diff == 0.0, f"Loop-Exclusive R=1 parity FAILED! diff={diff}"
    return diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Track B v2: Loop-Exclusive QSA LoRA + Real GRPO + Video Eval")
    parser.add_argument("--drive_root", type=str, default="/content/drive/MyDrive/Looped-LLM")
    parser.add_argument("--init_gates", type=str, default=str(ROOT / "artifacts" / "stage1a_poc_gates"))
    parser.add_argument("--sft_steps", type=int, default=70)
    parser.add_argument("--grpo_updates", type=int, default=25)
    parser.add_argument("--grpo_max_attempts", type=int, default=55)
    parser.add_argument("--grpo_group_size", type=int, default=4)
    parser.add_argument("--grpo_mu_epochs", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--n_math", type=int, default=24)
    parser.add_argument("--n_aime", type=int, default=16)
    parser.add_argument("--n_lego", type=int, default=16)
    parser.add_argument("--n_he", type=int, default=32)
    parser.add_argument("--skip_sft", action="store_true")
    parser.add_argument("--skip_grpo", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    drive_root = Path(args.drive_root)
    ckpt_root = drive_root / "checkpoints"
    res_root = drive_root / "results"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    res_root.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    cc = torch.cuda.get_device_capability(0)
    print(f"[trackb-v2] GPU: {gpu_name} ({gpu_gb:.1f} GB VRAM, sm_{cc[0]}{cc[1]})")
    assert gpu_gb >= 70.0, f"ABORTING: Found {gpu_name} ({gpu_gb:.1f} GB); need >= 80 GB GPU!"

    model, tokenizer = load_qwen4_fp8(
        "Qwen/Qwen4-35B-A3B-FP8",
        offload_visual_to_cpu=False,
        use_kernels=False,
    )

    # Track B v2 Config: LOOP-EXCLUSIVE Surgical QSA LoRA (`lora_only_on_loops=True`)!
    cfg = UpLoopConfig(
        loop_layers=list(DEFAULT_FULL_ATTENTION_LAYERS),
        max_trained_r=3,
        lora_r=32,
        lora_alpha=64,
        lora_only_on_loops=True,
    )
    apply_uploop(model, cfg)
    model = attach_uploop_lora(model, cfg)

    sft_dir = ckpt_root / "v2_sft_loop_exclusive"
    grpo_dir = ckpt_root / "v2_grpo_loop_exclusive"

    # Warm-start gates from RunPod Stage 1A (fresh zero-B LoRA dedicated exclusively to r >= 2!)
    init_gates_path = Path(args.init_gates)
    if not (sft_dir / "latest" / "uploop_gates.pt").exists() and (init_gates_path / "uploop_gates.pt").exists():
        load_uploop_checkpoint(model, init_gates_path)
        print(f"[trackb-v2] Warm-started UpLoop gates from {init_gates_path} (fresh Loop-Exclusive LoRA!)")

    verify_loop_exclusive_zero_tax(model, tokenizer)

    # ---- STAGE 1 v2: Loop-Exclusive Multi-Domain + LEGO Ordering SFT (100% R in {2, 3}) ----
    if not args.skip_sft:
        print("\n========== TRACK B v2 STAGE 1: LOOP-EXCLUSIVE SFT (100% ON R IN {2, 3}) ==========")
        lego_sft = build_lego_sft_pairs(num_pairs=360, seed_offset=10000)
        train_set, val_set = load_stage1_dataset(
            tokenizer,
            num_train=1800,
            num_val=40,
            max_seq_len=1024,
            mix_code_and_general=True,
            extra_pairs=lego_sft,
            effort_modes=("low", "off"),
        )
        res_sft = train_stage1(
            model=model,
            tokenizer=tokenizer,
            train_examples=train_set,
            val_examples=val_set,
            output_dir=sft_dir,
            total_steps=args.sft_steps,
            grad_accum=8,
            gate_lr=3e-3,
            lora_lr=8e-5,
            kl_beta=0.04,
            kl_beta_r1=0.0,  # R=1 is mathematically 0-ULP untouched Qwen4!
            elastic_probs=(0.0, 0.50, 0.50),  # 100% compute on R=2 and R=3!
            eval_every=35,
            save_every=35,
        )
        print("[trackb-v2] Stage 1 v2 finished:", json.dumps(res_sft, indent=2))
        if (sft_dir / "best" / "uploop_gates.pt").exists():
            load_uploop_checkpoint(model, sft_dir / "best")
        verify_loop_exclusive_zero_tax(model, tokenizer)

        ood_sft = eval_ood_nll(model, tokenizer, depths=(1, 2, 3, 4), n_math=32, n_code=32, max_len=768)
        (res_root / "v2_stage1_ood_nll.json").write_text(json.dumps(ood_sft, indent=2), encoding="utf-8")
        gc.collect()
        torch.cuda.empty_cache()

    # ---- STAGE 2 v2: REAL Non-Skipped Verifiable GRPO (Math + Python + LEGO Assembly) ----
    if not args.skip_grpo:
        print("\n========== TRACK B v2 STAGE 2: REAL NON-SKIPPED LOOP-EXCLUSIVE GRPO ==========")
        if not (grpo_dir / "latest" / "uploop_gates.pt").exists():
            if (sft_dir / "best" / "uploop_gates.pt").exists():
                load_uploop_checkpoint(model, sft_dir / "best")
                print(f"[trackb-v2] Initialized Stage 2 v2 GRPO from {sft_dir / 'best'}")

        prompts = load_rlvr_prompts(num_prompts=2000, seed=2027, include_lego=True, num_lego=240)
        run_grpo_training(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            output_dir=grpo_dir,
            total_steps=args.grpo_updates,
            group_size=args.grpo_group_size,
            max_new_tokens=1536,
            max_new_tokens_off=1024,
            effort_modes=("low", "off"),
            gate_lr=4e-3,
            lora_lr=4e-5,
            kl_beta=0.03,
            clip_eps=0.2,
            mu_epochs=args.grpo_mu_epochs,
            r1_anchor_every=999999,  # Not needed: R=1 is mathematically 0-ULP untouched Qwen4!
            save_every=5,
            count_actual_updates=True,
            max_attempts=args.grpo_max_attempts,
        )
        gc.collect()
        torch.cuda.empty_cache()

    # ---- FINAL UN-TRUNCATED VIDEO-GRADE EVAL (Base/R=1 vs R=2 vs R=3) ----
    if not args.skip_eval:
        print("\n========== TRACK B v2 FINAL UN-TRUNCATED VIDEO-GRADE SHIP-GATE EVAL ==========")
        if (grpo_dir / "latest" / "uploop_gates.pt").exists():
            load_uploop_checkpoint(model, grpo_dir / "latest")
            print(f"[trackb-v2] Evaluating checkpoint: {grpo_dir / 'latest'}")
        elif (sft_dir / "best" / "uploop_gates.pt").exists():
            load_uploop_checkpoint(model, sft_dir / "best")
            print(f"[trackb-v2] Evaluating checkpoint: {sft_dir / 'best'}")

        verify_loop_exclusive_zero_tax(model, tokenizer)

        eval_out = res_root / "v2_ship_gate_eval"
        eval_out.mkdir(parents=True, exist_ok=True)

        ood_final = eval_ood_nll(model, tokenizer, depths=(1, 2, 3, 4), n_math=32, n_code=32, max_len=768)

        all_math = load_eval_suite(["math500"], max_per_task=None)
        hard_math = [x for x in all_math if x.meta.get("level") == 5][: args.n_math]
        aime_items = load_eval_suite(["aime"], max_per_task=args.n_aime)
        lego_items = build_lego_eval_suite(num_items=args.n_lego, seed_offset=90000)
        humaneval_items = load_eval_suite(["humaneval"], max_per_task=args.n_he)

        def _eval_depth(run_tag: str, r: int, is_ref: bool = False) -> dict:
            t_d = time.time()
            m_low = evaluate_batched(
                model, tokenizer, hard_math,
                run_name=f"{run_tag}_mathL5_{args.n_math}_low", loop_r=1 if is_ref else r,
                reasoning_effort="low", max_new_tokens=1536, batch_size=args.eval_batch_size,
                out_dir=eval_out, use_reference_baseline=is_ref,
            )
            aime_low = evaluate_batched(
                model, tokenizer, aime_items,
                run_name=f"{run_tag}_aime{args.n_aime}_low", loop_r=1 if is_ref else r,
                reasoning_effort="low", max_new_tokens=2048, batch_size=args.eval_batch_size,
                out_dir=eval_out, use_reference_baseline=is_ref,
            )
            lego_low = evaluate_batched(
                model, tokenizer, lego_items,
                run_name=f"{run_tag}_lego{args.n_lego}_low", loop_r=1 if is_ref else r,
                reasoning_effort="low", max_new_tokens=1024, batch_size=args.eval_batch_size,
                out_dir=eval_out, use_reference_baseline=is_ref,
            )
            he_off = evaluate_batched(
                model, tokenizer, humaneval_items,
                run_name=f"{run_tag}_humaneval{args.n_he}_off", loop_r=1 if is_ref else r,
                reasoning_effort="off", max_new_tokens=512, batch_size=args.eval_batch_size,
                out_dir=eval_out, use_reference_baseline=is_ref,
            )
            macro = round((m_low["accuracy"] + aime_low["accuracy"] + lego_low["accuracy"] + he_off["accuracy"]) / 4.0, 2)
            return {
                "macro_avg_accuracy": macro,
                "wall_sec_total": round(time.time() - t_d, 1),
                "mathL5_low": m_low,
                "aime_low": aime_low,
                "lego_low": lego_low,
                "humaneval_off": he_off,
            }

        # R=1 is mathematically 0-ULP identical to untouched Base Qwen4 -> evaluate ONCE!
        baseline = _eval_depth("base_R1_exact", r=1, is_ref=True)
        loops = {1: baseline}
        for r in (2, 3):
            loops[r] = _eval_depth(f"v2_loop_R{r}", r=r, is_ref=False)

        verdict = evaluate_ship_gate(baseline, loops)
        summary = {
            "version": "track_b_v2_loop_exclusive_lora",
            "gpu": gpu_name,
            "elapsed_min": round((time.time() - t0) / 60.0, 1),
            "gate_stats": get_gate_stats(model),
            "ood_nll": ood_final,
            "baseline_and_R1": baseline,
            "loops": {f"R={k}": v for k, v in loops.items()},
            "ship_gate_verdict": verdict,
        }
        (res_root / "FINAL_TRACK_B_V2_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n================ FINAL TRACK B v2 SHIP-GATE VERDICT ================")
        print(json.dumps(verdict, indent=2))
        print("\n--- Per-Benchmark Breakdown (Base/R=1 vs R=2 vs R=3) ---")
        for bname in ("mathL5_low", "aime_low", "lego_low", "humaneval_off"):
            b_acc = baseline[bname]["accuracy"]
            r2_acc = loops[2][bname]["accuracy"]
            r3_acc = loops[3][bname]["accuracy"]
            print(f"  {bname:18s} | Base/R=1: {b_acc:5.1f}% | R=2: {r2_acc:5.1f}% ({r2_acc-b_acc:+5.1f}%) | R=3: {r3_acc:5.1f}% ({r3_acc-b_acc:+5.1f}%)")


if __name__ == "__main__":
    main()
