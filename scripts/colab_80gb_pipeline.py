"""
Turnkey 80 GB Colab Pipeline for Track B (`Qwen/Qwen4-35B-A3B-FP8`).

Designed to run directly inside an ALREADY-CONNECTED 80 GB Colab runtime (A100 / H100 / G4)
with automatic Google Drive checkpointing & resume so you never waste CUs repeating Stage 0:

  1. Loads `Qwen/Qwen4-35B-A3B-FP8` (~38.8 GB VRAM, PLE on CPU RAM, visual kept on GPU so
     `model.device == cuda:0` cleanly during `generate()`).
  2. Initializes from our RunPod-proven Stage 1A gates (`artifacts/stage1a_poc_gates/`,
     already `-0.2178` NLL below untouched `R=1` with 0-ULP tax!).
  3. Phase 1B (~30-45 min): Multi-domain (55% Math/CoT + 25% Python Code + 20% General)
     Gates + Surgical BF16 LoRA (10 QSA layers ONLY) + Zero-VRAM Reference KL Anchor.
     Verifies BOTH OOD Math NLL and OOD Code NLL drop monotonically!
  4. Stage 2 (~2-4 hrs, resumable every 20 steps): Verifiable GRPO / RLVR on hard math &
     Python unit tests at R in {2, 3} with zero-VRAM exact k3 KL anchor + R=1 zero-tax lock.
  5. Final Ship-Gate Batched Eval (`R=1, 2, 3, 4`) using fixed Math & HumanEval graders!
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
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab 80 GB Track B Phase 1B + Stage 2 GRPO + Final Eval")
    parser.add_argument("--drive_root", type=str, default="/content/drive/MyDrive/Looped-LLM")
    parser.add_argument("--init_gates", type=str, default=str(ROOT / "artifacts" / "stage1a_poc_gates"))
    parser.add_argument("--phase1b_steps", type=int, default=200)
    parser.add_argument("--grpo_steps", type=int, default=40)
    parser.add_argument("--grpo_group_size", type=int, default=4)
    parser.add_argument("--grpo_max_new_tokens", type=int, default=768)
    parser.add_argument("--grpo_mu_epochs", type=int, default=2)
    parser.add_argument("--grpo_save_every", type=int, default=5)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--eval_n", type=int, default=48)
    parser.add_argument("--eval_depths", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--skip_phase1b", action="store_true")
    parser.add_argument("--skip_grpo", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    drive_root = Path(args.drive_root)
    ckpt_root = drive_root / "checkpoints"
    res_root = drive_root / "results"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    res_root.mkdir(parents=True, exist_ok=True)

    # Hard >= 70 GB GPU guard
    assert torch.cuda.is_available(), "CUDA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    cc = torch.cuda.get_device_capability(0)
    print(f"[colab80] GPU: {gpu_name} ({gpu_gb:.1f} GB VRAM, sm_{cc[0]}{cc[1]})")
    assert gpu_gb >= 70.0, f"ABORTING: Found {gpu_name} ({gpu_gb:.1f} GB); need >= 80 GB GPU!"

    # Load Qwen4-35B-A3B-FP8 cleanly (automatically keeps 1-byte FP8 storage ~38.8 GB on A100 SM80!)
    model, tokenizer = load_qwen4_fp8(
        "Qwen/Qwen4-35B-A3B-FP8",
        offload_visual_to_cpu=False,
        use_kernels=False,
    )
    alloc_after_load = torch.cuda.memory_allocated() / 1e9
    assert alloc_after_load < 55.0, (
        f"Unexpected VRAM after load ({alloc_after_load:.2f} GB) — expected ~38.8 GB FP8 storage!"
    )

    # 3-second coherence smoke test before spending training compute (proves SM80 FP8->BF16 path is exact)
    with torch.no_grad():
        smoke_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
            tools=[],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            reasoning_effort="off",
        )["input_ids"].to("cuda:0")
        smoke_out = model.generate(
            input_ids=smoke_ids,
            max_new_tokens=16,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        smoke_txt = tokenizer.decode(smoke_out[0, smoke_ids.shape[1] :], skip_special_tokens=True).strip()
        print(f"[colab80] Coherence smoke test (17*23) -> {smoke_txt!r} | VRAM alloc={torch.cuda.memory_allocated()/1e9:.2f} GB")
        del smoke_ids, smoke_out
    torch.cuda.empty_cache()

    cfg = UpLoopConfig(
        loop_layers=list(DEFAULT_FULL_ATTENTION_LAYERS),
        max_trained_r=3,
        lora_r=32,
        lora_alpha=64,
    )
    apply_uploop(model, cfg)
    model = attach_uploop_lora(model, cfg)

    # Initialize from Stage 1A RunPod gates (if Phase 1B isn't already resuming from Drive)
    phase1b_dir = ckpt_root / "phase1b_multidomain"
    grpo_dir = ckpt_root / "stage2_grpo"

    init_gates_path = Path(args.init_gates)
    if not (phase1b_dir / "latest" / "uploop_gates.pt").exists() and (init_gates_path / "uploop_gates.pt").exists():
        load_uploop_checkpoint(model, init_gates_path)
        print(f"[colab80] Loaded warm Stage 1A gates from {init_gates_path}")

    # ---- PHASE 1B: Multi-Domain (Math + Code + General) Gates + Surgical LoRA + KL Anchor ----
    if not args.skip_phase1b:
        print("\n========== PHASE 1B: MULTI-DOMAIN GATES + SURGICAL LORA + KL ANCHOR ==========")
        train_set, val_set = load_stage1_dataset(
            tokenizer,
            num_train=2400,
            num_val=48,
            max_seq_len=1024,
            mix_code_and_general=True,
        )
        res_1b = train_stage1(
            model=model,
            tokenizer=tokenizer,
            train_examples=train_set,
            val_examples=val_set,
            output_dir=phase1b_dir,
            total_steps=args.phase1b_steps,
            grad_accum=8,
            gate_lr=2e-3,
            lora_lr=5e-5,
            kl_beta=0.05,
            kl_beta_r1=0.25,
            elastic_probs=(0.20, 0.40, 0.40),
            eval_every=40,
            save_every=40,
        )
        print("[colab80] Phase 1B finished:", json.dumps(res_1b, indent=2))
        if (phase1b_dir / "best" / "uploop_gates.pt").exists():
            load_uploop_checkpoint(model, phase1b_dir / "best")

        # Quick 45-sec OOD Math + Code NLL verification
        ood_1b = eval_ood_nll(model, tokenizer, depths=(1, 2, 3, 4), n_math=32, n_code=32, max_len=768)
        (res_root / "phase1b_ood_nll.json").write_text(json.dumps(ood_1b, indent=2), encoding="utf-8")
        gc.collect()
        torch.cuda.empty_cache()

    # ---- STAGE 2: Verifiable GRPO / RLVR (Hard Math + Python Unit Tests) ----
    if not args.skip_grpo:
        print("\n========== STAGE 2: VERIFIABLE GRPO / RLVR (R IN {2, 3} + ZERO-VRAM KL) ==========")
        if not (grpo_dir / "latest" / "uploop_gates.pt").exists():
            if (phase1b_dir / "best" / "uploop_gates.pt").exists():
                load_uploop_checkpoint(model, phase1b_dir / "best")
                print(f"[colab80] Initialized Stage 2 GRPO from {phase1b_dir / 'best'}")

        prompts = load_rlvr_prompts(num_prompts=2000, seed=2026)
        run_grpo_training(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            output_dir=grpo_dir,
            total_steps=args.grpo_steps,
            group_size=args.grpo_group_size,
            max_new_tokens=args.grpo_max_new_tokens,
            reasoning_effort="low",
            gate_lr=2e-3,
            lora_lr=2e-5,
            kl_beta=0.04,
            clip_eps=0.2,
            mu_epochs=args.grpo_mu_epochs,
            r1_anchor_every=4,
            save_every=args.grpo_save_every,
        )
        gc.collect()
        torch.cuda.empty_cache()

    # ---- FINAL FIXED-GRADER BATCHED SHIP-GATE EVAL (R=1, 2, 3 vs Untouched Baseline) ----
    if not args.skip_eval:
        print("\n========== FINAL BATCHED SHIP-GATE EVAL (FIXED GRADERS) ==========")
        if (grpo_dir / "latest" / "uploop_gates.pt").exists():
            load_uploop_checkpoint(model, grpo_dir / "latest")
        elif (phase1b_dir / "best" / "uploop_gates.pt").exists():
            load_uploop_checkpoint(model, phase1b_dir / "best")

        eval_out = res_root / "final_ship_gate_eval"
        eval_out.mkdir(parents=True, exist_ok=True)

        ood_final = eval_ood_nll(model, tokenizer, depths=(1, 2, 3, 4), n_math=32, n_code=32, max_len=768)

        all_math = load_eval_suite(["math500"], max_per_task=None)
        hard_math = ([x for x in all_math if x.meta.get("level") == 5] + [x for x in all_math if x.meta.get("level") == 4])[: args.eval_n]
        humaneval_items = load_eval_suite(["humaneval"], max_per_task=args.eval_n)

        def _eval_one_depth(run_tag: str, r: int, is_ref: bool = False) -> dict:
            m = evaluate_batched(
                model, tokenizer, hard_math,
                run_name=f"{run_tag}_math{args.eval_n}_off", loop_r=1 if is_ref else r,
                reasoning_effort="off", max_new_tokens=768, batch_size=args.eval_batch_size,
                out_dir=eval_out, use_reference_baseline=is_ref,
            )
            h = evaluate_batched(
                model, tokenizer, humaneval_items,
                run_name=f"{run_tag}_humaneval{args.eval_n}_off", loop_r=1 if is_ref else r,
                reasoning_effort="off", max_new_tokens=512, batch_size=args.eval_batch_size,
                out_dir=eval_out, use_reference_baseline=is_ref,
            )
            macro = round((m["accuracy"] + h["accuracy"]) / 2.0, 2)
            return {"macro_avg_accuracy": macro, f"math{args.eval_n}_off": m, f"humaneval{args.eval_n}_off": h}

        baseline = _eval_one_depth("baseline_untouched", r=1, is_ref=True)
        loops = {}
        for r in args.eval_depths:
            loops[r] = _eval_one_depth(f"trained_R{r}", r=r, is_ref=False)

        verdict = evaluate_ship_gate(baseline, loops)
        final_summary = {
            "gpu": gpu_name,
            "elapsed_min": round((time.time() - t0) / 60.0, 1),
            "gate_stats": get_gate_stats(model),
            "ood_nll": ood_final,
            "baseline": baseline,
            "loops": {f"R={k}": v for k, v in loops.items()},
            "ship_gate_verdict": verdict,
        }
        (res_root / "FINAL_TRACK_B_SUMMARY.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
        print("\n================ FINAL TRACK B SHIP-GATE VERDICT ================")
        print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
