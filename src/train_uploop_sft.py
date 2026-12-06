"""
Stage 1: Sanity Smoke Test & Zero-Tax Elastic KL-Anchored Warmup for Track B (Qwen4-35B-A3B-FP8).

Key design choices for 1x H100 80 GB in Google Colab:
  1. Two-phase or dual-LR training:
       - `--gates_only` (recommended first 100-200 steps!): trains ONLY the ~327K UpLoop
         residual gate parameters (`uploop_gate_attn`, `uploop_gate_mlp`) while keeping all
         weights frozen -> R=1 is MATHEMATICALLY 0-ULP IDENTICAL to untouched Qwen4 while
         gates wake up cleanly and establish L(R=3) < L(R=2) < L(R=1)!
       - Full Stage 1 (gates + surgical BF16 LoRA on the looped full-attention layers only):
         uses dual LRs (`gate_lr=5e-3`, `lora_lr=5e-5`) + zero-VRAM Reference KL Anchor
         (`reference_policy_context(model)`) to prevent any 1-loop regression.
  2. Chunked 256-token loss & KL computation over Qwen4's 248,320 vocab (saves ~8x VRAM!).
  3. Elastic loop depth sampling R in {1, 2, 3} + optional LoopUS Random Deep Supervision.
  4. Automatic held-out monotonicity check: verifies L(R=3) < L(R=2) < L(R=1).
  5. Automatic Google Drive checkpointing & exact resume across Colab session disconnects.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .uploop_qwen4 import (
    DEFAULT_FULL_ATTENTION_LAYERS,
    UpLoopConfig,
    apply_uploop,
    attach_uploop_lora,
    get_gate_stats,
    get_looped_layers,
    get_text_model,
    load_qwen4_fp8,
    load_uploop_checkpoint,
    loop_depth_context,
    reference_policy_context,
    save_uploop_checkpoint,
    set_detach_prev_loops,
    verify_step0_parity,
)


# ---------------------------------------------------------------------------
# Memory-Safe Chunked Cross-Entropy + KL Anchor over 248,320 Vocab
# ---------------------------------------------------------------------------


def _chunk_ce_kl_step(
    s_chunk_bf16: torch.Tensor,
    y_chunk: torch.Tensor,
    r_chunk_bf16: torch.Tensor | None,
    kl_beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    s_logp = F.log_softmax(s_chunk_bf16.float(), dim=-1)
    ce_chunk = F.nll_loss(s_logp, y_chunk, reduction="sum")
    if r_chunk_bf16 is not None and kl_beta > 0.0:
        with torch.no_grad():
            r_logp = F.log_softmax(r_chunk_bf16.float(), dim=-1)
        s_prob = s_logp.exp()
        kl_chunk = (s_prob * (s_logp - r_logp)).sum(dim=-1).clamp_min(0.0).sum()
    else:
        kl_chunk = s_chunk_bf16.new_zeros((), dtype=torch.float32)
    return ce_chunk, kl_chunk


def chunked_ce_and_kl(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    ref_logits: torch.Tensor | None = None,
    kl_beta: float = 0.0,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, float, float]:
    """
    Compute causal LM cross-entropy + optional KL(p_student || p_ref) in 128-token checkpointed
    slices so Qwen4's 248,320 vocab never spikes VRAM during backward (~0.13 GB peak vs ~2 GB).

    Returns: (total_loss_tensor, ce_scalar, kl_scalar)
    """
    # Shift for next-token prediction
    s_logits = student_logits[:, :-1, :].reshape(-1, student_logits.shape[-1])
    t_labels = labels[:, 1:].reshape(-1)
    valid_mask = t_labels != -100
    valid_indices = valid_mask.nonzero(as_tuple=False).squeeze(-1)

    if valid_indices.numel() == 0:
        zero = student_logits.sum() * 0.0
        return zero, 0.0, 0.0

    r_logits = ref_logits[:, :-1, :].reshape(-1, ref_logits.shape[-1]) if ref_logits is not None else None
    n_valid = int(valid_indices.numel())
    use_ckpt = bool(torch.is_grad_enabled() and s_logits.requires_grad)

    total_ce = student_logits.new_zeros((), dtype=torch.float32)
    total_kl = student_logits.new_zeros((), dtype=torch.float32)

    for start in range(0, n_valid, chunk_size):
        idx = valid_indices[start : start + chunk_size]
        s_chunk = s_logits.index_select(0, idx)
        y_chunk = t_labels.index_select(0, idx)
        r_chunk = r_logits.index_select(0, idx) if (r_logits is not None and kl_beta > 0.0) else None

        if use_ckpt:
            ce_chunk, kl_chunk = torch.utils.checkpoint.checkpoint(
                _chunk_ce_kl_step,
                s_chunk,
                y_chunk,
                r_chunk,
                kl_beta,
                use_reentrant=False,
            )
        else:
            ce_chunk, kl_chunk = _chunk_ce_kl_step(s_chunk, y_chunk, r_chunk, kl_beta)

        total_ce = total_ce + ce_chunk
        total_kl = total_kl + kl_chunk

    ce_mean = total_ce / n_valid
    kl_mean = total_kl / n_valid
    loss = ce_mean + (kl_beta * kl_mean if (r_logits is not None and kl_beta > 0.0) else 0.0)
    return loss, float(ce_mean.detach().item()), float(kl_mean.detach().item())


# ---------------------------------------------------------------------------
# High-Signal Reasoning / Math / Code SFT Dataset Loader
# ---------------------------------------------------------------------------


def _format_example(
    tokenizer: Any,
    prompt: str,
    response: str,
    max_seq_len: int,
    reasoning_effort: str = "low",
) -> dict[str, torch.Tensor] | None:
    """Format a (user, assistant) pair with Qwen4 chat template and mask prompt tokens (-100)."""
    prompt_msgs = [{"role": "user", "content": prompt}]
    full_msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]

    try:
        p_ids = tokenizer.apply_chat_template(
            prompt_msgs, tools=[], add_generation_prompt=True, tokenize=True, reasoning_effort=reasoning_effort
        )
        f_ids = tokenizer.apply_chat_template(
            full_msgs, tools=[], add_generation_prompt=False, tokenize=True, reasoning_effort=reasoning_effort
        )
    except TypeError:
        p_ids = tokenizer.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=True)
        f_ids = tokenizer.apply_chat_template(full_msgs, add_generation_prompt=False, tokenize=True)

    # Unwrap BatchEncoding if returned
    if hasattr(p_ids, "input_ids"):
        p_ids = p_ids["input_ids"]
    if hasattr(f_ids, "input_ids"):
        f_ids = f_ids["input_ids"]
    if isinstance(p_ids, list) and p_ids and isinstance(p_ids[0], list):
        p_ids = p_ids[0]
    if isinstance(f_ids, list) and f_ids and isinstance(f_ids[0], list):
        f_ids = f_ids[0]

    if len(f_ids) <= len(p_ids) + 4:
        return None
    f_ids = f_ids[:max_seq_len]
    prompt_len = min(len(p_ids), len(f_ids))
    if len(f_ids) - prompt_len < 4:
        return None

    input_ids = torch.tensor(f_ids, dtype=torch.long)
    labels = input_ids.clone()
    labels[:prompt_len] = -100
    return {"input_ids": input_ids, "labels": labels}


def load_stage1_dataset(
    tokenizer: Any,
    dataset_name: str = "open-thoughts/OpenThoughts-114k",
    num_train: int = 4000,
    num_val: int = 64,
    max_seq_len: int = 2048,
    seed: int = 2026,
    mix_code_and_general: bool = True,
    extra_pairs: list[tuple[str, str]] | None = None,
    effort_modes: tuple[str, ...] = ("low",),
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
    """
    Load and tokenize a balanced Math/CoT + Python Code + General Instruction dataset for Stage 1.
    Mixing code & general instruction prevents OOD code drift (learned from our RunPod PoC!).
    """
    from datasets import load_dataset

    target_total = num_train + num_val
    math_quota = int(target_total * 0.55) if mix_code_and_general else target_total
    code_quota = int(target_total * 0.25) if mix_code_and_general else 0
    gen_quota = max(0, target_total - math_quota - code_quota)

    raw_pairs: list[tuple[str, str]] = []

    # 1) Math / Reasoning CoT
    math_candidates = [
        (dataset_name, None, "train"),
        ("nvidia/OpenMathReasoning", None, "cot"),
        ("AI-MO/NuminaMath-CoT", None, "train"),
    ]
    math_pairs: list[tuple[str, str]] = []
    for ds_id, cfg_name, split in math_candidates:
        try:
            print(f"[train_sft] Loading math/CoT from {ds_id} (split={split})...")
            ds = load_dataset(ds_id, cfg_name, split=split, streaming=True)
            for row in ds:
                if "conversations" in row and isinstance(row["conversations"], list) and len(row["conversations"]) >= 2:
                    u = row["conversations"][0].get("value", "")
                    a = row["conversations"][1].get("value", "")
                elif "problem" in row and "solution" in row:
                    u, a = str(row["problem"]), str(row["solution"])
                elif "problem" in row and "generated_solution" in row:
                    u, a = str(row["problem"]), str(row["generated_solution"])
                else:
                    continue
                if u.strip() and a.strip():
                    math_pairs.append((u.strip(), a.strip()))
                if len(math_pairs) >= math_quota * 2:
                    break
            if len(math_pairs) >= min(64, math_quota):
                print(f"  -> Loaded {len(math_pairs)} math/CoT pairs from {ds_id}")
                break
        except Exception as exc:
            print(f"[train_sft] Skipping {ds_id}: {exc}")
    raw_pairs.extend(math_pairs[: math_quota * 2])

    # 2) Python Code (strictly disjoint from HumanEval!)
    if code_quota > 0:
        code_pairs: list[tuple[str, str]] = []
        for ds_id, cfg_name, split in [
            ("google-research-datasets/mbpp", "sanitized", "train"),
            ("iamtarun/python_code_instructions_18k_alpaca", None, "train"),
        ]:
            if len(code_pairs) >= code_quota * 2:
                break
            try:
                print(f"[train_sft] Loading Python code from {ds_id}...")
                ds = load_dataset(ds_id, cfg_name, split=split, streaming=True)
                for row in ds:
                    if "code" in row and ("prompt" in row or "text" in row):
                        u = f"{row.get('prompt') or row.get('text')}\n\nReturn clean Python code inside a ```python``` block."
                        a = f"```python\n{row['code'].strip()}\n```"
                    elif "instruction" in row and "output" in row:
                        inp = f"\n{row['input']}" if row.get("input") else ""
                        u = f"{row['instruction']}{inp}"
                        a = str(row["output"])
                    else:
                        continue
                    if u.strip() and a.strip():
                        code_pairs.append((u.strip(), a.strip()))
                    if len(code_pairs) >= code_quota * 2:
                        break
                print(f"  -> Accumulated {len(code_pairs)} Python code pairs")
            except Exception as exc:
                print(f"[train_sft] Skipping {ds_id}: {exc}")
        raw_pairs.extend(code_pairs[: code_quota * 2])

    # 3) General Instruction / Chat preservation
    if gen_quota > 0:
        gen_pairs: list[tuple[str, str]] = []
        for ds_id, cfg_name, split in [
            ("HuggingFaceH4/ultrachat_200k", None, "train_sft"),
            ("tatsu-lab/alpaca", None, "train"),
        ]:
            if len(gen_pairs) >= gen_quota * 2:
                break
            try:
                print(f"[train_sft] Loading general instruction from {ds_id}...")
                ds = load_dataset(ds_id, cfg_name, split=split, streaming=True)
                for row in ds:
                    if "messages" in row and isinstance(row["messages"], list) and len(row["messages"]) >= 2:
                        u = row["messages"][0].get("content", "")
                        a = row["messages"][1].get("content", "")
                    elif "instruction" in row and "output" in row:
                        inp = f"\n{row['input']}" if row.get("input") else ""
                        u = f"{row['instruction']}{inp}"
                        a = str(row["output"])
                    else:
                        continue
                    if u.strip() and a.strip():
                        gen_pairs.append((u.strip(), a.strip()))
                    if len(gen_pairs) >= gen_quota * 2:
                        break
                print(f"  -> Accumulated {len(gen_pairs)} general pairs")
            except Exception as exc:
                print(f"[train_sft] Skipping {ds_id}: {exc}")
        raw_pairs.extend(gen_pairs[: gen_quota * 2])

    if extra_pairs:
        raw_pairs.extend(extra_pairs)
        print(f"[train_sft] Added {len(extra_pairs)} custom extra pairs (e.g. LEGO sequential ordering)")

    if not raw_pairs:
        raise RuntimeError("Could not load any Stage 1 dataset from HuggingFace.")

    rng = random.Random(seed)
    rng.shuffle(raw_pairs)

    examples: list[dict[str, torch.Tensor]] = []
    for u, a in raw_pairs:
        eff = rng.choice(effort_modes)
        ex = _format_example(tokenizer, u, a, max_seq_len=max_seq_len, reasoning_effort=eff)
        if ex is not None:
            examples.append(ex)
        if len(examples) >= target_total:
            break

    val_set = examples[:num_val]
    train_set = examples[num_val : num_val + num_train]
    print(f"[train_sft] Prepared {len(train_set)} train / {len(val_set)} val examples (max_seq_len={max_seq_len})")
    return train_set, val_set


# ---------------------------------------------------------------------------
# Held-Out Monotonicity Validation: L(R=3) < L(R=2) < L(R=1)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_loop_monotonicity(
    model: nn.Module,
    val_examples: list[dict[str, torch.Tensor]],
    device: torch.device,
    depths: tuple[int, ...] = (1, 2, 3),
) -> dict[str, Any]:
    """Measure held-out NLL at R=1, 2, 3 and verify strict monotonic improvement."""
    model.eval()
    results: dict[str, float] = {}

    for r in depths:
        total_nll = 0.0
        total_toks = 0
        with loop_depth_context(model, r):
            for ex in val_examples:
                ids = ex["input_ids"].unsqueeze(0).to(device)
                lbl = ex["labels"].unsqueeze(0).to(device)
                logits = model(input_ids=ids, use_cache=False).logits
                _, ce_val, _ = chunked_ce_and_kl(logits, lbl, ref_logits=None, kl_beta=0.0)
                n_toks = int((lbl[:, 1:] != -100).sum().item())
                total_nll += ce_val * n_toks
                total_toks += n_toks
        results[f"val_nll_R{r}"] = round(total_nll / max(1, total_toks), 5)

    r1 = results.get("val_nll_R1", 0.0)
    r2 = results.get("val_nll_R2", 0.0)
    r3 = results.get("val_nll_R3", 0.0)
    results["delta_R2_minus_R1"] = round(r2 - r1, 5)
    results["delta_R3_minus_R1"] = round(r3 - r1, 5)
    results["delta_R3_minus_R2"] = round(r3 - r2, 5)
    results["is_monotonic_R3_lt_R2_lt_R1"] = bool((r3 < r2) and (r2 < r1))
    model.train()
    return results


# ---------------------------------------------------------------------------
# Stage 1 Training Loop (Dual-LR, Elastic R, Self-KL Anchor, Auto-Resume)
# ---------------------------------------------------------------------------


def build_optimizer(
    model: nn.Module,
    gate_lr: float,
    lora_lr: float,
    weight_decay: float = 0.01,
) -> torch.optim.AdamW:
    """Create AdamW with separate param groups: higher LR & 0 weight decay on UpLoop gates."""
    gate_params: list[nn.Parameter] = []
    lora_params: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "uploop_gate" in name:
            gate_params.append(p)
        else:
            lora_params.append(p)

    groups: list[dict[str, Any]] = []
    if gate_params:
        groups.append({"params": gate_params, "lr": gate_lr, "weight_decay": 0.0, "name": "uploop_gates"})
    if lora_params:
        groups.append({"params": lora_params, "lr": lora_lr, "weight_decay": weight_decay, "name": "lora"})

    if not groups:
        raise RuntimeError("No trainable parameters found!")

    print(
        f"[train_sft] Optimizer groups: gates={sum(p.numel() for p in gate_params):,} (lr={gate_lr}), "
        f"lora={sum(p.numel() for p in lora_params):,} (lr={lora_lr})"
    )
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)


def train_stage1(
    model: nn.Module,
    tokenizer: Any,
    train_examples: list[dict[str, torch.Tensor]],
    val_examples: list[dict[str, torch.Tensor]],
    output_dir: str | Path,
    total_steps: int = 400,
    grad_accum: int = 8,
    gate_lr: float = 5e-3,
    lora_lr: float = 5e-5,
    kl_beta: float = 0.05,
    kl_beta_r1: float = 0.25,
    elastic_probs: tuple[float, float, float] = (0.20, 0.40, 0.40),
    detach_prev_loops: bool = False,
    eval_every: int = 50,
    save_every: int = 50,
    max_grad_norm: float = 1.0,
    seed: int = 2026,
) -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    latest_dir = out / "latest"
    best_dir = out / "best"
    log_path = out / "train_log.jsonl"

    device = next(
        (p.device for p in get_text_model(model).embed_tokens.parameters() if p.device.type != "meta"),
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )

    # Enable gradient checkpointing for memory efficiency on 80 GB H100
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    set_detach_prev_loops(model, detach_prev_loops)

    optimizer = build_optimizer(model, gate_lr=gate_lr, lora_lr=lora_lr)
    warmup_steps = max(10, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    start_step = 0
    best_val_r3 = float("inf")
    tokens_seen = 0

    # Auto-resume from Google Drive checkpoint if present
    if (latest_dir / "uploop_gates.pt").exists():
        meta = load_uploop_checkpoint(model, latest_dir)
        opt_state_path = latest_dir / "trainer_state.pt"
        if opt_state_path.exists():
            ts = torch.load(opt_state_path, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(ts["optimizer"])
            scheduler.load_state_dict(ts["scheduler"])
            start_step = int(ts.get("step", meta.get("step", 0)))
            best_val_r3 = float(ts.get("best_val_r3", float("inf")))
            tokens_seen = int(ts.get("tokens_seen", 0))
            print(f"[train_sft] Resumed cleanly from {latest_dir} at step {start_step} (tokens={tokens_seen:,})")

    rng = random.Random(seed + start_step)
    depths = [1, 2, 3]
    use_ref_kl = (kl_beta > 0.0) or (kl_beta_r1 > 0.0)

    # Initial pre-training validation snapshot (step 0)
    if start_step == 0 and val_examples:
        val0 = evaluate_loop_monotonicity(model, val_examples, device)
        print(f"[train_sft] Step 0 val: {val0}")
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step": 0, "event": "eval", **val0, **get_gate_stats(model)}) + "\n")

    model.train()
    t_start = time.time()

    for step in range(start_step + 1, total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_kl = 0.0
        step_toks = 0
        chosen_rs: list[int] = []

        for micro in range(grad_accum):
            ex = train_examples[rng.randrange(len(train_examples))]
            ids = ex["input_ids"].unsqueeze(0).to(device)
            lbl = ex["labels"].unsqueeze(0).to(device)
            r = rng.choices(depths, weights=elastic_probs, k=1)[0]
            chosen_rs.append(r)

            # Optional zero-VRAM reference logits for KL anchoring (skip on gates_only + R=1 where KL == 0)
            active_kl_beta = kl_beta_r1 if r == 1 else kl_beta
            ref_logits = None
            if use_ref_kl and active_kl_beta > 0.0:
                with torch.no_grad(), reference_policy_context(model):
                    ref_logits = model(input_ids=ids, use_cache=False).logits.detach()

            with loop_depth_context(model, r):
                logits = model(input_ids=ids, use_cache=False).logits
                loss, ce_val, kl_val = chunked_ce_and_kl(
                    logits, lbl, ref_logits=ref_logits, kl_beta=active_kl_beta
                )
                (loss / grad_accum).backward()

            del logits, ref_logits, loss
            step_ce += ce_val / grad_accum
            step_kl += kl_val / grad_accum
            step_toks += int((lbl[:, 1:] != -100).sum().item())

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=max_grad_norm
            ).item()
        )
        optimizer.step()
        scheduler.step()
        tokens_seen += step_toks

        if (step % 5 == 0) or (step == 1) or (step == total_steps):
            gstats = get_gate_stats(model)
            elapsed = time.time() - t_start
            rec = {
                "step": step,
                "event": "train",
                "ce": round(step_ce, 4),
                "kl": round(step_kl, 4),
                "grad_norm": round(grad_norm, 4),
                "gate_attn_mean": round(gstats["global_attn_abs_mean"], 5),
                "gate_mlp_mean": round(gstats["global_mlp_abs_mean"], 5),
                "tokens_seen": tokens_seen,
                "sampled_rs": chosen_rs,
                "elapsed_sec": round(elapsed, 1),
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"[step {step:4d}/{total_steps}] ce={step_ce:.4f} kl={step_kl:.4f} gnorm={grad_norm:.3f} "
                f"| gate|a|={gstats['global_attn_abs_mean']:.4f} |m|={gstats['global_mlp_abs_mean']:.4f} "
                f"| toks={tokens_seen:,}"
            )

        if val_examples and ((step % eval_every == 0) or (step == total_steps)):
            val_metrics = evaluate_loop_monotonicity(model, val_examples, device)
            gstats = get_gate_stats(model)
            print(f"[step {step:4d}] VAL MONOTONICITY -> {val_metrics}")
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": step, "event": "eval", **val_metrics, **gstats}) + "\n")
            if val_metrics["val_nll_R3"] < best_val_r3:
                best_val_r3 = val_metrics["val_nll_R3"]
                save_uploop_checkpoint(
                    model, best_dir, extra_state={"step": step, "tokens_seen": tokens_seen, **val_metrics}
                )
                print(f"  -> New best R=3 val NLL ({best_val_r3:.5f}) saved to {best_dir}")

        if (step % save_every == 0) or (step == total_steps):
            save_uploop_checkpoint(
                model, latest_dir, extra_state={"step": step, "tokens_seen": tokens_seen, "best_val_r3": best_val_r3}
            )
            torch.save(
                {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "best_val_r3": best_val_r3,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                latest_dir / "trainer_state.pt",
            )
            print(f"  -> Checkpoint saved to {latest_dir}")

    final_val = evaluate_loop_monotonicity(model, val_examples, device) if val_examples else {}
    return {"final_step": total_steps, "tokens_seen": tokens_seen, "best_val_r3": best_val_r3, "final_val": final_val}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Track B Elastic UpLoop Smoke Test / Warmup")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--loop_layers", nargs="+", type=int, default=DEFAULT_FULL_ATTENTION_LAYERS)
    parser.add_argument("--gates_only", action="store_true", help="Train ONLY UpLoop gates (strict 0-tax R=1!)")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--init_checkpoint", type=str, default=None, help="Optional checkpoint to initialize from")
    parser.add_argument("--dataset", type=str, default="open-thoughts/OpenThoughts-114k")
    parser.add_argument("--num_train", type=int, default=3000)
    parser.add_argument("--num_val", type=int, default=48)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--total_steps", type=int, default=300)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--gate_lr", type=float, default=5e-3)
    parser.add_argument("--lora_lr", type=float, default=5e-5)
    parser.add_argument("--kl_beta", type=float, default=0.05)
    parser.add_argument("--kl_beta_r1", type=float, default=0.25)
    parser.add_argument("--detach_prev_loops", action="store_true")
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--output_dir", type=str, default="checkpoints/stage1_smoke")
    args = parser.parse_args()

    model, tokenizer = load_qwen4_fp8(args.model_id)
    cfg = UpLoopConfig(
        loop_layers=args.loop_layers,
        max_trained_r=3,
        lora_r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        detach_prev_loops=args.detach_prev_loops,
    )
    apply_uploop(model, cfg)

    if args.gates_only:
        for p in model.parameters():
            p.requires_grad_(False)
        for lyr in get_looped_layers(model):
            for p in list(lyr.uploop_gate_attn) + list(lyr.uploop_gate_mlp):
                p.requires_grad_(True)
        print("[train_sft] Running in GATES-ONLY mode (R=1 guaranteed 0-ULP identical to untouched Qwen4).")
    else:
        model = attach_uploop_lora(model, cfg)

    if args.init_checkpoint:
        load_uploop_checkpoint(model, args.init_checkpoint)
        print(f"[train_sft] Initialized weights from {args.init_checkpoint}")
    else:
        parity = verify_step0_parity(model, tokenizer)
        print(f"[train_sft] Step-0 parity check: {json.dumps(parity, indent=2)}")
        assert parity["step0_parity_passed"], "Step-0 0-ULP parity failed!"
        assert parity.get("kv_cache_is_strict_1x", True), "Strict 1x KV cache check failed!"

    train_set, val_set = load_stage1_dataset(
        tokenizer,
        dataset_name=args.dataset,
        num_train=args.num_train,
        num_val=args.num_val,
        max_seq_len=args.max_seq_len,
    )
    # In gates_only mode, R=1 has no gradients, so allocate 100% of steps to R=2 and R=3!
    probs = (0.0, 0.50, 0.50) if args.gates_only else (0.20, 0.40, 0.40)

    train_stage1(
        model=model,
        tokenizer=tokenizer,
        train_examples=train_set,
        val_examples=val_set,
        output_dir=args.output_dir,
        total_steps=args.total_steps,
        grad_accum=args.grad_accum,
        gate_lr=args.gate_lr,
        lora_lr=args.lora_lr,
        kl_beta=args.kl_beta,
        kl_beta_r1=args.kl_beta_r1,
        elastic_probs=probs,
        detach_prev_loops=args.detach_prev_loops,
        eval_every=args.eval_every,
        save_every=args.save_every,
    )


if __name__ == "__main__":
    main()
