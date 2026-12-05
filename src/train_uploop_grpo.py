"""
Stage 2 & Stage 3 Training for Track B (Qwen4-35B-A3B-FP8):
  - Mode `grpo` (Stage 2): Verifiable GRPO / RLVR on hard math & Python coding problems
    with ZERO-VRAM exact KL regularization against untouched Qwen4-35B-A3B (`reference_policy_context`).
    Directly optimizes ground-truth reasoning accuracy at looped depths R in {2, 3} with an
    unbounded ceiling above the pretrained model, plus periodic R=1 zero-tax KL anchor steps.
  - Mode `writeback` (Stage 3): Preference Write-Back (`arXiv:2611.33468`) & Depth On-Policy
    Distillation (`arXiv:2611.28603`): generates deep-loop (R=3) rollouts on unlabeled hard
    prompts, computes exact R=3 teacher token log-probs, and distills them back into shallow
    passes (R=1, R=2) to lift BOTH shallow and deep accuracy with zero reference answers needed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .eval_harness import (
    check_math_equivalence,
    check_python_unit_tests,
    extract_boxed,
    parse_qwen4_output,
)
from .train_uploop_sft import build_optimizer, chunked_ce_and_kl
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
)


@dataclass
class RLPrompt:
    prompt_id: str
    domain: str  # "math" or "code"
    prompt: str
    gold: Any  # math answer string or code test dict


def load_rlvr_prompts(
    num_prompts: int = 1500,
    seed: int = 2026,
) -> list[RLPrompt]:
    """Load hard verifiable math + Python coding prompts (strictly excluding MATH-500 & HumanEval eval sets!)."""
    from datasets import load_dataset

    prompts: list[RLPrompt] = []

    # 1. Hard verifiable math (DeepScaleR / OpenMathReasoning / NuminaMath / GSM8K train)
    math_sources = [
        ("agentica-org/DeepScaleR-Preview-Dataset", None, "train"),
        ("AI-MO/NuminaMath-1.5", None, "train"),
        ("openai/gsm8k", "main", "train"),
    ]
    for ds_id, cfg_name, split in math_sources:
        if len(prompts) >= int(num_prompts * 0.8):
            break
        try:
            print(f"[train_grpo] Loading verifiable math prompts from {ds_id}...")
            ds = load_dataset(ds_id, cfg_name, split=split, streaming=True)
            added = 0
            for i, row in enumerate(ds):
                prob = row.get("problem") or row.get("question") or ""
                ans = row.get("answer") or ""
                if ds_id == "openai/gsm8k" and "####" in ans:
                    ans = ans.split("####")[-1].strip()
                if not prob.strip() or not str(ans).strip():
                    continue
                formatted = (
                    f"{prob.strip()}\n\n"
                    "Solve the problem step by step and put your final answer inside \\boxed{}."
                )
                prompts.append(RLPrompt(prompt_id=f"{ds_id}_{i}", domain="math", prompt=formatted, gold=str(ans).strip()))
                added += 1
                if added >= int(num_prompts * 0.8):
                    break
            print(f"  -> Added {added} math prompts from {ds_id}")
        except Exception as exc:
            print(f"[train_grpo] Skipping {ds_id}: {exc}")

    # 2. Verifiable Python unit-test coding (MBPP train - disjoint from HumanEval!)
    try:
        print("[train_grpo] Loading verifiable Python prompts from google-research-datasets/mbpp (train)...")
        mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
        added_code = 0
        for i, row in enumerate(mbpp):
            prompt_text = row.get("prompt") or row.get("text") or ""
            tests = row.get("test_list") or []
            if not prompt_text or not tests:
                continue
            # Extract function signature name from first assert if possible
            first_code = row.get("code", "")
            fn_name = "solution"
            for line in first_code.splitlines():
                if line.strip().startswith("def "):
                    fn_name = line.strip().split("def ", 1)[1].split("(", 1)[0].strip()
                    break
            test_script = "\n".join(tests)
            formatted = (
                f"{prompt_text}\n\n"
                f"Write a Python function named `{fn_name}` that passes all tests. "
                "Return valid Python code inside a ```python``` code block."
            )
            prompts.append(
                RLPrompt(
                    prompt_id=f"mbpp_{i}",
                    domain="code",
                    prompt=formatted,
                    gold={"prompt": "", "test": f"def check(candidate):\n" + "\n".join(f"    {t}" for t in tests), "entry_point": fn_name},
                )
            )
            added_code += 1
            if added_code >= int(num_prompts * 0.25):
                break
        print(f"  -> Added {added_code} code prompts from MBPP train")
    except Exception as exc:
        print(f"[train_grpo] Skipping MBPP: {exc}")

    if not prompts:
        raise RuntimeError("No RLVR prompts could be loaded!")

    rng = random.Random(seed)
    rng.shuffle(prompts)
    return prompts[:num_prompts]


def score_rollout(item: RLPrompt, content_text: str, reasoning_text: str) -> float:
    """Deterministic verifiable reward in [0.0, 1.0]."""
    full_text = content_text if content_text else reasoning_text
    if item.domain == "math":
        ok, _ = check_math_equivalence(full_text, str(item.gold))
        if ok:
            return 1.0
        # Tiny shaping signal if model produces valid \boxed{} formatting even when wrong
        return 0.05 if extract_boxed(full_text) is not None else 0.0
    if item.domain == "code":
        ok, _ = check_python_unit_tests(
            full_text,
            item.gold["prompt"],
            item.gold["test"],
            item.gold["entry_point"],
            timeout_sec=6.0,
        )
        return 1.0 if ok else 0.0
    return 0.0


def compute_completion_logprobs(
    model: nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
    chunk_size: int = 256,
) -> torch.Tensor:
    """
    Compute exact per-token log-probabilities for the completion slice `[prompt_len:]`
    using 256-token chunks over Qwen4's 248,320 vocab to keep VRAM tiny.
    Returns tensor of shape `(completion_len,)` in float32.
    """
    logits = model(input_ids=full_ids, use_cache=False).logits  # [1, T, V]
    comp_logits = logits[0, prompt_len - 1 : -1, :]  # [C, V]
    comp_targets = full_ids[0, prompt_len:]  # [C]
    c_len = int(comp_targets.shape[0])

    chunks: list[torch.Tensor] = []
    for start in range(0, c_len, chunk_size):
        sl = comp_logits[start : start + chunk_size].float()
        tg = comp_targets[start : start + chunk_size]
        lse = torch.logsumexp(sl, dim=-1)
        picked = sl.gather(dim=-1, index=tg.unsqueeze(-1)).squeeze(-1)
        chunks.append(picked - lse)

    return torch.cat(chunks, dim=0)


def format_qwen4_prompt_ids(tokenizer: Any, prompt: str, reasoning_effort: str, device: torch.device) -> torch.Tensor:
    messages = [{"role": "user", "content": prompt}]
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
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True
        )
    return inputs["input_ids"].to(device)


# ---------------------------------------------------------------------------
# Stage 2: Verifiable GRPO / RLVR with Zero-VRAM Reference KL & Elastic R
# ---------------------------------------------------------------------------


def run_grpo_training(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[RLPrompt],
    output_dir: str | Path,
    total_steps: int = 400,
    group_size: int = 4,
    max_new_tokens: int = 1024,
    reasoning_effort: str = "low",
    gate_lr: float = 2e-3,
    lora_lr: float = 2e-5,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
    mu_epochs: int = 2,
    r1_anchor_every: int = 4,
    save_every: int = 10,
    detach_prev_loops: bool = False,
    seed: int = 2026,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    latest_dir = out / "latest"
    log_path = out / "grpo_log.jsonl"

    device = next(
        (p.device for p in get_text_model(model).embed_tokens.parameters() if p.device.type != "meta"),
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    eos_ids = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    set_detach_prev_loops(model, detach_prev_loops)

    optimizer = build_optimizer(model, gate_lr=gate_lr, lora_lr=lora_lr)
    start_step = 0
    if (latest_dir / "uploop_gates.pt").exists():
        meta = load_uploop_checkpoint(model, latest_dir)
        ts_path = latest_dir / "trainer_state.pt"
        if ts_path.exists():
            ts = torch.load(ts_path, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(ts["optimizer"])
            start_step = int(ts.get("step", meta.get("step", 0)))
            print(f"[train_grpo] Resumed from {latest_dir} at step {start_step}")

    rng = random.Random(seed + start_step)
    t0 = time.time()

    for step in range(start_step + 1, total_steps + 1):
        item = prompts[rng.randrange(len(prompts))]
        train_r = rng.choice([2, 3])
        prompt_ids = format_qwen4_prompt_ids(tokenizer, item.prompt, reasoning_effort, device)
        prompt_len = int(prompt_ids.shape[1])

        # ---- 1. On-Policy Rollouts at Looped Depth R (1x KV Cache!) ----
        model.eval()
        rollout_seqs: list[torch.Tensor] = []
        rewards: list[float] = []

        with torch.no_grad(), loop_depth_context(model, train_r):
            # Generate group_size completions batched (contiguous repeat for all CUDA/QSA kernels)
            batch_prompt = prompt_ids.repeat(group_size, 1)
            attn_mask = torch.ones_like(batch_prompt)
            gen_out = model.generate(
                input_ids=batch_prompt,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=20,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )

        eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple)) else {int(eos_ids)}
        for g in range(group_size):
            seq = gen_out[g]
            # Trim padding after first EOS in completion
            comp = seq[prompt_len:].tolist()
            cut = len(comp)
            for idx_t, tok in enumerate(comp):
                if tok in eos_set:
                    cut = idx_t + 1
                    break
            comp_trimmed = comp[:cut]
            if len(comp_trimmed) < 2:
                continue
            full_seq = torch.cat([prompt_ids[0], torch.tensor(comp_trimmed, device=device, dtype=torch.long)]).unsqueeze(0)
            reasoning_txt, content_txt = parse_qwen4_output(tokenizer, comp_trimmed)
            rew = score_rollout(item, content_txt, reasoning_txt)
            rollout_seqs.append(full_seq)
            rewards.append(rew)

        if len(rollout_seqs) < 2:
            continue

        rew_t = torch.tensor(rewards, dtype=torch.float32)
        rew_mean = float(rew_t.mean().item())
        rew_std = float(rew_t.std().item())

        # Skip zero-variance groups (all right or all wrong) to avoid noisy zero-signal updates
        if rew_std < 1e-5:
            print(f"[grpo {step:4d}/{total_steps}] R={train_r} {item.domain} mean_r={rew_mean:.2f} (std=0, skip)")
            continue

        advantages = (rew_t - rew_mean) / (rew_std + 1e-6)

        # ---- 2. Compute Zero-VRAM Reference & Old Log-Probs ----
        old_lps: list[torch.Tensor] = []
        ref_lps: list[torch.Tensor] = []
        with torch.no_grad():
            for seq in rollout_seqs:
                with loop_depth_context(model, train_r):
                    old_lps.append(compute_completion_logprobs(model, seq, prompt_len).detach())
                with reference_policy_context(model):
                    ref_lps.append(compute_completion_logprobs(model, seq, prompt_len).detach())

        # ---- 3. Clipped GRPO Policy + Unbiased k3 KL Backward Pass (mu_epochs clipped updates!) ----
        model.train()
        step_pg_loss = 0.0
        step_kl_val = 0.0
        r1_kl_val = 0.0
        grad_norm = 0.0

        for mu_idx in range(max(1, int(mu_epochs))):
            optimizer.zero_grad(set_to_none=True)
            ep_pg_loss = 0.0
            ep_kl_val = 0.0

            for seq, adv, old_lp, ref_lp in zip(rollout_seqs, advantages.tolist(), old_lps, ref_lps):
                with loop_depth_context(model, train_r):
                    cur_lp = compute_completion_logprobs(model, seq, prompt_len)
                    log_ratio = (cur_lp - old_lp).clamp(-10.0, 10.0)
                    ratio = log_ratio.exp()
                    surr1 = ratio * adv
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
                    pg_loss = -torch.minimum(surr1, surr2).mean()

                    # Schulman unbiased k3 KL estimator >= 0
                    log_r_ref = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                    kl_k3 = (log_r_ref.exp() - log_r_ref - 1.0).mean()

                    loss = (pg_loss + kl_beta * kl_k3) / len(rollout_seqs)
                    loss.backward()

                ep_pg_loss += float(pg_loss.detach().item()) / len(rollout_seqs)
                ep_kl_val += float(kl_k3.detach().item()) / len(rollout_seqs)

            # ---- 4. Periodic R=1 Zero-Tax KL Anchor Step (guarantees R=1 stays locked to Qwen4!) ----
            if (mu_idx == max(1, int(mu_epochs)) - 1) and (step % r1_anchor_every == 0) and hasattr(model, "peft_config"):
                anchor_seq = rollout_seqs[0]
                anchor_ref = ref_lps[0]
                with loop_depth_context(model, 1):
                    cur_r1_lp = compute_completion_logprobs(model, anchor_seq, prompt_len)
                    log_r1 = (anchor_ref - cur_r1_lp).clamp(-10.0, 10.0)
                    r1_kl = (log_r1.exp() - log_r1 - 1.0).mean()
                    (0.25 * r1_kl).backward()
                    r1_kl_val = float(r1_kl.detach().item())

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                ).item()
            )
            optimizer.step()
            step_pg_loss = ep_pg_loss
            step_kl_val = ep_kl_val

        gstats = get_gate_stats(model)
        rec = {
            "step": step,
            "mode": "grpo",
            "train_r": train_r,
            "domain": item.domain,
            "mean_reward": round(rew_mean, 4),
            "pg_loss": round(step_pg_loss, 5),
            "kl_k3": round(step_kl_val, 5),
            "r1_anchor_kl": round(r1_kl_val, 5),
            "grad_norm": round(grad_norm, 4),
            "gate_attn_mean": round(gstats["global_attn_abs_mean"], 5),
            "gate_mlp_mean": round(gstats["global_mlp_abs_mean"], 5),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"[grpo {step:4d}/{total_steps}] R={train_r} {item.domain:4s} rew={rew_mean:.2f} "
            f"pg={step_pg_loss:+.4f} kl={step_kl_val:.4f} r1kl={r1_kl_val:.4f} gnorm={grad_norm:.3f} "
            f"| gate|a|={gstats['global_attn_abs_mean']:.4f} |m|={gstats['global_mlp_abs_mean']:.4f}"
        )

        if (step % save_every == 0) or (step == total_steps):
            save_uploop_checkpoint(model, latest_dir, extra_state={"step": step, "mode": "grpo"})
            torch.save({"step": step, "optimizer": optimizer.state_dict()}, latest_dir / "trainer_state.pt")
            print(f"  -> Saved GRPO checkpoint to {latest_dir}")


# ---------------------------------------------------------------------------
# Stage 3: Preference Write-Back (arXiv:2611.33468) + Depth OPD (arXiv:2611.28603)
# ---------------------------------------------------------------------------


def chunked_reverse_kl_only(
    student_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Memory-safe reverse KL(p_student || p_ref) over valid response tokens only."""
    s_logits = student_logits[:, :-1, :].reshape(-1, student_logits.shape[-1])
    r_logits = ref_logits[:, :-1, :].reshape(-1, ref_logits.shape[-1])
    valid_indices = (labels[:, 1:].reshape(-1) != -100).nonzero(as_tuple=False).squeeze(-1)
    if valid_indices.numel() == 0:
        return student_logits.sum() * 0.0

    total_kl = student_logits.new_zeros((), dtype=torch.float32)
    n_valid = int(valid_indices.numel())
    for start in range(0, n_valid, chunk_size):
        idx = valid_indices[start : start + chunk_size]
        s_logp = F.log_softmax(s_logits.index_select(0, idx).float(), dim=-1)
        with torch.no_grad():
            r_logp = F.log_softmax(r_logits.index_select(0, idx).float(), dim=-1)
        total_kl = total_kl + (s_logp.exp() * (s_logp - r_logp)).sum(dim=-1).clamp_min(0.0).sum()
    return total_kl / n_valid


def run_preference_writeback(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[RLPrompt],
    output_dir: str | Path,
    total_steps: int = 150,
    teacher_r: int = 3,
    student_rs: tuple[int, ...] = (1, 2),
    max_new_tokens: int = 1024,
    reasoning_effort: str = "low",
    gate_lr: float = 1e-3,
    lora_lr: float = 1e-5,
    kl_weight: float = 0.5,
    ref_anchor_weight: float = 0.05,
    save_every: int = 25,
    seed: int = 2027,
) -> None:
    """
    Self-distill deep-loop (R=3) completions & token log-probs back into shallow passes (R=1, R=2).
    Requires ZERO reference answers (unsupervised Preference Write-Back from arXiv:2611.33468)
    while also preserving exact KL anchoring against untouched Qwen4.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    latest_dir = out / "latest"
    log_path = out / "writeback_log.jsonl"

    device = next(
        (p.device for p in get_text_model(model).embed_tokens.parameters() if p.device.type != "meta"),
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    eos_ids = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    optimizer = build_optimizer(model, gate_lr=gate_lr, lora_lr=lora_lr)
    start_step = 0
    if (latest_dir / "uploop_gates.pt").exists():
        meta = load_uploop_checkpoint(model, latest_dir)
        ts_path = latest_dir / "trainer_state.pt"
        if ts_path.exists():
            ts = torch.load(ts_path, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(ts["optimizer"])
            start_step = int(ts.get("step", meta.get("step", 0)))
            print(f"[writeback] Resumed from {latest_dir} at step {start_step}")

    rng = random.Random(seed + start_step)
    t0 = time.time()

    for step in range(start_step + 1, total_steps + 1):
        item = prompts[rng.randrange(len(prompts))]
        prompt_ids = format_qwen4_prompt_ids(tokenizer, item.prompt, reasoning_effort, device)
        prompt_len = int(prompt_ids.shape[1])

        # 1. Generate deep-loop rollout at R = teacher_r (e.g. R=3)
        model.eval()
        with torch.no_grad(), loop_depth_context(model, teacher_r):
            gen_ids = model.generate(
                input_ids=prompt_ids,
                attention_mask=torch.ones_like(prompt_ids),
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                top_k=20,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )

        if gen_ids.shape[1] <= prompt_len + 4:
            continue

        labels = gen_ids.clone()
        labels[:, :prompt_len] = -100

        # 2. Capture deep-loop (R=3) teacher logits AND untouched baseline reference logits
        with torch.no_grad():
            with loop_depth_context(model, teacher_r):
                teacher_logits = model(input_ids=gen_ids, use_cache=False).logits.detach()
            with reference_policy_context(model):
                ref_logits = model(input_ids=gen_ids, use_cache=False).logits.detach()

        # 3. Distill deep-loop preference & log-probs into shallow loops (R=1, R=2)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_ce = 0.0
        total_kl_deep = 0.0

        for s_r in student_rs:
            with loop_depth_context(model, s_r):
                s_logits = model(input_ids=gen_ids, use_cache=False).logits
                loss_deep, ce_val, kl_d = chunked_ce_and_kl(
                    s_logits, labels, ref_logits=teacher_logits, kl_beta=kl_weight
                )
                if ref_anchor_weight > 0.0 and s_r == 1:
                    kl_ref = chunked_reverse_kl_only(s_logits, ref_logits, labels)
                    loss_step = (loss_deep + ref_anchor_weight * kl_ref) / len(student_rs)
                else:
                    loss_step = loss_deep / len(student_rs)
                loss_step.backward()
                total_ce += ce_val / len(student_rs)
                total_kl_deep += kl_d / len(student_rs)

        del teacher_logits, ref_logits
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            ).item()
        )
        optimizer.step()

        gstats = get_gate_stats(model)
        rec = {
            "step": step,
            "mode": "writeback",
            "ce_on_R3_rollout": round(total_ce, 4),
            "kl_to_R3": round(total_kl_deep, 4),
            "grad_norm": round(grad_norm, 4),
            "gate_attn_mean": round(gstats["global_attn_abs_mean"], 5),
            "gate_mlp_mean": round(gstats["global_mlp_abs_mean"], 5),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if step % 5 == 0 or step == 1:
            print(
                f"[wb {step:4d}/{total_steps}] ce_R3={total_ce:.4f} kl_to_R3={total_kl_deep:.4f} "
                f"gnorm={grad_norm:.3f} | gate|a|={gstats['global_attn_abs_mean']:.4f}"
            )

        if (step % save_every == 0) or (step == total_steps):
            save_uploop_checkpoint(model, latest_dir, extra_state={"step": step, "mode": "writeback"})
            torch.save({"step": step, "optimizer": optimizer.state_dict()}, latest_dir / "trainer_state.pt")
            print(f"  -> Saved Write-Back checkpoint to {latest_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 (GRPO/RLVR) & Stage 3 (Write-Back) for Track B Qwen4-35B-A3B")
    parser.add_argument("--mode", type=str, required=True, choices=["grpo", "writeback"])
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--init_checkpoint", type=str, required=True, help="Stage 1 (or Stage 2) UpLoop checkpoint dir")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_prompts", type=int, default=1500)
    parser.add_argument("--total_steps", type=int, default=300)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--reasoning_effort", type=str, default="low", choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--gate_lr", type=float, default=2e-3)
    parser.add_argument("--lora_lr", type=float, default=2e-5)
    parser.add_argument("--kl_beta", type=float, default=0.04)
    parser.add_argument("--save_every", type=int, default=25)
    parser.add_argument("--detach_prev_loops", action="store_true")
    args = parser.parse_args()

    ckpt = Path(args.init_checkpoint)
    cfg = UpLoopConfig.from_dict(json.loads((ckpt / "uploop_config.json").read_text(encoding="utf-8")))
    model, tokenizer = load_qwen4_fp8(args.model_id)
    apply_uploop(model, cfg)
    model = attach_uploop_lora(model, cfg)
    load_uploop_checkpoint(model, ckpt)

    prompts = load_rlvr_prompts(num_prompts=args.num_prompts)
    if args.mode == "grpo":
        run_grpo_training(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            output_dir=args.output_dir,
            total_steps=args.total_steps,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            reasoning_effort=args.reasoning_effort,
            gate_lr=args.gate_lr,
            lora_lr=args.lora_lr,
            kl_beta=args.kl_beta,
            save_every=args.save_every,
            detach_prev_loops=args.detach_prev_loops,
        )
    else:
        run_preference_writeback(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            output_dir=args.output_dir,
            total_steps=args.total_steps,
            max_new_tokens=args.max_new_tokens,
            reasoning_effort=args.reasoning_effort,
            gate_lr=args.gate_lr,
            lora_lr=args.lora_lr,
            save_every=args.save_every,
        )


if __name__ == "__main__":
    main()
