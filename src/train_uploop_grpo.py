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
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .elgo_tsc import (
    ELGOAnchorManager,
    ThompsonCurriculum,
    chunked_logprobs_from_hidden,
    compute_completion_hidden_states,
    compute_elgo_k2_kd_loss,
    cpu_offload_context,
    get_lm_head,
)
from .eval_harness import (
    check_math_equivalence,
    check_python_unit_tests,
    extract_boxed,
    extract_python_code,
    parse_qwen4_output,
)
from .lego_benchmark import generate_assembly_problem, verify_assembly_order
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
    domain: str  # "math", "code", "lego", "lcb", "mbppplus", "mcq_aj"
    prompt: str
    gold: Any  # math answer string, code test dict, or MCQ letter
    effort: str | None = None
    max_new_tokens: int | None = None
    difficulty_bin: str = "default"


def load_rlvr_prompts(
    num_prompts: int = 1500,
    seed: int = 2026,
    include_lego: bool = False,
    num_lego: int = 240,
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

    # 3. Optional deterministic Multi-Step Sequential Assembly / Manual Ordering (LEGO-style DAGs, disjoint seeds 50000+)
    if include_lego and num_lego > 0:
        rng_lego = random.Random(seed + 50000)
        for i in range(num_lego):
            n_parts = rng_lego.choice([18, 22, 26, 30, 34, 40, 46])
            prob = generate_assembly_problem(seed=50000 + i, num_parts=n_parts, require_lex_smallest=True)
            prompts.append(
                RLPrompt(
                    prompt_id=f"lego_rl_{n_parts}p_{i}",
                    domain="lego",
                    prompt=prob["prompt"],
                    gold={
                        "num_parts": prob["num_parts"],
                        "edges": prob["edges"],
                        "canonical_order": prob["canonical_order"],
                        "require_lex_smallest": True,
                    },
                )
            )
        print(f"  -> Added {num_lego} deterministic LEGO sequential assembly prompts")

    if not prompts:
        raise RuntimeError("No RLVR prompts could be loaded!")

    rng = random.Random(seed)
    rng.shuffle(prompts)
    return prompts[:num_prompts]


def _run_mbppplus_script(response_text: str, test_script: str, test_imports: list[str] | None = None, timeout_sec: float = 5.0) -> bool:
    """Run adversarial EvalPlus MBPP+ test suite in a clean timeout-protected subprocess."""
    import subprocess
    import sys
    import tempfile

    code = extract_python_code(response_text)
    if not code.strip():
        return False
    preamble = (
        "from typing import *\n"
        "from collections import *\n"
        "from itertools import *\n"
        "from functools import *\n"
        "import math, re, sys\n"
    )
    if test_imports:
        preamble += "\n".join(str(x) for x in test_imports) + "\n"
    full_script = f"{preamble}\n{code}\n\n{test_script}\n"
    with tempfile.TemporaryDirectory() as tmpdir:
        p = Path(tmpdir) / "test_mbppplus.py"
        p.write_text(full_script, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=timeout_sec)
            return proc.returncode == 0
        except Exception:
            return False


_LEAKED_TOOL_TAGS = ("<tool_call>", "</tool_call>", "<|tool_call|>", "<function=", "</function>")


def check_code_format_clean(raw_text: str, required_fn: str | None = None) -> bool:
    """Reject tool-call tag leakage and missing `def <name>(` headers on coding completions."""
    if any(tag in raw_text for tag in _LEAKED_TOOL_TAGS):
        return False
    code = extract_python_code(raw_text)
    if not code.strip():
        return False
    if required_fn and not re.search(rf"\bdef\s+{re.escape(required_fn)}\s*\(", code):
        return False
    return True


def compute_dapo_advantages(
    rewards: list[float],
    truncated_flags: list[bool],
    mask_truncated: bool = True,
    normalize_std: bool = False,
) -> tuple[list[float], list[bool], float, float] | None:
    """
    DAPO-style overlong-masked group advantage normalization.

    Prevents implicit brevity/shortcut bias by masking truncated rollouts (`not hit_eos`)
    that scored < 0.99 out of the policy gradient instead of giving them negative advantage!
    Defaults to Dr. GRPO (`normalize_std=False`: `r - active_mean`) so tiny shaping groups
    like `[0.05, 0, 0, 0]` don't get amplified 40x; set `normalize_std=True` for classic GRPO.
    Returns `(advantages, active_mask, active_mean, active_std)` or `None` if zero variance.
    """
    if len(rewards) < 2:
        return None
    if mask_truncated:
        active_mask = [not (bool(tr) and float(r) < 0.99) for r, tr in zip(rewards, truncated_flags)]
    else:
        active_mask = [True] * len(rewards)

    active_rews = [float(r) for r, ok in zip(rewards, active_mask) if ok]
    if len(active_rews) < 2:
        return None
    t = torch.tensor(active_rews, dtype=torch.float32)
    mean_v = float(t.mean().item())
    std_v = float(t.std().item())
    if std_v < 1e-5:
        return None

    if normalize_std:
        advs = [((float(r) - mean_v) / (std_v + 1e-6)) if ok else 0.0 for r, ok in zip(rewards, active_mask)]
    else:
        advs = [(float(r) - mean_v) if ok else 0.0 for r, ok in zip(rewards, active_mask)]
    return advs, active_mask, mean_v, std_v


def score_rollout(item: RLPrompt, content_text: str, reasoning_text: str, strict_code_format: bool = True) -> float:
    """Deterministic verifiable reward in [0.0, 1.0] with optional clean-format code guardrails."""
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
        if not ok:
            return 0.0
        if strict_code_format and not check_code_format_clean(full_text, required_fn=item.gold.get("entry_point")):
            return 0.15
        return 1.0
    if item.domain == "mbppplus":
        ok = _run_mbppplus_script(
            full_text,
            test_script=str(item.gold["test"]),
            test_imports=item.gold.get("test_imports"),
            timeout_sec=5.0,
        )
        if not ok:
            return 0.0
        if strict_code_format and not check_code_format_clean(full_text, required_fn=item.gold.get("entry_point")):
            return 0.15
        return 1.0
    if item.domain == "lcb":
        from scripts.bench_llama_server import check_livecodebench_tests

        ok, _ = check_livecodebench_tests(
            full_text,
            starter_code=str(item.gold.get("starter_code", "")),
            test_cases=item.gold["tests"],
            func_name=str(item.gold.get("func_name", "")),
            timeout_sec=3.0,
        )
        if not ok:
            return 0.0
        if strict_code_format and not check_code_format_clean(full_text, required_fn=item.gold.get("func_name") or None):
            return 0.15
        return 1.0
    if item.domain == "mcq_aj":
        from scripts.bench_llama_server import check_mcq_aj_answer

        ok, pick = check_mcq_aj_answer(full_text, str(item.gold), valid_letters="ABCDEFGHIJ")
        if ok:
            return 1.0
        return 0.05 if pick else 0.0
    if item.domain == "lego":
        _, reward, _ = verify_assembly_order(
            full_text,
            num_parts=int(item.gold["num_parts"]),
            edges=item.gold["edges"],
            require_lex_smallest=bool(item.gold.get("require_lex_smallest", True)),
            canonical_order=item.gold.get("canonical_order"),
        )
        return float(reward)
    return 0.0


def _logprob_chunk_fn(sl_bf16: torch.Tensor, tg: torch.Tensor) -> torch.Tensor:
    sl = sl_bf16.float()
    lse = torch.logsumexp(sl, dim=-1)
    picked = sl.gather(dim=-1, index=tg.unsqueeze(-1)).squeeze(-1)
    return picked - lse


def compute_completion_logprobs(
    model: nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
    chunk_size: int = 128,
) -> torch.Tensor:
    """
    Compute exact per-token log-probabilities for the completion slice `[prompt_len:]`
    using checkpointed 128-token chunks directly from final hidden states (`[C, H]`), avoiding
    materializing the full `[1, T, 248320]` logits tensor (~0.25 GB peak even at 16K tok!).
    Returns tensor of shape `(completion_len,)` in float32.
    """
    comp_targets = full_ids[0, prompt_len:]
    try:
        lm_head = get_lm_head(model)
        h_comp = compute_completion_hidden_states(model, full_ids, prompt_len)
        return chunked_logprobs_from_hidden(lm_head, h_comp, comp_targets, chunk_size=chunk_size)
    except Exception:
        pass

    logits = model(input_ids=full_ids, use_cache=False).logits  # [1, T, V]
    comp_logits = logits[0, prompt_len - 1 : -1, :]  # [C, V]
    c_len = int(comp_targets.shape[0])
    use_ckpt = bool(torch.is_grad_enabled() and comp_logits.requires_grad)

    chunks: list[torch.Tensor] = []
    for start in range(0, c_len, chunk_size):
        sl = comp_logits[start : start + chunk_size]
        tg = comp_targets[start : start + chunk_size]
        if use_ckpt:
            chunks.append(torch.utils.checkpoint.checkpoint(_logprob_chunk_fn, sl, tg, use_reentrant=False))
        else:
            chunks.append(_logprob_chunk_fn(sl, tg))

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
    max_new_tokens_off: int | None = None,
    reasoning_effort: str = "low",
    effort_modes: tuple[str, ...] | None = None,
    gate_lr: float = 2e-3,
    lora_lr: float = 2e-5,
    kl_beta: float = 0.04,
    domain_kl_betas: dict[str, float] | None = None,
    clip_eps: float = 0.2,
    mu_epochs: int = 2,
    r1_anchor_every: int = 4,
    save_every: int = 10,
    count_actual_updates: bool = False,
    max_attempts: int | None = None,
    r_weights: tuple[float, float] = (0.5, 0.5),
    mask_truncated_rollouts: bool = True,
    normalize_advantages_std: bool = False,
    strict_code_format: bool = True,
    use_elgo: bool = False,
    elgo_w: float = 0.5,
    elgo_beta: float = 0.01,
    elgo_refresh_every: int = 5,
    elgo_refresh_kappa: float = 0.02,
    use_tsc: bool = False,
    save_activations_on_cpu: bool = False,
    on_checkpoint_saved: Any = None,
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
    saved_ts: dict[str, Any] = {}
    if (latest_dir / "uploop_gates.pt").exists():
        meta = load_uploop_checkpoint(model, latest_dir)
        ts_path = latest_dir / "trainer_state.pt"
        if ts_path.exists():
            saved_ts = torch.load(ts_path, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(saved_ts["optimizer"])
            start_step = int(saved_ts.get("step", meta.get("step", 0)))
            print(f"[train_grpo] Resumed from {latest_dir} at step {start_step}")

    elgo_mgr: ELGOAnchorManager | None = None
    if use_elgo:
        elgo_mgr = ELGOAnchorManager(
            model,
            w=elgo_w,
            beta=elgo_beta,
            ref_r=1,
            refresh_every=elgo_refresh_every,
            refresh_kappa=elgo_refresh_kappa,
        )
        if "elgo_state" in saved_ts:
            elgo_mgr.load_state_dict(saved_ts["elgo_state"])
            print(f"[train_grpo] Restored ELGO anchor (refreshes={elgo_mgr.num_refreshes})")

    tsc: ThompsonCurriculum | None = None
    if use_tsc:
        by_bin: dict[str, list[RLPrompt]] = {}
        for p in prompts:
            bkey = p.difficulty_bin if p.difficulty_bin != "default" else f"{p.domain}_{p.effort or reasoning_effort}"
            by_bin.setdefault(bkey, []).append(p)
        tsc = ThompsonCurriculum(by_bin, seed=seed + start_step)
        if "tsc_state" in saved_ts:
            tsc.load_state_dict(saved_ts["tsc_state"])
            print(f"[train_grpo] Restored TSC curriculum ({len(tsc.bins)} bins)")

    uploop_cfg = getattr(model, "uploop_config", None)
    loop_exclusive = bool(getattr(uploop_cfg, "lora_only_on_loops", False))
    modes = tuple(effort_modes) if effort_modes else (reasoning_effort,)

    rng = random.Random(seed + start_step)
    t0 = time.time()

    updates_done = start_step
    attempt = 0
    attempt_cap = max_attempts if max_attempts is not None else (total_steps * 4 if count_actual_updates else total_steps)
    last_saved_step = start_step

    while updates_done < total_steps and attempt < attempt_cap:
        attempt += 1
        step = updates_done + 1 if count_actual_updates else start_step + attempt
        if not count_actual_updates and step > total_steps:
            break

        if tsc is not None:
            selected_bin, item = tsc.select_prompt()
        else:
            item = prompts[rng.randrange(len(prompts))]
            selected_bin = item.difficulty_bin
        train_r = rng.choices([2, 3], weights=list(r_weights), k=1)[0]
        active_effort = item.effort if item.effort is not None else rng.choice(modes)
        if item.max_new_tokens is not None:
            step_max_toks = int(item.max_new_tokens)
        elif active_effort == "off" and max_new_tokens_off is not None:
            step_max_toks = int(max_new_tokens_off)
        else:
            step_max_toks = int(max_new_tokens)
        prompt_ids = format_qwen4_prompt_ids(tokenizer, item.prompt, active_effort, device)
        prompt_len = int(prompt_ids.shape[1])

        # ---- 1. On-Policy Rollouts at Looped Depth R (1x KV Cache!) ----
        model.eval()
        rollout_seqs: list[torch.Tensor] = []
        rewards: list[float] = []
        truncated_flags: list[bool] = []

        with torch.no_grad(), loop_depth_context(model, train_r):
            # Generate group_size completions batched (contiguous repeat for all CUDA/QSA kernels)
            batch_prompt = prompt_ids.repeat(group_size, 1)
            attn_mask = torch.ones_like(batch_prompt)
            gen_out = model.generate(
                input_ids=batch_prompt,
                attention_mask=attn_mask,
                max_new_tokens=step_max_toks,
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
            hit_eos = False
            for idx_t, tok in enumerate(comp):
                if tok in eos_set:
                    cut = idx_t + 1
                    hit_eos = True
                    break
            comp_trimmed = comp[:cut]
            if len(comp_trimmed) < 2:
                continue
            is_truncated = (not hit_eos) and (len(comp_trimmed) >= step_max_toks)
            full_seq = torch.cat([prompt_ids[0], torch.tensor(comp_trimmed, device=device, dtype=torch.long)]).unsqueeze(0)
            reasoning_txt, content_txt = parse_qwen4_output(tokenizer, comp_trimmed)
            rew = score_rollout(item, content_txt, reasoning_txt, strict_code_format=strict_code_format)
            rollout_seqs.append(full_seq)
            rewards.append(rew)
            truncated_flags.append(is_truncated)

        if tsc is not None:
            tsc.update(selected_bin, item, rewards)

        dapo_res = compute_dapo_advantages(
            rewards,
            truncated_flags,
            mask_truncated=mask_truncated_rollouts,
            normalize_std=normalize_advantages_std,
        )
        n_trunc = sum(1 for x in truncated_flags if x)
        if dapo_res is None:
            raw_mean = sum(rewards) / max(1, len(rewards))
            print(
                f"[grpo upd {updates_done:3d}/{total_steps} | try {attempt:3d}] "
                f"R={train_r} {item.domain:8s} bin={selected_bin} eff={active_effort:3s} mean_r={raw_mean:.2f} trunc={n_trunc}/{len(rewards)} (std=0/masked, skip)"
            )
            if not count_actual_updates:
                updates_done = step
            continue

        adv_list, active_mask, rew_mean, rew_std = dapo_res
        active_indices = [i for i, ok in enumerate(active_mask) if ok]
        active_seqs = [rollout_seqs[i] for i in active_indices]
        active_advs = [adv_list[i] for i in active_indices]
        step_kl_beta = float(domain_kl_betas.get(item.domain, kl_beta)) if domain_kl_betas else float(kl_beta)

        # ---- 2. Compute Zero-VRAM Reference / ELGO Teacher & Old Log-Probs (active rollouts only!) ----
        old_lps: list[torch.Tensor] = []
        ref_lps: list[torch.Tensor] = []
        elgo_teacher_lps: list[torch.Tensor | None] = []
        with torch.no_grad():
            for seq in active_seqs:
                with loop_depth_context(model, train_r):
                    old_lps.append(compute_completion_logprobs(model, seq, prompt_len).detach())
                if elgo_mgr is not None:
                    t_lp, _, r1_lp = elgo_mgr.compute_teacher_logprobs(model, seq, prompt_len, target_r=train_r)
                    elgo_teacher_lps.append(t_lp.to(old_lps[-1].device))
                    ref_lps.append(r1_lp.to(old_lps[-1].device))
                else:
                    elgo_teacher_lps.append(None)
                    with reference_policy_context(model):
                        ref_lps.append(compute_completion_logprobs(model, seq, prompt_len).detach())

        # ---- 3. Clipped GRPO Policy + ELGO / k3 KL Backward Pass (with optional CPU activation offload!) ----
        model.train()
        step_pg_loss = 0.0
        step_kl_val = 0.0
        step_elgo_kd = 0.0
        r1_kl_val = 0.0
        grad_norm = 0.0

        for mu_idx in range(max(1, int(mu_epochs))):
            optimizer.zero_grad(set_to_none=True)
            ep_pg_loss = 0.0
            ep_kl_val = 0.0
            ep_elgo_kd = 0.0

            for seq, adv, old_lp, ref_lp, t_lp in zip(active_seqs, active_advs, old_lps, ref_lps, elgo_teacher_lps):
                with cpu_offload_context(enabled=save_activations_on_cpu), loop_depth_context(model, train_r):
                    cur_lp = compute_completion_logprobs(model, seq, prompt_len)
                    log_ratio = (cur_lp - old_lp).clamp(-10.0, 10.0)
                    ratio = log_ratio.exp()
                    surr1 = ratio * adv
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
                    pg_loss = -torch.minimum(surr1, surr2).mean()

                    # Schulman unbiased k3 KL estimator >= 0 (can be 0.0 when ELGO supplies its own anchor trust region!)
                    log_r_ref = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                    kl_k3 = (log_r_ref.exp() - log_r_ref - 1.0).mean()

                    total_item_loss = pg_loss
                    if step_kl_beta > 0.0:
                        total_item_loss = total_item_loss + step_kl_beta * kl_k3
                    if elgo_mgr is not None and t_lp is not None:
                        elgo_kd = compute_elgo_k2_kd_loss(cur_lp, t_lp)
                        total_item_loss = total_item_loss + elgo_mgr.beta * elgo_kd
                        ep_elgo_kd += float(elgo_kd.detach().item()) / len(active_seqs)

                    (total_item_loss / len(active_seqs)).backward()

                ep_pg_loss += float(pg_loss.detach().item()) / len(active_seqs)
                ep_kl_val += float(kl_k3.detach().item()) / len(active_seqs)

            # ---- 4. Periodic R=1 Zero-Tax KL Anchor (skipped when lora_only_on_loops=True since R=1 is 0-ULP exact!) ----
            if (
                not loop_exclusive
                and (mu_idx == max(1, int(mu_epochs)) - 1)
                and (step % r1_anchor_every == 0)
                and hasattr(model, "peft_config")
            ):
                anchor_seq = active_seqs[0]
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
            step_elgo_kd = ep_elgo_kd

        elgo_refreshed = False
        if elgo_mgr is not None:
            elgo_refreshed, _ = elgo_mgr.record_step_and_maybe_refresh(step_elgo_kd, model)
            if elgo_refreshed:
                print(f"  [ELGO] Refreshed 46.6 MB frozen anchor at step {step} (total refreshes={elgo_mgr.num_refreshes})")

        updates_done = step
        gstats = get_gate_stats(model)
        rec = {
            "step": step,
            "attempt": attempt,
            "mode": "elgo" if elgo_mgr is not None else "grpo",
            "train_r": train_r,
            "effort": active_effort,
            "domain": item.domain,
            "difficulty_bin": selected_bin,
            "mean_reward": round(rew_mean, 4),
            "n_truncated": n_trunc,
            "n_active": len(active_seqs),
            "kl_beta_used": step_kl_beta,
            "pg_loss": round(step_pg_loss, 5),
            "kl_k3": round(step_kl_val, 5),
            "elgo_kd": round(step_elgo_kd, 5),
            "elgo_refreshed": elgo_refreshed,
            "r1_anchor_kl": round(r1_kl_val, 5),
            "grad_norm": round(grad_norm, 4),
            "gate_attn_mean": round(gstats["global_attn_abs_mean"], 5),
            "gate_mlp_mean": round(gstats["global_mlp_abs_mean"], 5),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"[{'elgo' if elgo_mgr else 'grpo'} {step:4d}/{total_steps} | try {attempt:3d}] R={train_r} {selected_bin:16s} eff={active_effort:4s} "
            f"rew={rew_mean:.2f} trunc={n_trunc} pg={step_pg_loss:+.4f} kd={step_elgo_kd:.4f} kl={step_kl_val:.4f} (b={step_kl_beta:.3f}) "
            f"gnorm={grad_norm:.3f} | gate|a|={gstats['global_attn_abs_mean']:.4f} |m|={gstats['global_mlp_abs_mean']:.4f}"
        )

        def _save_trainer_state(cur_step: int) -> None:
            payload: dict[str, Any] = {"step": cur_step, "optimizer": optimizer.state_dict()}
            if elgo_mgr is not None:
                payload["elgo_state"] = elgo_mgr.state_dict()
            if tsc is not None:
                payload["tsc_state"] = tsc.state_dict()
            torch.save(payload, latest_dir / "trainer_state.pt")

        if (step % save_every == 0) or (step == total_steps):
            save_uploop_checkpoint(model, latest_dir, extra_state={"step": step, "mode": "elgo" if elgo_mgr else "grpo"})
            _save_trainer_state(step)
            last_saved_step = step
            print(f"  -> Saved checkpoint (update {step}) to {latest_dir}")
            if on_checkpoint_saved is not None:
                on_checkpoint_saved(latest_dir, step)

    # Always save final weights even if the loop ended on a skipped prompt or hit max_attempts!
    if updates_done > last_saved_step:
        save_uploop_checkpoint(model, latest_dir, extra_state={"step": updates_done, "mode": "elgo" if elgo_mgr else "grpo"})
        final_ts: dict[str, Any] = {"step": updates_done, "optimizer": optimizer.state_dict()}
        if elgo_mgr is not None:
            final_ts["elgo_state"] = elgo_mgr.state_dict()
        if tsc is not None:
            final_ts["tsc_state"] = tsc.state_dict()
        torch.save(final_ts, latest_dir / "trainer_state.pt")
        print(f"  -> Saved final checkpoint (update {updates_done}) to {latest_dir}")
        if on_checkpoint_saved is not None:
            on_checkpoint_saved(latest_dir, updates_done)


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
