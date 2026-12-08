# Track B `v5` Handoff: ELGO + Metadata-TSC + `save_on_cpu` Long-CoT (HP Z840 HDD Only)

> **HARD STORAGE RULE:** Keep ALL repos, checkpoints, logs, caches, and GGUF exports strictly on the spinning HDD under `/media/cob/DATA/` (`ROTA=1`). **ZERO writes to the NVMe SSD**, **ZERO C++ / GGUF schema changes** (pure unmodified `R=2` inference), and **restore port 8080** cleanly when finished.

## Objective: Actually **Beat Base** at `high` Effort Too (Not Just Tie!)

- `v4` already swept **5/5 `low`-effort benchmarks** (`+11.7%` AIME, `+5.0%` GPQA zero-shot, `+3.7%` MATH-500 L5, `+2.5%` LCB, `+1.6%` MMLU-Pro) and tied `AIME high` (`70.0%`), while `v3` tied `HumanEval high` (`96.95%`).
- `v5` targets **the exact two bottlenecks** that prevented `v2–v4` from beating Base at full `high` (`8k–32k`):
  1. **Tiny gates (`|gate| ≈ 0.06`):** `v2–v4` used `kl_beta = 0.05–0.08` pulling `R=2` *back* toward `R=1` (Base) while GRPO gave only 1 bit per rollout.
     -> **Fix: Exact ELGO (`arXiv:2611.31939`)** replaces the backward `R=1` leash with dense per-token `k2` distillation toward a frozen-anchor extrapolated teacher $\log\pi_T = \log\mathrm{softmax}(1.5\,\ell_T - 0.5\,\ell_1)$ (`w=0.5`, `beta=0.01`, `kl_to_base = 0` on math/LCB, light `0.005–0.01` on `mbppplus`/`mcq_aj` if needed), refreshing the 46.6 MB CPU anchor every `K=5` updates whenever rolling mean `L_KD < 0.02`.
  2. **Zero `high`-effort (`4K–8K`) training rollouts + 71% wasted zero-variance rollouts:**
     -> **Fix: Exact `6K–8K` backward via `save_on_cpu` + hidden-state chunking + Metadata-TSC (`arXiv:2611.39369`) + `2605.28388` Medium Guardrail.**

---

## Step 0: Pull Latest Code & Verify Unit Tests

```bash
git -C /media/cob/DATA/Looped-LLM fetch origin
git -C /media/cob/DATA/Looped-LLM pull --ff-only
python3 -m unittest discover -s /media/cob/DATA/Looped-LLM/tests -v
```

New primary-source-verified primitives ready to import directly into `scripts/z840_trackb_v5.py`:
- **`src/elgo_tsc.py`:**
  - `ELGOAnchorManager(model, w=0.5, beta=0.01, ref_r=1, refresh_every=5, refresh_kappa=0.02, chunk_size=128)`
    - `.compute_teacher_logprobs(model, full_ids, prompt_len, target_r=train_r)` -> returns `(teacher_lp, anchor_rT_lp, ref_r1_lp)` in **~0.35 GB peak VRAM** even at 16K tokens (computes `[C, 2048]` hidden states -> 128-tok vocab-chunked `lm_head`!).
    - `.record_step_and_maybe_refresh(step_kd_loss, model)` -> refreshes 46.6 MB CPU anchor every `K=5` updates when window mean `L_KD < 0.02`.
    - `.state_dict()` / `.load_state_dict()` for crash-safe checkpoint resume.
  - `compute_elgo_k2_kd_loss(cur_lp, teacher_lp, mask=None, clamp_delta=10.0)` -> exact Eq. (5)-(6) `0.5 * delta^2` loss.
  - `cpu_offload_context(enabled=True, pin_memory=True)` -> wraps `torch.autograd.graph.save_on_cpu(pin_memory=True)` using the Z840's **283 GiB host RAM** for exact `6K–8K` backward on 48 GB VRAM!
  - `chunked_logprobs_from_hidden(lm_head, h_comp, comp_targets, chunk_size=128)` -> **40x less logits VRAM** (`0.25 GB` vs `10 GB` at 10K tokens; already wired into `compute_completion_logprobs` in `src/train_uploop_grpo.py`!).
  - `ThompsonCurriculum(bins, m0=0.3, v0=0.01, obs_var_R=0.0356, drift_tau=1e-5, prune_consecutive_perfect=2, replay_prob=0.10, seed=2030)` -> exact Algorithm 1 of `2611.39369` + LZE `p=1` pruning!
- **`scripts/build_v5_elgo_pool.py`:**
  - `build_v5_elgo_bins(cache_dir=Path("/media/cob/DATA/hf_cache"), seed=2030)` -> 8 strictly-disjoint metadata bins (`lcb_hard_high @ 8192`, `lcb_med_high @ 6144`, `lcb_easy_low @ 1536`, `mbppplus_high @ 4096`, `mbppplus_off @ 768`, `math_hard_high @ 8192`, `math_med_low @ 2048`, `mcq_stem_high_low @ 4096/1024`).

---

## Step 1: Pick Warm-Start from Experiment 2B Triage Winner

Wait for Experiment 2B's HumanEval triage (`v3`, `soup_v2_v4`, `soup_v3_v4`, `v4_upd15`) to complete:
- **Warm-start `v5` from whichever checkpoint wins 2B cleanly** (i.e. highest combined `HumanEval high` >= 96.5% + strong `low` suite — likely `v3` or `soup_v3_v4` or `v4_upd15`!).
- Remember: if warm-starting from a GGUF soup, load its PyTorch-averaged gate + LoRA weights (literally the same 50/50 average of the two parent `checkpoints/*/latest` `uploop_gates.pt` + `lora_adapter/adapter_model.safetensors`), OR warm-start directly from `checkpoints/v3_clean_sweep_z840/latest` if `v3` wins!

---

## Step 2: Wire `scripts/z840_trackb_v5.py` (Hybrid `llama-server` Q6_K + QaRL ELGO Trainer)

Start from `scripts/z840_trackb_v4.py` and make these exact surgical upgrades:

1. **Prompt selection -> `ThompsonCurriculum` over `build_v5_elgo_bins(...)`:**
   - Replace uniform sampling with `bin_name, item = tsc.select_prompt()`.
   - After scoring every rollout group (including zero-variance groups!), call `tsc.update(bin_name, item, rewards)` so TSC immediately down-weights saturated/impossible bins and focuses on mixed-signal frontier bins.
   - **Medium-difficulty guardrail (`arXiv:2605.28388`):** Ensure at least 1 of every 3 sampled prompts comes from the medium-difficulty anchor bins (`lcb_med_high`, `mbppplus_high`, `mbppplus_off`, `math_med_low`, `mcq_stem_high_low`) via `allowed_bins=...` so hard prompts never degrade clean coding/MCQ!
2. **Rollout generation (`llama-server` Q6_K):**
   - Use **`group_size = 6`** (or `4` for `low` bins and `6` for `high` bins — Infinite Sampling `2506.22950` style, serially or 2 rounds of 3 so peak server KV stays tiny while hard `high` prompts actually surface winning rollouts!).
   - Optional **APRIL (`2509.18521`)**: Over-provision prompt batch (`1.5x–2x`), stop cycle once target non-skipped updates accumulate, and keep unfinished long prompts in a continuation queue for the next cycle.
   - Keep **DAPO overlong masking** (`"limit"` stop reason -> `compute_dapo_advantages(..., mask_truncated=True, normalize_std=False)` — Dr. GRPO `r - active_mean`!).
   - Keep **`strict_code_format=True`** in `score_rollout(...)`.
3. **Backward pass -> `ELGO` + `save_on_cpu` + `detach_prev_loops=True`:**
   - **VRAM sanity smoke test FIRST** (single 8,192-token synthetic sequence): verify `detach_prev_loops=True` + `cpu_offload_context(enabled=True)` + `chunked_logprobs_from_hidden` peaks comfortably under GPU0/GPU1(A2)/GPU2 limits (`> 500 MiB` headroom on GPU1 A2) and uses `< 80 GiB` of the `283 GiB` host RAM!
     *(If 8,192 tok is tight on GPU1 A2, cap training backward sequences cleanly at `6,144` tok for `v5`, which still quadruples `v2–v4`'s max context length!)*
   - Initialize `elgo = ELGOAnchorManager(model, w=0.5, beta=0.01, ref_r=1, refresh_every=5, refresh_kappa=0.02)`.
   - Before `mu_epochs` backward on each active rollout `seq`:
     `teacher_lp, _, ref_r1_lp = elgo.compute_teacher_logprobs(model, seq, prompt_len, target_r=train_r)`
   - Inside backward (`with cpu_offload_context(True), loop_depth_context(model, train_r):`):
     - Compute `cur_lp = compute_completion_logprobs(model, seq, prompt_len)` (uses 40x-lighter hidden-state chunking automatically!).
     - Compute `pg_loss` (with existing QaRL trust-band masking!).
     - Compute `elgo_kd = compute_elgo_k2_kd_loss(cur_lp, teacher_lp, mask=tb_mask)`.
     - **Drop the heavy `R=1` Base KL leash!** Use `kl_to_base = 0.0` on `math`/`lcb` and tiny `0.005` on `mbppplus`/`mcq_aj` (ELGO's frozen anchor `R=2` trust region already regularizes cleanly!).
     - `total_loss = (pg_loss + elgo.beta * elgo_kd + step_kl_beta * kl_k3) / len(active_seqs)`
   - After `optimizer.step()`, call `refreshed, win_kd = elgo.record_step_and_maybe_refresh(step_elgo_kd, model)` and log `elgo_kd`, `elgo_refreshed`, `gate_attn_mean`, `gate_mlp_mean`, and `tsc.summary()`!
4. **Hyperparameters & Exports (all on HDD `/media/cob/DATA`):**
   - `r_weights = (0.85, 0.15)` (85% `R=2` / 15% `R=3`), `gate_lr = 3e-3` (slightly freer so ELGO can actually lift gates past `0.06`!), `lora_lr = 2e-5`, `mu_epochs = 2`, target **35–40 non-skipped updates**.
   - Output dir: `/media/cob/DATA/Looped-LLM/checkpoints/v5_elgo_z840/`
   - Auto-export every 5 updates via `scripts/export_uploop_gguf_sidecar.py` to `/media/cob/DATA/Looped-LLM/exports/qwen4_uploop_v5[_updNN].gguf`.
   - Verify after every cycle: `0.000000e+00` `R=1` parity, `0` non-finite grads, `0` NaN/Inf tensors, AND watch `gate_attn_mean` / `gate_mlp_mean` actually grow past `0.06`!

---

## Step 3: Benchmark `v5` (Pure Unmodified `R=2`) & Ship Gate

Benchmark `/media/cob/DATA/Looped-LLM/exports/qwen4_uploop_v5.gguf` (plus spot-check best intermediate snapshot if needed) under `/media/cob/DATA/Looped-LLM/results/z840_bench_v5/`:
- **Low/Off Suite:** `HumanEval (off)`, `LiveCodeBench (low)`, `MMLU-Pro STEM (low)`, `GPQA-Diamond (low)`, `MATH-500 L5 (low)`, `AIME (low)`
- **High Suite:** `HumanEval (high)`, `LiveCodeBench (high)`, `MMLU-Pro STEM (high)`, `AIME (high)`

**`v5` True Clean-Sweep Ship Gate (Pure `R=2`, beating Base with more compute!):**
- Keep `v4`'s **5/5 `low` wins** AND lift `HumanEval (off)` within <= 1 pt of Base (`>= 94.1%`).
- **Beat Base at `high` effort** (`AIME high > 70.0%`, `HumanEval high >= 97.0%`, `MMLU-Pro high >= 89.2%`, and `LiveCodeBench high` recovering past `71.2%`!).
- Restore port 8080 cleanly and write `/media/cob/DATA/Looped-LLM/results/z840_bench_v5/COMPARISON.md`!
