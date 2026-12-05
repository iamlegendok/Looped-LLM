# Looped LLM Upcycling Project — Architecture, Research Notes & Colab Execution Plan

> **Handoff note for Antigravity (pickup context):**
> This document was created from our Z840 optimization session (2026-12-04) so a fresh session on the **DELL (`GIR`)** can pick up immediately with zero lost context.
> Everything runs **in Google Colab first** using Cob's 1,000-compute-unit Google AI Ultra pool; we **only** export to GGUF / `llama.cpp` and bring the model home if it decisively beats the untouched baseline on apples-to-apples benchmarks.

---

## 1. Objective & Strict Go/No-Go Gate

- **Goal**: Upcycle an existing strong pretrained model (Qwen family) into a **gated looped (recurrent-depth) LLM** using post-training recipes from late-2026 research, keeping parameter count fixed and KV cache at **1×** memory while scaling reasoning/coding accuracy with extra inference loops ($R = 1, 2, 3, 4$).
- **Strict Ship Gate**:
  1. Measure the **untouched baseline** on the exact same eval harness in Colab before any training (and cross-check against Qwen's published benchmark numbers).
  2. Train and evaluate at $R = 1, 2, 3$ (plus $R = 4$ extrapolation).
  3. **Only bring the model home** if:
     - $R = 1$ matches baseline (within $\le 0.5\%$ — no "one-loop tax"), AND
     - $R = 2/3$ beats the untouched baseline cleanly across reasoning, math, and coding benchmarks.
  4. If it passes, export to GGUF and add gated-layer looping + cross-loop KV sharing + loop self-speculative decoding to `llama.cpp`.

---

## 2. Available Resources & Environment

### Cloud Training (Primary Execution)
- **Google Colab (Google AI Ultra)**: **1,000 compute units** available.
  - **1× H100 80 GB**: ~15–18 CUs/hr → **~55–65 hours** total budget.
  - **1× A100 80 GB**: ~10–15 CUs/hr → **~65–100 hours** total budget.
  - **Google Drive**: Must mount Drive for all checkpoints, datasets, teacher rollouts, and eval JSONs so Colab session timeouts never lose progress.
  - **Throughput estimate on 1× H100 80 GB (bf16 + FlashAttn2 + grad ckpt)**:
    - Dense 4B–8B model: ~15K–35K tok/s → **~1.5B–4B tokens** easily fits well within budget while keeping 350+ CUs in reserve for evals & iterations.

### Local Home Hardware (Optional Teacher Generation + Final Deployment)
- **DELL (`GIR`, Windows, `192.168.1.7`)**: This workstation (`D:\AI\Looped-LLM` on 2 TB NVMe SSD, ~666 GB free). Connected to Z840 over LAN via **DriveBridge** (peer `Z840` at `192.168.1.138`).
- **HP Z840 (`192.168.1.138`, Ubuntu)**:
  - GPUs: `2× RTX 2080 Ti` (22 GB modded `CUDA0` + 11 GB `CUDA2`) + `Tesla A2` (15 GB `CUDA1`), 283 GiB RAM.
  - Currently running our Phase 3 optimized **Qwen4-35B-A3B** (`llama.cpp-qwen4` branch `opt/phase3-100tps`, tag `qwen4-opt-p3`) on `http://127.0.0.1:8080` at **~94–106 tok/s** (256K ctx).
  - **Zero-CU bonus**: The Z840 can generate high-quality **teacher rollouts / CoT traces** from Qwen4-35B-A3B locally overnight for **$0 Colab compute units**, which can then be uploaded to Google Drive for On-Policy Distillation (OPD) / SFT in Colab!

---

## 3. Literature Synthesis (All 5 Papers Reviewed)

| Paper | arXiv / Date | Core Idea | What We Use vs. Skip |
|---|---|---|---|
| **UpLoop**: *Upcycling Large Language Models with Gated Loop* | [2610.25004](https://arxiv.org/abs/2610.25004) (Oct 2026) | Post-training upcycling of pretrained LLMs (tested on `Qwen3-4B`). Loops **selected individual layers locally** (not whole blocks) with **hidden-wise residual gates** on Attn & MLP branches. Breaks the usual $R=2$ ceiling (**+6.17% avg across 20 benchmarks on Qwen3-4B at $R=3$**). Shares KV cache across loops (1× KV VRAM) + uses early loops for **self-speculative decoding (>2× speedup)**. | **USE as our primary architecture.** Cleanest post-training fit, zero-init friendly, 1× KV cache, and ~200 lines to add to `llama.cpp`. |
| **LoopUS**: *Recasting Pretrained LLMs into Looped Latent Refinement Models* | [2605.11011](https://arxiv.org/abs/2605.11011) (May 2026) · [GitHub](https://github.com/Thrillcrazyer/LoopUS) · [HF Qwen3-1.7B](https://huggingface.co/Thrillcrazyer/Qwen3_1.7B_LoopUS) | Splits pretrained Qwen3 (`1.7B/4B/8B`) into `[Encoder \| Looped Middle Block \| Decoder]` with input-dependent selective gate, **Random Deep Supervision** (stepwise detach to avoid full BPTT OOM), and a **confidence head** for per-token early exit. | **USE reference code + Random Deep Supervision** (essential for fitting $R=3\text{--}4$ on 1× 80 GB H100). Skip whole-block looping in favor of UpLoop's local layer-wise looping. |
| **Bridging Teacher–Student Capability Gaps with Recurrent Computation** | [2611.28603](https://arxiv.org/abs/2611.28603) (Nov 2026) | Converts a pretrained vanilla Qwen directly into a looped/recurrent model **jointly with On-Policy Distillation (OPD)** in a single post-training stage — no pretraining redo. Recurrent students avoid teacher-size saturation and outperform vanilla baselines with near-vanilla latency. | **USE as our primary training objective.** Crucial so we don't regress an already-RL'd Qwen Instruct/Thinking model with naive static SFT. |
| **Learning from Recurrence**: *Internalizing Depth-Induced Preferences in Looped Language Models* | [2611.33468](https://arxiv.org/abs/2611.33468) (Nov 2026) | Converts `OLMo-2-1B`, then applies **preference write-back**: generates rollouts at deeper loops ($R=4$) and trains the shallow pass on its own deeper-loop outputs with **no reference answers needed**. Improves both shallow and deep passes (up to +46.2% relative math gain over matched non-recurrent control). | **USE as Stage 3 cheap polish** once $R=3$ is working (self-distills deep loop gains back into $R=1$ and improves $R=3$ further). |
| **Elastic Latent Recurrence (ELR)** (*One Model to Loop Them All*, NVIDIA Koi-4B / Dory 1.0-4B) | [2610.12582](https://arxiv.org/abs/2610.12582) (Oct 2026) | Pretrained 4B model on **6 trillion tokens** (4.5T NVFP4 + 300B 256K ctx + SFT + RLVR). Eliminates "one-loop tax" via mixed-depth training and caches only the **last loop's KV** (1× memory). Koi-4B jumps from 18 ($R=1$) → 29 ($R=4$) on AA index, matching Qwen3.5-4B. | **SKIP from-scratch 6T pretraining.** **STEAL two free tricks**: (1) mixed-depth elastic sampling ($R \in \{1,2,3\}$) during training to eliminate the 1-loop tax, (2) 1× KV cache rule. |

---

## 4. Open Decision #1: Pick Target Base Model (Confirm With User First)

Before spending any Colab compute units, confirm which track Cob wants to run first:

### Track A — Dense 4B–8B Qwen (Recommended First Run: Highest Probability of Clean Win)
- **Candidates**: `Qwen/Qwen3-4B` (or `Qwen3-4B-Base` for exact UpLoop apples-to-apples), `Qwen/Qwen3.5-4B`, or `Qwen/Qwen3-8B`.
- **Why it's ideal**:
  - Full-parameter bf16 UpLoop + OPD + Random Deep Supervision fits cleanly on **1× H100 80 GB**.
  - Pure standard Transformer layers (no hybrid recurrent-state complications).
  - Fast iteration: baseline eval + layer probe + smoke test + full run + final eval all comfortably fit inside **~400–600 CUs** (leaving 400+ CUs spare!).
  - If it wins, runs at **200+ tok/s** locally on a single RTX 2080 Ti or the DELL's GPU, and can even serve as an ultra-fast local coding/agent/draft model.
- **Base vs. Instruct/Thinking nuance**:
  - Starting from **Base** + SFT/OPD makes it easy to reproduce UpLoop's `+6%` gain cleanly against a matched non-looped baseline.
  - Starting from **Instruct / Thinking** (to beat Qwen's official published scores directly!) **requires** zero-initialized residual gates (so $R=1$ starts bit-exact to official Qwen) + **OPD / verifiable RLVR** rather than naive static SFT (which otherwise risks regressing Qwen's proprietary RLVR post-training).

### Track B — Experimental Surgical UpLoop on `Qwen4-35B-A3B` Itself
- **Feasibility on 1× H100 80 GB**: Too large for full-parameter training; requires **frozen quantized MoE + QLoRA + UpLoop residual gates**.
- **Critical architecture constraint**: 30 of Qwen4's 40 layers are **Gated DeltaNet (linear recurrent state $S_t$)** + 4-stream Hyper-Connections. Looping a DeltaNet layer naively mutates $S_t$ multiple times per token! Therefore, Track B must **only loop the 10 full-attention/MoE layers** (`blk.3, 7, 11, 15, 19, 23, 27, 31, 35, 39`) — leaving all 30 DeltaNet layers at $R=1$.
- **Tradeoff**: Much harder to beat Qwen4's already massive RLVR in ~55 H100 hours, higher engineering risk, but huge upside if 2-loop gated attention layers boost hard reasoning with 0 extra model VRAM.

---

## 5. Target Architecture Spec (UpLoop + Elastic + Shared KV)

For a selected subset of layers $\ell \in \mathcal{L}_{\text{loop}}$ (chosen by Stage 0 importance probe; typically middle-to-upper-middle layers, ~30–60% of layers):

1. **Zero-Regression Gated Layer-Wise Loop (UpLoop style)**:
   - **Loop $r = 1$** (always executes): standard pretrained attention + MLP residual block, completely unchanged.
   - **Loops $r = 2, \dots, R$** (only for $\ell \in \mathcal{L}_{\text{loop}}$):
     $$h \leftarrow h + \gamma^{\text{attn}}_{\ell, r}(h) \odot \text{Attn}_\ell(\text{Norm}(h))$$
     $$h \leftarrow h + \gamma^{\text{mlp}}_{\ell, r}(h) \odot \text{MLP}_\ell(\text{Norm}(h))$$
     where $\gamma_{\ell, r}(h) = \tanh(W_{\ell, r} h + b_{\ell, r})$ (or $\sigma(\cdot)$ with negative bias init, or scalar+vector hidden-wise gate initialized strictly at **`0.0`**).
   - **Invariant at step 0**: Because $\gamma_{\ell, r \ge 2} = 0$ at initialization, the model at $R=1, 2, 3$ produces **bit-identical logits** to the untouched pretrained checkpoint before step 1!
   - **Parameter overhead**: Tiny — even hidden-wise gates (`2 * d_model` per loop per looped layer, or low-rank `d_model -> r_g -> d_model`) add `<0.5%` parameters.

2. **1× KV Cache Rule (Cross-Loop KV Reuse)**:
   - During prefill & decode on looped layer $\ell$:
     - **Option 1 (UpLoop cross-loop reuse — fastest & simplest for `llama.cpp`)**: Loop $r=1$ computes and writes $K_\ell, V_\ell$ into the KV cache; loops $r \ge 2$ compute fresh $Q_\ell^{(r)}$ from the refined hidden state $h^{(r)}$ and attend over the **shared** KV cache (optionally also attending to the current token's refined $k^{(r)}, v^{(r)}$ without growing cached history).
     - **Option 2 (ELR last-loop KV)**: Overwrite the current token's KV slot on the final loop $r = R$.
   - Verify exact KV semantics during Stage 1 smoke test so training and inference (`PyTorch` & future `llama.cpp`) match **bit-for-bit**.

3. **Memory-Efficient Elastic Training**:
   - Sample loop depth $R \in \{1, 2, 3\}$ per microbatch/step (Elastic Latent Recurrence) so $R=1$ stays sharp (zero 1-loop tax) and $R=2, 3$ monotonically improve accuracy.
   - Use **Random Deep Supervision** (LoopUS): detach hidden state gradients before earlier loops when memory is tight, or gradient-checkpoint per loop iteration on 80 GB H100.

---

## 6. Phased Execution Plan & Colab CU Budget (Target: ~400–650 / 1,000 CUs)

### Stage 0 — Baseline Evals & Layer Importance Probe (~25–40 CUs, ~2 hrs H100)
- Build modular repo structure (can live in `D:\AI\Looped-LLM\` and sync to Colab via Drive/Git):
  - `src/uploop_model.py` — clean HF-compatible wrapper adding gated layer-wise looping + shared KV.
  - `src/probe_layers.py` — compute per-layer importance metrics on a calibration set (reasoning/code/general):
    1. Residual angular change $1 - \cos(h_{\ell-1}, h_\ell)$
    2. Leave-one-layer-out perplexity / logit-KL sensitivity
    3. Zero-shot 2-loop perturbation sensitivity (which layers degrade *least* when repeated once without training!)
  - `notebooks/00_baseline_and_probe.ipynb` — runs **untouched baseline** on our fixed eval suite and saves `results/baseline.json` to Google Drive:
    - **Math**: GSM8K, MATH-500, AIME 2024/2025
    - **Reasoning / Knowledge**: GPQA-Diamond, MMLU-Pro (stratified subset for fast iteration, full for final)
    - **Code**: HumanEval+, MBPP+, LiveCodeBench (subset)
    - **General / Instruction**: IFEval

### Stage 1 — Sanity Smoke Test (~25–50 CUs, ~2–3 hrs H100)
- `notebooks/01_smoke_test.ipynb`:
  - Verify step-0 **0-ULP parity** between `UpLoop(R=1/2/3)` with zero-init gates and untouched baseline.
  - Train ~50M–100M tokens on a high-signal math/code/general mix (e.g., OpenThoughts / OpenMathReasoning / Nemotron-Post-Training-Dataset / teacher traces).
  - Confirm: (a) gate norms wake up cleanly without NaNs, (b) $L(R=3) < L(R=2) < L(R=1)$ on held-out validation, (c) automatic Drive checkpointing & resume works cleanly across Colab disconnects.

### Stage 2 — Main UpLoop + Elastic + OPD Training (~200–350 CUs, ~12–20 hrs H100)
- `notebooks/02_train_uploop_opd.ipynb`:
  - Joint **UpLoop + Elastic ($R \in \{1, 2, 3\}$) + On-Policy Distillation (`2611.28603`)**:
    - Generate on-policy student rollouts on math/code/reasoning prompts; score/supervise with teacher logprobs (either a stronger teacher in Colab, e.g., Qwen3-32B/30B-A3B, OR offline traces/logprobs from Z840's Qwen4-35B-A3B).
    - Mix in general instruction/chat data (~20–30%) to preserve IFEval and conversational quality.
  - Run intermediate eval checkpoints every ~50–75 CUs so we can early-stop or pivot immediately if a config plateaus.

### Stage 3 — Preference Write-Back / RLVR Polish & Final Eval Gate (~50–120 CUs, ~4–7 hrs H100)
- Optional **Preference Write-Back (`2611.33468`)**: generate $R=3$ completions on unlabeled prompts, fine-tune $R=1/2$ on the $R=3$ outputs to lift *both* shallow and deep loops.
- Optional short **GRPO / RLVR** pass on verifiable math & Python unit-test problems.
- Run **full final benchmark suite** at $R=1, 2, 3, 4$ vs `results/baseline.json` and Qwen's published numbers.

### Stage 4 — Local Deployment (ONLY If Stage 3 Passes Gate!)
- Write GGUF exporter (`convert_hf_to_gguf.py` extension) saving gate weights + `loop.layers`, `loop.max_r`, `loop.kv_mode` metadata.
- Add UpLoop gated-layer execution + cross-loop shared KV + loop self-speculative decoding (~200 lines C++) into `llama.cpp`, verify 0-ULP parity vs PyTorch, quantize (`Q6_K`/`Q8_0`), and benchmark tok/s on the DELL / Z840.

---

## 7. Quick-Start Checklist for Next Antigravity Session (on DELL)

When Cob opens this folder (`D:\AI\Looped-LLM`) in Antigravity on the DELL:
1. Read this file (`LOOPED_LLM_PLAN.md`) in full.
2. Check the DELL's local GPU/Python setup if relevant, and ask Cob to confirm **2 quick choices**:
   - **Target model**: Track A (`Qwen3-4B` / `Qwen3.5-4B` / `Qwen3-8B`, Base vs. Instruct/Thinking) or Track B (experimental `Qwen4-35B-A3B` 10-attention-layer QLoRA UpLoop)?
   - **Teacher source for OPD**: Use a teacher directly in Colab, or generate teacher rollouts locally on the Z840 (`Qwen4-35B-A3B` at ~95 tok/s, 0 Colab CUs)?
3. Scaffold `src/uploop_model.py`, `src/probe_layers.py`, and `notebooks/00_baseline_and_probe.ipynb` right inside `D:\AI\Looped-LLM\` and run **Stage 0** first (~25–40 CUs) before committing real training credits!
