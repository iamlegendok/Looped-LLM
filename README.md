# Track B: Surgical UpLoop on `Qwen4-35B-A3B-FP8` (Google Colab H100)

Surgical layer-wise UpLoop (`arXiv:2610.25004`) + Elastic Recurrence (`arXiv:2610.12582`) + Verifiable GRPO/RLVR + Preference Write-Back (`arXiv:2611.33468`) on **`Qwen/Qwen4-35B-A3B-FP8`**, executed 100% on **Google Colab 1× H100 80 GB**.

## Why `Qwen/Qwen4-35B-A3B-FP8` Fits Cleanly on 1× H100 80 GB
- **Routed 256-expert MoE weights**: Stored in native H100 blockwise FP8 (`FineGrainedFP8`) with upstream chunked autograd backward (`FP8GroupedMatmulFunction`) — **~37 GB GPU VRAM total**.
- **20.5B N-gram PLE table (Layer 2)**: Stored in `FP8Embedding` (~21 GB) and automatically kept in **Colab CPU RAM** (~167 GB available) via upstream `_no_placement_params`.
- **All Attention, QSA Indexer, 4-Stream Hyper-Connections, Shared Experts, Routers**: Kept in **full BF16** on GPU — leaving **~43 GB free H100 VRAM** for activations, UpLoop gates, surgical LoRA adapters, and batched rollouts.
- **30 Gated DeltaNet (`linear_attention`) layers**: Strictly untouched at $R = 1$ (recurrent states $S_t$ and conv buffers are never corrupted).
- **10 Qwen Sparse Attention (`full_attention`) layers** (`[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`): Wrapped with zero-initialized per-stream channel gates (`tanh(s)`, exact `0.0` at step 0, gradient `1.0` at step 0) and **strict 1× KV + 1× QSA compressed-key cache reuse** (0-ULP parity between `cache=None` training and `cache=DynamicCache` generation!).
- **Zero-VRAM Reference Policy**: Toggling LoRA adapters off + $R = 1$ recovers untouched `Qwen4-35B-A3B-FP8` logits in-place with **0 extra VRAM** for KL anchoring & GRPO!

## Colab Execution Order (~400–650 / 1,000 CUs)
1. Sync this folder to Google Drive (`MyDrive/Looped-LLM`) **or** push to a private GitHub repo and set `REPO_URL` in cell 1 of each notebook.
2. Select **Runtime → Change runtime type → H100 GPU (80 GB) + High-RAM**.
3. Run the notebooks in order:
   - [`notebooks/00_stage0_baseline_and_probe.ipynb`](notebooks/00_stage0_baseline_and_probe.ipynb) (~25–40 CUs): Verifies 0-ULP step-0 parity + 1× KV cache invariant, probes all 10 full-attention layers, and saves `results/baseline.json` + `results/layer_probe.json` to Drive.
   - [`notebooks/01_stage1_smoke_test.ipynb`](notebooks/01_stage1_smoke_test.ipynb) (~25–50 CUs): Runs Phase 1A (`--gates_only`, strictly 0.0% one-loop tax) → Phase 1B (gates + surgical LoRA + KL anchor) and verifies held-out monotonicity $L(R=3) < L(R=2) < L(R=1)$.
   - [`notebooks/02_stage2_train_grpo.ipynb`](notebooks/02_stage2_train_grpo.ipynb) (~200–350 CUs): Verifiable GRPO/RLVR on hard math & Python coding at $R \in \{2, 3\}$ with zero-VRAM KL anchor + periodic $R=1$ zero-tax lock.
   - [`notebooks/03_stage3_writeback_and_final_eval.ipynb`](notebooks/03_stage3_writeback_and_final_eval.ipynb) (~50–120 CUs): Stage 3 Preference Write-Back polish + full final eval at $R = 1, 2, 3, 4$ vs untouched baseline + automatic **Ship Gate Go/No-Go verdict**.

## Repo Structure
- `src/uploop_qwen4.py` — Track B UpLoop wrapper, 1× shared KV/QSA cache, surgical LoRA, 0-ULP parity suite, lightweight Drive checkpoint I/O.
- `src/probe_layers.py` — Stage 0 4-stream angular delta + LOLO + zero-shot 2-loop sensitivity probe.
- `src/eval_harness.py` — Resumable apples-to-apples benchmark harness (MATH-500, AIME 24/25, GPQA-Diamond, HumanEval, GSM8K) + Ship Gate check.
- `src/train_uploop_sft.py` — Stage 1 zero-tax Elastic KL-anchored warmup & monotonicity tracker.
- `src/train_uploop_grpo.py` — Stage 2 verifiable GRPO/RLVR + Stage 3 Preference Write-Back trainer.
- `tests/test_uploop_qwen4.py` — Automated mathematical verification suite (0-ULP parity, 1× KV/QSA cache invariance, gradient flow, checkpoint roundtrip).
