# HP Z840 Stage 4 Handoff — Running & Benchmarking Track B v2 Looped `Qwen4-35B-A3B` on the HDD

> **Target Agent**: Neon CLI on **HP Z840 (`192.168.1.138`, Ubuntu)**
> **HARD CONSTRAINT FROM USER**: Put **ALL** new files, git worktree, CMake build directory, sidecar GGUF, and benchmark outputs **ON THE HARD DRIVE (HDD) — DO NOT PUT THEM ON THE NVMe SSD**, and **DO NOT modify or break the existing NVMe `llama.cpp-qwen4` (`opt/phase3-100tps`) install or base Qwen4 GGUF!**

---

## 1. What We Achieved on Colab A100 80 GB (Ship Gate ✅ PASSED!)

Track B v2 (**Loop-Exclusive Surgical QSA LoRA**) upcycled `Qwen/Qwen4-35B-A3B` by looping **ONLY the 10 full/indexed QSA attention layers** (`blk.3, 7, 11, 15, 19, 23, 27, 31, 35, 39`), leaving all 30 Gated DeltaNet layers, the 20.5B PLE table, and all 256 MoE experts strictly untouched at `R=1`:

- **Bit-exact Zero One-Loop Tax**: `[v2-check] Loop-Exclusive R=1 vs untouched Qwen4 max_abs_diff = 0.000000e+00`
- **AIME 2024/2025 (`16` probs, `effort="low"`, 2048 tok)**: `37.5%` → **`50.0%` (`+12.5%`**, `-7.3%` fewer tokens!)
- **Hard MATH-500 Level-5 (`24` probs, `effort="low"`, 1536 tok)**: `58.3%` → **`62.5%` (`+4.2%`**, `-5.6%` fewer tokens!)
- **OOD MATH-500 NLL**: `0.70953` (`PPL 2.033`) → **`0.67599` (`PPL 1.966`, `-0.0335 nats`)**
- **HumanEval (`32` probs, `effort="off"`)**: `100.0%` at `R=1` (0-ULP exact), `96.9%` at `R=2` (`-23.5%` fewer tokens!)

Because the checkpoint is **Loop-Exclusive (`r=1` = exact untouched base Qwen4!)**, we **DO NOT** re-export or duplicate the 35B GGUF! The entire trained brain packs into a **~48 MB GGUF v3 sidecar** (`qwen4_uploop_v2.gguf`) loaded alongside the Z840's **existing** base `Qwen4-35B-A3B` GGUF!

---

## 2. Step-by-Step Deployment Plan (100% on the Z840 HDD!)

### Step 1 — Locate the HDD Mount & Create Workspace on HDD
1. Run `lsblk -o NAME,SIZE,ROTA,MOUNTPOINT,FSTYPE` and identify the spinning hard drive (`ROTA=1`, large HDD mount — e.g. `/mnt/hdd` or `/media/...`). **Verify `ROTA=1` before writing anything!**
2. Create `$HDD/Looped-LLM` (where `$HDD` is the HDD mountpoint):
   ```bash
   git clone https://github.com/iamlegendok/Looped-LLM.git "$HDD/Looped-LLM"
   ```
3. Place the downloaded Google Drive checkpoint (`MyDrive/Looped-LLM/checkpoints/v2_grpo_loop_exclusive/latest/`) at:
   ```
   $HDD/Looped-LLM/checkpoints/v2_grpo_loop_exclusive/latest/
     ├── uploop_config.json
     ├── uploop_gates.pt              (~1.3 MB)
     └── lora_adapter/
           ├── adapter_config.json
           └── adapter_model.safetensors  (~97 MB)
   ```

### Step 2 — Export the ~48 MB GGUF v3 UpLoop Sidecar on the HDD
Run our zero-dependency exporter (already tested in `tests/test_uploop_qwen4.py`):
```bash
python3 "$HDD/Looped-LLM/scripts/export_uploop_gguf_sidecar.py" \
  --checkpoint_dir "$HDD/Looped-LLM/checkpoints/v2_grpo_loop_exclusive/latest" \
  --out "$HDD/Looped-LLM/qwen4_uploop_v2.gguf" \
  --lora_dtype f16
```
This creates **`qwen4_uploop_v2.gguf`** (~48 MB) with:
- Metadata:
  - `uploop.lora_only_on_loops = true`
  - `uploop.max_trained_r = 3`
  - `uploop.hc_count = 4`, `uploop.hidden_size = 2048`
  - `uploop.loop_layers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`
  - `uploop.gate_pre_tanh = true` (gates already passed through `tanh()` in FP32!)
  - `uploop.lora_scale_prebaked = true` (`lora_B` already multiplied by `lora_alpha / lora_r = 2.0`!)
- Tensors for each looped layer `L in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`:
  - `blk.{L}.uploop_gate_attn.r2`, `blk.{L}.uploop_gate_attn.r3` — FP32, ggml dims `(2048, 4)`
  - `blk.{L}.uploop_gate_mlp.r2`, `blk.{L}.uploop_gate_mlp.r3` — FP32, ggml dims `(2048, 4)`
  - For each of the 11 active projections `P` in `{attn_q, attn_output, attn_hc_down, attn_hc_up, attn_hc_inject, mlp_hc_down, mlp_hc_up, mlp_hc_inject, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp}`:
    - `blk.{L}.uploop.{P}.lora_a` — FP16, ggml dims `(in_dim, 32)`
    - `blk.{L}.uploop.{P}.lora_b` — FP16, ggml dims `(32, out_dim)`
  - *(Note: `attn_k` and `attn_v` are intentionally omitted because `r >= 2` reuses `r=1`'s exact KV cache!)*

### Step 3 — Create a Separate `llama.cpp-qwen4` Worktree & Build on the HDD
Do **NOT** modify the NVMe repo/binary! Add a git worktree on the HDD from the existing `opt/phase3-100tps` repo:
```bash
git -C <NVME_LLAMA_CPP_QWEN4_DIR> worktree add -b feat/uploop-v2 "$HDD/llama.cpp-qwen4-uploop" opt/phase3-100tps
```
Build inside `$HDD/llama.cpp-qwen4-uploop/build` (matching the existing CUDA architectures for RTX 2080 Ti `sm_75` + Tesla A2 `sm_86`, i.e. `-DCMAKE_CUDA_ARCHITECTURES="75;86"`).

### Step 4 — Exact Mathematical Spec for the `llama.cpp-qwen4` C++ UpLoop Patch (~180 lines)

Reference PyTorch ground truth: `src/uploop_qwen4.py` (`UpLoopQwen4DecoderLayer.forward`, lines 375–472).

1. **CLI flags & params** (`common/arg.cpp`, `llama_model_params` / `llama_context_params`):
   - `--uploop-file <path>` (path to `qwen4_uploop_v2.gguf`, optional; if unset, behavior is 100% unchanged!)
   - `--uploop-r <int>` (default `1`; runtime loop depth `R in {1, 2, 3, 4}`).
2. **Sidecar Loader**:
   - Load `qwen4_uploop_v2.gguf` into a small `ggml_context` + backend buffer placed on the **same GPU device as each looped layer `blk.{L}`** (tiny: ~4.8 MB per looped layer across the 10 QSA layers!).
   - Helper `uploop_linear(ctx0, W_base, lora_a, lora_b, x)`:
     ```cpp
     ggml_tensor * y = build_lora_mm(W_base, x); // existing base matmul
     if (lora_a && lora_b) {
         ggml_tensor * lo = ggml_mul_mat(ctx0, lora_a, x);   // (in, 32) x (in, n_tok) -> (32, n_tok)
         ggml_tensor * hi = ggml_mul_mat(ctx0, lora_b, lo);  // (32, out) x (32, n_tok) -> (out, n_tok)
         y = ggml_add(ctx0, y, hi);
     }
     ```
     *(No transpose needed — `lora_scale = alpha / r` is already pre-baked into `lora_b`!)*
3. **Graph Construction for Qwen4-MoE Decoder Layer `il`** (`src/models/qwen4moe.cpp` or equivalent):
   - **If `il` is NOT in `uploop.loop_layers` (all 30 Gated DeltaNet layers & PLE) OR `uploop_r <= 1`**:
     - Execute the **EXACT EXISTING** graph untouched! (**Guarantees 0-ULP parity and ~95–105 tok/s at `R=1`!**)
   - **If `il` IS in `uploop.loop_layers` AND `uploop_r >= 2`**:
     - **Loop `r = 1`** (exact untouched base weights, NO LoRA):
       - Run existing `attn_hyper_connection`, `self_attn` (which computes Q, K, V, writes K/V into the KV cache ONCE, computes QSA indexer `topk_indices` / sparse mask ONCE, runs attention & `o_proj`), and injects into the 4-stream residual `cur` (`[hidden_size * 4, n_tok]`).
       - Capture the loop-1 attention state pointers:
         - Cached K/V are ALREADY in the KV cache at the current position! (Do **NOT** call `kv_cache_update` again in `r >= 2`!)
         - Keep the loop-1 QSA `topk_indices` / sparse mask tensor (`cached_topk`, `cached_mask`) in a local C++ variable!
       - Run existing `mlp_hyper_connection` + `mlp` (256-expert MoE + shared expert, untouched base weights) and inject into `cur`.
     - **Loops `r = 2 .. uploop_r`** (Loop-Exclusive LoRA ON + pre-tanh gate scaling!):
       - Gate index: `g_idx = std::min(r, max_trained_r)` (so `r=2 -> .r2`, `r=3 -> .r3`, `r=4 -> .r3`).
       - **Attention refinement pass**:
         1. Run `attn_hyper_connection` using `uploop_linear` for `attn_hc_down`, `attn_hc_up`, `attn_hc_inject` → `(mixed_attn_in, hyper_input, injection_weights)`.
         2. Compute fresh Q + Q-gate via `uploop_linear(wq, lora_a_q, lora_b_q, mixed_attn_in)`, apply `q_norm` + RoPE to Q ONLY.
         3. Attend fresh Q over **existing loop-1 K, V already in the KV cache** using `cached_topk` / `cached_mask` with **ZERO KV cache writes and ZERO QSA indexer cache writes**!
         4. Apply `sigmoid(gate)` and `uploop_linear(wo, lora_a_o, lora_b_o, attn_out)`.
         5. Per-stream gated 4-stream injection (exact match to `src/uploop_qwen4.py` line 460):
            ```cpp
            // attn_out_r: (2048, n_tok) -> reshape (2048, 1, n_tok)
            // injection_weights: (4, n_tok) -> reshape (1, 4, n_tok)
            // gate_attn: (2048, 4) [already tanh'd!]
            // inj = (attn_out_r * injection_weights) * gate_attn -> reshape (8192, n_tok)
            // cur = hyper_input + inj
            ```
       - **MoE MLP refinement pass** (enables fresh top-8 routing from refined hidden state!):
         1. Run `mlp_hyper_connection` using `uploop_linear` for `mlp_hc_down`, `mlp_hc_up`, `mlp_hc_inject` → `(mixed_mlp_in, hyper_input, injection_weights)`.
         2. Run existing 256-expert routed MoE (base weights, fresh router logits on `mixed_mlp_in`!) + shared expert using `uploop_linear` for `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`.
         3. Scale 4-stream injection by `gate_mlp` (`(2048, 4)`, already `tanh`'d!) and add to `hyper_input`.

### Step 5 — Mandatory Verification Before Benchmarking!
1. **0-ULP `R=1` Parity Test**: Compare `llama-server --uploop-file qwen4_uploop_v2.gguf --uploop-r 1` vs untouched `qwen4-opt-p3` with `temperature=0` on 3 prompts → outputs must be **token-for-token identical** and speed **~95–105 tok/s**!
2. **`R=2` Sanity & Speed Check**: Run `--uploop-r 2` on `What is 17 * 23?` and 1 hard MATH-500 problem → confirm coherent math output, **1× KV VRAM**, and measure `tok/s` (expected **~70–85 tok/s**!).
3. **Optional PyTorch Cross-Check**: Compare top-5 logit tokens on a short prompt at `R=2` vs PyTorch (if needed, minor Q4/Q6 quantization diff only).

### Step 6 — Full \$0 Local Benchmark Suite on the HP Z840 (`~75–105 tok/s`!)
Run our included harness `$HDD/Looped-LLM/scripts/bench_llama_server.py` (saves resumable JSONLs to `$HDD/Looped-LLM/results/z840_bench/`):

```bash
# 1) Start server at R=1 (Untouched Base exact!) on port 8081 (leaving existing 8080 untouched if desired)
# Benchmark ALL 60 AIME 2024+2025, ALL 134 MATH-500 L5, ALL 164 HumanEval, and 16 LEGO kits:
python3 "$HDD/Looped-LLM/scripts/bench_llama_server.py" --base_url http://127.0.0.1:8081 --run_name z840_base_R1 --task aime --reasoning_effort low --max_tokens 2048 --out_dir "$HDD/Looped-LLM/results/z840_bench"
python3 "$HDD/Looped-LLM/scripts/bench_llama_server.py" --base_url http://127.0.0.1:8081 --run_name z840_base_R1 --task math500_l5 --reasoning_effort low --max_tokens 1536 --out_dir "$HDD/Looped-LLM/results/z840_bench"
python3 "$HDD/Looped-LLM/scripts/bench_llama_server.py" --base_url http://127.0.0.1:8081 --run_name z840_base_R1 --task humaneval --reasoning_effort off --max_tokens 512 --out_dir "$HDD/Looped-LLM/results/z840_bench"
python3 "$HDD/Looped-LLM/scripts/bench_llama_server.py" --base_url http://127.0.0.1:8081 --run_name z840_base_R1 --task lego --reasoning_effort low --max_tokens 2048 --out_dir "$HDD/Looped-LLM/results/z840_bench"

# 2) Restart server with --uploop-file "$HDD/Looped-LLM/qwen4_uploop_v2.gguf" --uploop-r 2
# Run the EXACT SAME 4 commands with --run_name z840_uploop_R2!
# (And optionally --uploop-r 3 with --run_name z840_uploop_R3!)
```

Expected wall-clock on Z840: **~15–20 min per depth for ALL 60 AIME 2024+2025 problems** (for **\$0.00**)!
