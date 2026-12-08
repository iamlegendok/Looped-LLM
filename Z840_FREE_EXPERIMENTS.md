# Z840 Zero-Training Experiments: GGUF Weight Soup + Length-Gated Looping (`--uploop-max-pos`)

> **HARD STORAGE RULE:** Keep ALL repos, builds, sidecars, logs, and results strictly on the spinning HDD under `/media/cob/DATA/` (`ROTA=1`). **ZERO writes to the NVMe SSD**, do **NOT** touch the existing NVMe `llama.cpp-qwen4` install, and **restore the live port-8080 server** cleanly when finished.

## Motivation (Why These 2 Free Experiments Matter)

Across 10 benchmarks on `Qwen4-35B-A3B` (`UD-Q6_K_XL`), **`v4` already swept 5/5 `low`-effort thinking benchmarks** (`AIME +11.7%`, `GPQA-Diamond +5.0%` zero-shot, `MATH-500 L5 +3.7%`, `LiveCodeBench +2.5%`, `MMLU-Pro STEM +1.6%`, `+26` net solved across 592 problems in `1.20x` wall time) and **tied Base on `AIME high` (`70.0%`)**.

Only two spots trailed Base, for two completely separate reasons:
1. **`HumanEval` (`off`: `92.7%` vs `95.1%`; `high`: `v2 = 98.2%` -> `v4 = 93.9%`):** 60 cumulative RL updates + DAPO length-penalty removal caused `v4` to over-deliberate on simple functions (2 spun to 32k tokens), whereas `v2` *beat* Base at `high` (`98.2%`) and `v3` was never tested at `high`.
2. **`LiveCodeBench high` (`32k` cap: `65.0–66.2%` vs `71.2%`):** On the 12 LCB Hard problems `R=2` solved, it used **45% fewer tokens** (`7,164` vs `13,010`), yet lost 5 ultra-long `15k–32k` problems because `R=2` was never trained beyond `2,560` tokens on its 10 global full-attention layers.

Both hypotheses can be tested **for `$0` with ZERO retraining** using our existing artifacts + a ~5-line C++ toggle in `/media/cob/DATA/llama.cpp-qwen4-uploop`.

---

## Step 0: Pull Latest Scripts & Verify Unit Tests

```bash
git -C /media/cob/DATA/Looped-LLM fetch origin
git -C /media/cob/DATA/Looped-LLM pull --ff-only
python3 -m unittest discover -s /media/cob/DATA/Looped-LLM/tests -v   # expect 17/17 OK
```

New helpers included in this commit:
- `scripts/slice_compute_curve.py` — 0-GPU-second Accuracy vs. Token Budget / Active-FLOPs (`1.25x`) / Wall-Clock slicer over existing `*_samples.jsonl` logs.
- `scripts/soup_uploop_gguf.py` — <0.5s pure-NumPy linear GGUF v3 sidecar blender (preserves exact `F32` gates + `F16` LoRA + checks `0` NaN/Inf + SHA-256).

---

## Experiment 2A (5 seconds, 0 GPU cost): Slice Existing `high` JSONLs to Find Crossover `K*`

Before editing a single line of C++, run `slice_compute_curve.py` on the already-saved `LiveCodeBench high` (and `AIME high`) sample JSONLs for `Base`, `v2`, and `v4` (adjust paths to match exact filenames under `/media/cob/DATA/Looped-LLM/results/`):

```bash
python3 /media/cob/DATA/Looped-LLM/scripts/slice_compute_curve.py \
  --runs \
    Base:1.0:<path_to_base_lcb_high_samples.jsonl> \
    v2:1.25:<path_to_v2_lcb_high_samples.jsonl> \
    v4:1.25:<path_to_v4_lcb_high_samples.jsonl>
```

Also run it filtered to the **35 LiveCodeBench Hard item IDs** (pass `--item_ids`) and on **`AIME high`** (`Base`, `v2`, `v4`).

**Record from output:**
1. Exact **Accuracy vs. Equal Active FLOPs (`1.25x`)** and **Accuracy vs. Equal Wall-Clock** tables.
2. Exact empirical crossover token position **`K*`** where `R=2` stops outperforming Base (expected `K* = 6144` or `8192`). Use this `K*` in Experiment 2C!

---

## Experiment 2B (~25 min fast triage, 0 training): `v3 high` + GGUF Weight Soups (`v2+v4`, `v3+v4`) + `v4_upd15`

### 1. Build two 46.6 MB GGUF soups in <1 second (all on HDD `/media/cob/DATA`):

```bash
# Soup 1: 50/50 v2 (98.2% HumanEval high!) + v4 (5/5 low sweep + 70% AIME high!)
python3 /media/cob/DATA/Looped-LLM/scripts/soup_uploop_gguf.py \
  --inputs /media/cob/DATA/Looped-LLM/exports/qwen4_uploop_v2.gguf \
           /media/cob/DATA/Looped-LLM/exports/qwen4_uploop_v4.gguf \
  --weights 0.5 0.5 \
  --out /media/cob/DATA/Looped-LLM/exports/qwen4_uploop_soup_v2_v4_50_50.gguf

# Soup 2: 50/50 v3 (45.0% AIME low!) + v4 (85.8% MMLU, 50.0% LCB, 73.7% GPQA, 76.1% MATH500!)
python3 /media/cob/DATA/Looped-LLM/scripts/soup_uploop_gguf.py \
  --inputs /media/cob/DATA/Looped-LLM/exports/qwen4_uploop_v3.gguf \
           /media/cob/DATA/Looped-LLM/exports/qwen4_uploop_v4.gguf \
  --weights 0.5 0.5 \
  --out /media/cob/DATA/Looped-LLM/exports/qwen4_uploop_soup_v3_v4_50_50.gguf
```

*(Verify both print `nonfinite_tensors: 0` and `num_tensors: 260`.)*

### 2. Fast HumanEval Triage (`off` @ 512 tok + `high` @ 32k tok) — save under `/media/cob/DATA/Looped-LLM/results/z840_free_exp/`

Run ONLY `humaneval` (`off` and `high`) first across these 4 candidates:
1. `qwen4_uploop_v3.gguf` — `high` only (`off` already known: `92.7%`)
2. `qwen4_uploop_soup_v2_v4_50_50.gguf` — `off` + `high`
3. `qwen4_uploop_soup_v3_v4_50_50.gguf` — `off` + `high`
4. `qwen4_uploop_v4_upd15.gguf` *(optional if still on disk)* — `off` + `high`

### 3. Smart Gate (don't waste hours on non-winners!)
- **ONLY** if a Soup (or `v3` / `v4_upd15`) beats `v4` on HumanEval AND hits **`>= 94.0%` on `HumanEval (off)`** OR **`>= 96.5%` on `HumanEval (high)`**, run the full `low` suite (`mmlu_pro_stem`, `livecodebench`, `gpqa_diamond`, `math500_l5`, `aime`) on that **single best winner** to confirm it retains `v4`'s 5-for-5 `low` sweep!
- If none beat `v4` meaningfully on HumanEval, stop 2B right after the 25-min triage and proceed straight to **Experiment 2C** using `qwen4_uploop_v4.gguf`.

---

## Experiment 2C (~2–3 hours, ~5–10 lines C++): Length-Gated Looping (`--uploop-max-pos K*`)

### Why this is mathematically clean
In our Loop-Exclusive UpLoop implementation (`/media/cob/DATA/llama.cpp-qwen4-uploop`), pass `r=1` writes the **exact `0-ULP` base Qwen4 `1x` KV cache**, and pass `r=2` reads that shared KV cache without touching `K`/`V`. Dropping from `R=2 -> R=1` at position `pos >= K*` requires:
- **0 extra VRAM**,
- **0 KV-cache rebuild**,
- **~5–10 lines of C++**, and
- Gives **full `104 tok/s` `0-ULP` base behavior** on ultra-long `> K*` trajectories while keeping **`R=2`'s 2x Hard solve rate & 45% token compression** on the first `K*` tokens!

### C++ Patch Spec (STRICTLY in HDD `/media/cob/DATA/llama.cpp-qwen4-uploop` on a new branch `feat/uploop-max-pos`)
1. Add CLI / model-context flag:
   - `--uploop-max-pos <int>` (default `0` = unlimited, **100% bit-identical** to current behavior when `0`).
2. Inside the `qwen4moe` UpLoop block in `src/models/qwen4moe.cpp` (or wherever `uploop_r >= 2` is checked during graph build):
   - Determine whether the current batch/decode token position has reached the cutoff:
     - For decode (`n_tokens == 1`), `cur_pos = ubatch.pos[0]`.
     - For prompt prefill (`n_tokens > 1`), use `ubatch.pos[n_tokens - 1]` (or `ubatch.pos[0]`, noting prefill is typically `< 1,000` tokens on all our benchmarks).
   - If `uploop_max_pos > 0 && cur_pos >= uploop_max_pos`, set effective loop depth `eff_r = 1` (skip the `r >= 2` gated loop branch entirely!).
   - **Important:** Make sure the graph key / `llama_graph_reuse` invalidates cleanly at the single step where `eff_r` flips from `2 -> 1` (typically automatic if `eff_r` changes the graph node count, or include `eff_r` in graph params / check `cgraph` rebuild!).
3. **10-second verification smoke tests before benchmarking:**
   - **Parity check:** Run with `--uploop-r 2 --uploop-max-pos 1` on a short prompt -> verify output is **exact `0-ULP` identical** to `--uploop-r 1` (Base).
   - **Transition check:** Run with `--uploop-r 2 --uploop-max-pos 64` on a 128-token generation -> verify zero crash/NaN, smooth text across token 64, and tok/s visibly steps up from `~80 tok/s` to `~104 tok/s` after token 64!

### Benchmark 2C (use winning sidecar from 2B, or `qwen4_uploop_v4.gguf` if 2B didn't beat `v4`)
Pick `K*` from Experiment 2A (default **`8192`** if 2A puts the crossover near 6k–10k; if 2A shows crossover closer to `4096`, test `K* = 4096` or `6144`):

1. **`HumanEval (high, 164, 32k cap)`** with `--uploop-r 2 --uploop-max-pos K*`
   - *Test:* Does dropping to `R=1` past `K*` kill the 32k spin-outs and lift `HumanEval high`?
2. **`LiveCodeBench v6 (high, 80, 32k cap)`** with `--uploop-r 2 --uploop-max-pos K*`
   - *Headline Test:* Does `R=2` (`< K*`) + `R=1` (`>= K*`) recover or **beat Base `71.2%`** while solving early Hard problems in ~45% fewer tokens?!
3. **`AIME high8k (60, 8k cap)`** *(only needed if `K* < 8192` — at `K* = 8192`, `AIME high8k` is already `100%` inside `R=2` = `70.0%` tied Base!)*

---

## Step 3: Restore Port 8080 & Write Summary Report

1. Restore the normal live port-8080 `qwen4-35b-a3b` server and verify `/health` responds `200 OK`.
2. Write `/media/cob/DATA/Looped-LLM/results/z840_free_exp/SUMMARY.md` with:
   - **2A:** Raw Token Cap, Equal-FLOPs (`1.25x`), and Equal-Wall-Clock tables + empirical crossover `K*`.
   - **2B:** HumanEval (`off` + `high`) table for `Base`, `v2`, `v3`, `v4`, `soup_v2_v4`, `soup_v3_v4`, (`v4_upd15`) + full `low` suite if a soup passed the gate.
   - **2C:** `HumanEval high` & `LiveCodeBench high` (total + Hard solved + avg tokens + avg wall time + 32k cap hits) for `Base`, `v4 (unlimited R=2)`, and `v4 (--uploop-max-pos K*)`.
   - **Final Ship Recommendation:** Compare best single sidecar + `--uploop-max-pos K*` vs effort-gated `R` (`off -> R=1`, `low/med -> R=2`, `high -> R=2 w/ max_pos=K*` or `R=1`).
