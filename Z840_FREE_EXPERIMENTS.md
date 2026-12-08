# Z840 Zero-Training Experiments: Compute-Scaling Curve + GGUF Weight Soup (Pure `R=2`)

> **HARD STORAGE RULE:** Keep ALL repos, sidecars, logs, and results strictly on the spinning HDD under `/media/cob/DATA/` (`ROTA=1`). **ZERO writes to the NVMe SSD**, do **NOT** touch the existing NVMe `llama.cpp-qwen4` install, make **ZERO C++ / runtime hacks** (pure unmodified `R=2` everywhere), and **restore the live port-8080 server** cleanly when finished.

## Goal

Test two completely clean, zero-training, pure-`R=2` questions:
1. **Experiment 2A (5 sec, 0 GPU cost):** Slice the already-saved `high` benchmark JSONLs (`Base`, `v2`, `v4`) into honest **Accuracy vs. Raw Token Cap**, **Accuracy vs. Equal Active FLOPs (`1.25x`)**, and **Accuracy vs. Equal Wall-Clock** curves.
2. **Experiment 2B (~25 min triage, 0 training):** Test whether **untested `v3` at `high`** or a pure **GGUF Weight Soup** (`0.5*v2 + 0.5*v4`, `0.5*v3 + 0.5*v4`) or earlier snapshot (`v4_upd15`) recovers `v2`'s `98.2%` HumanEval `high` (and lifts `HumanEval off` / `LiveCodeBench high`) while preserving `v4`'s 5-for-5 `low`-effort sweep.

---

## Step 0: Pull Latest Commit & Verify Unit Tests

```bash
git -C /media/cob/DATA/Looped-LLM fetch origin
git -C /media/cob/DATA/Looped-LLM pull --ff-only
python3 -m unittest discover -s /media/cob/DATA/Looped-LLM/tests -v   # expect 17/17 OK
```

---

## Experiment 2A (5 seconds, 0 GPU cost): Honest Compute-Scaling Curve

Run `scripts/slice_compute_curve.py` on the already-saved `LiveCodeBench high` (all 80 + filtered to the 35 Hard IDs via `--item_ids`) and `AIME high` sample JSONLs for `Base` (`1.0`), `v2` (`1.25`), and `v4` (`1.25`):

```bash
python3 /media/cob/DATA/Looped-LLM/scripts/slice_compute_curve.py \
  --runs \
    Base:1.0:<path_to_base_lcb_high_samples.jsonl> \
    v2:1.25:<path_to_v2_lcb_high_samples.jsonl> \
    v4:1.25:<path_to_v4_lcb_high_samples.jsonl>
```

Save all three tables (Raw Token Cap, Equal Active FLOPs `1.25x`, Equal Wall-Clock) + the exact empirical crossover point into `SUMMARY.md`.

---

## Experiment 2B (~25 min fast triage, 0 training): `v3 high` + Pure GGUF Weight Soups

### 1. Build two 46.6 MB GGUF soups in <1 second (all on HDD `/media/cob/DATA`):

```bash
# Soup 1: 50/50 v2 (98.2% HumanEval high) + v4 (5/5 low sweep + 70% AIME high)
python3 /media/cob/DATA/Looped-LLM/scripts/soup_uploop_gguf.py \
  --inputs /media/cob/DATA/Looped-LLM/exports/qwen4_uploop_v2.gguf \
           /media/cob/DATA/Looped-LLM/exports/qwen4_uploop_v4.gguf \
  --weights 0.5 0.5 \
  --out /media/cob/DATA/Looped-LLM/exports/qwen4_uploop_soup_v2_v4_50_50.gguf

# Soup 2: 50/50 v3 (45.0% AIME low) + v4 (85.8% MMLU, 50.0% LCB, 73.7% GPQA, 76.1% MATH500)
python3 /media/cob/DATA/Looped-LLM/scripts/soup_uploop_gguf.py \
  --inputs /media/cob/DATA/Looped-LLM/exports/qwen4_uploop_v3.gguf \
           /media/cob/DATA/Looped-LLM/exports/qwen4_uploop_v4.gguf \
  --weights 0.5 0.5 \
  --out /media/cob/DATA/Looped-LLM/exports/qwen4_uploop_soup_v3_v4_50_50.gguf
```

Verify both print `nonfinite_tensors: 0` and `num_tensors: 260`.

### 2. Fast HumanEval Triage (`off` @ 512 tok + `high` @ 32k tok)

Save all outputs under `/media/cob/DATA/Looped-LLM/results/z840_free_exp/` using pure unmodified `R=2`:
1. `qwen4_uploop_v3.gguf` — `HumanEval high` only (`off` already known: `92.7%`)
2. `qwen4_uploop_soup_v2_v4_50_50.gguf` — `HumanEval off` + `HumanEval high`
3. `qwen4_uploop_soup_v3_v4_50_50.gguf` — `HumanEval off` + `HumanEval high`
4. `qwen4_uploop_v4_upd15.gguf` *(if present on disk)* — `HumanEval off` + `HumanEval high`

### 3. Smart Gate (only run full eval on a genuine winner!)
- **If a candidate beats `v4` on HumanEval AND hits `>= 94.0%` (`off`) OR `>= 96.5%` (`high`):**
  Run the full `low` suite (`mmlu_pro_stem`, `livecodebench`, `gpqa_diamond`, `math500_l5`, `aime`) + `high` suite (`mmlu_pro_stem`, `aime`, `livecodebench`) on that **single best winner** to check whether it passes the full Ship Gate purely as a single unmodified `R=2` sidecar!
- **If none beat `v4` meaningfully on HumanEval:**
  Stop cleanly right after the ~25-min triage (do not burn extra hours) and report the exact HumanEval numbers so we can decide whether to train a clean `high`-aware `v5` or ship `v4`.

---

## Step 3: Restore Port 8080 & Write Summary Report

1. Restore the live port-8080 `qwen4-35b-a3b` server and verify `/health` responds `200 OK`.
2. Write `/media/cob/DATA/Looped-LLM/results/z840_free_exp/SUMMARY.md` with:
   - **2A:** Raw Token Cap, Equal Active-FLOPs (`1.25x`), and Equal Wall-Clock tables + crossover point.
   - **2B:** Full HumanEval (`off` + `high`) comparison across `Base`, `v2`, `v3`, `v4`, `soup_v2_v4`, `soup_v3_v4`, (`v4_upd15`), plus full `low`/`high` tables if a candidate passed the gate.
