"""
Stage 0: Layer Importance & Loop-Tolerance Probe for Qwen4-35B-A3B (Track B).

Analyzes all 10 full-attention (QSA + MoE + 4-stream Hyper-Connections) layers:
    [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]

Computes three complementary signals on a balanced math + code + reasoning calibration set:
  1. Hyper-Connection Angular Residual Change: 1 - cos(h_{l-1}, h_l) across the 4 streams
     (measures how much representational refinement layer l performs).
  2. Leave-One-Layer-Out (LOLO) NLL & Logit-KL Sensitivity: temporarily bypass layer l
     and measure delta_NLL and KL(p_base || p_{-l}) (measures layer criticality).
  3. Zero-Shot 2-Loop Perturbation Sensitivity (at alpha = 1.0 and alpha = 0.25): repeat
     layer l once using strict 1x shared KV cache without training and measure delta_NLL
     and KL(p_base || p_{2loop_l}) — layers that degrade LEAST when repeated zero-shot
     are the most naturally receptive to UpLoop iterative refinement!

Outputs `results/layer_probe.json` and recommends `top_6`, `top_8`, and `all_10` subsets.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .uploop_qwen4 import (
    DEFAULT_FULL_ATTENTION_LAYERS,
    UpLoopConfig,
    UpLoopQwen4DecoderLayer,
    apply_uploop,
    get_text_model,
    load_qwen4_fp8,
    loop_depth_context,
)


CALIBRATION_TEXTS: list[str] = [
    # Math & Competition Reasoning
    (
        "Problem: Find all positive integers n such that n^2 + 2024 is divisible by n + 20. "
        "Solution: Note that n^2 - 400 = (n - 20)(n + 20) is divisible by n + 20. "
        "Subtracting this from n^2 + 2024 gives 2424, so n + 20 must divide 2424. "
        "Prime factorization: 2424 = 2^3 * 3 * 101. We enumerate all divisors d > 20 of 2424."
    ),
    (
        "Theorem: Let p be an odd prime and let a be an integer not divisible by p. "
        "By Euler's criterion, a^((p-1)/2) is congruent to the Legendre symbol (a/p) modulo p. "
        "Proof: Since the multiplicative group (Z/pZ)* is cyclic of order p-1, pick a generator g. "
        "Writing a = g^k mod p, a is a quadratic residue iff k is even."
    ),
    (
        "Problem: A box contains 5 red balls, 4 blue balls, and 3 green balls. Three balls are drawn "
        "without replacement. Compute the probability that all three balls have distinct colors, "
        "and the expected number of red balls drawn. Total ways: C(12,3) = 220. Favorable: 5*4*3 = 60."
    ),
    # Algorithms & Systems Coding
    (
        "```python\n"
        "def dijkstra(graph: dict[int, list[tuple[int, int]]], start: int) -> dict[int, int]:\n"
        "    import heapq\n"
        "    dist = {start: 0}\n"
        "    pq = [(0, start)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, w in graph.get(u, []):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
        "```"
    ),
    (
        "```cpp\n"
        "// Lock-free ring buffer single-producer single-consumer queue\n"
        "template <typename T, size_t Capacity>\n"
        "class SpscQueue {\n"
        "    std::array<T, Capacity> buf_;\n"
        "    std::atomic<size_t> head_{0};\n"
        "    std::atomic<size_t> tail_{0};\n"
        "public:\n"
        "    bool push(const T& item) {\n"
        "        size_t t = tail_.load(std::memory_order_relaxed);\n"
        "        size_t next = (t + 1) % Capacity;\n"
        "        if (next == head_.load(std::memory_order_acquire)) return false;\n"
        "        buf_[t] = item;\n"
        "        tail_.store(next, std::memory_order_release);\n"
        "        return true;\n"
        "    }\n"
        "};\n"
        "```"
    ),
    # Science / GPQA-style Reasoning
    (
        "In quantum mechanics, consider a spin-1/2 particle in a uniform magnetic field B along the z-axis. "
        "The Hamiltonian is H = -gamma * B * S_z. If the initial state at t=0 is the eigenstate |+x> of S_x, "
        "the time-evolved state precesses in the xy-plane at the Larmor frequency omega = gamma * B, "
        "yielding <S_x(t)> = (hbar/2) cos(omega t) and <S_y(t)> = (hbar/2) sin(omega t)."
    ),
    (
        "In organic synthesis, the Diels-Alder [4+2] cycloaddition between a conjugated diene and an "
        "electron-deficient dienophile proceeds through a concerted pericyclic transition state governed "
        "by Woodward-Hoffmann orbital symmetry rules. Secondary orbital interactions typically favor "
        "the kinetically preferred endo product over the thermodynamically more stable exo isomer."
    ),
    # Multi-step Logic & Planning
    (
        "Five engineers (Alice, Bob, Carol, Dave, Eve) sit in a row of five chairs numbered 1 to 5. "
        "Alice is not at either end. Bob sits immediately to the left of Carol. Dave sits to the right of Eve, "
        "with exactly one person between them. If Carol is in chair 4, determine every person's exact chair."
    ),
]


def load_calibration_batches(
    tokenizer: Any,
    num_samples: int = 32,
    max_seq_len: int = 512,
    use_hf_datasets: bool = True,
) -> list[torch.Tensor]:
    """Build deterministic calibration token sequences mixing math, code, and reasoning."""
    texts: list[str] = []

    if use_hf_datasets:
        try:
            from datasets import load_dataset

            # Sample from HuggingFaceH4/MATH-500 + openai_humaneval if reachable
            math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
            for row in list(math_ds)[: max(8, num_samples // 2)]:
                texts.append(f"Problem: {row['problem']}\n\nSolution:\n{row['solution']}")
            code_ds = load_dataset("openai/openai_humaneval", split="test")
            for row in list(code_ds)[: max(8, num_samples // 4)]:
                texts.append(f"{row['prompt']}{row['canonical_solution']}")
        except Exception as exc:
            print(f"[probe_layers] HF dataset fetch fallback ({exc}); using built-in calibration prompts.")

    # Always include built-in high-signal prompts to guarantee coverage across domains
    texts.extend(CALIBRATION_TEXTS)
    texts = texts[:num_samples]

    batches: list[torch.Tensor] = []
    for txt in texts:
        ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_seq_len)["input_ids"]
        if ids.shape[1] >= 16:
            batches.append(ids)
    return batches


@torch.no_grad()
def _compute_nll_and_logprobs(
    model: torch.nn.Module,
    batches: list[torch.Tensor],
    device: torch.device,
) -> tuple[float, list[torch.Tensor]]:
    """Compute token-averaged cross-entropy NLL and store CPU float32 log-probs for KL comparisons."""
    total_nll = 0.0
    total_toks = 0
    saved_logprobs: list[torch.Tensor] = []

    for ids in batches:
        ids = ids.to(device)
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
        targets = ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(log_probs.reshape(-1, log_probs.shape[-1]), targets.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_toks += int(targets.numel())
        # Store top-256 baseline log-probs & indices for fast, accurate, low-RAM KL
        top_k = min(256, log_probs.shape[-1])
        top_lp, top_idx = torch.topk(log_probs, k=top_k, dim=-1)
        saved_logprobs.append((top_lp.cpu(), top_idx.cpu()))

    return total_nll / max(1, total_toks), saved_logprobs


@torch.no_grad()
def _compute_nll_and_kl_vs_base(
    model: torch.nn.Module,
    batches: list[torch.Tensor],
    base_topk: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[float, float]:
    """Compute NLL and truncated KL(p_base || p_perturbed) over baseline top-256 support (>99.9% mass)."""
    total_nll = 0.0
    total_kl = 0.0
    total_toks = 0

    for ids, (base_top_lp, base_top_idx) in zip(batches, base_topk):
        ids = ids.to(device)
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
        targets = ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)

        nll = F.nll_loss(log_probs.reshape(-1, log_probs.shape[-1]), targets.reshape(-1), reduction="sum")
        total_nll += float(nll.item())

        # KL(p_base || p_cur) over top-256 baseline tokens (renormalized to sum to 1)
        b_lp = base_top_lp.to(device)
        b_idx = base_top_idx.to(device)
        cur_lp = torch.gather(log_probs, dim=-1, index=b_idx)
        b_p = torch.softmax(b_lp, dim=-1)
        kl = (b_p * (b_lp - cur_lp)).sum(dim=-1).clamp_min(0.0).sum()

        total_kl += float(kl.item())
        total_toks += int(targets.numel())

    return total_nll / max(1, total_toks), total_kl / max(1, total_toks)


@torch.no_grad()
def run_layer_probe(
    model: torch.nn.Module,
    tokenizer: Any,
    candidate_layers: list[int] | None = None,
    num_samples: int = 24,
    max_seq_len: int = 512,
    use_hf_datasets: bool = True,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Run all three Stage 0 probes across the 10 full-attention layers of Qwen4-35B-A3B.
    Note: Expects an unwrapped or UpLoop-wrapped model (will wrap candidate layers if not already wrapped).
    """
    t0 = time.time()
    model.eval()
    text_model = get_text_model(model)
    candidate_layers = candidate_layers or list(DEFAULT_FULL_ATTENTION_LAYERS)

    # Ensure all candidate layers are wrapped so we can toggle zero-shot 2-loop per layer
    already_wrapped = any(isinstance(text_model.layers[i], UpLoopQwen4DecoderLayer) for i in candidate_layers)
    if not already_wrapped:
        probe_cfg = UpLoopConfig(loop_layers=candidate_layers, max_trained_r=2, gate_init_value=0.0)
        apply_uploop(model, probe_cfg)

    device = next(
        (p.device for p in text_model.embed_tokens.parameters() if p.device.type != "meta"),
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )

    batches = load_calibration_batches(
        tokenizer, num_samples=num_samples, max_seq_len=max_seq_len, use_hf_datasets=use_hf_datasets
    )
    print(f"[probe_layers] Calibrating on {len(batches)} sequences (max_len={max_seq_len}) across layers {candidate_layers}")

    # ---- Probe 1: Baseline NLL + Angular Residual Change (1 - cos(h_in, h_out)) ----
    angular_sums = {idx: 0.0 for idx in candidate_layers}
    angular_counts = {idx: 0 for idx in candidate_layers}
    hooks = []

    def _make_angular_hook(layer_idx: int):
        def hook(_mod, args, output):
            h_in = args[0].detach().float()
            h_out = output.detach().float()
            # Reshape [B, T, 4*D] -> [B, T, 4, D] and compute mean angular change across streams & tokens
            hc = int(getattr(text_model.config, "hc_count", 4))
            d = int(text_model.config.hidden_size)
            cos = F.cosine_similarity(h_in.view(-1, hc, d), h_out.view(-1, hc, d), dim=-1)
            ang = (1.0 - cos).mean().item()
            angular_sums[layer_idx] += ang
            angular_counts[layer_idx] += 1

        return hook

    for idx in candidate_layers:
        hooks.append(text_model.layers[idx].register_forward_hook(_make_angular_hook(idx)))

    with loop_depth_context(model, 1):
        base_nll, base_topk = _compute_nll_and_logprobs(model, batches, device)

    for h in hooks:
        h.remove()

    print(f"[probe_layers] Untouched baseline calibration NLL = {base_nll:.4f} (PPL = {math.exp(base_nll):.2f})")

    # ---- Probe 2 & 3: LOLO Sensitivity + Zero-Shot 2-Loop Perturbation (alpha=0.25 & alpha=1.0) ----
    layer_results: list[dict[str, Any]] = []

    for idx in candidate_layers:
        lyr: UpLoopQwen4DecoderLayer = text_model.layers[idx]

        # Probe 2: Leave-One-Layer-Out (bypass layer completely via pre/forward hook replacement)
        orig_forward = lyr.forward

        def _bypass_forward(hidden_states, *args, **kwargs):
            return hidden_states

        lyr.forward = _bypass_forward
        try:
            lolo_nll, lolo_kl = _compute_nll_and_kl_vs_base(model, batches, base_topk, device)
        finally:
            lyr.forward = orig_forward

        # Probe 3a: Zero-shot 2-loop with gentle gate tanh(s) = 0.25 (s = atanh(0.25))
        # Probe 3b: Zero-shot 2-loop with strong gate tanh(s) = 0.76 (s = 1.0)
        z2_metrics: dict[str, dict[str, float]] = {}
        saved_a = lyr.uploop_gate_attn[0].detach().clone()
        saved_m = lyr.uploop_gate_mlp[0].detach().clone()
        try:
            lyr.active_r = 2
            for label, s_val in [("alpha_0.25", math.atanh(0.25)), ("alpha_0.76", 1.0)]:
                lyr.uploop_gate_attn[0].fill_(s_val)
                lyr.uploop_gate_mlp[0].fill_(s_val)
                nll_2, kl_2 = _compute_nll_and_kl_vs_base(model, batches, base_topk, device)
                z2_metrics[label] = {
                    "nll": nll_2,
                    "delta_nll": nll_2 - base_nll,
                    "kl_vs_base": kl_2,
                }
        finally:
            lyr.active_r = 1
            lyr.uploop_gate_attn[0].copy_(saved_a)
            lyr.uploop_gate_mlp[0].copy_(saved_m)

        ang_delta = angular_sums[idx] / max(1, angular_counts[idx])
        # Composite UpLoop suitability score:
        #   High representational utility (LOLO KL + angular delta) paired with LOW zero-shot 2-loop shock!
        #   Higher score = better candidate for local UpLoop recurrence.
        suitability = math.log1p(lolo_kl) / (1.0 + z2_metrics["alpha_0.25"]["kl_vs_base"])

        row = {
            "layer_idx": idx,
            "angular_residual_delta": ang_delta,
            "lolo_nll": lolo_nll,
            "lolo_delta_nll": lolo_nll - base_nll,
            "lolo_kl": lolo_kl,
            "zero_shot_2loop": z2_metrics,
            "uploop_suitability_score": suitability,
        }
        layer_results.append(row)
        print(
            f"  Layer {idx:2d} | ang={ang_delta:.4f} | LOLO dNLL={lolo_nll - base_nll:+.4f}, KL={lolo_kl:.4f} "
            f"| 2-loop(0.25) dNLL={z2_metrics['alpha_0.25']['delta_nll']:+.4f}, KL={z2_metrics['alpha_0.25']['kl_vs_base']:.4f} "
            f"| score={suitability:.4f}"
        )

    ranked = sorted(layer_results, key=lambda r: r["uploop_suitability_score"], reverse=True)
    recommendations = {
        "top_6": sorted(r["layer_idx"] for r in ranked[:6]),
        "top_8": sorted(r["layer_idx"] for r in ranked[:8]),
        "all_10": sorted(candidate_layers),
    }

    report = {
        "model_type": "Qwen4-35B-A3B-FP8 (Track B)",
        "baseline_calibration_nll": base_nll,
        "baseline_calibration_ppl": math.exp(base_nll),
        "num_calibration_seqs": len(batches),
        "elapsed_seconds": round(time.time() - t0, 2),
        "layers": layer_results,
        "ranked_by_suitability": [r["layer_idx"] for r in ranked],
        "recommended_subsets": recommendations,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[probe_layers] Saved report to {out}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 Layer Importance Probe for Qwen4-35B-A3B-FP8")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--num_samples", type=int, default=24)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--output", type=str, default="results/layer_probe.json")
    args = parser.parse_args()

    model, tokenizer = load_qwen4_fp8(args.model_id)
    run_layer_probe(
        model,
        tokenizer,
        num_samples=args.num_samples,
        max_seq_len=args.max_seq_len,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
