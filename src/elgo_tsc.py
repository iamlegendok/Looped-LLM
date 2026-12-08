"""
Track B v5 Core Primitives:
  1. ELGO (`arXiv:2611.31939` — "Beyond the Last Loop"):
       - Frozen-anchor extrapolated-loop teacher:
           log pi_T(. | s) = log_softmax((1 + w) * log P_anchor^(T)(. | s) - w * log P^(1)(. | s))
         computed in 128-token chunks directly from final hidden states (`[C, H]`), using
         ~0.35 GB peak VRAM even at 16,384 tokens over Qwen4's 248,320 vocabulary!
       - KDRL k2 dense per-token distillation loss:
           delta = log pi_T(y_j | s_j) - log pi_theta(y_j | s_j)
           L_KD  = mean(0.5 * delta^2)
           L_tot = L_GRPO + beta * L_KD   (default w=0.5, beta=0.01, kl_to_base=0!)
       - KL-gated anchor refresh (Section 3.4 & 3.6):
           Every K=5 updates, if rolling mean L_KD < kappa (0.02), refresh the ~46.6 MB
           CPU anchor copy of UpLoop gates + LoRA weights from the current student.
  2. Memory-Exact Long-Context Backward (`6K-12K` high-effort rollouts on 48 GB VRAM + 283 GiB RAM):
       - `cpu_offload_context(enabled=True)`: wraps `torch.autograd.graph.save_on_cpu(pin_memory=True)`.
       - `chunked_logprobs_from_hidden(...)`: computes exact checkpointed log-probs from `[C, H]`
         hidden states without ever materializing `[C, 248320]` full logits (40x less VRAM at 10K tok!).
  3. Metadata-Binned Thompson-Sampled Curriculum (`arXiv:2611.39369` Algorithm 1) +
     LZE Online Pruning (`arXiv:2605.17003`):
       - Scalar Kalman Gaussian belief N(m_c, v_c) per difficulty bin (m_0=0.3, v_0=0.01,
         obs_var_R=0.0356, drift_tau=1e-5) tracking observed group reward spread sigma_p.
       - Zero upfront full-pool calibration rollouts needed (uses dataset difficulty/effort bins).
       - Online consecutive `p=1` prompt pruning with periodic replay (`rho=0.1`) + JSON state resume.
"""

from __future__ import annotations

import math
import random
from collections import deque
from contextlib import contextmanager, nullcontext
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .uploop_qwen4 import (
    get_text_model,
    loop_depth_context,
    reference_policy_context,
)


# ---------------------------------------------------------------------------
# 1. Hidden-State & Checkpointed Vocab-Chunked Log-Probs (40x less VRAM!)
# ---------------------------------------------------------------------------


def get_lm_head(model: nn.Module) -> nn.Module:
    """Resolve `lm_head` across PeftModel, ConditionalGeneration, or CausalLM wrappers."""
    cur = model
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    if hasattr(cur, "lm_head") and isinstance(cur.lm_head, nn.Module):
        return cur.lm_head
    if hasattr(cur, "get_output_embeddings"):
        emb = cur.get_output_embeddings()
        if isinstance(emb, nn.Module):
            return emb
    raise AttributeError(f"Could not locate lm_head inside {type(model).__name__}.")


@contextmanager
def cpu_offload_context(enabled: bool = True, pin_memory: bool = True):
    """
    Offload saved autograd activations to host RAM (`283 GiB` on HP Z840) during long-context
    `6K-12K` high-effort backward passes. Safely falls back to a no-op when CUDA is unavailable.
    """
    if enabled and torch.cuda.is_available() and hasattr(torch.autograd.graph, "save_on_cpu"):
        with torch.autograd.graph.save_on_cpu(pin_memory=pin_memory):
            yield
    else:
        with nullcontext():
            yield


def compute_completion_hidden_states(
    model: nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """
    Run the text backbone ONLY (without materializing `[1, T, 248320]` logits!) and return the
    completion-predicting hidden states `h_comp = last_hidden_state[0, prompt_len - 1 : -1, :]`
    of shape `(completion_len, hidden_size)` (~40 MB at 10,000 tokens in BF16).
    """
    text_model = get_text_model(model)
    out = text_model(input_ids=full_ids, use_cache=False)
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return h[0, prompt_len - 1 : -1, :]


def _hidden_chunk_logprob_fn(
    h_chunk: torch.Tensor,
    targets_chunk: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    logits = F.linear(h_chunk.to(weight.dtype), weight, bias).float()
    lse = torch.logsumexp(logits, dim=-1)
    picked = logits.gather(dim=-1, index=targets_chunk.unsqueeze(-1)).squeeze(-1)
    return picked - lse


def chunked_logprobs_from_hidden(
    lm_head: nn.Module,
    hidden_comp: torch.Tensor,
    comp_targets: torch.Tensor,
    chunk_size: int = 128,
) -> torch.Tensor:
    """
    Compute exact per-token log-probabilities `(completion_len,)` in float32 from completion
    hidden states `[C, H]` using checkpointed 128-token chunks over Qwen4's 248,320 vocab.
    Peak logits+grad VRAM is ~0.25 GB regardless of sequence length (even at 16,384 tokens!).
    """
    w = lm_head.weight
    b = getattr(lm_head, "bias", None)
    head_dev = w.device
    c_len = int(comp_targets.shape[0])
    use_ckpt = bool(torch.is_grad_enabled() and (hidden_comp.requires_grad or w.requires_grad))

    chunks: list[torch.Tensor] = []
    for start in range(0, c_len, chunk_size):
        end = min(start + chunk_size, c_len)
        h_sl = hidden_comp[start:end].to(head_dev)
        tg = comp_targets[start:end].to(head_dev)
        if use_ckpt:
            if b is not None:
                lp = torch.utils.checkpoint.checkpoint(
                    _hidden_chunk_logprob_fn, h_sl, tg, w, b, use_reentrant=False
                )
            else:
                lp = torch.utils.checkpoint.checkpoint(
                    lambda h, t, wt: _hidden_chunk_logprob_fn(h, t, wt, None),
                    h_sl,
                    tg,
                    w,
                    use_reentrant=False,
                )
        else:
            lp = _hidden_chunk_logprob_fn(h_sl, tg, w, b)
        chunks.append(lp)
    return torch.cat(chunks, dim=0)


# ---------------------------------------------------------------------------
# 2. ELGO (`arXiv:2611.31939`): Frozen-Anchor Extrapolated-Loop Distillation
# ---------------------------------------------------------------------------


def _is_uploop_trainable_param(name: str, param: nn.Parameter) -> bool:
    if param.requires_grad:
        return True
    return ("uploop_gate_" in name) or (".lora_A." in name) or (".lora_B." in name)


def snapshot_uploop_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot ONLY the tiny (~46.6 MB) UpLoop gate + LoRA weights onto CPU float32."""
    snap: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if _is_uploop_trainable_param(name, p):
            snap[name] = p.detach().float().cpu().clone()
    return snap


@contextmanager
def anchor_weights_context(model: nn.Module, anchor_state: dict[str, torch.Tensor]):
    """Temporarily load the frozen CPU anchor's UpLoop weights into `model` under `no_grad`."""
    saved: list[tuple[nn.Parameter, torch.Tensor]] = []
    param_map = dict(model.named_parameters())
    try:
        with torch.no_grad():
            for name, anc_cpu in anchor_state.items():
                p = param_map.get(name)
                if p is None:
                    continue
                saved.append((p, p.data.detach().clone()))
                p.data.copy_(anc_cpu.to(device=p.device, dtype=p.dtype))
        yield
    finally:
        with torch.no_grad():
            for p, orig in saved:
                p.data.copy_(orig)


def compute_elgo_k2_kd_loss(
    cur_lp: torch.Tensor,
    teacher_lp: torch.Tensor,
    mask: torch.Tensor | None = None,
    clamp_delta: float = 10.0,
) -> torch.Tensor:
    """
    ELGO Eq. (5)-(6) / KDRL k2 reverse-KL distillation estimator:
      delta_j = clamp(log pi_T(y_j | s_j) - log pi_theta(y_j | s_j), -clamp_delta, +clamp_delta)
      L_KD    = mean(0.5 * delta_j^2)

    Note on gradient sign:
      d(0.5 * (log pi_T - log pi_theta)^2) / d(log pi_theta) = -(log pi_T - log pi_theta) = -delta.
      Minimizing `L_GRPO + beta * L_KD` increases `log pi_theta` whenever `log pi_T > log pi_theta`.
    """
    delta = (teacher_lp.detach().to(cur_lp.device, dtype=torch.float32) - cur_lp.float()).clamp(
        -clamp_delta, clamp_delta
    )
    per_tok = 0.5 * (delta * delta)
    if mask is not None:
        m = mask.to(per_tok.device, dtype=torch.float32)
        return (per_tok * m).sum() / m.sum().clamp_min(1.0)
    return per_tok.mean()


class ELGOAnchorManager:
    """
    Manages the frozen ~46.6 MB CPU anchor copy for ELGO (`arXiv:2611.31939`):
      - Computes exact chunked LoopCD teacher log-probs:
          log pi_T = log_softmax((1 + w) * ell_T - w * ell_ref)
        in ~0.35 GB peak VRAM even for 16K-token rollouts.
      - Tracks rolling mean L_KD over `refresh_every` (K=5) optimizer updates and refreshes
        the frozen anchor when `window_mean_kd < refresh_kappa` (0.02).
    """

    def __init__(
        self,
        model: nn.Module,
        w: float = 0.5,
        beta: float = 0.01,
        ref_r: int = 1,
        refresh_every: int = 5,
        refresh_kappa: float = 0.02,
        chunk_size: int = 128,
    ) -> None:
        self.w = float(w)
        self.beta = float(beta)
        self.ref_r = int(ref_r)
        self.refresh_every = max(1, int(refresh_every))
        self.refresh_kappa = float(refresh_kappa)
        self.chunk_size = max(16, int(chunk_size))
        self.anchor_state: dict[str, torch.Tensor] = snapshot_uploop_weights(model)
        self.kd_window: list[float] = []
        self.steps_since_check: int = 0
        self.num_refreshes: int = 0

    @torch.no_grad()
    def compute_teacher_logprobs(
        self,
        model: nn.Module,
        full_ids: torch.Tensor,
        prompt_len: int,
        target_r: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute exact ELGO teacher log-probs on completion tokens `[prompt_len:]` in 128-tok chunks.
        Returns `(teacher_lp, anchor_rT_lp, ref_r1_lp)`, each float32 of shape `(completion_len,)`.
        """
        lm_head = get_lm_head(model)
        head_dev = lm_head.weight.device
        comp_targets = full_ids[0, prompt_len:].to(head_dev)

        # 1. Reference loop (r=1 -> exact 0-ULP untouched base Qwen4!) hidden states (offload to CPU!)
        if self.ref_r == 1:
            with reference_policy_context(model):
                h_ref = compute_completion_hidden_states(model, full_ids, prompt_len).detach().cpu()
        else:
            with anchor_weights_context(model, self.anchor_state), loop_depth_context(model, self.ref_r):
                h_ref = compute_completion_hidden_states(model, full_ids, prompt_len).detach().cpu()

        # 2. Frozen anchor's target loop (e.g. R=2 or R=3) hidden states
        with anchor_weights_context(model, self.anchor_state), loop_depth_context(model, target_r):
            h_tgt = compute_completion_hidden_states(model, full_ids, prompt_len).detach().cpu()

        # 3. Exact vocab-chunked LoopCD extrapolation (Eq. 4a of arXiv:2611.31939)
        c_len = int(comp_targets.shape[0])
        w = self.w
        wt = lm_head.weight
        bias = getattr(lm_head, "bias", None)

        teacher_chunks: list[torch.Tensor] = []
        anchor_chunks: list[torch.Tensor] = []
        ref_chunks: list[torch.Tensor] = []

        for start in range(0, c_len, self.chunk_size):
            end = min(start + self.chunk_size, c_len)
            tg = comp_targets[start:end].unsqueeze(-1)
            z_ref = F.linear(h_ref[start:end].to(device=head_dev, dtype=wt.dtype), wt, bias).float()
            z_tgt = F.linear(h_tgt[start:end].to(device=head_dev, dtype=wt.dtype), wt, bias).float()

            ell_ref = F.log_softmax(z_ref, dim=-1)
            ell_tgt = F.log_softmax(z_tgt, dim=-1)
            extrap_logits = (1.0 + w) * ell_tgt - w * ell_ref
            log_pi_t = F.log_softmax(extrap_logits, dim=-1)

            teacher_chunks.append(log_pi_t.gather(dim=-1, index=tg).squeeze(-1).cpu())
            anchor_chunks.append(ell_tgt.gather(dim=-1, index=tg).squeeze(-1).cpu())
            ref_chunks.append(ell_ref.gather(dim=-1, index=tg).squeeze(-1).cpu())

        return (
            torch.cat(teacher_chunks, dim=0),
            torch.cat(anchor_chunks, dim=0),
            torch.cat(ref_chunks, dim=0),
        )

    def record_step_and_maybe_refresh(self, step_kd_loss: float, model: nn.Module) -> tuple[bool, float]:
        """
        Record step's mean L_KD; every `refresh_every` steps, refresh anchor if window mean < kappa.
        Returns `(did_refresh, window_mean_kd)`.
        """
        self.kd_window.append(float(step_kd_loss))
        self.steps_since_check += 1
        if self.steps_since_check < self.refresh_every:
            return False, float(sum(self.kd_window) / len(self.kd_window))

        mean_kd = float(sum(self.kd_window) / len(self.kd_window))
        self.kd_window.clear()
        self.steps_since_check = 0
        if mean_kd < self.refresh_kappa:
            self.anchor_state = snapshot_uploop_weights(model)
            self.num_refreshes += 1
            return True, mean_kd
        return False, mean_kd

    def state_dict(self) -> dict[str, Any]:
        return {
            "w": self.w,
            "beta": self.beta,
            "ref_r": self.ref_r,
            "refresh_every": self.refresh_every,
            "refresh_kappa": self.refresh_kappa,
            "kd_window": list(self.kd_window),
            "steps_since_check": self.steps_since_check,
            "num_refreshes": self.num_refreshes,
            "anchor_state": {k: v.cpu() for k, v in self.anchor_state.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.w = float(state.get("w", self.w))
        self.beta = float(state.get("beta", self.beta))
        self.ref_r = int(state.get("ref_r", self.ref_r))
        self.refresh_every = int(state.get("refresh_every", self.refresh_every))
        self.refresh_kappa = float(state.get("refresh_kappa", self.refresh_kappa))
        self.kd_window = [float(x) for x in state.get("kd_window", [])]
        self.steps_since_check = int(state.get("steps_since_check", 0))
        self.num_refreshes = int(state.get("num_refreshes", 0))
        if "anchor_state" in state:
            self.anchor_state = {k: v.float().cpu().clone() for k, v in state["anchor_state"].items()}


# ---------------------------------------------------------------------------
# 3. Metadata-Binned Thompson-Sampled Curriculum (`arXiv:2611.39369`) + LZE Pruning
# ---------------------------------------------------------------------------


def group_reward_spread(rewards: list[float]) -> float:
    """Population standard deviation sigma_p of group rewards (`sqrt(k(G-k))/G` for binary)."""
    n = len(rewards)
    if n < 2:
        return 0.0
    mu = sum(float(r) for r in rewards) / n
    var = sum((float(r) - mu) ** 2 for r in rewards) / n
    return math.sqrt(max(0.0, var))


class ThompsonCurriculum:
    """
    Algorithm 1 of `arXiv:2611.39369` (Thompson-Sampled Curriculum for GRPO) adapted to
    zero-calibration metadata difficulty bins + LZE (`arXiv:2605.17003`) consecutive `p=1`
    prompt pruning with replay.

    Kalman Gaussian belief N(m_c, v_c) over each bin's reward spread sigma_p:
      - Exact paper constants: m_0=0.3, v_0=0.01, obs_var_R=0.0356, drift_tau=1e-5
      - Served bin c:
          v' = v_c + tau
          g  = v' / (v' + R)
          m_c <- m_c + g * (sigma_p - m_c)
          v_c <- (1 - g) * v'
      - Unserved bins:
          v_c <- min(v_c + tau, v_0)
    """

    def __init__(
        self,
        prompts_by_bin: dict[str, list[Any]],
        m0: float = 0.3,
        v0: float = 0.01,
        obs_var_R: float = 0.0356,
        drift_tau: float = 1e-5,
        prune_consecutive_perfect: int = 2,
        replay_prob: float = 0.10,
        seed: int = 2030,
    ) -> None:
        self.bins: dict[str, list[Any]] = {k: list(v) for k, v in prompts_by_bin.items() if v}
        if not self.bins:
            raise ValueError("ThompsonCurriculum requires at least one non-empty bin.")
        self.m0 = float(m0)
        self.v0 = float(v0)
        self.obs_var_R = float(obs_var_R)
        self.drift_tau = float(drift_tau)
        self.prune_consecutive_perfect = max(1, int(prune_consecutive_perfect))
        self.replay_prob = float(replay_prob)
        self.rng = random.Random(seed)

        self.means: dict[str, float] = {b: self.m0 for b in self.bins}
        self.vars: dict[str, float] = {b: self.v0 for b in self.bins}
        self.served_counts: dict[str, int] = {b: 0 for b in self.bins}
        self.perfect_streak: dict[str, int] = {}
        self.pruned_ids: set[str] = set()
        self.recent_ids: deque[str] = deque(maxlen=64)

    def _pid(self, item: Any) -> str:
        return str(getattr(item, "prompt_id", id(item)))

    def select_prompt(self, allowed_bins: list[str] | None = None) -> tuple[str, Any]:
        """Draw u_c ~ N(m_c, v_c) per bin, pick argmax bin, and sample an active prompt."""
        cand_bins = [b for b in (allowed_bins or list(self.bins.keys())) if b in self.bins and self.bins[b]]
        if not cand_bins:
            cand_bins = list(self.bins.keys())

        best_bin = cand_bins[0]
        best_draw = -1e9
        for b in cand_bins:
            draw = self.rng.gauss(self.means[b], math.sqrt(max(1e-12, self.vars[b])))
            if draw > best_draw:
                best_draw = draw
                best_bin = b

        pool = self.bins[best_bin]
        active = [x for x in pool if self._pid(x) not in self.pruned_ids]
        pruned = [x for x in pool if self._pid(x) in self.pruned_ids]

        # LZE replay: occasionally re-check pruned prompts; fall back to full pool if all pruned
        if pruned and (not active or self.rng.random() < self.replay_prob):
            item = self.rng.choice(pruned)
        else:
            fresh = [x for x in active if self._pid(x) not in self.recent_ids]
            item = self.rng.choice(fresh if fresh else active)

        self.recent_ids.append(self._pid(item))
        return best_bin, item

    def update(self, bin_name: str, item: Any, rewards: list[float]) -> dict[str, float]:
        """Run exact TSC Kalman update on `bin_name` + drift on unserved bins + LZE p=1 pruning."""
        sigma_p = group_reward_spread(rewards)
        if bin_name in self.means:
            v_pred = self.vars[bin_name] + self.drift_tau
            gain = v_pred / (v_pred + self.obs_var_R)
            self.means[bin_name] = self.means[bin_name] + gain * (sigma_p - self.means[bin_name])
            self.vars[bin_name] = (1.0 - gain) * v_pred
            self.served_counts[bin_name] = self.served_counts.get(bin_name, 0) + 1

        for other in self.bins:
            if other != bin_name:
                self.vars[other] = min(self.vars[other] + self.drift_tau, self.v0)

        # LZE consecutive p=1 prompt pruning / restoration
        pid = self._pid(item)
        all_perfect = bool(rewards) and all(float(r) >= 0.99 for r in rewards)
        if all_perfect:
            self.perfect_streak[pid] = self.perfect_streak.get(pid, 0) + 1
            if self.perfect_streak[pid] >= self.prune_consecutive_perfect:
                self.pruned_ids.add(pid)
        else:
            self.perfect_streak[pid] = 0
            self.pruned_ids.discard(pid)

        return {
            "sigma_p": round(sigma_p, 4),
            "bin_mean": round(self.means.get(bin_name, 0.0), 4),
            "bin_std": round(math.sqrt(max(0.0, self.vars.get(bin_name, 0.0))), 4),
            "n_pruned": float(len(self.pruned_ids)),
        }

    def summary(self) -> dict[str, dict[str, float]]:
        return {
            b: {
                "mean_spread": round(self.means[b], 4),
                "std": round(math.sqrt(max(0.0, self.vars[b])), 4),
                "served": int(self.served_counts[b]),
                "size": len(self.bins[b]),
            }
            for b in sorted(self.bins)
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "means": dict(self.means),
            "vars": dict(self.vars),
            "served_counts": dict(self.served_counts),
            "perfect_streak": dict(self.perfect_streak),
            "pruned_ids": sorted(self.pruned_ids),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for b in self.bins:
            if b in state.get("means", {}):
                self.means[b] = float(state["means"][b])
            if b in state.get("vars", {}):
                self.vars[b] = float(state["vars"][b])
            if b in state.get("served_counts", {}):
                self.served_counts[b] = int(state["served_counts"][b])
        self.perfect_streak = {str(k): int(v) for k, v in state.get("perfect_streak", {}).items()}
        self.pruned_ids = set(state.get("pruned_ids", []))
