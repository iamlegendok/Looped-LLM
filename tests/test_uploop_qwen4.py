"""
Automated verification suite for Track B (Qwen4-35B-A3B Surgical UpLoop).

Tests:
  1. Pure-Python verifier accuracy (math boxed extraction, normalization, MCQ, sandboxed Python unit tests,
     Ship Gate decision logic, LoRA target regex strictly excluding DeltaNet layers).
  2. Full PyTorch synthetic Qwen4-MoE integration tests (exact 4-stream Hyper-Connections,
     Gated DeltaNet refusal guard, QSA + 1x KV cache invariance, step-0 0-ULP parity at R=1/2/3,
     non-zero gate train-vs-cached-decode 0-ULP parity, gradient flow into step-0 tanh gates,
     chunked CE + KL loss, and lightweight checkpoint save/load roundtrip).
"""

from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestPurePythonLogic(unittest.TestCase):
    def test_math_verifier(self):
        from src.eval_harness import check_math_equivalence, extract_boxed

        self.assertEqual(extract_boxed(r"Therefore \boxed{\frac{3}{4}}."), r"\frac{3}{4}")
        self.assertEqual(extract_boxed(r"First \boxed{1}, final \boxed{42}."), "42")
        ok, pred = check_math_equivalence(r"The sum is \boxed{1,024}.", "1024")
        self.assertTrue(ok)
        self.assertEqual(pred, "1,024")
        # Audited RunPod & Z840 AIME edge cases: leading variable assignment, multi-roots, zero-padded AIME golds
        self.assertTrue(check_math_equivalence(r"Thus \boxed{C = 4}.", "4")[0])
        self.assertTrue(check_math_equivalence(r"Roots are \boxed{-2,\ 1}.", "1,-2")[0])
        self.assertTrue(check_math_equivalence(r"Final answer is \boxed{25}.", "025")[0])
        self.assertTrue(check_math_equivalence(r"Final answer is \boxed{073}.", "73")[0])
        ok2, _ = check_math_equivalence(r"Final answer is \boxed{7}", "8")
        self.assertFalse(ok2)

    def test_mcq_verifier(self):
        from scripts.bench_llama_server import check_livecodebench_tests, check_mcq_aj_answer
        from src.eval_harness import check_mcq_answer

        self.assertEqual(check_mcq_answer(r"Thus the correct choice is \boxed{C}.", "C"), (True, "C"))
        self.assertEqual(check_mcq_answer("Final answer: (b)", "B"), (True, "B"))
        self.assertEqual(check_mcq_answer("Final answer: A", "D"), (False, "A"))
        # 10-choice MMLU-Pro STEM A..J check
        self.assertEqual(check_mcq_aj_answer(r"Therefore \boxed{I}.", "I"), (True, "I"))
        self.assertEqual(check_mcq_aj_answer("Final answer: H", "J"), (False, "H"))
        # LiveCodeBench stdin & functional sandboxed graders
        ok_stdin, _ = check_livecodebench_tests(
            "```python\nn = int(input())\nprint(n * 2)\n```",
            starter_code="",
            test_cases=[{"input": "21\n", "output": "42\n", "testtype": "stdin"}],
        )
        self.assertTrue(ok_stdin)
        ok_func, _ = check_livecodebench_tests(
            "```python\nclass Solution:\n    def addTwo(self, a: int, b: int) -> int:\n        return a + b\n```",
            starter_code="class Solution:\n    def addTwo(self, a: int, b: int) -> int:\n",
            test_cases=[{"input": "3\n4\n", "output": "7", "testtype": "functional"}],
            func_name="addTwo",
        )
        self.assertTrue(ok_func)

    def test_v3_rlvr_score_rollout_domains(self):
        if not HAS_TORCH:
            return
        from src.train_uploop_grpo import RLPrompt, compute_dapo_advantages, score_rollout

        p_mbpp = RLPrompt(
            prompt_id="m1",
            domain="mbppplus",
            prompt="Double x",
            gold={"test": "assert double(5) == 10\nassert double(-3) == -6\n", "test_imports": [], "entry_point": "double"},
            effort="off",
            max_new_tokens=768,
        )
        self.assertEqual(score_rollout(p_mbpp, "```python\ndef double(x): return x * 2\n```", ""), 1.0)
        self.assertEqual(score_rollout(p_mbpp, "```python\ndef double(x): return x + 2\n```", ""), 0.0)
        # Format guardrail: leaked <tool_call> wrapper or missing `def <name>(` gets penalized (0.15 instead of 1.0!)
        self.assertEqual(
            score_rollout(p_mbpp, "<tool_call>\n```python\ndef double(x): return x * 2\n```\n</tool_call>", ""),
            0.15,
        )
        self.assertEqual(
            score_rollout(p_mbpp, "```python\ndouble = lambda x: x * 2\n```", ""),
            0.15,
        )

        # DAPO overlong masking: group where ONLY failures were truncated -> skipped (returns None), never teaches laziness!
        self.assertIsNone(compute_dapo_advantages([1.0, 0.0, 0.0, 1.0], [False, True, True, False], mask_truncated=True))
        # Mixed group: truncated rollout gets 0.0 advantage & active_mask=False, clean win/loss keep exact +/- adv
        res = compute_dapo_advantages([1.0, 0.0, 0.0, 0.0], [False, True, False, True], mask_truncated=True)
        self.assertIsNotNone(res)
        advs, mask, _, _ = res
        self.assertEqual(mask, [True, False, True, False])
        self.assertGreater(advs[0], 0.0)
        self.assertEqual(advs[1], 0.0)
        self.assertLess(advs[2], 0.0)
        self.assertEqual(advs[3], 0.0)
        # Dr. GRPO default (normalize_std=False): shaping group [0.05, 0, 0, 0] is NOT amplified 40x!
        res_shape = compute_dapo_advantages([0.05, 0.0, 0.0, 0.0], [False] * 4, mask_truncated=True)
        self.assertIsNotNone(res_shape)
        self.assertAlmostEqual(res_shape[0][0], 0.0375, places=5)

        p_mcq = RLPrompt(prompt_id="q1", domain="mcq_aj", prompt="Pick G", gold="G", effort="low", max_new_tokens=1024)
        self.assertEqual(score_rollout(p_mcq, r"Answer: \boxed{G}", ""), 1.0)
        self.assertEqual(score_rollout(p_mcq, r"Answer: \boxed{B}", ""), 0.05)

    def test_soup_uploop_gguf_and_compute_curve_slicer(self):
        import numpy as np

        from scripts.export_uploop_gguf_sidecar import GGML_TYPE_F16, GGML_TYPE_F32, write_gguf_v3
        from scripts.slice_compute_curve import find_crossover_cap, slice_by_budget
        from scripts.soup_uploop_gguf import load_gguf_v3_tensors, soup_uploop_ggufs

        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "v2.gguf"
            p2 = Path(td) / "v4.gguf"
            p_out = Path(td) / "soup.gguf"
            meta = {"general.type": "uploop_adapter", "uploop.version": 2, "uploop.loop_layers": [3, 7]}
            g1 = np.full((4, 8), 0.10, dtype=np.float32)
            g2 = np.full((4, 8), 0.30, dtype=np.float32)
            a1 = np.full((2, 8), 1.0, dtype=np.float16)
            a2 = np.full((2, 8), 3.0, dtype=np.float16)
            write_gguf_v3(p1, meta, [("blk.3.uploop_gate_attn.r2", g1, GGML_TYPE_F32), ("blk.3.uploop.attn_q.lora_a", a1, GGML_TYPE_F16)])
            write_gguf_v3(p2, meta, [("blk.3.uploop_gate_attn.r2", g2, GGML_TYPE_F32), ("blk.3.uploop.attn_q.lora_a", a2, GGML_TYPE_F16)])

            rep = soup_uploop_ggufs([p1, p2], [0.5, 0.5], p_out)
            self.assertEqual(rep["nonfinite_tensors"], 0)
            self.assertEqual(rep["num_tensors"], 2)
            out_meta, out_tensors = load_gguf_v3_tensors(p_out)
            self.assertIn("v2.gguf", out_meta["uploop.soup_recipe"])
            tmap = {n: arr for n, arr, _ in out_tensors}
            self.assertTrue(np.allclose(tmap["blk.3.uploop_gate_attn.r2"], 0.20, atol=1e-5))
            self.assertTrue(np.allclose(tmap["blk.3.uploop.attn_q.lora_a"].astype(np.float32), 2.0, atol=1e-3))

        # Compute curve slicer + crossover detection (at 8192: Loop=1 > Base=0; at 16384: Base=2 > Loop=1 -> K*=8192)
        base_rows = [{"passed": True, "gen_tokens": 10000}, {"passed": True, "gen_tokens": 12000}]
        loop_rows = [{"passed": True, "gen_tokens": 4000}, {"passed": False, "gen_tokens": 32000}]
        bc = slice_by_budget(base_rows, (2048, 4096, 8192, 16384, 32768), multiplier=1.0)
        lc = slice_by_budget(loop_rows, (2048, 4096, 8192, 16384, 32768), multiplier=1.25)
        self.assertEqual(find_crossover_cap(bc, lc), 8192)

    def test_thompson_curriculum_kalman_lze_pruning_and_resume(self):
        if not HAS_TORCH:
            return
        from src.elgo_tsc import ThompsonCurriculum, group_reward_spread
        from src.train_uploop_grpo import RLPrompt

        self.assertAlmostEqual(group_reward_spread([1.0, 1.0, 0.0, 0.0]), 0.5, places=6)
        self.assertAlmostEqual(group_reward_spread([1.0, 1.0, 1.0, 1.0]), 0.0, places=6)

        bins = {
            "easy_bin": [RLPrompt(f"e{i}", "math", "q", "1", difficulty_bin="easy_bin") for i in range(4)],
            "frontier_bin": [RLPrompt(f"f{i}", "math", "q", "1", difficulty_bin="frontier_bin") for i in range(4)],
            "impossible_bin": [RLPrompt(f"h{i}", "math", "q", "1", difficulty_bin="impossible_bin") for i in range(4)],
        }
        tsc = ThompsonCurriculum(bins, seed=42, prune_consecutive_perfect=2, replay_prob=0.0)

        # Feed 25 steps: easy_bin always 4/4 (spread 0), impossible_bin always 0/4 (spread 0), frontier_bin 2/4 (spread 0.5)
        for _ in range(25):
            b, item = tsc.select_prompt()
            if b == "frontier_bin":
                tsc.update(b, item, [1.0, 1.0, 0.0, 0.0])
            elif b == "easy_bin":
                tsc.update(b, item, [1.0, 1.0, 1.0, 1.0])
            else:
                tsc.update(b, item, [0.0, 0.0, 0.0, 0.0])

        # Frontier bin belief mean must dominate easy & impossible bins!
        self.assertGreater(tsc.means["frontier_bin"], tsc.means["easy_bin"])
        self.assertGreater(tsc.means["frontier_bin"], tsc.means["impossible_bin"])
        self.assertGreater(tsc.served_counts["frontier_bin"], tsc.served_counts["impossible_bin"])

        # LZE consecutive p=1 pruning + restore on miss
        e0 = bins["easy_bin"][0]
        tsc.update("easy_bin", e0, [1.0, 1.0, 1.0, 1.0])
        tsc.update("easy_bin", e0, [1.0, 1.0, 1.0, 1.0])
        self.assertIn("e0", tsc.pruned_ids)
        tsc.update("easy_bin", e0, [1.0, 0.0, 1.0, 1.0])
        self.assertNotIn("e0", tsc.pruned_ids)

        # State dict resume round-trip
        sd = tsc.state_dict()
        tsc2 = ThompsonCurriculum(bins, seed=99)
        tsc2.load_state_dict(sd)
        self.assertAlmostEqual(tsc2.means["frontier_bin"], tsc.means["frontier_bin"], places=6)
        self.assertEqual(tsc2.served_counts, tsc.served_counts)

    def test_python_unit_test_verifier(self):
        from src.eval_harness import check_python_unit_tests

        good = "```python\ndef add(a, b):\n    return a + b\n```"
        bad = "```python\ndef add(a, b):\n    return a - b\n```"
        test_code = "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"
        self.assertTrue(check_python_unit_tests(good, "", test_code, "add")[0])
        self.assertFalse(check_python_unit_tests(bad, "", test_code, "add")[0])
        # Audited RunPod HumanEval edge case: model omits `from typing import List` & helper fn from prompt_code
        prompt_with_helper = "from typing import List\n\ndef helper(x: int) -> int:\n    return x * 2\n\ndef double_all(xs: List[int]) -> List[int]:\n"
        completion_no_import = "```python\ndef double_all(xs: List[int]) -> List[int]:\n    return [helper(x) for x in xs]\n```"
        test_helper = "def check(candidate):\n    assert candidate([1, 2, 3]) == [2, 4, 6]\n"
        self.assertTrue(check_python_unit_tests(completion_no_import, prompt_with_helper, test_helper, "double_all")[0])

    def test_ship_gate_verdict(self):
        from src.eval_harness import evaluate_ship_gate

        base = {"macro_avg_accuracy": 70.0}
        pass_loops = {
            1: {"macro_avg_accuracy": 69.8},  # -0.2% (within 0.5% tolerance)
            2: {"macro_avg_accuracy": 71.5},
            3: {"macro_avg_accuracy": 73.2},  # +3.2% gain
        }
        v_pass = evaluate_ship_gate(base, pass_loops)
        self.assertTrue(v_pass["SHIP_GATE_PASSED"])

        fail_tax = {
            1: {"macro_avg_accuracy": 68.5},  # -1.5% one-loop tax -> FAIL
            2: {"macro_avg_accuracy": 72.0},
            3: {"macro_avg_accuracy": 74.0},
        }
        v_fail = evaluate_ship_gate(base, fail_tax)
        self.assertFalse(v_fail["SHIP_GATE_PASSED"])
        self.assertFalse(v_fail["no_one_loop_tax_passed"])

    def test_lego_benchmark_generator_and_verifier(self):
        from src.lego_benchmark import build_lego_eval_suite, generate_assembly_problem, verify_assembly_order

        prob = generate_assembly_problem(seed=42, num_parts=24, require_lex_smallest=True)
        canon = prob["canonical_order"]
        ok, rew, tag = verify_assembly_order(
            f"Final order: \\boxed{{{', '.join(map(str, canon))}}}",
            prob["num_parts"],
            prob["edges"],
            require_lex_smallest=True,
            canonical_order=canon,
        )
        self.assertTrue(ok)
        self.assertEqual(rew, 1.0)
        self.assertEqual(tag, "exact_pass")

        # Reversed order violates DAG edges
        ok_bad, rew_bad, tag_bad = verify_assembly_order(
            f"\\boxed{{{', '.join(map(str, reversed(canon)))}}}",
            prob["num_parts"],
            prob["edges"],
            require_lex_smallest=True,
            canonical_order=canon,
        )
        self.assertFalse(ok_bad)
        self.assertIn("dag_violations", tag_bad)
        self.assertLess(rew_bad, 0.3)

        # Held-out suite reaches 86 parts
        suite = build_lego_eval_suite(num_items=16)
        self.assertEqual(len(suite), 16)
        self.assertEqual(max(x.meta["num_parts"] for x in suite), 86)

    def test_gguf_sidecar_export_and_verify(self):
        if not HAS_TORCH:
            return
        from scripts.export_uploop_gguf_sidecar import export_uploop_checkpoint_to_gguf, read_gguf_v3_summary

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            (ckpt / "lora_adapter").mkdir(parents=True)
            cfg = {
                "loop_layers": [3, 7],
                "max_trained_r": 3,
                "gate_type": "tanh_zero",
                "lora_r": 4,
                "lora_alpha": 8,
                "lora_only_on_loops": True,
            }
            (ckpt / "uploop_config.json").write_text(json.dumps(cfg), encoding="utf-8")
            gates = {}
            for lidx in (3, 7):
                for i in (0, 1):
                    gates[f"layer_{lidx}.gate_attn.{i}"] = torch.full((4, 16), 0.1 * (i + 1))
                    gates[f"layer_{lidx}.gate_mlp.{i}"] = torch.full((4, 16), -0.05 * (i + 1))
            torch.save(gates, ckpt / "uploop_gates.pt")

            # Fake PEFT adapter_model.bin containing active q_proj + unused k_proj (must be dropped!)
            sd = {
                "base_model.model.model.language_model.layers.3.layer.self_attn.q_proj.lora_A.weight": torch.randn(4, 16),
                "base_model.model.model.language_model.layers.3.layer.self_attn.q_proj.lora_B.weight": torch.randn(32, 4),
                "base_model.model.model.language_model.layers.3.layer.self_attn.k_proj.lora_A.weight": torch.zeros(4, 16),
                "base_model.model.model.language_model.layers.3.layer.self_attn.k_proj.lora_B.weight": torch.zeros(16, 4),
            }
            torch.save(sd, ckpt / "lora_adapter" / "adapter_model.bin")

            out_gguf = Path(tmp) / "sidecar.gguf"
            res = export_uploop_checkpoint_to_gguf(ckpt, out_gguf, lora_dtype="f16")
            self.assertEqual(res["lora_pairs_exported"], 1)
            self.assertEqual(res["lora_pairs_skipped_unused_kv"], 1)

            parsed = read_gguf_v3_summary(out_gguf)
            self.assertEqual(parsed["version"], 3)
            self.assertTrue(parsed["metadata"]["uploop.lora_only_on_loops"])
            self.assertEqual(parsed["metadata"]["uploop.loop_layers"], [3, 7])
            # PyTorch (4, 16) -> ggml dims (16, 4); lora_a (4, 16) -> (16, 4); lora_b (32, 4) -> (4, 32)
            self.assertEqual(parsed["tensors"]["blk.3.uploop_gate_attn.r2"]["ggml_dims"], [16, 4])
            self.assertEqual(parsed["tensors"]["blk.3.uploop.attn_q.lora_a"]["ggml_dims"], [16, 4])
            self.assertEqual(parsed["tensors"]["blk.3.uploop.attn_q.lora_b"]["ggml_dims"], [4, 32])
            self.assertNotIn("blk.3.uploop.attn_k.lora_a", parsed["tensors"])

    def test_lora_regex_never_matches_deltanet(self):
        from src.uploop_qwen4 import DEFAULT_FULL_ATTENTION_LAYERS, UpLoopConfig, _build_lora_target_regex

        cfg = UpLoopConfig(loop_layers=DEFAULT_FULL_ATTENTION_LAYERS)
        pat = re.compile(_build_lora_target_regex(cfg.loop_layers, cfg))

        # Must match full-attention layer 3 projections
        self.assertIsNotNone(pat.match("model.language_model.layers.3.layer.self_attn.q_proj"))
        self.assertIsNotNone(pat.match("model.language_model.layers.39.layer.attn_hyper_connection.input_mix_weight_up"))
        self.assertIsNotNone(pat.match("model.language_model.layers.15.layer.mlp.shared_expert.gate_proj"))

        # Must NEVER match DeltaNet layers (0, 1, 2, 4, ...) or FP8 routed experts
        self.assertIsNone(pat.match("model.language_model.layers.0.linear_attn.in_proj_qkv"))
        self.assertIsNone(pat.match("model.language_model.layers.1.self_attn.q_proj"))
        self.assertIsNone(pat.match("model.language_model.layers.3.layer.mlp.experts.0.gate_proj"))

    def test_notebooks_valid_json(self):
        nb_dir = ROOT / "notebooks"
        nbs = sorted(nb_dir.glob("*.ipynb"))
        self.assertEqual(len(nbs), 4)
        for nb_path in nbs:
            data = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(data["nbformat"], 4)
            self.assertGreaterEqual(len(data["cells"]), 4)
            # Compile every code cell (ignoring IPython `!` shell magics) to catch syntax errors
            for cell in data["cells"]:
                if cell["cell_type"] == "code":
                    src = "".join(line for line in cell["source"] if not line.lstrip().startswith("!"))
                    compile(src, str(nb_path), "exec")


if HAS_TORCH:
    # -----------------------------------------------------------------------
    # Minimal exact-contract mock of Qwen4MoeTextDecoderLayer + 4-stream HC + QSA Cache
    # -----------------------------------------------------------------------

    def _mock_rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)

    def _mock_apply_rope(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        rd = cos.shape[-1]
        qr = torch.cat([(q[..., :rd] * cos) + (_mock_rotate_half(q[..., :rd]) * sin), q[..., rd:]], dim=-1)
        if k is not None:
            kr = torch.cat([(k[..., :rd] * cos) + (_mock_rotate_half(k[..., :rd]) * sin), k[..., rd:]], dim=-1)
            return qr, kr
        return qr

    def _mock_eager_attn(module, q, k, v, attention_mask, scaling, dropout=0.0, **kwargs):
        rep = module.num_key_value_groups
        k = k[:, :, None, :, :].expand(k.shape[0], k.shape[1], rep, k.shape[2], k.shape[3]).reshape(k.shape[0], -1, k.shape[2], k.shape[3])
        v = v[:, :, None, :, :].expand(v.shape[0], v.shape[1], rep, v.shape[2], v.shape[3]).reshape(v.shape[0], -1, v.shape[2], v.shape[3])
        w = torch.matmul(q, k.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask
        w = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(w, v).transpose(1, 2).contiguous()
        return out, w

    def _mock_build_mask(config, topk_indices, query_states, kv_length):
        q_len = query_states.shape[-2]
        # Causal mask for last q_len queries over kv_length keys
        past = kv_length - q_len
        q_pos = torch.arange(past, kv_length, device=query_states.device)[:, None]
        k_pos = torch.arange(kv_length, device=query_states.device)[None, :]
        causal = k_pos > q_pos
        mask = torch.zeros((1, 1, q_len, kv_length), dtype=query_states.dtype, device=query_states.device)
        mask.masked_fill_(causal[None, None, :, :], float("-inf"))
        return mask

    class _MockCache:
        def __init__(self, num_layers: int):
            self.k: list[torch.Tensor | None] = [None] * num_layers
            self.v: list[torch.Tensor | None] = [None] * num_layers
            self.update_calls: dict[int, int] = {}

        def update(self, k, v, layer_idx, kwargs=None):
            self.update_calls[layer_idx] = self.update_calls.get(layer_idx, 0) + 1
            if self.k[layer_idx] is None:
                self.k[layer_idx] = k
                self.v[layer_idx] = v
            else:
                self.k[layer_idx] = torch.cat([self.k[layer_idx], k], dim=-2)
                self.v[layer_idx] = torch.cat([self.v[layer_idx], v], dim=-2)
            return self.k[layer_idx], self.v[layer_idx]

        def get_seq_length(self, layer_idx: int = 3) -> int:
            for t in self.k:
                if t is not None:
                    return int(t.shape[-2])
            return 0

    class _MockGatedResidual(nn.Module):
        def __init__(self, hc_count: int, d: int, lowrank: int, use_combine: bool = True):
            super().__init__()
            self.hc_count = hc_count
            self.hidden_size = d
            self.hc_norm = nn.LayerNorm(hc_count * d)
            self.input_mix_weight_down = nn.Linear(hc_count * d, lowrank, bias=False)
            self.input_mix_weight_up = nn.Linear(lowrank, hc_count * d, bias=False)
            self.block_inject_weight = nn.Linear(hc_count * d, hc_count, bias=False) if use_combine else None

        def forward(self, hyper_input):
            h = self.hc_norm(hyper_input)
            w = torch.sigmoid(self.input_mix_weight_up(F.silu(self.input_mix_weight_down(h) / self.hc_count)))
            w = w.unflatten(-1, (self.hc_count, self.hidden_size))
            mixed = (w * h.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
            if self.block_inject_weight is None:
                return mixed
            inj = 2 * torch.sigmoid(self.block_inject_weight(h) / self.hc_count)
            return mixed, hyper_input, inj

    class _MockIndexer(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.index_n_heads = 2
            self.index_kv_heads = 1
            self.index_head_dim = 8
            self.token_budget = 64
            self.compress_ratio = 4
            self.index_qk_proj = nn.Linear(d, 24, bias=False)
            self.q_layernorm = nn.LayerNorm(8)
            self.k_layernorm = nn.LayerNorm(8)

        def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
            return torch.zeros((hidden_states.shape[0], hidden_states.shape[1], 1), dtype=torch.long, device=hidden_states.device)

    class _MockAttention(nn.Module):
        def __init__(self, d: int, layer_idx: int):
            super().__init__()
            self.layer_idx = layer_idx
            self.head_dim = 8
            self.num_key_value_groups = 2
            self.scaling = self.head_dim**-0.5
            self.attention_dropout = 0.0
            self.config = SimpleNamespace(_attn_implementation="eager")
            self.q_proj = nn.Linear(d, 4 * self.head_dim * 2, bias=False)
            self.k_proj = nn.Linear(d, 2 * self.head_dim, bias=False)
            self.v_proj = nn.Linear(d, 2 * self.head_dim, bias=False)
            self.o_proj = nn.Linear(4 * self.head_dim, d, bias=False)
            self.q_norm = nn.LayerNorm(self.head_dim)
            self.k_norm = nn.LayerNorm(self.head_dim)
            self.indexer = _MockIndexer(d)

        def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
            inp_shape = hidden_states.shape[:-1]
            h_shape = (*inp_shape, -1, self.head_dim)
            q, gate = torch.chunk(self.q_proj(hidden_states).view(*inp_shape, -1, self.head_dim * 2), 2, dim=-1)
            gate = gate.reshape(*inp_shape, -1)
            q = self.q_norm(q.view(h_shape)).transpose(1, 2)
            k = self.k_norm(self.k_proj(hidden_states).view(h_shape)).transpose(1, 2)
            v = self.v_proj(hidden_states).view(h_shape).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = _mock_apply_rope(q, k, cos, sin)
            if cache is not None:
                k, v = cache.update(k, v, self.layer_idx)
            mask = _mock_build_mask(self.config, None, q, k.shape[-2])
            out, _ = _mock_eager_attn(self, q, k, v, mask, self.scaling)
            out = out.reshape(*inp_shape, -1).contiguous() * torch.sigmoid(gate)
            return self.o_proj(out), None

    class _MockDecoderLayer(nn.Module):
        def __init__(self, layer_type: str, layer_idx: int, d: int = 32, hc: int = 4):
            super().__init__()
            self.layer_type = layer_type
            self.layer_idx = layer_idx
            self.ple = None
            self.attn_hyper_connection = _MockGatedResidual(hc, d, 16)
            self.mlp_hyper_connection = _MockGatedResidual(hc, d, 16)
            if layer_type == "full_attention":
                self.self_attn = _MockAttention(d, layer_idx)
            else:
                self.linear_attn = nn.Linear(d, d, bias=False)
            self.mlp = nn.Sequential(nn.Linear(d, d * 2, bias=False), nn.SiLU(), nn.Linear(d * 2, d, bias=False))

        def forward(self, hidden_states, position_embeddings, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=None, **kwargs):
            h, hyper_in, inj_w = self.attn_hyper_connection(hidden_states)
            if self.layer_type == "linear_attention":
                h = self.linear_attn(h)
            else:
                h, _ = self.self_attn(h, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
            hidden_states = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            h, hyper_in, inj_w = self.mlp_hyper_connection(hidden_states)
            h = self.mlp(h)
            hidden_states = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            return hidden_states

    class _MockQwen4Model(nn.Module):
        def __init__(self, vocab: int = 128, d: int = 32, hc: int = 4):
            super().__init__()
            self.config = SimpleNamespace(hc_count=hc, hidden_size=d, num_hidden_layers=4)
            self.embed_tokens = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([
                _MockDecoderLayer("linear_attention", 0, d, hc),
                _MockDecoderLayer("linear_attention", 1, d, hc),
                _MockDecoderLayer("linear_attention", 2, d, hc),
                _MockDecoderLayer("full_attention", 3, d, hc),
            ])
            self.hyper_connection_mixer = _MockGatedResidual(hc, d, 16, use_combine=False)

        def forward(self, input_ids, cache=None, use_cache=False, **kwargs):
            if use_cache and cache is None:
                cache = _MockCache(len(self.layers))
            past = cache.get_seq_length() if cache is not None else 0
            B, T = input_ids.shape
            pos = torch.arange(past, past + T, device=input_ids.device, dtype=torch.float32)[None, :, None]
            freqs = pos / (10000.0 ** (torch.arange(0, 4, 2, device=input_ids.device, dtype=torch.float32) / 4.0))
            cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).expand(B, -1, -1)
            sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).expand(B, -1, -1)
            h = self.embed_tokens(input_ids).repeat(1, 1, self.config.hc_count)
            for lyr in self.layers:
                h = lyr(h, position_embeddings=(cos, sin), cache=cache)
            h = self.hyper_connection_mixer(h)
            return SimpleNamespace(last_hidden_state=h, cache=cache)

    class _MockQwen4ForCondGen(nn.Module):
        def __init__(self, vocab: int = 128, d: int = 32, hc: int = 4):
            super().__init__()
            self.model = SimpleNamespace(language_model=_MockQwen4Model(vocab, d, hc))
            # Register language_model as real submodule
            self.language_model = self.model.language_model
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids, attention_mask=None, cache=None, use_cache=False, **kwargs):
            out = self.language_model(input_ids, cache=cache, use_cache=use_cache)
            return SimpleNamespace(logits=self.lm_head(out.last_hidden_state), cache=out.cache)

    class _MockTokenizer:
        def __call__(self, text, return_tensors="pt"):
            ids = torch.tensor([[1, 5, 9, 13, 17, 21, 25, 29]], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def _mock_helpers():
        all_attn = SimpleNamespace(get_interface=lambda impl, default: default)
        return (all_attn, _mock_apply_rope, _mock_build_mask, _mock_eager_attn, None, None)

    class TestUpLoopPyTorchInvariants(unittest.TestCase):
        def test_refuses_deltanet_layer(self):
            from src.uploop_qwen4 import UpLoopConfig, apply_uploop

            m = _MockQwen4ForCondGen()
            with self.assertRaises(ValueError):
                apply_uploop(m, UpLoopConfig(loop_layers=[0]), helpers_provider=_mock_helpers)

        def test_step0_0ulp_and_1x_kv_cache_parity(self):
            from src.uploop_qwen4 import UpLoopConfig, apply_uploop, verify_step0_parity

            torch.manual_seed(0)
            m = _MockQwen4ForCondGen()
            apply_uploop(m, UpLoopConfig(loop_layers=[3], max_trained_r=3), helpers_provider=_mock_helpers)
            report = verify_step0_parity(m, _MockTokenizer(), test_nonzero_cache_parity=True)
            self.assertTrue(report["step0_parity_passed"], f"Parity report failed: {report}")
            self.assertTrue(report["kv_cache_is_strict_1x"], f"KV cache 1x failed: {report}")
            self.assertLess(report["nonzero_gate_R3_cache_vs_uncached_max_abs_diff"], 1e-5)

        def test_step0_gate_gradient_flow_and_checkpoint_roundtrip(self):
            from src.train_uploop_sft import chunked_ce_and_kl
            from src.uploop_qwen4 import (
                UpLoopConfig,
                apply_uploop,
                get_looped_layers,
                load_uploop_checkpoint,
                loop_depth_context,
                save_uploop_checkpoint,
            )

            torch.manual_seed(7)
            m = _MockQwen4ForCondGen()
            apply_uploop(m, UpLoopConfig(loop_layers=[3], max_trained_r=3), helpers_provider=_mock_helpers)
            ids = torch.tensor([[1, 4, 8, 12, 16, 20]], dtype=torch.long)
            labels = ids.clone()
            labels[:, :2] = -100

            with loop_depth_context(m, 3):
                logits = m(input_ids=ids, use_cache=False).logits
                loss, ce_v, _ = chunked_ce_and_kl(logits, labels, chunk_size=2)
                loss.backward()

            lyr = get_looped_layers(m)[0]
            # Because tanh'(0) == 1.0, both r=2 and r=3 gates MUST receive non-zero gradients on step 1!
            for idx, p in enumerate(list(lyr.uploop_gate_attn) + list(lyr.uploop_gate_mlp)):
                self.assertIsNotNone(p.grad, f"Gate {idx} missing gradient!")
                self.assertGreater(float(p.grad.abs().sum().item()), 0.0, f"Gate {idx} received zero gradient!")

            # Test checkpoint save/load roundtrip
            with torch.no_grad():
                lyr.uploop_gate_attn[0].fill_(0.33)
                lyr.uploop_gate_mlp[1].fill_(-0.27)

            with tempfile.TemporaryDirectory() as tmp:
                save_uploop_checkpoint(m, tmp, extra_state={"step": 42})
                with torch.no_grad():
                    lyr.uploop_gate_attn[0].zero_()
                    lyr.uploop_gate_mlp[1].zero_()
                meta = load_uploop_checkpoint(m, tmp)
                self.assertEqual(meta["step"], 42)
                self.assertTrue(torch.allclose(lyr.uploop_gate_attn[0], torch.full_like(lyr.uploop_gate_attn[0], 0.33)))
                self.assertTrue(torch.allclose(lyr.uploop_gate_mlp[1], torch.full_like(lyr.uploop_gate_mlp[1], -0.27)))

        def test_chunked_losses_and_logprobs_match_exact_full(self):
            from src.train_uploop_grpo import chunked_reverse_kl_only, compute_completion_logprobs
            from src.train_uploop_sft import chunked_ce_and_kl
            from src.uploop_qwen4 import UpLoopConfig, apply_uploop

            torch.manual_seed(123)
            s_logits = torch.randn(1, 10, 64, requires_grad=True)
            r_logits = torch.randn(1, 10, 64)
            labels = torch.tensor([[-100, -100, -100, 3, 7, 11, 15, 19, 23, 27]], dtype=torch.long)

            loss_c, ce_c, kl_c = chunked_ce_and_kl(s_logits, labels, ref_logits=r_logits, kl_beta=0.3, chunk_size=2)
            kl_only = chunked_reverse_kl_only(s_logits, r_logits, labels, chunk_size=2)

            # Reference unchunked calculation
            sl = s_logits[0, 2:-1].float()
            rl = r_logits[0, 2:-1].float()
            tg = labels[0, 3:]
            exact_ce = float(F.cross_entropy(sl, tg).item())
            s_lp = F.log_softmax(sl, dim=-1)
            r_lp = F.log_softmax(rl, dim=-1)
            exact_kl = float((s_lp.exp() * (s_lp - r_lp)).sum(dim=-1).mean().item())

            self.assertAlmostEqual(ce_c, exact_ce, places=5)
            self.assertAlmostEqual(kl_c, exact_kl, places=5)
            self.assertAlmostEqual(float(kl_only.item()), exact_kl, places=5)
            self.assertAlmostEqual(float(loss_c.item()), exact_ce + 0.3 * exact_kl, places=5)

            # Verify checkpointed chunked_ce_and_kl backward gradients match exact unchunked gradients
            loss_c.backward()
            grad_chunked = s_logits.grad.detach().clone()
            s_ref = s_logits.detach().clone().requires_grad_(True)
            sl2 = s_ref[0, 2:-1].float()
            s_lp2 = F.log_softmax(sl2, dim=-1)
            r_lp2 = F.log_softmax(r_logits[0, 2:-1].float(), dim=-1)
            ref_loss = F.cross_entropy(sl2, tg) + 0.3 * (s_lp2.exp() * (s_lp2 - r_lp2)).sum(dim=-1).mean()
            ref_loss.backward()
            self.assertTrue(torch.allclose(grad_chunked, s_ref.grad, atol=1e-5))

            # Verify compute_completion_logprobs (checkpointed!) matches full log_softmax value AND backward grad!
            m = _MockQwen4ForCondGen()
            apply_uploop(m, UpLoopConfig(loop_layers=[3], max_trained_r=3), helpers_provider=_mock_helpers)
            ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
            comp_lp = compute_completion_logprobs(m, ids, prompt_len=4, chunk_size=2)
            full_lp = F.log_softmax(m(input_ids=ids).logits[0, 3:-1].float(), dim=-1)
            ref_lp = full_lp.gather(-1, ids[0, 4:].unsqueeze(-1)).squeeze(-1)
            self.assertTrue(torch.allclose(comp_lp, ref_lp, atol=1e-5))
            # Check gradient flows cleanly through checkpointed logprob chunks
            comp_lp.sum().backward()
            self.assertIsNotNone(m.lm_head.weight.grad)
            self.assertGreater(float(m.lm_head.weight.grad.abs().sum().item()), 0.0)

        def test_sm80_fp8_grouped_matmul_parity_single_and_chunked(self):
            from src.uploop_qwen4 import _dequantize_fp8_blockwise, sm80_fp8_grouped_matmul

            torch.manual_seed(2026)
            num_experts, n_out, k_in = 8, 64, 64
            block_size = (32, 32)
            # Build block-quantized FP8 weights & scales (including sparse zero-token experts)
            w_fp32 = torch.randn(num_experts, n_out, k_in) * 0.25
            w_fp8 = w_fp32.to(torch.float8_e4m3fn)
            scales = torch.rand(num_experts, n_out // 32, k_in // 32) * 0.5 + 0.25

            # Tokens sorted by expert with experts 0, 2, 5, 7 having ZERO tokens!
            counts = torch.tensor([0, 3, 0, 2, 4, 0, 1, 0], dtype=torch.int32)
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            x = torch.randn(int(counts.sum().item()), k_in, dtype=torch.bfloat16)

            # Exact reference via dense per-expert dequant + F.linear
            w_dense = _dequantize_fp8_blockwise(w_fp8, scales, block_size, torch.bfloat16)
            ref_rows = []
            start = 0
            for e, end in enumerate(offs.tolist()):
                if end > start:
                    ref_rows.append(F.linear(x[start:end], w_dense[e]))
                start = end
            ref = torch.cat(ref_rows, dim=0)

            # 1. Single-shot active-expert path (large budget)
            out_single = sm80_fp8_grouped_matmul(
                x, w_fp8, scales, offs, counts, block_size, budget_bytes=1024 * 1024
            )
            self.assertTrue(torch.allclose(out_single, ref, atol=1e-3, rtol=1e-3))

            # 2. Multi-chunk path (tiny budget forcing 2 experts/chunk)
            expert_bytes = w_fp8[0].numel() * x.element_size()
            out_chunked = sm80_fp8_grouped_matmul(
                x, w_fp8, scales, offs, counts, block_size, budget_bytes=expert_bytes * 2
            )
            self.assertTrue(torch.allclose(out_chunked, ref, atol=1e-3, rtol=1e-3))

            # 3. Edge case: all zero counts
            zero_counts = torch.zeros_like(counts)
            out_zero = sm80_fp8_grouped_matmul(
                x[:0], w_fp8, scales, zero_counts, zero_counts, block_size
            )
            self.assertEqual(tuple(out_zero.shape), (0, n_out))

        def test_loop_exclusive_lora_0ulp_at_r1_and_active_at_r2_r3(self):
            from src.uploop_qwen4 import UpLoopConfig, apply_uploop, get_looped_layers, loop_depth_context

            class _MockPeftLinear(nn.Module):
                """Exact PEFT LoraLayer toggle contract (`disable_adapters` + `enable_adapters`)."""
                def __init__(self, base: nn.Linear):
                    super().__init__()
                    self.base_layer = base
                    self.lora_a = nn.Parameter(torch.randn(base.in_features, 4) * 0.2)
                    self.lora_b = nn.Parameter(torch.randn(4, base.out_features) * 0.2)
                    self._disable_adapters = False

                @property
                def disable_adapters(self) -> bool:
                    return self._disable_adapters

                def enable_adapters(self, enabled: bool) -> None:
                    self._disable_adapters = not enabled

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    out = self.base_layer(x)
                    if not self._disable_adapters:
                        out = out + (x @ self.lora_a) @ self.lora_b
                    return out

            torch.manual_seed(11)
            m = _MockQwen4ForCondGen()
            ids = torch.tensor([[1, 5, 9, 13, 17, 21]], dtype=torch.long)

            # Capture exact untouched baseline logits BEFORE wrapping or adding non-zero LoRA
            with torch.no_grad():
                untouched_logits = m(input_ids=ids, use_cache=False).logits.clone()

            # Inject a NON-ZERO PEFT LoRA adapter on layer 3 q_proj & o_proj and wrap with lora_only_on_loops=True
            apply_uploop(
                m,
                UpLoopConfig(loop_layers=[3], max_trained_r=3, lora_only_on_loops=True),
                helpers_provider=_mock_helpers,
            )
            lyr = get_looped_layers(m)[0]
            lyr.layer.self_attn.q_proj = _MockPeftLinear(lyr.layer.self_attn.q_proj)
            lyr.layer.self_attn.o_proj = _MockPeftLinear(lyr.layer.self_attn.o_proj)

            # Perturb gates to non-zero too!
            with torch.no_grad():
                for p in list(lyr.uploop_gate_attn) + list(lyr.uploop_gate_mlp):
                    p.fill_(0.35)

            # 1. R=1 MUST STILL BE 0-ULP IDENTICAL to untouched Qwen4 even with non-zero LoRA + non-zero gates!
            with loop_depth_context(m, 1):
                r1_logits = m(input_ids=ids, use_cache=False).logits
                self.assertEqual(float((r1_logits - untouched_logits).abs().max().item()), 0.0)
                r1_logits.sum().backward()
                self.assertIsNone(lyr.layer.self_attn.q_proj.lora_a.grad)
                self.assertIsNone(lyr.uploop_gate_attn[0].grad)

            # 2. R=2 MUST engage BOTH non-zero LoRA and UpLoop gates and receive non-zero gradients!
            m.zero_grad(set_to_none=True)
            with loop_depth_context(m, 2):
                r2_logits = m(input_ids=ids, use_cache=False).logits
                self.assertGreater(float((r2_logits - untouched_logits).abs().max().item()), 1e-3)
                r2_logits.sum().backward()
                self.assertIsNotNone(lyr.layer.self_attn.q_proj.lora_a.grad)
                self.assertGreater(float(lyr.layer.self_attn.q_proj.lora_a.grad.abs().sum().item()), 0.0)
                self.assertIsNotNone(lyr.uploop_gate_attn[0].grad)
                self.assertGreater(float(lyr.uploop_gate_attn[0].grad.abs().sum().item()), 0.0)

        def test_layer_probe_end_to_end(self):
            from src.probe_layers import run_layer_probe
            from src.uploop_qwen4 import UpLoopConfig, apply_uploop

            torch.manual_seed(99)
            m = _MockQwen4ForCondGen()
            apply_uploop(m, UpLoopConfig(loop_layers=[3], max_trained_r=2), helpers_provider=_mock_helpers)

            class _LongMockTok:
                def __call__(self, text, return_tensors="pt", truncation=True, max_length=512):
                    ids = torch.arange(1, 25, dtype=torch.long).unsqueeze(0)
                    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

            with tempfile.TemporaryDirectory() as tmp:
                out_json = Path(tmp) / "probe.json"
                rep = run_layer_probe(
                    m,
                    _LongMockTok(),
                    candidate_layers=[3],
                    num_samples=2,
                    max_seq_len=32,
                    use_hf_datasets=False,
                    output_path=out_json,
                )
                self.assertTrue(out_json.exists())
                self.assertEqual(len(rep["layers"]), 1)
                self.assertEqual(rep["layers"][0]["layer_idx"], 3)
                self.assertIn("alpha_0.25", rep["layers"][0]["zero_shot_2loop"])

        def test_elgo_teacher_extrapolation_k2_grad_sign_and_anchor_refresh(self):
            import torch.nn.functional as F

            from src.elgo_tsc import (
                ELGOAnchorManager,
                compute_elgo_k2_kd_loss,
                cpu_offload_context,
            )
            from src.train_uploop_grpo import compute_completion_logprobs
            from src.uploop_qwen4 import (
                UpLoopConfig,
                apply_uploop,
                get_looped_layers,
                loop_depth_context,
                reference_policy_context,
            )

            torch.manual_seed(123)
            m = _MockQwen4ForCondGen()
            apply_uploop(
                m,
                UpLoopConfig(loop_layers=[3], max_trained_r=3, lora_only_on_loops=True),
                helpers_provider=_mock_helpers,
            )
            lyr = get_looped_layers(m)[0]
            with torch.no_grad():
                for p in list(lyr.uploop_gate_attn) + list(lyr.uploop_gate_mlp):
                    p.fill_(0.25)

            ids = torch.tensor([[1, 4, 7, 10, 13, 16, 19, 22]], dtype=torch.long)
            prompt_len = 3
            comp_targets = ids[0, prompt_len:]

            # 1. Hidden-state chunked compute_completion_logprobs must match exact full logits & exact gate grads!
            with loop_depth_context(m, 2):
                lp_chunk = compute_completion_logprobs(m, ids, prompt_len, chunk_size=2)
                full_logits = m(input_ids=ids, use_cache=False).logits[0, prompt_len - 1 : -1, :].float()
                lp_exact = F.log_softmax(full_logits, dim=-1).gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)
                self.assertLess(float((lp_chunk - lp_exact).abs().max().item()), 1e-5)

            # 2. ELGOAnchorManager exact chunked LoopCD teacher must match naive full-vocab Eq. (4a)!
            elgo = ELGOAnchorManager(m, w=0.5, beta=0.01, ref_r=1, refresh_every=3, refresh_kappa=0.05, chunk_size=2)
            t_lp, anc_lp, r1_lp = elgo.compute_teacher_logprobs(m, ids, prompt_len, target_r=2)

            with torch.no_grad():
                with reference_policy_context(m):
                    z1 = m(input_ids=ids, use_cache=False).logits[0, prompt_len - 1 : -1, :].float()
                with loop_depth_context(m, 2):
                    z2 = m(input_ids=ids, use_cache=False).logits[0, prompt_len - 1 : -1, :].float()
                ell1 = F.log_softmax(z1, dim=-1)
                ell2 = F.log_softmax(z2, dim=-1)
                t_exact = F.log_softmax(1.5 * ell2 - 0.5 * ell1, dim=-1).gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)
                self.assertLess(float((t_lp - t_exact).abs().max().item()), 1e-5)
                self.assertLess(float((anc_lp - ell2.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)).abs().max().item()), 1e-5)
                self.assertLess(float((r1_lp - ell1.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)).abs().max().item()), 1e-5)

            # 3. Verify k2 KD gradient sign & optimization step (plus cpu_offload_context safety)
            probe_cur = torch.tensor([-3.0, -1.0], requires_grad=True)
            probe_tgt = torch.tensor([-2.0, -2.5])  # token0: teacher > student -> grad < 0; token1: teacher < student -> grad > 0
            kd_probe = compute_elgo_k2_kd_loss(probe_cur, probe_tgt)
            kd_probe.backward()
            self.assertLess(float(probe_cur.grad[0].item()), 0.0)
            self.assertGreater(float(probe_cur.grad[1].item()), 0.0)

            # Real backward through UpLoop gates decreases L_KD toward extrapolated teacher!
            m.zero_grad(set_to_none=True)
            with cpu_offload_context(True), loop_depth_context(m, 2):
                cur_lp_before = compute_completion_logprobs(m, ids, prompt_len, chunk_size=2)
                loss_before = compute_elgo_k2_kd_loss(cur_lp_before, t_lp)
                loss_before.backward()
            self.assertIsNotNone(lyr.uploop_gate_attn[0].grad)
            self.assertGreater(float(lyr.uploop_gate_attn[0].grad.abs().sum().item()), 0.0)

            # 4. Anchor refresh logic (K=3, kappa=0.05) + state_dict resume
            self.assertFalse(elgo.record_step_and_maybe_refresh(0.10, m)[0])
            self.assertFalse(elgo.record_step_and_maybe_refresh(0.10, m)[0])
            self.assertFalse(elgo.record_step_and_maybe_refresh(0.10, m)[0])  # mean=0.10 >= 0.05 -> no refresh
            self.assertEqual(elgo.num_refreshes, 0)

            with torch.no_grad():
                lyr.uploop_gate_attn[0].fill_(0.40)
            self.assertFalse(elgo.record_step_and_maybe_refresh(0.01, m)[0])
            self.assertFalse(elgo.record_step_and_maybe_refresh(0.01, m)[0])
            did_ref, mean_kd = elgo.record_step_and_maybe_refresh(0.01, m)  # mean=0.01 < 0.05 -> REFRESH!
            self.assertTrue(did_ref)
            self.assertAlmostEqual(mean_kd, 0.01, places=5)
            self.assertEqual(elgo.num_refreshes, 1)
            # Anchor tensor must now reflect updated 0.40 gate!
            sd = elgo.state_dict()
            elgo2 = ELGOAnchorManager(m)
            elgo2.load_state_dict(sd)
            self.assertEqual(elgo2.num_refreshes, 1)
            anc_gate = [v for k, v in elgo2.anchor_state.items() if "uploop_gate_attn.0" in k][0]
            self.assertTrue(torch.allclose(anc_gate, torch.full_like(anc_gate, 0.40), atol=1e-5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
