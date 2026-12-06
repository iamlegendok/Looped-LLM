"""
Deterministic Multi-Step Sequential Assembly / Manual Ordering Benchmark & Verifier.

Inspired by multi-part physical kit assembly (e.g. an 86-part LEGO Hot Rod kit where
every part must be installed in strict prerequisite order without skipping, duplicating,
or violating mechanical dependencies).

Provides:
  - `generate_assembly_problem(seed, num_parts)`: creates a realistic kit manual with
    scrambled part dependency constraints (DAG with sub-assemblies, cross-stage locks,
    and deterministic tie-breaking by lowest part ID so the canonical solution is unique
    AND ANY valid topological order can also be verified!).
  - `verify_assembly_order(response_text, num_parts, edges, require_lex_smallest=False)`:
    exact 0.1-ms deterministic verifier checking:
      1. Every part `1..N` appears exactly once (zero missing, zero duplicates, zero out-of-range).
      2. Every prerequisite constraint `A before B` is satisfied (`pos[A] < pos[B]`).
      3. Optional strict tie-breaking (`require_lex_smallest=True`) when requested.
  - `build_lego_eval_suite(num_items=16)`: held-out benchmark spanning 32 to 86 parts!
  - `build_lego_sft_pairs(num_pairs=360)` & `build_lego_rlvr_prompts(num_prompts=250)`:
    strictly disjoint seeds from eval!
"""

from __future__ import annotations

import heapq
import random
import re
from dataclasses import dataclass
from typing import Any

from .eval_harness import EvalItem, extract_boxed

KIT_THEMES: list[tuple[str, list[str]]] = [
    (
        "Classic Hot Rod",
        [
            "chassis_rail", "crossmember", "front_axle", "rear_axle", "leaf_spring",
            "engine_block", "crankshaft", "piston_bank", "intake_manifold", "blower_scoop",
            "exhaust_header", "radiator_core", "grille_shell", "firewall_plate", "floor_pan",
            "steering_column", "bucket_seat", "gear_shifter", "dashboard_panel", "windshield_frame",
            "side_door", "rear_fender", "front_fender", "trunk_lid", "hood_panel",
            "headlight_pod", "taillight_bar", "bumper_chrome", "wheel_hub", "slick_tire",
        ],
    ),
    (
        "Orbital Mech",
        [
            "pelvis_core", "hip_joint", "thigh_strut", "knee_actuator", "shin_armor",
            "ankle_servo", "foot_pad", "spine_column", "reactor_housing", "chest_rib",
            "cockpit_pod", "shoulder_mount", "upper_arm", "elbow_hinge", "forearm_guard",
            "wrist_clamp", "manipulator_hand", "neck_ring", "sensor_head", "visor_lens",
            "thruster_pack", "fuel_cell", "stabilizer_fin", "heat_sink", "antenna_mast",
        ],
    ),
    (
        "Starfighter",
        [
            "keel_beam", "bulkhead_frame", "nose_cone", "sensor_array", "cockpit_tub",
            "flight_stick", "canopy_glass", "avionics_bay", "wing_spar", "aileron_flap",
            "wingtip_cannon", "intake_duct", "turbine_core", "afterburner_nozzle", "tail_boom",
            "vertical_fin", "rudder_tab", "landing_strut", "wheel_bay", "hull_plating",
        ],
    ),
]


def _lex_toposort(num_parts: int, edges: list[tuple[int, int]]) -> list[int]:
    """Return lexicographically smallest valid build order (1-indexed part IDs)."""
    adj: dict[int, list[int]] = {i: [] for i in range(1, num_parts + 1)}
    indeg: dict[int, int] = {i: 0 for i in range(1, num_parts + 1)}
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1

    heap = [i for i in range(1, num_parts + 1) if indeg[i] == 0]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    assert len(order) == num_parts, "Generated DAG had a cycle!"
    return order


def generate_assembly_problem(
    seed: int,
    num_parts: int = 36,
    require_lex_smallest: bool = True,
) -> dict[str, Any]:
    """
    Generate a scrambled-ID kit assembly DAG with realistic multi-stage bottlenecks.
    Returns dict with prompt, num_parts, edges, canonical_order, and kit_name.
    """
    rng = random.Random(seed)
    theme_name, base_names = KIT_THEMES[rng.randrange(len(KIT_THEMES))]

    # Create a hidden true topological permutation so part IDs are NOT trivially 1..N!
    perm = list(range(1, num_parts + 1))
    rng.shuffle(perm)
    pos_of = {part_id: idx for idx, part_id in enumerate(perm)}

    # Assign descriptive names (with numbered suffixes) for readability
    part_names: dict[int, str] = {}
    for pid in range(1, num_parts + 1):
        bname = base_names[(pid - 1) % len(base_names)]
        part_names[pid] = f"P{pid}({bname}_{(pid - 1) // len(base_names) + 1})"

    # Build a dense-enough layered DAG: each part depends on 1-2 earlier parts in `perm`
    edges_set: set[tuple[int, int]] = set()
    stage_size = max(4, num_parts // 6)
    for idx in range(1, num_parts):
        v = perm[idx]
        # Local dependency from recent window (creates chains)
        win_lo = max(0, idx - stage_size)
        u1 = perm[rng.randrange(win_lo, idx)]
        edges_set.add((u1, v))
        # Optional cross-stage dependency (creates long-range constraints!)
        if idx >= 3 and rng.random() < 0.45:
            u2 = perm[rng.randrange(0, idx)]
            if u2 != u1:
                edges_set.add((u2, v))

    # Shuffle constraint presentation order so model must resolve the whole graph!
    edges = sorted(edges_set)
    rng.shuffle(edges)

    canonical = _lex_toposort(num_parts, edges)

    # Group rules compactly by target part so prompt stays crisp even at 86 parts
    prereqs_by_target: dict[int, list[int]] = {}
    for u, v in edges:
        prereqs_by_target.setdefault(v, []).append(u)
    targets_shuffled = list(prereqs_by_target.keys())
    rng.shuffle(targets_shuffled)

    rule_lines = [
        f"- Part {v} requires: " + ", ".join(str(u) for u in sorted(prereqs_by_target[v]))
        for v in targets_shuffled
    ]

    tie_rule = (
        "Whenever multiple parts are ready to install at the same time, ALWAYS install the part with the SMALLEST part number first. "
        if require_lex_smallest
        else ""
    )
    prompt = (
        f"You are assembling a {num_parts}-part {theme_name} model kit (parts numbered 1 to {num_parts}).\n"
        f"Each rule below lists the prerequisite parts that MUST be installed strictly BEFORE the target part:\n"
        + "\n".join(rule_lines)
        + "\n\n"
        f"Determine a complete valid assembly order containing every part 1 through {num_parts} exactly once. "
        f"{tie_rule}"
        "Put ONLY the final comma-separated list of part numbers inside \\boxed{} (example: \\boxed{3, 1, 4, 2})."
    )
    return {
        "seed": seed,
        "kit_name": theme_name,
        "num_parts": num_parts,
        "edges": edges,
        "canonical_order": canonical,
        "require_lex_smallest": require_lex_smallest,
        "prompt": prompt,
    }


def _parse_int_sequence(text: str) -> list[int] | None:
    boxed = extract_boxed(text)
    target = boxed if boxed is not None else text[-600:]
    nums = re.findall(r"\b\d+\b", target)
    if not nums:
        return None
    return [int(x) for x in nums]


def verify_assembly_order(
    response_text: str,
    num_parts: int,
    edges: list[tuple[int, int]],
    require_lex_smallest: bool = False,
    canonical_order: list[int] | None = None,
) -> tuple[bool, float, str]:
    """
    Verify a predicted assembly sequence.
    Returns `(exact_pass, partial_reward, diagnostic_tag)`.
    """
    seq = _parse_int_sequence(response_text)
    if not seq:
        return False, 0.0, "no_sequence"

    expected_set = set(range(1, num_parts + 1))
    if len(seq) != num_parts or set(seq) != expected_set:
        # Small shaping reward if length is close and format had \boxed{}
        has_box = extract_boxed(response_text) is not None
        overlap = len(set(seq) & expected_set) / max(1, num_parts)
        return False, round(0.10 * overlap if has_box else 0.0, 3), f"bad_parts(len={len(seq)}/{num_parts})"

    pos = {part: i for i, part in enumerate(seq)}
    violations = sum(1 for u, v in edges if pos[u] >= pos[v])
    if violations > 0:
        sat_frac = 1.0 - (violations / max(1, len(edges)))
        return False, round(0.25 * sat_frac, 3), f"dag_violations={violations}/{len(edges)}"

    if require_lex_smallest:
        canon = canonical_order if canonical_order is not None else _lex_toposort(num_parts, edges)
        if seq != canon:
            # Valid DAG order, just didn't follow smallest-ID tie-break: partial credit in RL, fail strict
            return False, 0.60, "valid_dag_wrong_tiebreak"

    return True, 1.0, "exact_pass"


def build_lego_sft_pairs(num_pairs: int = 360, seed_offset: int = 10000) -> list[tuple[str, str]]:
    """Generate clean SFT (prompt, step-by-step verified solution) pairs for 16-48 part kits."""
    rng = random.Random(seed_offset)
    pairs: list[tuple[str, str]] = []
    for i in range(num_pairs):
        n_parts = rng.choice([16, 20, 24, 28, 32, 36, 42, 48])
        prob = generate_assembly_problem(seed=seed_offset + i, num_parts=n_parts, require_lex_smallest=True)
        order_str = ", ".join(str(x) for x in prob["canonical_order"])
        # Concise verified derivation + exact boxed answer
        roots = sorted(set(range(1, n_parts + 1)) - {v for _, v in prob["edges"]})
        sol = (
            f"We perform topological sorting with smallest-ID tie-breaking (Kahn's algorithm) across all {n_parts} parts.\n"
            f"Parts with zero prerequisites initially ready: {', '.join(str(r) for r in roots)}.\n"
            f"Repeatedly installing the smallest ready part and unlocking dependents yields the complete verified order:\n"
            f"\\boxed{{{order_str}}}"
        )
        pairs.append((prob["prompt"], sol))
    return pairs


def build_lego_eval_suite(num_items: int = 16, seed_offset: int = 90000) -> list[EvalItem]:
    """
    Held-out LEGO Manual Assembly Stress Test (disjoint seeds 90000..90015),
    scaling cleanly from 24 parts all the way up to 86-part Hot Rod kits!
    """
    part_counts = [24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 78, 82, 86]
    items: list[EvalItem] = []
    for i in range(num_items):
        n_parts = part_counts[i % len(part_counts)]
        prob = generate_assembly_problem(seed=seed_offset + i, num_parts=n_parts, require_lex_smallest=True)
        items.append(
            EvalItem(
                task="lego_assembly",
                item_id=f"lego_{n_parts}p_{i}",
                prompt=prob["prompt"],
                gold={
                    "num_parts": prob["num_parts"],
                    "edges": prob["edges"],
                    "canonical_order": prob["canonical_order"],
                    "require_lex_smallest": True,
                },
                meta={"num_parts": n_parts, "kit_name": prob["kit_name"]},
            )
        )
    return items
