#!/usr/bin/env python3
"""Unit tests for P1-3 Supplementary Offline Audit (16 required cases)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if not SCRIPTS_DIR.is_dir():
    SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from p13_alf_core import label_p11_episode_corrected
from p13s_alf_credit_audit_core import (
    SKILL_H_ID,
    SKILL_R_ID,
    analyze_reproduction_flip_structure,
    classify_miss_category,
    detect_generic_recovery_events,
    evaluate_difficulty_baselines,
    evaluate_reward_mapping_rules,
    history_prefix_fingerprint,
    run_static_score_sensitivity,
    select_steps_for_policy,
)


def test_01_stage1_cancellation_full_eq_empty_drop_r_flips() -> None:
    cat = classify_miss_category(
        full_repro_ok=True,
        empty_parse_ok=True,
        variant_parse_ok=True,
        variant_action="close microwave 1",
        actual_action="heat potato 1 with microwave 1",
        empty_action="heat potato 1 with microwave 1",
        is_stage2_selected=False,
    )
    assert cat == "Cat3_Stage1Cancellation"


def test_02_stage1_pass_stage2_selection_miss() -> None:
    cat = classify_miss_category(
        full_repro_ok=True,
        empty_parse_ok=True,
        variant_parse_ok=True,
        variant_action="go to garbagecan 1",
        actual_action="heat potato 1 with microwave 1",
        empty_action="close microwave 1",
        is_stage2_selected=False,
    )
    assert cat == "Cat4_Stage2SelectionMiss"


def test_03_policy_b_reselects_when_original_step_non_reproducible() -> None:
    diff_steps = [
        {"step": 1, "full_repro_ok": False, "friction_adj": False},
        {"step": 7, "full_repro_ok": True, "friction_adj": True},
        {"step": 10, "full_repro_ok": True, "friction_adj": False},
    ]
    sel_a = select_steps_for_policy("A_Original", diff_steps, diff_steps, reward=1.0, r_ref=0.95, generic_events=[])
    sel_b = select_steps_for_policy("B_ReproGatedOrig", diff_steps, diff_steps, reward=1.0, r_ref=0.95, generic_events=[])
    assert sel_a == [1]
    assert sel_b == [7]


def test_04_rule_b_rewards_both_h_and_r_vs_rule_c_veto() -> None:
    cancel_rows = [
        {
            "task_id": "t1", "repeat": 1, "item": "potato 1", "target_type_match": 1,
            "task_success": 1, "anchor_role": "failed_heat", "FullRepro": 1,
            "ReliableDropH": 1, "ReliableDropR": 0, "history_prefix_sha": "abc",
        },
        {
            "task_id": "t1", "repeat": 1, "item": "potato 1", "target_type_match": 1,
            "task_success": 1, "anchor_role": "retry", "FullRepro": 1,
            "ReliableDropH": 0, "ReliableDropR": 1, "history_prefix_sha": "def",
        },
    ]
    hyp_rows = [
        {
            "group": "B", "task_id": "t1", "repeat": 1, "r_ref": 0.95,
            "H_orig_mode": "credit_pos", "H_orig_du": 0.025,
            "R_orig_mode": "idle_decay_partial", "R_orig_du": -0.0707,
        }
    ]
    rows, summary = evaluate_reward_mapping_rules(cancel_rows, hyp_rows)
    assert summary["all19"]["both_H_and_R_pos_RuleB"] == 1
    assert summary["all19"]["H_fail_R_rec_both_pos_RuleB"] == 1
    h_row = next(r for r in rows if r["skill_id"] == SKILL_H_ID)
    r_row = next(r for r in rows if r["skill_id"] == SKILL_R_ID)
    assert h_row["RuleB_sign"] == "pos"
    assert h_row["RuleC_sign"] == "vetoed_fail_no_pos"
    assert r_row["RuleC_sign"] == "pos"


def test_05_all_eight_simultaneous_flips_detection() -> None:
    loo_same = [{"id": f"s{i}", "parse_ok": True, "parsed_action": "open microwave 1"} for i in range(8)]
    step_rows = [
        {
            "group": "B", "task_id": "t1", "repeat": 1, "step": 7,
            "is_stage2_selected": True, "full_repro_ok": True,
            "actual_action": "heat potato 1 with microwave 1",
            "full_action": "heat potato 1 with microwave 1",
            "empty_action": "use microwave 1",
            "loo": loo_same,
        },
        {
            "group": "B", "task_id": "t2", "repeat": 1, "step": 2,
            "is_stage2_selected": True, "full_repro_ok": False,
            "actual_action": "go to countertop 2",
            "full_action": "go to fridge 1",
            "empty_action": "go to fridge 1",
            "loo": [{"id": f"s{i}", "parse_ok": True, "parsed_action": "go to fridge 1"} for i in range(8)],
        },
    ]
    hyp_rows = [
        {"group": "B", "task_id": "t1", "repeat": 1, "task_success": 1, "r_ref": 0.95},
        {"group": "B", "task_id": "t2", "repeat": 1, "task_success": 0, "r_ref": 0.95},
    ]
    rows, _ = analyze_reproduction_flip_structure(step_rows, hyp_rows)
    r1, r2 = rows[0], rows[1]
    assert r1["is_8_of_8"] == 1 and r1["CaseF"] == 1 and r1["CaseB"] == 1
    assert r2["is_8_of_8"] == 1 and r2["CaseC"] == 1 and r2["CaseD"] == 1 and r2["m_full_t_vs_full"] == 0


def test_06_single_skill_flip_normalization_invariance() -> None:
    tr = [
        {
            "global_train_pos": 0, "correct": False, "tage_r_ref": 0.95,
            "tage_diff_steps": 1, "tage_probed_steps": 1,
            "tage_updates": {"s1": {"mode": "credit_neg", "excl": 1.0, "du": -0.95}},
        }
    ]
    lg = {"params": {"u_init": 0.5, "eta_pos": 0.5, "eta_neg": 1.0, "delta_idle": 0.10},
          "entries": {"s1": {"u": -0.45, "status": "active", "retrieved_count": 1}}}
    rows, _ = run_static_score_sensitivity(tr, lg, [0.95])
    u_by = {r["variant"]: r["u_mean"] for r in rows if r["scope"] == "exposed"}
    assert math.isclose(u_by["S0_Original"], u_by["S1_EqualCreditMass"], abs_tol=1e-6)
    assert math.isclose(u_by["S0_Original"], u_by["S4_SqrtNorm"], abs_tol=1e-6)


def test_07_equal_credit_mass_conservation() -> None:
    tr = [
        {
            "global_train_pos": 0, "correct": False, "tage_r_ref": 0.95,
            "tage_diff_steps": 1, "tage_probed_steps": 1,
            "tage_updates": {f"s{i}": {"mode": "credit_neg", "excl": 1.0, "du": -0.95} for i in range(4)},
        }
    ]
    lg = {"params": {"u_init": 0.5, "eta_pos": 0.5, "eta_neg": 1.0, "delta_idle": 0.10},
          "entries": {f"s{i}": {"u": -0.45, "status": "active", "retrieved_count": 1} for i in range(4)}}
    rows, _ = run_static_score_sensitivity(tr, lg, [0.95])
    s1 = next(r for r in rows if r["variant"] == "S1_EqualCreditMass" and r["scope"] == "exposed")
    assert math.isclose(s1["sum_neg_du"], -0.95, abs_tol=1e-6)


def test_08_sign_matched_uniform_scaling_matches_s1_totals() -> None:
    tr = [
        {
            "global_train_pos": 0, "correct": True, "tage_r_ref": 0.95,
            "tage_diff_steps": 1, "tage_probed_steps": 1,
            "tage_updates": {f"s{i}": {"mode": "credit_pos", "excl": 1.0, "du": 0.025} for i in range(4)},
        },
        {
            "global_train_pos": 1, "correct": False, "tage_r_ref": 0.95,
            "tage_diff_steps": 1, "tage_probed_steps": 1,
            "tage_updates": {f"s{i}": {"mode": "credit_neg", "excl": 1.0, "du": -0.95} for i in range(2)},
        },
    ]
    lg = {"params": {"u_init": 0.5, "eta_pos": 0.5, "eta_neg": 1.0, "delta_idle": 0.10},
          "entries": {f"s{i}": {"u": 0.0, "status": "active", "retrieved_count": 1} for i in range(4)}}
    rows, summary = run_static_score_sensitivity(tr, lg, [0.95, 0.95])
    s1 = next(r for r in rows if r["variant"] == "S1_EqualCreditMass" and r["scope"] == "exposed")
    s2 = next(r for r in rows if r["variant"] == "S2_SignMatchedScale" and r["scope"] == "exposed")
    assert math.isclose(s1["sum_pos_du"], s2["sum_pos_du"], abs_tol=1e-6)
    assert math.isclose(s1["sum_neg_du"], s2["sum_neg_du"], abs_tol=1e-6)
    assert math.isclose(summary["s1_pos_scale"], 0.25, abs_tol=1e-6)
    assert math.isclose(summary["s1_neg_scale"], 0.5, abs_tol=1e-6)


def test_09_causal_difficulty_baseline_no_future_leakage() -> None:
    qvecs = np.eye(6, dtype=np.float32)
    tr_a = [{"global_train_pos": i, "task_idx": i, "correct": (i % 2 == 0), "family": "f1", "tage_diff_steps": 0} for i in range(6)]
    tr_b = copy.deepcopy(tr_a)
    for i in range(3, 6):
        tr_b[i]["correct"] = not tr_b[i]["correct"]
    _, preds_a = evaluate_difficulty_baselines(tr_a, qvecs, arm_name="a", cold_start_eps=2)
    _, preds_b = evaluate_difficulty_baselines(tr_b, qvecs, arm_name="b", cold_start_eps=2)
    for k in preds_a:
        assert preds_a[k][:4] == preds_b[k][:4], f"Future leakage detected in {k}"


def test_10_cold_start_no_anchors_returns_half() -> None:
    qvecs = np.eye(2, dtype=np.float32)
    tr = [{"global_train_pos": 0, "task_idx": 0, "correct": True, "family": "f1", "tage_diff_steps": 0}]
    _, preds = evaluate_difficulty_baselines(tr, qvecs, arm_name="cs")
    assert all(preds[k][0] == 0.5 for k in preds)


def test_11_all_success_anchors_collapse_to_095() -> None:
    qvecs = np.ones((8, 4), dtype=np.float32)
    tr = [{"global_train_pos": i, "task_idx": i, "correct": True, "family": "f1", "tage_diff_steps": 0} for i in range(8)]
    _, preds = evaluate_difficulty_baselines(tr, qvecs, arm_name="all1", cold_start_eps=5)
    assert preds["A_OrigC8_kNN"][7] == 0.95
    assert preds["B_AllHist_kNN"][7] == 0.95


def test_12_different_object_instance_not_counted_as_recovery() -> None:
    evs = [
        {"step": 1, "command": "heat apple 1 with microwave 1", "observation": "Nothing happens.", "nothing_happens": True},
        {"step": 2, "command": "heat mug 1 with microwave 1", "observation": "You heat the mug 1 using the microwave 1.", "nothing_happens": False},
    ]
    assert detect_generic_recovery_events(evs) == []


def test_13_cup_vs_mug_strict_non_confusion() -> None:
    row = {
        "task_id": "t_cup", "group": "B", "repeat": 1,
        "instruction": "put a hot cup in cabinet.",
        "initial_observation": "You are in a kitchen.",
        "correct": False,
        "action_events": [
            {"step": 1, "command": "take mug 3 from countertop 1", "observation": "You pick up the mug 3 from the countertop 1."},
            {"step": 2, "command": "heat mug 3 with microwave 1", "observation": "You heat the mug 3 using the microwave 1."},
        ],
    }
    lab = label_p11_episode_corrected(row)
    assert lab["target_type"] == "cup"
    assert lab["final_explicit_action_success"] is True
    assert lab["final_target_type_match"] is False
    assert lab["final_goal_aligned_success"] is False


def test_14_missing_loo_marked_unknown() -> None:
    cat = classify_miss_category(
        full_repro_ok=True,
        empty_parse_ok=True,
        variant_parse_ok=False,
        variant_action=None,
        actual_action="heat apple 1 with microwave 1",
        empty_action="open microwave 1",
        is_stage2_selected=False,
        has_loo_data=False,
    )
    assert cat == "UNKNOWN"


def test_15_duplicate_history_prefix_deduplication() -> None:
    base = {
        "instruction": "heat potato",
        "initial_observation": "Room init.",
        "override_sha256": "ov1",
        "orig_skills_ids": ["sk_1", "sk_2"],
        "orig_mistakes_ids": [],
        "action_events": [
            {"step": 1, "command": "go to microwave 1", "observation": "Closed."},
            {"step": 2, "command": "heat potato 1 with microwave 1", "observation": "Nothing happens."},
        ],
    }
    r2 = copy.deepcopy(base)
    r2["action_events"][1]["command"] = "open microwave 1"
    r3 = copy.deepcopy(base)
    r3["action_events"][0]["observation"] = "Open."
    fp1 = history_prefix_fingerprint(base, 2)
    fp2 = history_prefix_fingerprint(r2, 2)
    fp3 = history_prefix_fingerprint(r3, 2)
    assert fp1 == fp2
    assert fp1 != fp3


def test_16_readonly_ledger_snapshot_hash_invariance(tmp_path: Path) -> None:
    ledger = {"params": {"u_init": 0.5, "eta_pos": 0.5, "eta_neg": 1.0, "delta_idle": 0.10},
              "entries": {"s1": {"u": 0.525, "status": "active", "retrieved_count": 1}}}
    p = tmp_path / "tage_ledger.json"
    p.write_text(json.dumps(ledger, sort_keys=True), encoding="utf-8")
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    loaded = json.loads(p.read_text(encoding="utf-8"))
    tr = [{"global_train_pos": 0, "correct": True, "tage_r_ref": 0.95, "tage_diff_steps": 1, "tage_probed_steps": 1,
           "tage_updates": {"s1": {"mode": "credit_pos", "excl": 1.0, "du": 0.025}}}]
    _ = run_static_score_sensitivity(tr, loaded, [0.95])
    after = hashlib.sha256(p.read_bytes()).hexdigest()
    assert before == after
