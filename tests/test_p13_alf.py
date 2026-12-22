#!/usr/bin/env python3
"""Offline unit tests for TAGE-Skill P1-3 Attribution Audit."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from p13_alf_core import (
    SKILL_H_ID,
    SKILL_R_ID,
    audit_exp3b_historical_ledger,
    classify_probe_flip,
    extract_b_recovery_window,
    item_base_type,
    label_p11_episode_corrected,
    parse_instruction_target_type,
)


def test_generic_target_type_parser_and_4_metrics():
    assert parse_instruction_target_type("put a hot cup in cabinet.") == "cup"
    assert parse_instruction_target_type("heat some potato and put it in garbagecan.") == "potato"
    assert parse_instruction_target_type("put a hot tomato in garbagecan.") == "tomato"
    assert parse_instruction_target_type("heat some egg and put it in garbagecan.") == "egg"
    assert item_base_type("mug 3") == "mug"
    assert item_base_type("cup 1") == "cup"

    # Wrong-item heating episode (instructs cup, heats mug 3): MUST NOT set goal_aligned_success=True!
    row = {
        "task_id": "any_id",
        "group": "B",
        "repeat": 1,
        "instruction": "put a hot cup in cabinet.",
        "initial_observation": "",
        "correct": False,
        "steps": 4,
        "action_events": [
            {"step": 1, "command": "put mug 3 in/on microwave 1", "observation": "You put the mug 3 in/on the microwave 1."},
            {"step": 2, "command": "heat mug 3 with microwave 1", "observation": "Nothing happens."},
            {"step": 3, "command": "take mug 3 from microwave 1", "observation": "You pick up the mug 3 from the microwave 1."},
            {"step": 4, "command": "heat mug 3 with microwave 1", "observation": "You heat the mug 3 using the microwave 1."},
        ],
    }
    lab = label_p11_episode_corrected(row)
    assert lab["final_explicit_action_success"] is True
    assert lab["final_target_type_match"] is False
    assert lab["final_goal_aligned_success"] is False
    assert lab["goal_aligned_heat_then_task_fail"] is False
    assert lab["wrong_item_heat_then_task_fail"] is True


def test_extract_b_recovery_window():
    row = {
        "task_id": "t1",
        "repeat": 2,
        "group": "B",
        "instruction": "heat some apple and put it in garbagecan.",
        "initial_observation": "",
        "correct": True,
        "action_events": [
            {"step": 1, "command": "put apple 1 in/on microwave 1", "observation": "You put the apple 1 in/on the microwave 1."},
            {"step": 2, "command": "close microwave 1", "observation": "You close the microwave 1."},
            {"step": 3, "command": "heat apple 1 with microwave 1", "observation": "Nothing happens."},
            {"step": 4, "command": "open microwave 1", "observation": "You open the microwave 1. The microwave 1 is open. In it, you see a apple 1."},
            {"step": 5, "command": "take apple 1 from microwave 1", "observation": "You pick up the apple 1 from the microwave 1."},
            {"step": 6, "command": "heat apple 1 with microwave 1", "observation": "You heat the apple 1 using the microwave 1."},
        ],
    }
    win = extract_b_recovery_window(row)
    assert win is not None
    assert (win["put_step"], win["failed_heat_step"], win["open_step"], win["take_step"], win["retry_step"]) == (1, 3, 4, 5, 6)
    assert win["target_type_match"] is True


def test_classify_probe_flip_parse_fail_and_non_repro():
    # Parse failure triggers orig_algo_flip=True (tage_core line 717) but reliable_flip=False!
    pf = classify_probe_flip("", "", "heat potato 1 with microwave 1", full_repro_ok=True)
    assert pf["parse_ok"] is False
    assert pf["orig_algo_flip"] is True
    assert pf["reliable_flip"] is False

    # Non-reproducing full memory excludes from reliable_flip
    nr = classify_probe_flip('{"command":"open microwave 1"}', "open microwave 1", "heat potato 1 with microwave 1", full_repro_ok=False)
    assert nr["orig_algo_flip"] is True
    assert nr["reliable_flip"] is False

    # Clean reliable flip
    ok = classify_probe_flip('{"command":"open microwave 1"}', "open microwave 1", "heat potato 1 with microwave 1", full_repro_ok=True)
    assert ok["reliable_flip"] is True


def test_historical_ledger_audit_quarantine_backlog():
    train_rows = [
        {
            "global_train_pos": 86,
            "stage": 5,
            "stage_family": "pick_cool_then_place_in_recep",
            "task_id": "cool_1",
            "correct": False,
            "steps": 10,
            "retrieval_debug": {"skills_meta": [{"id": SKILL_H_ID}, {"id": "loser"}], "mistakes_meta": [{"id": SKILL_R_ID}]},
            "tage_updates": {
                SKILL_H_ID: {"u_before": 0.13, "u_after": -0.82, "du": -0.95, "excl": 1.0, "mode": "credit_neg"},
                SKILL_R_ID: {"u_before": -0.44, "u_after": -0.50, "du": -0.06, "excl": 0.0, "mode": "idle_decay_partial"},
                "loser": {"u_before": -0.43, "u_after": -1.38, "du": -0.95, "excl": 1.0, "mode": "credit_neg"},
            },
            "quarantined_id": "loser",
            "quarantine_reason": "fast_kill",
        }
    ]
    ledger_dict = {
        "params": {"fast_kill_u": -0.5, "min_disagree_for_demote": 2, "min_idle_retrievals_for_demote": 5},
        "entries": {
            SKILL_H_ID: {"name": "H", "type": "skill", "status": "active", "u": -0.82, "disagree_count": 3, "retrieved_count": 11},
            SKILL_R_ID: {"name": "R", "type": "skill", "status": "active", "u": -0.49, "disagree_count": 5, "retrieved_count": 8},
            "loser": {"name": "L", "type": "skill", "status": "quarantined", "u": -1.38, "disagree_count": 3, "retrieved_count": 4},
        },
    }
    s6_eval = [{"task_id": "e1", "retrieval_debug": {"skills_meta": [{"id": SKILL_H_ID}, {"id": SKILL_R_ID}], "mistakes_meta": []}}]
    res = audit_exp3b_historical_ledger(train_rows, ledger_dict, s6_eval)
    bq = res["quarantine_backlog_summary"]
    assert bq["fast_kill_active_count"] == 1
    assert bq["any_eligible_active_count"] == 2
    assert res["global_train_pos_86"]["quarantined_id"] == "loser"
