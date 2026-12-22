#!/usr/bin/env python3
"""Offline unit tests for P1-1 ALFWorld Error-Inducing vs Recovery Skill Intervention."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from p11_alf_core import (
    NEUTRAL_H_CONTENT,
    NEUTRAL_H_NAME,
    SKILL_H_ID,
    SKILL_H_NAME,
    SKILL_H_ORIG_LEN,
    SKILL_R_ID,
    UNTOUCHED_OTHER_G2_IDS,
    apply_p11_override,
    build_2x2_override_maps,
    check_neutral_text_hygiene,
    compute_factorial_effects,
    parse_heat_episode_strict,
)


def test_neutral_placeholder_hygiene_and_exact_length():
    assert len(NEUTRAL_H_NAME) == len(SKILL_H_NAME)
    assert len(NEUTRAL_H_CONTENT) == SKILL_H_ORIG_LEN
    assert check_neutral_text_hygiene(NEUTRAL_H_NAME, NEUTRAL_H_CONTENT) == []
    assert check_neutral_text_hygiene("Bad", "Always hold the item and heat it.")


def test_2x2_override_isolation_and_order_preservation():
    maps = build_2x2_override_maps("Revised R guidance text.")
    assert maps["A"] == {}
    assert set(maps["B"].keys()) == {SKILL_R_ID}
    assert set(maps["C"].keys()) == {SKILL_H_ID}
    assert set(maps["D"].keys()) == {SKILL_H_ID, SKILL_R_ID}
    for bad in UNTOUCHED_OTHER_G2_IDS:
        for grp in ("A", "B", "C", "D"):
            assert bad not in maps[grp]

    sk = [
        {"id": SKILL_R_ID, "type": "skill", "name": "Clear Appliance Before Use", "content": "origR"},
        {"id": SKILL_H_ID, "type": "skill", "name": SKILL_H_NAME, "content": "origH"},
        {"id": "sk_a39ad75b7ce0", "type": "skill", "name": "Other", "content": "origO"},
    ]
    mk = [{"id": "mk_1", "type": "mistake", "name": "M1", "content": "origM"}]

    # Group D neutralizes H display title & content, revises ONLY R, keeps IDs & order intact.
    ov_sk, ov_mk, ov_ids, ov_pos = apply_p11_override(sk, mk, maps["D"])
    assert [n["id"] for n in ov_sk] == [SKILL_R_ID, SKILL_H_ID, "sk_a39ad75b7ce0"]
    assert [n["id"] for n in ov_mk] == ["mk_1"]
    assert ov_ids == [SKILL_R_ID, SKILL_H_ID]
    assert ov_pos == [0, 1]
    assert ov_sk[0]["content"] == "Revised R guidance text."
    assert ov_sk[1]["name"] == NEUTRAL_H_NAME
    assert ov_sk[1]["content"] == NEUTRAL_H_CONTENT
    assert ov_sk[2]["content"] == "origO"
    assert sk[1]["name"] == SKILL_H_NAME  # Source dict unmutated

    # Negative-control simulation (no Skill H in Top-8): A==C and B==D.
    neg_sk = [sk[0], sk[2]]
    a_sk, a_mk, _, _ = apply_p11_override(neg_sk, mk, maps["A"])
    c_sk, c_mk, _, _ = apply_p11_override(neg_sk, mk, maps["C"])
    b_sk, b_mk, _, _ = apply_p11_override(neg_sk, mk, maps["B"])
    d_sk, d_mk, _, _ = apply_p11_override(neg_sk, mk, maps["D"])
    assert a_sk == c_sk and a_mk == c_mk
    assert b_sk == d_sk and b_mk == d_mk


def test_strict_heat_same_item_recovery():
    events = [
        {"step": 1, "command": "take apple 1 from countertop 1", "observation": "You pick up the apple 1 from the countertop 1."},
        {"step": 2, "command": "go to microwave 1", "observation": "You arrive at loc 16. The microwave 1 is closed."},
        {"step": 3, "command": "open microwave 1", "observation": "You open the microwave 1. The microwave 1 is open. In it, you see a egg 1."},
        {"step": 4, "command": "take egg 1 from microwave 1", "observation": "Nothing happens."},
        {"step": 5, "command": "put apple 1 in/on microwave 1", "observation": "You put the apple 1 in/on the microwave 1."},
        {"step": 6, "command": "close microwave 1", "observation": "You close the microwave 1."},
        {"step": 7, "command": "heat apple 1 with microwave 1", "observation": "Nothing happens."},
        {"step": 8, "command": "open microwave 1", "observation": "You open the microwave 1. The microwave 1 is open. In it, you see a apple 1, and a egg 1."},
        {"step": 9, "command": "take apple 1 from microwave 1", "observation": "You pick up the apple 1 from the microwave 1."},
        {"step": 10, "command": "heat apple 1 with microwave 1", "observation": "You heat the apple 1 using the microwave 1."},
    ]
    st = parse_heat_episode_strict(events, correct=True)
    assert st["heat_attempted"] is True
    assert st["first_heat_step"] == 7
    assert st["first_heat_item"] == "apple 1"
    assert st["placed_in_appliance_before_first_heat"] is True
    assert st["first_attempt_valid_state"] is False
    assert st["first_attempt_success"] is False
    assert st["first_attempt_failed"] is True
    assert st["same_item_recovered"] is True
    assert st["recovery_steps_delta"] == 3
    assert st["recovery_pattern_open_take_retry"] is True
    assert st["attempted_clear_unrelated_item"] is True
    assert st["explicit_heat_success"] is True
    assert st["heat_category"] == "recovered_same_item_task_ok"


def test_strict_heat_rejects_different_object_recovery_pairing():
    events = [
        {"step": 1, "command": "heat apple 1 with microwave 1", "observation": "Nothing happens."},
        {"step": 2, "command": "take mug 1 from countertop 1", "observation": "You pick up the mug 1 from the countertop 1."},
        {"step": 3, "command": "heat mug 1 with microwave 1", "observation": "You heat the mug 1 using the microwave 1."},
    ]
    st = parse_heat_episode_strict(events, correct=False)
    assert st["first_heat_item"] == "apple 1"
    assert st["first_attempt_failed"] is True
    # MUST NOT pair apple 1 failure with mug 1 success!
    assert st["same_item_recovered"] is False
    assert st["recovery_step"] is None
    assert st["explicit_heat_success"] is True
    assert st["heat_category"] == "first_try_fail_unrecovered"


def test_strict_heat_rejects_empty_or_unconfirmed_observation():
    events = [
        {"step": 1, "command": "take apple 1 from table 1", "observation": "You pick up the apple 1 from the table 1."},
        {"step": 2, "command": "heat apple 1 with microwave 1", "observation": ""},
        {"step": 3, "command": "heat apple 1 with microwave 1", "observation": "Okay."},
    ]
    st = parse_heat_episode_strict(events, correct=False)
    assert st["heat_attempted"] is True
    assert st["first_attempt_success"] is False
    assert st["explicit_heat_success"] is False
    assert st["same_item_recovered"] is False


def test_factorial_effects_math_task_level():
    # Pure additive test: H removal adds +0.4, R revision adds +0.2, interaction 0.
    task_means = {
        f"t{i}": {"A": 0.0, "B": 0.2, "C": 0.4, "D": 0.6}
        for i in range(5)
    }
    fe = compute_factorial_effects(task_means)
    assert fe["n_tasks"] == 5
    assert fe["Effect_remove_H"]["mean"] == 0.4
    assert fe["Effect_revise_R"]["mean"] == 0.2
    assert fe["Interaction"]["mean"] == 0.0
    assert fe["Effect_remove_H"]["pos_tie_neg"] == "5/0/0"
    assert abs(fe["Effect_remove_H"]["exact_sign_p"] - 0.0625) < 1e-4
