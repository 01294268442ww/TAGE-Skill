#!/usr/bin/env python3
"""Unit tests for Route B Minimal 2x2 on ALFWorld Exp3B (12 tests)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if not SCRIPTS_DIR.is_dir():
    SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from rb2x2_alf_core import (
    RouteBTageLedger,
    RouteBTageScorer,
    build_evidence_extraction_prompt,
    compute_2x2_interaction,
    filter_extracted_items_by_evidence,
    parse_eval_stages,
    parse_evidence_extraction_json,
)


class _ScriptedTransport:
    """Deterministic fake transport returning scripted raw greedy replies by prompt predicate."""

    def __init__(self, reply_fn: Any):
        self.reply_fn = reply_fn
        self.calls = 0

    def raw_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        user_text = payload["messages"][0]["content"]
        act = self.reply_fn(user_text, payload)
        return {
            "choices": [{"message": {"content": act}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "completion_tokens_details": {"reasoning_tokens": 0}},
        }


def _fmt_prompt(rec: dict[str, Any], nodes: list[dict[str, Any]]) -> str:
    ids = ",".join(str(n["id"]) for n in nodes)
    return f"STEP={rec['step']}|NODES=[{ids}]"


def _parse_act(text: str, _rec: dict[str, Any]) -> str:
    return str(text or "").strip()


def test_01_evidence_prompt_annotations_and_mock_markers() -> None:
    evs = [
        {"step": 1, "command": "put apple 1 in/on microwave 1", "observation": "You put the apple 1 in/on the microwave 1.", "nothing_happens": False, "invalid": False},
        {"step": 2, "command": "heat apple 1 with microwave 1", "observation": "Nothing happens.", "nothing_happens": True, "invalid": True},
        {"step": 3, "command": "take apple 1 from microwave 1", "observation": "You pick up the apple 1 from the microwave 1.", "nothing_happens": False, "invalid": False},
        {"step": 4, "command": "heat apple 1 with microwave 1", "observation": "You heat the apple 1 using the microwave 1.", "nothing_happens": False, "invalid": False},
    ]
    p_ok, tev = build_evidence_extraction_prompt("heat an apple", evs, is_correct=True, score=1.0)
    assert "Extract as JSON" in p_ok and "SUCCESSFUL" in p_ok
    assert "[FAILED]" in p_ok and "[SUCCEEDED]" in p_ok
    assert "recovery" in p_ok.lower() and "put_then_take" in p_ok
    assert tev["failed_step_ids"] == [2]
    assert len(tev["recovery_pairs"]) == 1

    p_fail, _ = build_evidence_extraction_prompt("heat an apple", evs, is_correct=False, score=0.0)
    assert "Extract as JSON" in p_fail and "FAILED" in p_fail


def test_02_filter_demotes_all_failed_skill_and_keeps_embed_text_clean() -> None:
    evs = [
        {"step": 1, "command": "heat apple 1 with microwave 1", "observation": "Nothing happens.", "nothing_happens": True, "invalid": True},
        {"step": 2, "command": "take apple 1 from microwave 1", "observation": "You pick up the apple 1 from the microwave 1.", "nothing_happens": False, "invalid": False},
    ]
    _, tev = build_evidence_extraction_prompt("heat an apple", evs, is_correct=True, score=1.0)
    raw = json.dumps({
        "skills": [
            {"name": "Bad Heat Order", "content": "Heat inside appliance.", "supporting_step_ids": [1]},
            {"name": "Take Item Out", "content": "Take the item before heating.", "supporting_step_ids": [2]},
        ],
        "mistakes": [],
    })
    parsed = parse_evidence_extraction_json(raw)
    assert parsed is not None
    items, stats = filter_extracted_items_by_evidence(parsed, tev, is_correct=True)
    assert stats["evidence_demoted_skills"] == 1
    bad = next(x for x in items if x["name"] == "Bad Heat Order")
    good = next(x for x in items if x["name"] == "Take Item Out")
    assert bad["type"] == "mistake" and bad["id"].startswith("mk_") and bad["metadata"]["demoted_from_skill"] is True
    assert good["type"] == "skill" and good["id"].startswith("sk_")
    assert good["embed_text"] == "Take Item Out. Take the item before heating."
    assert "supporting_step_ids" not in good["content"]
    assert "supporting_step_ids" not in good["embed_text"]


def test_03_route_b_ledger_fixed_half_and_c6_cap() -> None:
    led = RouteBTageLedger(fixed_r_ref=0.5, u_init=0.5, eta_pos=0.5, eta_neg=1.0, delta_idle=0.10)
    q = np.ones(8, dtype=np.float32)
    for ep in range(10):
        res = led.update_episode(["a", "b"], {"a": 1.0, "b": 1.0}, reward=1.0, qvec=q, ep_idx=ep, n_diff_steps=0, n_probed_steps=0)
        assert res["r_ref"] == 0.5
        assert res["anchor_added"] is False
        assert res["n_anchors"] == 0
    assert led.estimate_r_ref(q) == 0.5

    # Verify C6 single-demotion cap stays active when both nodes drop <= -0.5 on same fail ep
    led2 = RouteBTageLedger(fixed_r_ref=0.5, u_init=0.0, eta_pos=0.5, eta_neg=1.0, delta_idle=0.10, fast_kill_u=-0.5)
    r = led2.update_episode(["x", "y"], {"x": 1.0, "y": 1.0}, reward=0.0, qvec=q, ep_idx=0, n_diff_steps=1, n_probed_steps=1)
    assert r["n_quarantined_total"] == 1
    assert r["n_active_total"] == 1


def test_04_repro_gate_reselects_next_valid_diff_step() -> None:
    def reply_fn(prompt: str, _p: dict[str, Any]) -> str:
        if "STEP=1|NODES=[]" in prompt:
            return "alt_1"
        if "STEP=1|NODES=[s1,s2]" in prompt:
            return "alt_1"  # non-reproducing (actual is act_1)
        if "STEP=2|NODES=[]" in prompt:
            return "alt_2"
        if "STEP=2|NODES=[s1,s2]" in prompt:
            return "act_2"  # reproduces!
        if "STEP=2|NODES=[s2]" in prompt:
            return "alt_2"  # dropping s1 flips!
        return "act_2"

    scorer = RouteBTageScorer(_ScriptedTransport(reply_fn), model_id="m", greedy_max_tokens=128)
    recs = [
        {"step": 1, "action": "act_1", "friction": False, "local_failed": False},
        {"step": 2, "action": "act_2", "friction": False, "local_failed": False},
    ]
    diag = scorer.evaluate_episode_disagreements(
        recs, [{"id": "s1"}, {"id": "s2"}], _fmt_prompt, _parse_act, "alfworld", reward=1.0, r_ref=0.5, max_stage2_steps=2
    )
    assert diag["n_nonrepro_diff_steps"] == 1
    assert diag["n_repro_diff_steps"] == 1
    assert diag["probed_step_indices"] == [2]
    assert diag["excl_by_id"]["s1"] == 1.0
    assert diag["excl_by_id"]["s2"] == 0.0


def test_05_zero_reproducing_diff_steps_returns_zero_probed() -> None:
    def reply_fn(prompt: str, _p: dict[str, Any]) -> str:
        return "wrong_pred"

    scorer = RouteBTageScorer(_ScriptedTransport(reply_fn), model_id="m", greedy_max_tokens=128)
    recs = [{"step": 1, "action": "act_1", "friction": False, "local_failed": False}]
    diag = scorer.evaluate_episode_disagreements(
        recs, [{"id": "s1"}], _fmt_prompt, _parse_act, "alfworld", reward=1.0, r_ref=0.5
    )
    assert diag["n_diff_steps"] == 1
    assert diag["n_repro_diff_steps"] == 0
    assert diag["n_probed_steps"] == 0
    assert diag["excl_by_id"] == {}


def test_06_loo_parse_failure_is_not_counted_as_flip() -> None:
    def reply_fn(prompt: str, _p: dict[str, Any]) -> str:
        if "NODES=[]" in prompt:
            return "alt_1"
        if "NODES=[s1,s2]" in prompt:
            return "act_1"
        if "NODES=[s2]" in prompt:
            return ""  # parse failure on LOO for s1!
        return "act_1"

    scorer = RouteBTageScorer(_ScriptedTransport(reply_fn), model_id="m", greedy_max_tokens=128)
    recs = [{"step": 1, "action": "act_1", "friction": False, "local_failed": False}]
    diag = scorer.evaluate_episode_disagreements(
        recs, [{"id": "s1"}, {"id": "s2"}], _fmt_prompt, _parse_act, "alfworld", reward=0.0, r_ref=0.5
    )
    assert diag["parse_fail_loo_count"] == 1
    assert diag["excl_by_id"]["s1"] == 0.0
    assert diag["excl_by_id"]["s2"] == 0.0


def test_07_policy_e_selects_recovery_pair_and_falls_back() -> None:
    evs = [
        {"step": 1, "command": "go to microwave 1", "observation": "Closed.", "nothing_happens": False},
        {"step": 2, "command": "heat potato 1 with microwave 1", "observation": "Nothing happens.", "nothing_happens": True},
        {"step": 3, "command": "heat potato 1 with microwave 1", "observation": "You heat the potato 1 using the microwave 1.", "nothing_happens": False},
    ]

    def reply_fn(prompt: str, _p: dict[str, Any]) -> str:
        if "NODES=[]" in prompt:
            return "empty_alt"
        if "NODES=[h,r]" in prompt:
            if "STEP=1|" in prompt:
                return evs[0]["command"]
            if "STEP=2|" in prompt:
                return evs[1]["command"]
            return evs[2]["command"]
        if "STEP=2|NODES=[r]" in prompt:
            return "open microwave 1"  # h causes fail
        if "STEP=3|NODES=[h]" in prompt:
            return "close microwave 1"  # r causes retry
        if "STEP=2|" in prompt:
            return evs[1]["command"]
        return evs[2]["command"]

    scorer = RouteBTageScorer(_ScriptedTransport(reply_fn), model_id="m", greedy_max_tokens=128)
    recs = [
        {"step": 1, "action": evs[0]["command"], "friction": False, "local_failed": False},
        {"step": 2, "action": evs[1]["command"], "friction": True, "local_failed": True},
        {"step": 3, "action": evs[2]["command"], "friction": False, "local_failed": False},
    ]
    diag = scorer.evaluate_episode_disagreements(
        recs, [{"id": "h"}, {"id": "r"}], _fmt_prompt, _parse_act, "alfworld",
        reward=1.0, r_ref=0.5, max_stage2_steps=2, action_events=evs,
    )
    assert diag["recovery_pair_selected"] is True
    assert diag["probed_step_indices"] == [2, 3]


def test_08_rule_c_vetoes_positive_credit_on_local_failure_but_keeps_recovery() -> None:
    evs = [
        {"step": 1, "command": "heat potato 1 with microwave 1", "observation": "Nothing happens.", "nothing_happens": True},
        {"step": 2, "command": "heat potato 1 with microwave 1", "observation": "You heat the potato 1 using the microwave 1.", "nothing_happens": False},
    ]

    def reply_fn(prompt: str, _p: dict[str, Any]) -> str:
        if "NODES=[]" in prompt:
            return "empty_alt"
        if "NODES=[h,r]" in prompt:
            return evs[0]["command"]
        if "STEP=1|NODES=[r]" in prompt:
            return "open microwave 1"  # h flips failed step
        if "STEP=2|NODES=[h]" in prompt:
            return "close microwave 1"  # r flips recovery step
        return evs[0]["command"]

    scorer = RouteBTageScorer(_ScriptedTransport(reply_fn), model_id="m", greedy_max_tokens=128)
    recs = [
        {"step": 1, "action": evs[0]["command"], "friction": True, "local_failed": True},
        {"step": 2, "action": evs[1]["command"], "friction": False, "local_failed": False},
    ]
    diag = scorer.evaluate_episode_disagreements(
        recs, [{"id": "h"}, {"id": "r"}], _fmt_prompt, _parse_act, "alfworld",
        reward=1.0, r_ref=0.5, max_stage2_steps=2, action_events=evs,
    )
    assert diag["vetoed_fail_flips"] == 1
    assert diag["excl_by_id"]["h"] == 0.0
    assert diag["excl_by_id"]["r"] == 1.0


def test_09_failed_episode_still_penalizes_local_failure_flip() -> None:
    def reply_fn(prompt: str, _p: dict[str, Any]) -> str:
        if "NODES=[]" in prompt:
            return "empty_alt"
        if "NODES=[h]" in prompt:
            return "heat potato 1 with microwave 1"
        return "open microwave 1"

    scorer = RouteBTageScorer(_ScriptedTransport(reply_fn), model_id="m", greedy_max_tokens=128)
    recs = [{"step": 1, "action": "heat potato 1 with microwave 1", "friction": True, "local_failed": True}]
    diag = scorer.evaluate_episode_disagreements(
        recs, [{"id": "h"}], _fmt_prompt, _parse_act, "alfworld", reward=0.0, r_ref=0.5
    )
    assert diag["vetoed_fail_flips"] == 0
    assert diag["excl_by_id"]["h"] == 1.0
    led = RouteBTageLedger(fixed_r_ref=0.5)
    res = led.update_episode(["h"], diag["excl_by_id"], reward=0.0, qvec=None, ep_idx=0, n_diff_steps=1, n_probed_steps=1)
    assert math.isclose(res["updates"]["h"]["du"], -0.5, abs_tol=1e-6)


def test_10_scorer_max_tokens_aligned_with_actor() -> None:
    scorer = RouteBTageScorer(_ScriptedTransport(lambda *_: "look"), model_id="m", greedy_max_tokens=128)
    assert scorer.greedy_max_tokens == 128
    assert scorer.requested_mode == "blackbox"


def test_11_compute_2x2_interaction_cases_a_to_e() -> None:
    assert compute_2x2_interaction(0.75, 0.89, 0.86, 0.97)["case"] == "Case_A_BothIndependentValue"
    assert compute_2x2_interaction(0.75, 0.94, 0.78, 0.94)["case"] == "Case_B_WriteDominant"
    assert compute_2x2_interaction(0.75, 0.81, 0.92, 0.94)["case"] == "Case_C_GovDominant"
    d = compute_2x2_interaction(0.75, 0.81, 0.81, 0.97)
    assert d["case"] == "Case_D_StrongPositiveInteraction"
    assert math.isclose(d["interaction"], 0.10, abs_tol=1e-6)
    assert compute_2x2_interaction(0.75, 0.89, 0.89, 0.86)["case"] == "Case_E_Interference"


def test_12_parse_eval_stages() -> None:
    assert parse_eval_stages("4,5,6") == (4, 5, 6)
    assert parse_eval_stages("6, 4, 5, 4") == (4, 5, 6)
    assert parse_eval_stages("1,2,3,4,5,6") == (1, 2, 3, 4, 5, 6)
