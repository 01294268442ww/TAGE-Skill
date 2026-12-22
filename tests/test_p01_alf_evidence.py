#!/usr/bin/env python3
"""Offline unit tests for P0-1 ALFWorld Evidence-Grounded Skill Extraction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, "/root/ww/hyperskill_probes")

from analyze_p01_alf import build_report, exact_mcnemar_p
from p01_alf_evidence_core import (
    analyze_state_change_episode,
    apply_content_override,
    extract_trajectory_evidence,
    validate_audit_record,
)


def _sample_heat_recovery_events() -> list[dict]:
    return [
        {"step": 1, "command": "go to countertop 1", "observation": "You arrive at loc 11. On the countertop 1, you see a apple 1.", "invalid": False, "nothing_happens": False},
        {"step": 2, "command": "take apple 1 from countertop 1", "observation": "You pick up the apple 1 from the countertop 1.", "invalid": False, "nothing_happens": False},
        {"step": 3, "command": "go to microwave 1", "observation": "You arrive at loc 16. The microwave 1 is closed.", "invalid": False, "nothing_happens": False},
        {"step": 4, "command": "open microwave 1", "observation": "You open the microwave 1. The microwave 1 is open.", "invalid": False, "nothing_happens": False},
        {"step": 5, "command": "put apple 1 in/on microwave 1", "observation": "You put the apple 1 in/on the microwave 1.", "invalid": False, "nothing_happens": False},
        {"step": 6, "command": "close microwave 1", "observation": "You close the microwave 1.", "invalid": False, "nothing_happens": False},
        {"step": 7, "command": "heat apple 1 with microwave 1", "observation": "Nothing happens.", "invalid": True, "nothing_happens": True},
        {"step": 8, "command": "open microwave 1", "observation": "You open the microwave 1. The microwave 1 is open.", "invalid": False, "nothing_happens": False},
        {"step": 9, "command": "take apple 1 from microwave 1", "observation": "You pick up the apple 1 from the microwave 1.", "invalid": False, "nothing_happens": False},
        {"step": 10, "command": "close microwave 1", "observation": "You close the microwave 1.", "invalid": False, "nothing_happens": False},
        {"step": 11, "command": "heat apple 1 with microwave 1", "observation": "You heat the apple 1 using the microwave 1.", "invalid": False, "nothing_happens": False},
    ]


def test_extract_trajectory_evidence_and_recovery():
    evs = _sample_heat_recovery_events()
    tev = extract_trajectory_evidence(evs)
    assert tev["n_steps"] == 11
    assert tev["failed_step_ids"] == [7]
    assert len(tev["recovery_pairs"]) == 1
    rp = tev["recovery_pairs"][0]
    assert rp["failed_step_id"] == 7 and rp["succeeded_step_id"] == 11
    assert rp["state_diff"]["held_item"] == [None, "apple 1"]
    assert any(c["kind"] == "put_then_take" and c["step_ids"] == [5, 9] for c in tev["undone_sequences"])


def test_validate_audit_record_revision_gate():
    tev = extract_trajectory_evidence(_sample_heat_recovery_events())
    node = {"id": "sk_test", "name": "Test", "type": "skill", "source_task_id": "t1", "source_correct": True, "content": "orig text"}

    # Invalid step IDs alone must NOT authorize revision
    r_bad = validate_audit_record(
        {"evidence_status": "contradicted", "contradicting_step_ids": [999], "revised_content": "new text"},
        node, tev, "fam", True,
    )
    assert not r_bad["is_revised"] and r_bad["revised_content"] == "orig text" and r_bad["invalid_step_ids_dropped"] == [999]

    # Supported must retain original verbatim
    r_sup = validate_audit_record(
        {"evidence_status": "supported", "supporting_step_ids": [11], "contradicting_step_ids": [7], "revised_content": "different"},
        node, tev, "fam", True,
    )
    assert not r_sup["is_revised"] and r_sup["revised_content"] == "orig text"

    # Contradicted with valid step ID -> revised
    r_ok = validate_audit_record(
        {"evidence_status": "contradicted", "contradicting_step_ids": [7], "recovery_step_ids": [8, 9, 10, 11], "recovery_misattributed": True, "revised_content": "Hold item before heating."},
        node, tev, "fam", True,
    )
    assert r_ok["is_revised"] and r_ok["revised_content"] == "Hold item before heating."


def test_apply_content_override_preserves_ids_and_order():
    sk = [{"id": "sk_1", "name": "A", "type": "skill", "content": "old A"}, {"id": "sk_2", "name": "B", "type": "skill", "content": "old B"}]
    mk = [{"id": "mk_1", "name": "M", "type": "mistake", "content": "old M"}]
    ov_sk, ov_mk, ov_ids, ov_pos = apply_content_override(sk, mk, {"sk_2": "new B", "mk_1": "new M"})
    assert [x["id"] for x in ov_sk] == ["sk_1", "sk_2"]
    assert [x["id"] for x in ov_mk] == ["mk_1"]
    assert ov_sk[0]["content"] == "old A" and ov_sk[1]["content"] == "new B" and ov_mk[0]["content"] == "new M"
    assert sk[1]["content"] == "old B"  # original untouched!
    assert ov_ids == ["sk_2", "mk_1"] and ov_pos == [1, 2]


def test_analyze_state_change_4_categories():
    evs = _sample_heat_recovery_events()
    ok_row = {"eval_family": "pick_heat_then_place_in_recep", "correct": True, "action_events": evs}
    a1 = analyze_state_change_episode(ok_row, ["sk_2"])
    assert a1["category"] == "local_ok_task_ok" and a1["executed_in_valid_state"] and a1["recovered_after_failure"] and a1["first_valid_step"] == 11

    dn_row = {"eval_family": "pick_heat_then_place_in_recep", "correct": False, "action_events": evs}
    a2 = analyze_state_change_episode(dn_row, ["sk_2"])
    assert a2["category"] == "local_ok_task_failed" and a2["succeeded_then_failed_downstream"]

    fail_row = {"eval_family": "pick_heat_then_place_in_recep", "correct": False, "action_events": evs[:7]}
    a3 = analyze_state_change_episode(fail_row, ["sk_2"])
    assert a3["category"] == "complied_env_failed" and not a3["explicit_success"]

    no_att = {"eval_family": "pick_heat_then_place_in_recep", "correct": False, "action_events": evs[:3]}
    a4 = analyze_state_change_episode(no_att, ["sk_2"])
    assert a4["category"] == "injected_no_comply"


def test_build_report_invariance_and_mcnemar(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    run = tmp_path / "run"
    (run / "p01_g1_placebo").mkdir(parents=True)
    (run / "p01_g2_evidence").mkdir(parents=True)

    (run / "evidence_audit_all172.json").write_text(json.dumps([{"skill_id": "sk_x", "skill_name": "X", "source_family": "pick_heat_then_place_in_recep"}]), encoding="utf-8")
    (run / "override_map_g1.json").write_text(json.dumps({"sk_x": "g1"}), encoding="utf-8")
    (run / "override_map_g2.json").write_text(json.dumps({"sk_x": "g2"}), encoding="utf-8")
    (run / "rewrite_manifest.json").write_text(json.dumps({
        "src_exp3b_dir": str(src), "override_g1_sha256": "a" * 64, "override_g2_sha256": "b" * 64,
        "n_total_audited": 1, "n_active_audited": 1, "n_revised_total": 1, "n_revised_active": 1,
        "n_recovery_misattributed_total": 1, "n_recovery_misattributed_active": 1, "n_placebo_fidelity_flagged": 0,
        "status_all": {"contradicted": 1}, "status_active": {"contradicted": 1},
        "by_family": {"pick_heat_then_place_in_recep": {"total": 1, "revised": 1, "active": 1, "active_revised": 1}},
        "overhead_stats": {"calls": 3, "input_tokens": 100, "output_tokens": 50}, "parse_failures": 0,
        "length_summary": {"total_orig_chars": 10, "total_g1_chars": 11, "total_g2_chars": 12, "total_orig_toks_est": 3, "total_g1_toks_est": 3, "total_g2_toks_est": 3,
                           "per_node": [{"skill_id": "sk_x", "orig_chars": 10, "g1_chars": 11, "g2_chars": 12, "len_diff_pct": -8.3}]},
    }), encoding="utf-8")

    def mk(tid: str, ok: bool, sks: list[str]) -> dict:
        return {
            "task_id": tid, "eval_family": "pick_heat_then_place_in_recep", "correct": ok, "steps": 10,
            "actor_llm_calls": 10, "actor_total_tokens": 500, "action_events": _sample_heat_recovery_events() if ok else _sample_heat_recovery_events()[:7],
            "retrieval_debug": {"skills_meta": [{"id": s} for s in sks], "mistakes_meta": [], "memory_chars": 50},
            "orig_skills_ids": sks, "orig_mistakes_ids": [], "memory_chars_used": 50,
        }

    (src / "eval_after_stage6__exp3b_mode_b.jsonl").write_text("\n".join([json.dumps(mk("t1", False, ["sk_x"])), json.dumps(mk("t2", False, ["sk_y"]))]) + "\n", encoding="utf-8")
    (run / "p01_g1_placebo" / "p01_g1_placebo__r1.jsonl").write_text("\n".join([json.dumps(mk("t1", False, ["sk_x"])), json.dumps(mk("t2", False, ["sk_y"]))]) + "\n", encoding="utf-8")
    (run / "p01_g2_evidence" / "p01_g2_evidence__r1.jsonl").write_text("\n".join([json.dumps(mk("t1", True, ["sk_x"])), json.dumps(mk("t2", False, ["sk_y"]))]) + "\n", encoding="utf-8")

    payload, md = build_report("run", tmp_path, src, smoke=True)
    assert payload["coverage"]["covered_tasks"] == 1 and payload["coverage"]["covered_slots"] == 1
    assert payload["paired"]["covered"]["G2_vs_G0"]["wins"] == 1
    assert payload["paired"]["uncovered"]["G2_vs_G0"]["ties"] == 1
    assert abs(exact_mcnemar_p(1, 0) - 1.0) < 1e-9
    assert "P0-1 ALFWorld Evidence-Grounded" in md
