#!/usr/bin/env python3
"""Offline unit tests for P0-2 AppWorld AST audit, sanitization, validators, override, and metrics."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from p02_aw_core import (
    audit_train_episode,
    check_pii_or_literal_leak,
    classify_api_call,
    classify_transition,
    compute_episode_metrics,
    exact_mcnemar,
    format_overridden_memory,
    parse_code_calls,
    sanitize_code_for_llm,
    scenario_clustered_stats,
    validate_executable_rewrite,
    validate_verification_rewrite,
)


def test_classify_api_calls():
    assert classify_api_call("api_docs", "show_api_doc") == "doc_query"
    assert classify_api_call("supervisor", "show_account_passwords") == "auth_login"
    assert classify_api_call("spotify", "login") == "auth_login"
    assert classify_api_call("supervisor", "complete_task") == "final_submit"
    assert classify_api_call("spotify", "show_song_library") == "read_business"
    assert classify_api_call("file_system", "file_exists") == "read_business"
    assert classify_api_call("venmo", "create_transaction") == "write_state_change"
    assert classify_api_call("simple_note", "delete_note") == "write_state_change"


def test_parse_truncated_prefix_ast_and_regex_fallback():
    long_code = (
        "res = apis.spotify.show_song_library(access_token='tok123', page_index=0, page_limit=20)\n"
        "x = '" + ("a" * 740) + "\napis.spotify.show_song(song_id=12"
    )
    assert len(long_code) >= 800
    parsed = parse_code_calls(long_code, invalid=False, output=None)
    assert parsed["code_truncated"] is True
    assert parsed["ast_parse_mode"] == "truncated_prefix_ast"
    apis = [c["api"] for c in parsed["calls"]]
    assert "spotify.show_song_library" in apis
    assert "spotify.show_song" in apis
    assert any(c["regex_only"] for c in parsed["calls"] if c["api"] == "spotify.show_song")
    assert parsed["output_logged"] is False


def test_sanitize_and_pii_leak_detector():
    src_row = {
        "query": "Find playlist for john.doe@example.org",
        "action_events": [
            {
                "step": 1,
                "invalid": False,
                "code": "apis.spotify.login(username='john.doe@example.org', password='SecretPw!9')",
            },
            {
                "step": 2,
                "invalid": False,
                "code": "apis.supervisor.complete_task(answer='Distant Love')",
            },
        ],
    }
    san = sanitize_code_for_llm(src_row["action_events"][0]["code"])
    assert "SecretPw!9" not in san
    assert "john.doe@example.org" not in san
    assert check_pii_or_literal_leak("Call apis.spotify.login(username=<username>, password=<secret>)", src_row) == []
    assert check_pii_or_literal_leak("Use SecretPw!9 to login", src_row)
    assert check_pii_or_literal_leak("Return Distant Love", src_row)
    assert check_pii_or_literal_leak("Email john.doe@example.org", src_row)


def test_audit_and_validators():
    src_row = {
        "task_id": "t_1",
        "task_idx": 1,
        "correct": True,
        "task_completed": True,
        "steps": 4,
        "query": "List songs",
        "action_events": [
            {"step": 1, "invalid": False, "code": "print(apis.api_docs.show_app_descriptions())"},
            {"step": 2, "invalid": True, "code": "apis.spotify.login(username='u@gmail.com', password='badpw')"},
            {"step": 3, "invalid": False, "code": "r = apis.spotify.show_song_library(page_index=0, page_limit=20)\nprint(r)"},
            {"step": 4, "invalid": False, "code": "apis.supervisor.complete_task(answer='SongTitleHere')"},
        ],
    }
    aud = audit_train_episode(src_row)
    assert aud["output_logged"] is False
    assert "spotify.show_song_library" in aud["valid_non_doc_apis"]
    assert "spotify.login" not in aud["valid_non_doc_apis"]
    assert len(aud["invalid_to_valid_recoveries"]) == 1

    orig = "x" * 200
    # Valid E rewrite
    ok_e, errs_e = validate_executable_rewrite(
        {
            "action": "rewrite",
            "evidence_step_ids": [3],
            "revised_content": ("Use apis.spotify.show_song_library(page_index=0, page_limit=20) " + "with token. " * 12)[:195],
        },
        orig,
        aud,
        src_row,
    )
    assert ok_e, errs_e

    # Hallucinated API rejected in E
    ok_bad, errs_bad = validate_executable_rewrite(
        {
            "action": "rewrite",
            "evidence_step_ids": [3],
            "revised_content": ("Use apis.spotify.fake_method(id=<id>) " + "with token. " * 14)[:195],
        },
        orig,
        aud,
        src_row,
    )
    assert not ok_bad and any("hallucinated" in e for e in errs_bad)

    # Wildcard / pseudo API syntax rejected in E
    ok_wild, errs_wild = validate_executable_rewrite(
        {
            "action": "rewrite",
            "evidence_step_ids": [3],
            "revised_content": ("Use apis.<app>.login(user=user) and apis.spotify.show_song_library(page_index=0) " + "with token. " * 10)[:195],
        },
        orig,
        aud,
        src_row,
    )
    assert not ok_wild and any("wildcard_or_pseudo_api_syntax" in e for e in errs_wild)

    # API call template rejected in V
    ok_vbad, errs_vbad = validate_verification_rewrite(
        {
            "action": "rewrite",
            "evidence_step_ids": [3],
            "revised_content": "Trigger: call apis.spotify.show_song_library() Check: ok Success condition: ok Recovery: retry" + " " * 100,
        },
        orig,
        aud,
        src_row,
    )
    assert not ok_vbad and any("forbidden_api_template_in_V" in e for e in errs_vbad)

    # Valid V rewrite
    v_txt = (
        "Trigger: Before finalizing paginated retrieval. "
        "Check: Confirm no failed call remains and pages are complete. "
        "Success condition: Results verified across steps. "
        "Recovery: Retry after inspecting failure details."
    )
    ok_v, errs_v = validate_verification_rewrite(
        {"action": "rewrite", "evidence_step_ids": [2, 3], "revised_content": v_txt},
        orig,
        aud,
        src_row,
    )
    assert ok_v, errs_v


def test_override_preserves_id_order_and_source_immutability():
    nodes = [
        {"id": "sk_1", "type": "skill", "name": "S1", "content": "orig1"},
        {"id": "sk_2", "type": "skill", "name": "S2", "content": "orig2"},
        {"id": "mk_1", "type": "mistake", "name": "M1", "content": "orig3"},
    ]
    mem, out_ids, mod = format_overridden_memory(nodes, {"sk_2": "new2"})
    assert out_ids == ["sk_1", "sk_2", "mk_1"]
    assert mod == ["sk_2"]
    assert "new2" in mem and "orig1" in mem and "orig3" in mem
    assert nodes[1]["content"] == "orig2"


def test_metrics_unknown_handling_and_paired_stats():
    row_no_out = {
        "task_id": "sc1_1",
        "scenario_id": "sc1",
        "correct": False,
        "task_completed": False,
        "steps": 25,
        "max_steps": 25,
        "action_events": [
            {"step": 1, "invalid": False, "code": "print(apis.api_docs.show_app_descriptions())"},
            {"step": 2, "invalid": False, "code": "r = apis.venmo.create_transaction(amount=5)"},
        ],
    }
    mc = compute_episode_metrics(row_no_out, compact_view=True)
    assert mc["first_confirmed_biz_step"] == "unknown"
    assert mc["n_confirmed_biz_apis"] == "unknown"
    assert mc["biz_by_step5"] is True

    row_with_out = {
        **row_no_out,
        "action_events": [
            {"step": 1, "invalid": False, "code": "print(apis.api_docs.show_app_descriptions())", "output": "ok"},
            {"step": 2, "invalid": False, "code": "r = apis.venmo.create_transaction(amount=5)", "output": '{"id": 1}'},
            {"step": 3, "invalid": False, "code": "print(apis.venmo.show_transactions())", "output": "[]"},
        ],
    }
    mf = compute_episode_metrics(row_with_out, compact_view=False)
    assert mf["first_confirmed_biz_step"] == 2
    assert mf["n_confirmed_biz_apis"] == 2
    assert mf["has_post_write_read"] is True

    w, l, p = exact_mcnemar([1, 1, 0, 0], [0, 0, 0, 1])
    assert (w, l) == (2, 1) and 0.0 < p <= 1.0
    sc = scenario_clustered_stats(
        [{"task_id": "a_1", "scenario_id": "a", "correct": True}, {"task_id": "b_1", "scenario_id": "b", "correct": False}],
        [{"task_id": "a_1", "scenario_id": "a", "correct": False}, {"task_id": "b_1", "scenario_id": "b", "correct": False}],
    )
    assert sc["scenario_wtl"] == "1/1/0"
    assert classify_transition({"correct": False, "task_completed": False}, {"correct": True}) == "unsubmitted->correct"
    assert classify_transition({"correct": True}, {"correct": False, "task_completed": True}) == "correct->wrong_submit"
