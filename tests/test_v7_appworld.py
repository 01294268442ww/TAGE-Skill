#!/usr/bin/env python3
"""Offline unit + real IsolatedAppWorld mock + resume tests for Phase 1 AppWorld (0 API calls)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("APPWORLD_ROOT", "/root/ww/appworld_data")
sys.path.insert(0, "/root/ww/hyperskill_probes")
sys.path.insert(0, "/root/ww/skill_evolution")

from tage_core import actions_equal, format_action_json

PY_BIN = "/root/ww/envs/appworld_env/bin/python"
RUNNER = "/root/ww/hyperskill_probes/run_v7_appworld.py"
SUMMARIZER = "/root/ww/hyperskill_probes/summarize_v7_appworld.py"


def test_appworld_api_signature_and_actions_equal() -> None:
    c1 = "x = apis.spotify.search_songs(query='Rock', limit=5)\nprint(x)"
    c2 = "# same call with renamed var and kw order\nres = apis.spotify.search_songs(limit=5, query='rock')\nprint('ok', res)"
    c3 = "res = apis.spotify.search_songs(query='jazz', limit=5)\nprint(res)"
    c4 = "print(apis.gmail.search_threads(query='rock'))"
    bad1 = "apis.spotify.search_songs(query='x'\n# broken"
    bad2 = "apis.spotify.search_songs(query='y'"
    bad3 = "apis.gmail.search_threads("

    assert actions_equal(c1, c2, "appworld"), "Expected equivalent API calls with renamed vars & kw order"
    assert not actions_equal(c1, c3, "appworld"), "Expected different literal query to disagree"
    assert not actions_equal(c1, c4, "appworld"), "Expected different API endpoints to disagree"
    assert actions_equal(bad1, bad2, "appworld"), "Expected syntax-error fallback to match same API call"
    assert not actions_equal(bad1, bad3, "appworld"), "Expected syntax-error fallback to distinguish APIs"

    js = format_action_json(c1, "appworld")
    assert json.loads(js)["code"] == c1
    print("[PASS] AppWorld AST/API-signature actions_equal & format_action_json")


def test_appworld_mock_and_resume_end_to_end() -> None:
    tag = "_tmp_test_v7_aw_offline"
    run_dir = Path("/root/ww/hyperskill_probes/runs") / tag
    if run_dir.exists():
        shutil.rmtree(run_dir)
    env = dict(os.environ, APPWORLD_ROOT="/root/ww/appworld_data")
    workers = [
        ("v7_aw_base", "v7_aw_base", False),
        ("v7_aw_openloop", "v7_aw_q3_openloop_prune", True),
        ("v7_aw_tage", "v7_aw_q3_tage", True),
        ("v7_aw_mode_b", "v7_aw_q3_tage_mode_b", True),
    ]
    try:
        for wk, arm, is_mem in workers:
            base_cmd = [
                PY_BIN, RUNNER, "--worker", wk, "--split", "smoke4",
                "--run-tag", tag, "--transport", "mock", "--max-steps", "3", "--max-tokens", "256",
            ]
            subprocess.run(base_cmd + ["--stop-after", "2"], check=True, env=env)
            subprocess.run(base_cmd, check=True, env=env)
            rows = [json.loads(l) for l in (run_dir / wk / f"{arm}__r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            assert len(rows) == 3, f"{wk}: expected 3 rows, got {len(rows)}"
            assert all(r["steps"] > 0 and r["actor_llm_calls"] > 0 and r["total_llm_calls"] >= r["actor_llm_calls"] for r in rows)
            if is_mem:
                led = json.loads((run_dir / wk / "tage_ledger.json").read_text(encoding="utf-8"))
                st = json.loads((run_dir / wk / "flat_store/flat_store.json").read_text(encoding="utf-8"))
                assert led["episode_count"] == 3 and st["episode_count"] == 3
                assert not (run_dir / wk / "aw_worlds").exists(), f"{wk}: aw_worlds not cleaned up"
            print(f"[PASS] {wk} mock+resume: rows=3 last_mode={rows[-1]['tage_mode']} steps={rows[-1]['steps']} calls={rows[-1]['total_llm_calls']}")

        subprocess.run([PY_BIN, SUMMARIZER, "--run-tag", tag], check=True, env=env)
        summary_md = (run_dir / "v7_appworld_summary.md").read_text(encoding="utf-8")
        assert "TGC (SR)" in summary_md and "SGC" in summary_md and "#Steps" in summary_md and "#Calls" in summary_md
        print("[PASS] summarize_v7_appworld.py output verified")
    finally:
        if run_dir.exists():
            shutil.rmtree(run_dir)


if __name__ == "__main__":
    test_appworld_api_signature_and_actions_equal()
    test_appworld_mock_and_resume_end_to_end()
    print("ALL V7 APPWORLD OFFLINE TESTS PASSED")
