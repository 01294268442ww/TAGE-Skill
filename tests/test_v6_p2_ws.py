#!/usr/bin/env python3
"""Offline unit tests for P2 WebShop-100 raw runner and summarizer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, "/root/ww/hyperskill_probes")

from run_v6_p1_alf import AdMemNoisyORLedger
from run_v6_p2_ws import WSAdMemLedger, _pair_cos_from_vecs, retrieve_ws_rb
from summarize_v6_p2_ws import summarize_dir


def test_ws_admem_matches_binary_and_uses_continuous_reward(tmp_path: Path):
    for rew in (0.0, 1.0):
        a_bin = AdMemNoisyORLedger(lr=0.10, q0=0.0)
        a_ws = WSAdMemLedger(lr=0.10, q0=0.0)
        a_bin.ensure_node("s1", 0, "skill", "S1")
        a_ws.ensure_node("s1", 0, "skill", "S1")
        a_bin.entries["s1"]["v"] = 0.55
        a_ws.entries["s1"]["v"] = 0.55
        rb = a_bin.update_episode([("s1", 0.72)], reward=rew, ep_idx=0)
        rw = a_ws.update_episode([("s1", 0.72)], reward=rew, ep_idx=0)
        assert abs(rb["updates"]["s1"]["grad"] - rw["updates"]["s1"]["grad"]) < 1e-4
        assert abs(a_bin.entries["s1"]["v"] - a_ws.entries["s1"]["v"]) < 1e-6

    # Continuous reward: p_pred = 0.5 * 0.8 = 0.40 -> r=0.80 pushes UP, r=0.20 pushes DOWN
    up = WSAdMemLedger(lr=0.10, q0=0.0)
    dn = WSAdMemLedger(lr=0.10, q0=0.0)
    up.ensure_node("x", 0, "skill", "X")
    dn.ensure_node("x", 0, "skill", "X")
    up.entries["x"]["v"] = 0.5
    dn.entries["x"]["v"] = 0.5
    ru = up.update_episode([("x", 0.8)], reward=0.8, ep_idx=0)
    rd = dn.update_episode([("x", 0.8)], reward=0.2, ep_idx=0)
    assert ru["updates"]["x"]["grad"] > 0 and up.entries["x"]["v"] > 0.5
    assert rd["updates"]["x"]["grad"] < 0 and dn.entries["x"]["v"] < 0.5

    # Eviction & save/load round-trip
    ev = WSAdMemLedger(lr=0.25, q0=0.0, evict_thr=0.35, min_evals=5, merge_corate=0.99)
    ev.ensure_node("bad", 0, "skill", "Bad")
    for ep in range(6):
        ev.update_episode([("bad", 0.9)], reward=0.0, ep_idx=ep)
    assert ev.entries["bad"]["status"] == "evicted"
    p = tmp_path / "ws_admem.json"
    ev.save(p)
    reloaded = WSAdMemLedger.load(p)
    assert reloaded.entries["bad"]["status"] == "evicted" and reloaded.episode_count == 6


def test_ws_admem_coreretrieval_merge():
    am = WSAdMemLedger(lr=0.05, q0=0.0, evict_thr=0.05, min_evals=10, merge_corate=0.80, merge_min_rounds=5)
    am.ensure_node("a", 0, "skill", "A")
    am.ensure_node("b", 1, "skill", "B")
    for ep in range(5):
        res = am.update_episode([("a", 0.7), ("b", 0.7)], reward=0.8, ep_idx=ep)
    assert len(am.merge_log) == 1
    statuses = {am.entries["a"]["status"], am.entries["b"]["status"]}
    assert statuses == {"active", "merged"}


def test_ws_rb_retrieve_empty_and_nonempty():
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    r0 = retrieve_ws_rb([], np.zeros((0, 0), dtype=np.float32), q, "rb", "ws_0", 0, top_k=4)
    assert r0.formatted_memory == ""
    items = [
        {"title": "T1", "description": "D1", "content": "C1"},
        {"title": "T2", "description": "D2", "content": "C2"},
    ]
    vecs = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    r1 = retrieve_ws_rb(items, vecs, q, "rb", "ws_1", 1, top_k=2)
    assert "T2" in r1.formatted_memory and r1.formatted_memory.index("T2") < r1.formatted_memory.index("T1")
    pc = _pair_cos_from_vecs([vecs[0], vecs[1]])
    assert pc["n_pairs"] == 1 and abs(pc["mean"]) < 1e-5


def test_summarize_ws_p2_synthetic(tmp_path: Path):
    def write_rows(rel: str, arm: str, rows_r1: list[dict], rows_r2: list[dict]) -> None:
        d = tmp_path / rel
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{arm}__r1.jsonl").write_text("\n".join(json.dumps(r) for r in rows_r1) + "\n", encoding="utf-8")
        (d / f"{arm}__r2.jsonl").write_text("\n".join(json.dumps(r) for r in rows_r2) + "\n", encoding="utf-8")

    def mk(tid: str, ok: bool, rew: float, steps: int = 7, ovh: int = 2) -> dict:
        return {
            "task_id": tid,
            "status": "success",
            "correct": ok,
            "reward": rew,
            "steps": steps,
            "actor_llm_calls": steps,
            "overhead_llm_calls": ovh,
            "actor_total_tokens": 1000,
            "overhead_input_tokens": 200,
            "overhead_output_tokens": 50,
            "pair_cos_mean": 0.55,
            "n_quarantined_ledger": 1,
        }

    write_rows("run1/v6_ws_p2_react", "v6_ws_p2_react", [mk("t1", False, 0.2, 6, 0), mk("t2", True, 1.0, 5, 0)], [mk("t1", False, 0.3, 6, 0), mk("t2", False, 0.4, 7, 0)])
    write_rows("colab_v6_main_pro6000/v6_ws_q3", "v6_ws_q3_raw_tage", [mk("t1", True, 1.0), mk("t2", True, 1.0)], [mk("t1", True, 1.0), mk("t2", False, 0.5)])
    payload, md = summarize_dir("run1", tmp_path)
    assert payload["arms"]["v6_ws_q3_raw_tage"]["sr"] == 75.0
    assert payload["arms"]["v6_ws_p2_react"]["sr"] == 25.0
    c = payload["contrasts"]["v6_ws_q3_raw_tage_vs_v6_ws_p2_react"]
    assert c["n"] == 4 and c["sr_wins"] == 2 and c["sr_losses"] == 0 and c["rew_pos"] == 3
    assert "v6_ws_q3_raw_tage" in md and "Sign-test p" in md
