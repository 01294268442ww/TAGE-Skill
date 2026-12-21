#!/usr/bin/env python3
"""Offline unit tests for P2 Experiment 3B split, immutability, and BWT/Forgetting math."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, "/root/ww/hyperskill_probes")

from run_v6_p2_exp3b import EXP3B_STAGES, _set_store_writeable, build_exp3b_split, state_hash
from summarize_v6_p2_exp3b import compute_transfer_metrics, summarize_dir


def _make_synthetic_alf134() -> list[dict]:
    counts = {
        "pick_and_place_simple": 24,
        "look_at_obj_in_light": 18,
        "pick_clean_then_place_in_recep": 31,
        "pick_heat_then_place_in_recep": 23,
        "pick_cool_then_place_in_recep": 21,
        "pick_two_obj_and_place": 17,
    }
    tasks = []
    idx = 0
    for fam in EXP3B_STAGES:
        for _ in range(counts[fam]):
            tasks.append({"task_id": f"alf_{idx}", "task_idx": idx, "family": fam, "instruction": f"do {fam}"})
            idx += 1
    assert len(tasks) == 134
    return tasks


def test_build_exp3b_split_deterministic_zero_leak():
    raw = _make_synthetic_alf134()
    tr1, ev1, sha1 = build_exp3b_split(raw, eval_per_family=6, split_seed=2026)
    tr2, ev2, sha2 = build_exp3b_split(list(reversed(raw)), eval_per_family=6, split_seed=2026)
    assert sha1 == sha2
    assert [t["task_id"] for t in ev1] == [t["task_id"] for t in ev2]
    assert len(ev1) == 36
    assert sum(len(v) for v in tr1.values()) == 98
    assert set(t["task_id"] for t in ev1).isdisjoint(t["task_id"] for v in tr1.values() for t in v)
    for fam in EXP3B_STAGES:
        assert sum(1 for t in ev1 if t["family"] == fam) == 6
    assert len(tr1["pick_and_place_simple"]) == 18
    assert len(tr1["look_at_obj_in_light"]) == 12
    assert len(tr1["pick_clean_then_place_in_recep"]) == 25
    assert len(tr1["pick_heat_then_place_in_recep"]) == 17
    assert len(tr1["pick_cool_then_place_in_recep"]) == 15
    assert len(tr1["pick_two_obj_and_place"]) == 11


def test_store_writeable_toggle_and_state_hash(tmp_path: Path):
    fs_dir = tmp_path / "flat_store"
    fs_dir.mkdir(parents=True)
    (fs_dir / "flat_store.json").write_text('{"nodes": []}', encoding="utf-8")
    np.savez_compressed(fs_dir / "flat_vecs.npz", vecs=np.ones((2, 4), dtype=np.float32))
    (tmp_path / "tage_ledger.json").write_text('{"entries": {}}', encoding="utf-8")

    class DummyStore:
        def __init__(self) -> None:
            self.vecs = np.ones((2, 4), dtype=np.float32)

    st = DummyStore()
    h1 = state_hash(tmp_path, "tage")
    _set_store_writeable(st, False)
    assert not st.vecs.flags.writeable
    _set_store_writeable(st, True)
    assert st.vecs.flags.writeable
    assert state_hash(tmp_path, "tage") == h1

    (tmp_path / "tage_ledger.json").write_text('{"entries": {"a": 1}}', encoding="utf-8")
    assert state_hash(tmp_path, "tage") != h1


def test_transfer_metrics_exact_math():
    # K=3 hand-checked matrix
    mat = [
        [0.8, 0.2, 0.1],  # after S1
        [0.7, 0.9, 0.4],  # after S2
        [0.5, 1.0, 0.6],  # after S3
    ]
    react = [0.5, 0.2, 0.2]
    m = compute_transfer_metrics(mat, react)
    # Forgetting: i=0 -> max(0.8, 0.7)-0.5=0.3; i=1 -> max(0.9)-1.0 -> 0.0 -> mean = 0.15 = 15.0 pp
    # BWT: i=0 -> 0.5-0.8=-0.3; i=1 -> 1.0-0.9=+0.1 -> mean = -0.10 = -10.0 pp
    # FWT: j=1 -> 0.2-0.2=0.0; j=2 -> 0.4-0.2=+0.2 -> mean = +0.10 = +10.0 pp
    assert abs(m["final_avg_pct"] - 70.0) < 1e-4
    assert abs(m["forgetting_pp"] - 15.0) < 1e-4
    assert abs(m["bwt_pp"] - (-10.0)) < 1e-4
    assert abs(m["fwt_pp"] - 10.0) < 1e-4


def test_summarize_exp3b_synthetic(tmp_path: Path):
    run = tmp_path / "exp3b_demo"
    sha = "abc123"
    # ReAct eval (6 tasks, 1 per family)
    rdir = run / "exp3b_react"
    rdir.mkdir(parents=True)
    (rdir / "split_manifest.json").write_text(json.dumps({"split_sha256": sha}), encoding="utf-8")
    react_hits = [True, False, False, False, False, False]
    rrows = [
        {"task_id": f"e{i}", "status": "success", "correct": ok, "eval_family": fam, "steps": 10, "actor_llm_calls": 10, "total_tokens": 500}
        for i, (fam, ok) in enumerate(zip(EXP3B_STAGES, react_hits))
    ]
    (rdir / "eval_react__r1.jsonl").write_text("\n".join(json.dumps(r) for r in rrows) + "\n", encoding="utf-8")

    # TAGE hits: S1..S6 all True except S6 loses e0 (1 neg transfer) and gains e1, e2, e3 (3 pos transfer)
    tdir = run / "exp3b_tage"
    tdir.mkdir(parents=True)
    (tdir / "split_manifest.json").write_text(json.dumps({"split_sha256": sha}), encoding="utf-8")
    for s in range(1, 7):
        trow = {"task_id": f"t{s}", "status": "success", "correct": True, "steps": 8, "total_llm_calls": 12, "total_tokens": 700}
        (tdir / f"train_stage{s}__exp3b_tage.jsonl").write_text(json.dumps(trow) + "\n", encoding="utf-8")
        hits = [s < 6, True, True, True, False, False]
        erows = [
            {
                "task_id": f"e{i}", "status": "success", "correct": ok, "eval_family": fam,
                "steps": 9, "actor_llm_calls": 9, "total_tokens": 400, "pair_cos_mean": 0.55,
                "n_active_ledger": s, "n_quarantined_ledger": 1,
            }
            for i, (fam, ok) in enumerate(zip(EXP3B_STAGES, hits))
        ]
        (tdir / f"eval_after_stage{s}__exp3b_tage.jsonl").write_text("\n".join(json.dumps(r) for r in erows) + "\n", encoding="utf-8")

    payload, md = summarize_dir("exp3b_demo", tmp_path)
    st = payload["arms"]["exp3b_tage"]
    assert abs(st["final_avg_pct"] - 50.0) < 1e-2
    assert abs(st["pos_transfer_s6_pct"] - 50.0) < 1e-2  # 3/6
    assert abs(st["neg_transfer_s6_pct"] - (100.0 / 6.0)) < 1e-2  # 1/6
    assert abs(st["forgetting_pp"] - 20.0) < 1e-2  # 1/5 dropped from 1->0
    assert abs(st["bwt_pp"] - (-20.0)) < 1e-2
    assert "Transfer Matrix" in md and "exp3b_tage" in md
