#!/usr/bin/env python3
"""Offline unit & mock smoke tests for run_v6_p1_alf.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, "/root/ww/hyperskill_probes")

from run_v6_p1_alf import (
    AdMemNoisyORLedger,
    P1TageLedger,
    P1TageScorer,
    order_tasks,
    parse_rb_items,
)
from tage_core import TageMockTransport


def test_order_tasks_deterministic_and_permuted():
    tasks = [{"task_id": f"t{i}"} for i in range(20)]
    o0, h0 = order_tasks(tasks, 0)
    o42a, h42a = order_tasks(tasks, 42)
    o42b, h42b = order_tasks(tasks, 42)
    o123, h123 = order_tasks(tasks, 123)
    assert [t["task_id"] for t in o0] == [f"t{i}" for i in range(20)]
    assert h42a == h42b and [t["task_id"] for t in o42a] == [t["task_id"] for t in o42b]
    assert h42a != h0 and h123 != h0 and h42a != h123


def test_parse_rb_items():
    raw = (
        "# Memory Item 1\n"
        "## Title Check Microwave\n"
        "## Description Use when heating an object.\n"
        "## Content Always open and inspect microwave before heating.\n"
        "# Memory Item 2\n"
        "## Title Check Lamp\n"
        "## Description Use for look tasks.\n"
        "## Content Find desklamp before examining held item.\n"
    )
    items = parse_rb_items(raw, max_items=3)
    assert len(items) == 2
    assert items[0]["title"] == "Check Microwave"
    assert "desklamp" in items[1]["content"].lower()


def test_p1_ledger_no_asym_global_decay_and_no_cap(tmp_path: Path):
    qv = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    # Symmetric eta_neg == eta_pos
    led_sym = P1TageLedger(eta_pos=0.5, eta_neg=0.5, u_init=0.5, c8_diff_threshold=0.0)
    led_sym.ensure_node("a", 0, "skill", "A")
    res_s = led_sym.update_episode(["a"], {"a": 1.0}, reward=0.0, qvec=qv, ep_idx=0, n_diff_steps=1, n_probed_steps=1)
    assert abs(res_s["updates"]["a"]["du"] - (-0.5 * 1.0 * 0.5)) < 1e-5

    # Global decay ages unretrieved active node too
    led_g = P1TageLedger(delta_idle=0.10, u_init=0.5, decay_mode="global", quarantine_cap=1)
    led_g.ensure_node("ret", 0, "skill", "R")
    led_g.ensure_node("unret", 0, "skill", "U")
    res_g = led_g.update_episode(["ret"], {"ret": 1.0}, reward=1.0, qvec=qv, ep_idx=0, n_diff_steps=1, n_probed_steps=1)
    assert res_g["global_aged"] == 1
    assert abs(led_g.entries["unret"]["u"] - 0.4) < 1e-5

    # Uncapped quarantine drops both eligible nodes in a single episode
    led_uc = P1TageLedger(u_init=-0.4, fast_kill_u=-0.5, eta_neg=1.0, quarantine_cap=None)
    led_uc.ensure_node("b1", 0, "skill", "B1")
    led_uc.ensure_node("b2", 0, "skill", "B2")
    res_uc = led_uc.update_episode(["b1", "b2"], {"b1": 1.0, "b2": 1.0}, reward=0.0, qvec=qv, ep_idx=0, n_diff_steps=1, n_probed_steps=1)
    assert set(res_uc["quarantined_ids"]) == {"b1", "b2"}
    assert led_uc.entries["b1"]["status"] == "quarantined"
    assert led_uc.entries["b2"]["status"] == "quarantined"

    # Save/load round-trip preserves p1_params
    p = tmp_path / "led.json"
    led_g.save(p)
    reloaded = P1TageLedger.load(p)
    assert reloaded.decay_mode == "global" and reloaded.quarantine_cap == 1


def test_admem_noisy_or_asymmetric_evict_and_merge():
    am = AdMemNoisyORLedger(lr=0.20, q0=0.0, evict_thr=0.35, min_evals=3, merge_corate=0.80, merge_min_rounds=3)
    am.ensure_node("n1", 0, "skill", "S1")
    am.ensure_node("n2", 0, "skill", "S2")
    # Repeated failures drive v down -> evict
    for ep in range(4):
        res = am.update_episode([("n1", 0.9), ("n2", 0.9)], reward=0.0, ep_idx=ep)
    assert am.entries["n1"]["v"] < 1.0 and am.entries["n2"]["v"] < 1.0
    assert am.entries["n1"]["status"] in ("evicted", "merged")
    # Check success moves utility up
    am2 = AdMemNoisyORLedger(lr=0.10, q0=0.0)
    am2.ensure_node("p", 0, "skill", "P")
    am2.entries["p"]["v"] = 0.5
    am2.update_episode([("p", 0.8)], reward=1.0, ep_idx=0)
    assert am2.entries["p"]["v"] > 0.5


def test_no_margin_scorer_mock():
    transport = TageMockTransport(bench="alfworld", model_id="mock-alfworld")
    scorer = P1TageScorer(transport=transport, model_id="mock-alfworld", mode="logprob", no_margin=True)
    recs = [{"step": 1, "action": "go to desk 1", "obs": "You see desk 1.", "friction": False, "history": [], "task": "look at mug", "admissible": ["go to desk 1", "look"]}]
    nodes = [{"id": "sk1", "type": "skill", "name": "Check desk", "content": "Inspect desk first."}]
    diag = scorer.evaluate_episode_disagreements(
        step_records=recs,
        nodes=nodes,
        format_prompt_fn=lambda r, ns: f"rules={'. **'.join(n['name'] for n in ns)}|{r['task']}",
        parse_action_fn=lambda _txt, _r: "look",
        bench="alfworld",
        reward=1.0,
        r_ref=0.5,
        max_stage2_steps=1,
    )
    assert diag["mode"] == "vllm_prompt_logprobs_no_margin"
    assert diag["step_details"] and diag["step_details"][0]["d_at_tot"] is not None
    assert "sk1" in diag["excl_by_id"]


def test_mock_end_to_end_p1_alf_workers():
    script = "/root/ww/hyperskill_probes/run_v6_p1_alf.py"
    if not Path(script).is_file():
        return
    for w in ("v6_alf_ext_react", "v6_alf_ext_rb", "v6_alf_ext_admem", "v6_alf_ab_no_margin", "v6_alf_ab_global_decay", "v6_alf_s2_tage"):
        proc = subprocess.run(
            [
                sys.executable, "-B", script,
                "--worker", w, "--task-set", "smoke4", "--run-tag", "pytest_p1_alf_mock",
                "--transport", "mock", "--stop-after", "2",
            ],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"{w} failed: {proc.stderr[-400:]}"
