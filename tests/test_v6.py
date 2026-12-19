#!/usr/bin/env python3
"""Offline mathematical & end-to-end mock/resume verification for Stage-6 (v6) TAGE-Skill v2."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/ww/hyperskill_probes")
sys.path.insert(0, "/root/ww/skill_evolution")

from tage_core import TageLedger, actions_equal, extract_suffix_logprob

PY = "/root/ww/skillos/env/bin/python"
PROBE = "/root/ww/hyperskill_probes/probe_v6_tage_offline.py"
RUN_ALF = "/root/ww/hyperskill_probes/run_v6_tage_alf.py"
RUN_WS = "/root/ww/hyperskill_probes/run_v6_tage_ws.py"


def test_c1_did_vs_naive() -> None:
    # Suppression mistake: P(buy|0)=0.60, P(back|0)=0.30 -> P(buy|S)=0.25, P(back|S)=0.32
    d_at = math.log(0.32) - math.log(0.30)
    d_alt = math.log(0.25) - math.log(0.60)
    d_m = d_at - d_alt
    assert d_at < 0.08, f"Expected tiny naive delta, got {d_at}"
    assert d_m > 0.90, f"Expected large DiD margin, got {d_m}"
    print(f"[PASS] C1 suppression mistake: naive d_at={d_at:.3f} vs DiD dM={d_m:.3f}")


def test_c3_prop1_drift() -> None:
    # Easy task r_ref=0.78, zero-gain noise p=0.78 -> E[du] < 0
    r_ref = 0.78
    eta_p, eta_n = 0.5, 1.0
    e_noise = r_ref * (eta_p * (1.0 - r_ref)) + (1.0 - r_ref) * (-eta_n * r_ref)
    assert e_noise < -0.05, f"Expected negative drift on zero-gain noise, got {e_noise}"
    # Hard task r_ref=0.35, hero skill lifts p -> 0.65 -> E[du] > 0
    r_hard, p_hero = 0.35, 0.65
    e_hero = p_hero * (eta_p * (1.0 - r_hard)) + (1.0 - p_hero) * (-eta_n * r_hard)
    assert e_hero > 0.05, f"Expected positive drift on hard-task hero skill, got {e_hero}"
    print(f"[PASS] C3 Prop 1 drift: zero_gain={e_noise:.4f} < 0, hard_hero={e_hero:.4f} > 0")


def test_c8_red_queen_protection() -> None:
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    l_safe = TageLedger()
    l_bad = TageLedger()
    # Cold start: 5 agreement episodes establish ~0.20 base difficulty before hero skill enters
    for i in range(5):
        r = 1.0 if i == 0 else 0.0
        l_safe.update_episode([], {}, r, q, ep_idx=i, n_diff_steps=0, n_probed_steps=0)
        l_bad.update_episode([], {}, r, q, ep_idx=i, n_diff_steps=0, n_probed_steps=0)
    # Next 30 episodes: hero skill pushes success rate to 75% (n_diff_steps=1)
    for i in range(5, 35):
        r = 1.0 if (i % 4 != 0) else 0.0
        l_safe.update_episode(["hero"], {"hero": 1.0}, r, q, ep_idx=i, n_diff_steps=1, n_probed_steps=1, disable_c8_anchor=False)
        l_bad.update_episode(["hero"], {"hero": 1.0}, r, q, ep_idx=i, n_diff_steps=1, n_probed_steps=1, disable_c8_anchor=True)
    rs = l_safe.estimate_r_ref(q)
    rb = l_bad.estimate_r_ref(q)
    assert rs < 0.35, f"Expected agreement-anchored r_ref < 0.35, got {rs}"
    assert rb > 0.55, f"Expected unanchored r_ref > 0.55, got {rb}"
    assert l_safe.is_active("hero") and l_safe.entries["hero"]["u"] > 1.0
    print(f"[PASS] C8 Red-Queen: anchored r_ref={rs:.3f} (u={l_safe.entries['hero']['u']:.2f}) vs unanchored r_ref={rb:.3f}")


def test_c6_c7_niche_twins_and_unprobed() -> None:
    q = np.array([1.0, 0.0], dtype=np.float32)
    led = TageLedger()
    led.ensure_node("niche", created_ep=0, ntype="skill", name="pick_heat_special")
    led.ensure_node("twin_old", created_ep=1, ntype="skill", name="generic_a")
    led.ensure_node("twin_new", created_ep=3, ntype="skill", name="generic_b")

    # C7: unprobed disagreement (n_probed_steps=0, e.g. dM_tot<=0.25 skip) skips idle decay
    res = led.update_episode(["twin_old", "twin_new"], {}, 1.0, q, ep_idx=10, n_diff_steps=3, n_probed_steps=0)
    assert res["updates"]["twin_old"]["mode"] == "unprobed_skip"
    assert led.entries["twin_old"]["u"] == 0.5

    # C7 coverage scaling: n_diff_steps=4, n_probed_steps=1 -> sqrt(1/4)=0.5 -> du=-0.05
    led.ensure_node("partial_node", created_ep=2, ntype="skill", name="partial_dummy")
    res_p = led.update_episode(["partial_node"], {}, 1.0, q, ep_idx=10, n_diff_steps=4, n_probed_steps=1)
    assert res_p["updates"]["partial_node"]["mode"] == "idle_decay_partial", res_p["updates"]["partial_node"]
    assert abs(res_p["updates"]["partial_node"]["du"] - (-0.05)) < 1e-6, res_p["updates"]["partial_node"]

    # C6: 5 idle exposures -> twins both hit u=0.00 simultaneously, ONLY twin_new quarantined!
    for i in range(5):
        res = led.update_episode(["twin_old", "twin_new"], {}, 1.0, q, ep_idx=11 + i, n_diff_steps=0, n_probed_steps=0)
    assert res["quarantined_id"] == "twin_new", f"Expected newer twin_new demoted, got {res['quarantined_id']}"
    assert not led.is_active("twin_new") and led.is_active("twin_old")
    # Niche skill untouched after 7 unrelated episodes
    assert led.entries["niche"]["u"] == 0.5 and led.is_active("niche")
    print("[PASS] C6/C7: unprobed skipped, niche untouched (u=0.5), only twin_new quarantined")


def test_suffix_logprob_and_actions_equal() -> None:
    target = '{"command": "look"}'
    plp = [
        None,
        {"1": {"logprob": -0.2, "rank": 1, "decoded_token": "user prompt "}},
        {"2": {"logprob": -0.4, "rank": 1, "decoded_token": '{"command": '}},
        {
            "99": {"logprob": -0.05, "rank": 1, "decoded_token": "wrong"},
            "3": {"logprob": -0.6, "rank": 2, "decoded_token": '"look"}'},
        },
        {"4": {"logprob": -0.01, "rank": 1, "decoded_token": "<|im_end|>"}},
    ]
    lp, nt = extract_suffix_logprob(plp, target)
    assert nt == 2 and lp is not None and abs(lp - (-1.0)) < 1e-5, f"Got lp={lp} nt={nt}"
    assert actions_equal("search[red running shoes]", "search[running shoes red]", "webshop")
    assert not actions_equal("search[red shoes]", "search[blue coat]", "webshop")
    print("[PASS] extract_suffix_logprob (1-key & 2-key rank>1 + EOS) and actions_equal")


def test_mock_and_resume_end_to_end() -> None:
    tmp_tag = "_test_v6_mock_resume"
    tmp_dir = Path("/root/ww/hyperskill_probes/runs") / tmp_tag
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    try:
        # 1. Stage-1 offline probe mock
        r_p = subprocess.run(
            [PY, "-Bu", PROBE, "--worker", "v6_stage1", "--task-set", "smoke4", "--run-tag", tmp_tag, "--transport", "mock"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180,
        )
        assert r_p.returncode == 0, f"probe failed:\n{r_p.stdout}"
        assert (tmp_dir / "stage1_probe_summary.md").is_file()
        print("[PASS] Stage-1 offline probe mock (smoke4)")

        # 2. ALFWorld Stage-2 mock + resume (2 -> 4)
        for wk, arm in (("v6_alf_tage", "v6_alf_q3_tage"), ("v6_alf_openloop", "v6_alf_q3_openloop_prune")):
            for stop in ("2", "0"):
                cmd = [PY, "-Bu", RUN_ALF, "--worker", wk, "--task-set", "smoke4", "--run-tag", tmp_tag, "--transport", "mock"]
                if stop != "0":
                    cmd.extend(["--stop-after", stop])
                rr = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
                assert rr.returncode == 0, f"{wk} stop={stop} failed:\n{rr.stdout}"
            rows = [json.loads(l) for l in (tmp_dir / wk / f"{arm}__r1.jsonl").read_text().splitlines() if l.strip()]
            led = json.loads((tmp_dir / wk / "tage_ledger.json").read_text())
            assert len(rows) == 4 and led["episode_count"] == 4
            print(f"[PASS] {wk} mock+resume: rows=4 ledger_ep={led['episode_count']} last_mode={rows[-1]['tage_mode']}")

        # 3. WebShop Stage-2 mock + resume (2 -> 4)
        for wk, arm in (("v6_ws_q3", "v6_ws_q3_raw_tage"), ("v6_ws_m12", "v6_ws_m12_raw_tage")):
            for stop in ("2", "0"):
                cmd = [PY, "-Bu", RUN_WS, "--worker", wk, "--task-set", "smoke4", "--run-tag", tmp_tag, "--transport", "mock", "--repeats", "1"]
                if stop != "0":
                    cmd.extend(["--stop-after", stop])
                rr = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
                assert rr.returncode == 0, f"{wk} stop={stop} failed:\n{rr.stdout}"
            rows = [json.loads(l) for l in (tmp_dir / wk / f"{arm}__r1.jsonl").read_text().splitlines() if l.strip()]
            led = json.loads((tmp_dir / wk / "tage_ledger__r1.json").read_text())
            assert len(rows) == 4 and led["episode_count"] == 4
            print(f"[PASS] {wk} mock+resume: rows=4 ledger_ep={led['episode_count']} last_diff={rows[-1]['tage_diff_steps']}")
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    test_c1_did_vs_naive()
    test_c3_prop1_drift()
    test_c8_red_queen_protection()
    test_c6_c7_niche_twins_and_unprobed()
    test_suffix_logprob_and_actions_equal()
    test_mock_and_resume_end_to_end()
    print("ALL V6 OFFLINE TESTS PASSED")
