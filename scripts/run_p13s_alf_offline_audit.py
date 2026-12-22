#!/usr/bin/env python3
"""TAGE-Skill P1-3 Supplementary Offline Audit Runner (P1-3s).

Strictly offline:
  - ZERO LLM API calls
  - ZERO embedding calls
  - ZERO environment episodes
  - ZERO mutations to existing memory stores, ledgers, snapshots, reports, CSVs, JSONLs, or caches.

Creates an independent directory:
  /root/ww/hyperskill_probes/runs/p13s_alf_credit_failure_audit_20261222_r{k}/
(auto-incrementing r1 -> r2 -> r3 if already present).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/root/ww/skill_evolution")
sys.path.insert(0, "/root/ww/hyperskill_probes")
sys.path.insert(0, "/root/ww/HyperSkill")

from p11_alf_core import SKILL_H_ID, SKILL_R_ID, sha256_text
from p13s_alf_credit_audit_core import (
    SKILL_G_ID,
    analyze_anchor_selection_bias,
    analyze_credit_mass_distribution,
    analyze_reproduction_flip_structure,
    analyze_stage1_cancellation,
    audit_pos71_cross_method,
    build_ghr_lifecycle,
    compare_actions_equal_implementations,
    detect_recovery_prevalence,
    evaluate_difficulty_baselines,
    evaluate_reward_mapping_rules,
    evaluate_step_selection_policies,
    extract_cross_run_metrics,
    l2_normalize,
    run_static_score_sensitivity,
    validate_p13_p11_joins,
)
from run_v5_alf_online import ALF_M12_QUERY_CACHE, ALF_Q3_CACHE
from run_v6_p2_exp3b import state_hash

RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")
SCRIPTS_ROOT = Path("/root/ww/hyperskill_probes")

DEFAULT_EXP3B_DIR = RUNS_ROOT / "colab_v6_p2_exp3b_20261221_r1"
DEFAULT_P11_DIR = RUNS_ROOT / "p11_alf_error_recovery_20261222_r1"
DEFAULT_P13_DIR = RUNS_ROOT / "p13_alf_attribution_audit_20261222_r1"

EXPECTED_EXP3B_SHA = "42493792b1b90b1d873a1c8a182b93078c76448b8d00d34944711dacc4da9539"
PROTECTED_SCRIPTS: tuple[str, ...] = (
    "run_v7_appworld.py",
    "tage_core.py",
    "appworld_c8.py",
    "run_v7_frozen_dev.py",
    "summarize_v7_c8.py",
    "run_v7_frozen_baselines.py",
)
AUDIT_PARITY_SCRIPTS: tuple[str, ...] = (
    "tage_core.py",
    "run_v6_p2_exp3b.py",
    "run_v6_tage_alf.py",
    "p11_alf_core.py",
    "run_p11_alf_eval.py",
    "p13_alf_core.py",
    "run_p13_alf_audit.py",
    "analyze_p13_alf.py",
    "probe_v6_tage_offline.py",
)


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        return "<MISSING>"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _pick_output_dir(runs_root: Path, base_prefix: str) -> Path:
    idx = 1
    while True:
        cand = runs_root / f"{base_prefix}_r{idx}"
        if not cand.exists():
            cand.mkdir(parents=True, exist_ok=False)
            return cand
        idx += 1


def _load_exp3b_train(arm_dir: Path, arm: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for st in range(1, 7):
        p = arm_dir / f"train_stage{st}__{arm}.jsonl"
        rows.extend(_load_jsonl(p))
    rows.sort(key=lambda r: int(r.get("global_train_pos", 0)))
    return rows


def _verify_p11_step1_prompt_parity(
    eval_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify P1-1 saved step1_actor_prompt_sha256 == P1-3 reconstructed _fmt_alf_prompt(rec, ep_nodes)."""
    from skill_evolution.adapters.alfworld import ACTOR_INSTRUCTIONS
    from skill_evolution.adapters.scienceworld_exec import wrap_memory_guidance

    n_checked = 0
    n_match = 0
    mismatches: list[str] = []
    for r in eval_rows:
        want = str(r.get("step1_actor_prompt_sha256") or "")
        if not want:
            continue
        n_checked += 1
        base = (
            f"{ACTOR_INSTRUCTIONS}\n\n"
            f"Goal: {r['instruction']}\n\n"
            f"Initial observation:\n{r['initial_observation']}"
        )
        mem = str(r.get("formatted_memory") or "")
        prompt = f"{base}\n\n{wrap_memory_guidance(mem)}" if mem else base
        turn = f"{prompt}\n\nAction 1/{int(r.get('max_steps', 30))}:"
        got = sha256_text(turn)
        if got == want:
            n_match += 1
        else:
            mismatches.append(f"{r.get('group')}:{r.get('task_id')}:R{r.get('repeat')}")
    return {
        "n_checked": n_checked,
        "n_exact_match": n_match,
        "mismatches": mismatches[:10],
    }


def _scan_cross_runs(runs_root: Path) -> list[dict[str, Any]]:
    """Read-only scan of all valid non-dryrun, non-smoke ALFWorld train runs."""
    specs = [
        # Exp3B 6-stage sequential (split_seed=2026, 98 train eps)
        ("colab_v6_p2_exp3b_20261221_r1", "exp3b_mode_b", "exp3b_6stage", "2026", "blackbox", "1", "c8_strict_0.0", True),
        ("colab_v6_p2_exp3b_20261221_r1", "exp3b_tage", "exp3b_6stage", "2026", "logprob", "1", "c8_strict_0.0", True),
        ("colab_v6_p2_exp3b_20261221_r1", "exp3b_openloop", "exp3b_6stage", "2026", "openloop", "0", "none", True),
        ("colab_v6_p2_exp3b_20261221_r1", "exp3b_pq3", "exp3b_6stage", "2026", "pq3_no_prune", "0", "none", True),
        ("colab_v6_p2_exp3b_20261221_r1", "exp3b_admem", "exp3b_6stage", "2026", "admem", "0", "none", True),
        # ALFWorld-134 online Seed 0 (v6 main + ablations)
        ("colab_v6_main_pro6000", "v6_alf_tage", "alf134_online", "0", "logprob", "1", "c8_strict_0.0", False),
        ("colab_v6_main_pro6000", "v6_alf_openloop", "alf134_online", "0", "openloop", "0", "none", False),
        ("colab_v6_ablation_pro6000", "v6_alf_ab_mode_b", "alf134_online", "0", "blackbox", "1", "c8_strict_0.0", False),
        ("colab_v6_ablation_pro6000", "v6_alf_ab_no_c8", "alf134_online", "0", "logprob", "1", "disabled", False),
        ("colab_v6_ablation_pro6000", "v6_alf_ab_no_idle", "alf134_online", "0", "logprob", "1", "c8_strict_0.0", False),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_ab_global_decay", "alf134_online", "0", "logprob", "1", "c8_strict_0.0", False),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_ab_no_asym", "alf134_online", "0", "logprob", "1", "c8_strict_0.0", False),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_ab_no_cap", "alf134_online", "0", "logprob", "1", "c8_strict_0.0", False),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_ab_no_margin", "alf134_online", "0", "logprob_no_margin", "1", "c8_strict_0.0", False),
        # ALFWorld-134 online Seed 2 (order_seed=42)
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s2_tage", "alf134_online", "42", "logprob", "1", "c8_strict_0.0", False),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s2_mode_b", "alf134_online", "42", "blackbox", "1", "c8_strict_0.0", False),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s2_openloop", "alf134_online", "42", "openloop", "0", "none", False),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s2_pq3", "alf134_online", "42", "pq3_no_prune", "0", "none", False),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s2_admem", "alf134_online", "42", "admem", "0", "none", False),
        # ALFWorld-134 online Seed 3 (order_seed=123)
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s3_tage", "alf134_online", "123", "logprob", "1", "c8_strict_0.0", False),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s3_mode_b", "alf134_online", "123", "blackbox", "1", "c8_strict_0.0", False),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s3_openloop", "alf134_online", "123", "openloop", "0", "none", False),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s3_pq3", "alf134_online", "123", "pq3_no_prune", "0", "none", False),
        # v5 ALFWorld-134 online (Seed 0, no TAGE)
        ("colab_v5_dual_pro6000", "v5_alf_pq3", "v5_alf134_online", "0", "pq3_no_prune", "0", "none", False),
    ]
    out: list[dict[str, Any]] = []
    for run_id, sub, proto, oseed, amode, ms2, c8cfg, is_exp3b in specs:
        sdir = runs_root / run_id / sub
        if not sdir.is_dir():
            continue
        if is_exp3b:
            rows = _load_exp3b_train(sdir, sub)
        else:
            jfiles = sorted(sdir.glob("*__r1.jsonl"))
            if not jfiles:
                continue
            rows = _load_jsonl(jfiles[0])
        if not rows:
            continue
        lg_path = sdir / "tage_ledger.json"
        lg = json.loads(lg_path.read_text(encoding="utf-8")) if lg_path.is_file() else None
        model_name = str(rows[0].get("model") or "UNKNOWN")
        k_val = str((rows[0].get("retrieval_debug") or {}).get("top_k") or "8")
        out.append(
            extract_cross_run_metrics(
                rows,
                lg,
                run_id=run_id,
                arm=sub,
                protocol=proto,
                order_seed=oseed,
                model_name=model_name,
                retrieval_k=k_val,
                attribution_mode=amode,
                max_stage2_steps=ms2,
                c8_config=c8cfg,
            )
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="TAGE-Skill P1-3s Offline Supplementary Audit")
    parser.add_argument("--runs-root", default=str(RUNS_ROOT))
    parser.add_argument("--base-prefix", default="p13s_alf_credit_failure_audit_20261222")
    args = parser.parse_args()

    t0 = time.perf_counter()
    runs_root = Path(args.runs_root)
    exp3b_dir = DEFAULT_EXP3B_DIR
    p11_dir = DEFAULT_P11_DIR
    p13_dir = DEFAULT_P13_DIR
    mb_dir = exp3b_dir / "exp3b_mode_b"

    # Pre-run integrity hashes
    pre_exp3b_sha = state_hash(mb_dir, "tage")
    if pre_exp3b_sha != EXPECTED_EXP3B_SHA:
        raise RuntimeError(f"Exp3B Mode B S6 SHA mismatch BEFORE audit: {pre_exp3b_sha}")
    pre_protected = {fn: _sha256_file(SCRIPTS_ROOT / fn) for fn in PROTECTED_SCRIPTS}
    pre_parity = {fn: _sha256_file(SCRIPTS_ROOT / fn) for fn in AUDIT_PARITY_SCRIPTS}

    out_dir = _pick_output_dir(runs_root, args.base_prefix)
    print(f"[p13s_audit] Output dir: {out_dir}", flush=True)

    missing_files: list[str] = []
    source_paths = {
        "p13_step_probes_bd": p13_dir / "step_probes_bd.jsonl",
        "p13_recovery_window_probes": p13_dir / "recovery_window_probes.jsonl",
        "p13_hypothetical_credit_bd": p13_dir / "hypothetical_credit_bd.csv",
        "p13_paired_bd_audit": p13_dir / "paired_bd_audit.csv",
        "p13_corrected_labels": p13_dir / "p11_corrected_labels.csv",
        "p11_eval_B": p11_dir / "eval_B.jsonl",
        "p11_eval_D": p11_dir / "eval_D.jsonl",
        "p11_action_state_events": p11_dir / "action_state_events.jsonl",
        "exp3b_mb_ledger": mb_dir / "tage_ledger.json",
        "exp3b_ma_ledger": exp3b_dir / "exp3b_tage" / "tage_ledger.json",
        "exp3b_ol_ledger": exp3b_dir / "exp3b_openloop" / "tage_ledger.json",
        "m12_query_cache": Path(ALF_M12_QUERY_CACHE),
        "q3_cache": Path(ALF_Q3_CACHE),
    }
    source_file_shas: dict[str, str] = {}
    for k, p in source_paths.items():
        if not p.is_file():
            missing_files.append(str(p))
            source_file_shas[k] = "<MISSING>"
        else:
            source_file_shas[k] = _sha256_file(p)

    # Load P1-3 & P1-1 formal logs (never smoke!)
    step_rows = _load_jsonl(source_paths["p13_step_probes_bd"])
    rec_rows = _load_jsonl(source_paths["p13_recovery_window_probes"])
    hyp_rows = _load_csv(source_paths["p13_hypothetical_credit_bd"])
    corrected_labels = _load_csv(source_paths["p13_corrected_labels"])
    eval_b_all = _load_jsonl(source_paths["p11_eval_B"])
    eval_d_all = _load_jsonl(source_paths["p11_eval_D"])
    eval_b_main = [r for r in eval_b_all if not r.get("is_negative_control")]
    eval_d_main = [r for r in eval_d_all if not r.get("is_negative_control")]

    # Join validation + actions_equal parity + Step-1 prompt parity
    join_check = validate_p13_p11_joins(step_rows, rec_rows, hyp_rows, eval_b_main, eval_d_main, corrected_labels)
    if not join_check["all_ok"]:
        raise RuntimeError(f"P1-3/P1-1 join validation FAILED: {join_check}")
    if join_check["n_section2_steps"] != 641 or join_check["n_section3_rows"] != 380 or join_check["n_recovery_windows"] != 19:
        raise RuntimeError(f"Unexpected formal P1-3 counts: {join_check}")

    ae_cmp = compare_actions_equal_implementations(step_rows, rec_rows)
    prompt_parity = _verify_p11_step1_prompt_parity(eval_b_main + eval_d_main)

    # Exp 1: Stage-1 cancellation & joint failure/recovery
    cancel_rows, joint_rows, exp1_summary = analyze_stage1_cancellation(
        step_rows, rec_rows, eval_b_main, hyp_rows, corrected_labels
    )
    _write_csv(out_dir / "p13s_stage1_cancellation.csv", cancel_rows)
    _write_csv(out_dir / "p13s_joint_failure_recovery.csv", joint_rows)

    # Exp 2: Offline step-selection policy comparison (A-H)
    sel_rows = evaluate_step_selection_policies(step_rows, cancel_rows, eval_b_main, hyp_rows, top_k=8)
    _write_csv(out_dir / "p13s_step_selection_comparison.csv", sel_rows)

    # Exp 3: Reward mapping rules (A-D)
    rew_rows, exp3_summary = evaluate_reward_mapping_rules(cancel_rows, hyp_rows)
    _write_csv(out_dir / "p13s_reward_mapping.csv", rew_rows)

    # Exp 4: Reproduction & multi-skill flip structure
    flip_rows, exp4_summary = analyze_reproduction_flip_structure(step_rows, hyp_rows)
    _write_csv(out_dir / "p13s_reproduction_flip_structure.csv", flip_rows)

    # Load Exp3B train rows & query caches
    m12_texts = [str(x) for x in np.load(ALF_M12_QUERY_CACHE, allow_pickle=False)["texts"].tolist()]
    q3_q_vecs = np.asarray(np.load(ALF_Q3_CACHE, allow_pickle=False)["q_vecs"], dtype=np.float32)
    q3_q_vecs = np.asarray([l2_normalize(v) for v in q3_q_vecs], dtype=np.float32)

    exp3b_arms = {
        arm: _load_exp3b_train(exp3b_dir / arm, arm)
        for arm in ("exp3b_mode_b", "exp3b_tage", "exp3b_openloop", "exp3b_pq3", "exp3b_admem")
    }
    mb_tr = exp3b_arms["exp3b_mode_b"]
    ma_tr = exp3b_arms["exp3b_tage"]
    ol_tr = exp3b_arms["exp3b_openloop"]
    mb_ledger = json.loads(source_paths["exp3b_mb_ledger"].read_text(encoding="utf-8"))

    # Exp 5: Anchor selection bias & causal difficulty baselines
    anc_rows_mb, anc_sum_mb = analyze_anchor_selection_bias(mb_tr, "exp3b_mode_b")
    anc_rows_ma, anc_sum_ma = analyze_anchor_selection_bias(ma_tr, "exp3b_tage")
    anc_rows_ol, anc_sum_ol = analyze_anchor_selection_bias(ol_tr, "exp3b_openloop")
    _write_csv(out_dir / "p13s_anchor_selection_bias.csv", anc_rows_mb + anc_rows_ma + anc_rows_ol)

    diff_rows_mb, preds_mb = evaluate_difficulty_baselines(mb_tr, q3_q_vecs, arm_name="exp3b_mode_b")
    diff_rows_ma, preds_ma = evaluate_difficulty_baselines(ma_tr, q3_q_vecs, arm_name="exp3b_tage")
    _write_csv(out_dir / "p13s_difficulty_baseline_comparison.csv", diff_rows_mb + diff_rows_ma)

    # Check Baseline A exact parity against logged tage_r_ref
    ba_mb_max_err = max(abs(p - float(r["tage_r_ref"])) for p, r in zip(preds_mb["A_OrigC8_kNN"], mb_tr))
    ba_ma_max_err = max(abs(p - float(r["tage_r_ref"])) for p, r in zip(preds_ma["A_OrigC8_kNN"], ma_tr))

    # Exp 6: Credit mass distribution & S0-S7 static replay
    cm_mb, cm_sum_mb = analyze_credit_mass_distribution(mb_tr, "exp3b_mode_b", is_openloop=False)
    cm_ma, cm_sum_ma = analyze_credit_mass_distribution(ma_tr, "exp3b_tage", is_openloop=False)
    cm_ol, cm_sum_ol = analyze_credit_mass_distribution(ol_tr, "exp3b_openloop", is_openloop=True)
    _write_csv(out_dir / "p13s_credit_mass_distribution.csv", cm_mb + cm_ma + cm_ol)

    static_rows, static_sum = run_static_score_sensitivity(mb_tr, mb_ledger, preds_mb["B_AllHist_kNN"])
    _write_csv(out_dir / "p13s_static_score_sensitivity.csv", static_rows)
    if static_sum["s0_vs_ledger_max_abs_diff"] > 1e-4:
        raise RuntimeError(f"S0 static replay diverged from tage_ledger.json: {static_sum['s0_vs_ledger_max_abs_diff']}")

    # Exp 7: G/H/R lifecycle + pos=71 cross-method check
    ghr_rows = build_ghr_lifecycle(mb_tr, m12_texts, static_sum["trajectories"], mb_ledger)
    _write_csv(out_dir / "p13s_ghr_lifecycle.csv", ghr_rows)
    pos71_tid = str(mb_tr[71]["task_id"])
    pos71_cmp = audit_pos71_cross_method(exp3b_arms, pos71_tid, m12_texts)

    # Exp 8: Recovery prevalence (strict + extended) & cross-run / cross-seed validation
    prev_rows: list[dict[str, Any]] = []
    for arm, rows in exp3b_arms.items():
        prev_rows.append(detect_recovery_prevalence(rows, arm, "exp3b_6stage", scope="strict"))
        prev_rows.append(detect_recovery_prevalence(rows, arm, "exp3b_6stage", scope="extended"))
    # Also include ALF-134 Seed 0/2/3 TAGE & Mode B prevalence strictly separated
    for run_id, sub, proto in [
        ("colab_v6_main_pro6000", "v6_alf_tage", "alf134_s0"),
        ("colab_v6_ablation_pro6000", "v6_alf_ab_mode_b", "alf134_s0"),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s2_tage", "alf134_s2"),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s2_mode_b", "alf134_s2"),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s3_tage", "alf134_s3"),
        ("colab_v6_p1_alf_20261221_r1", "v6_alf_s3_mode_b", "alf134_s3"),
    ]:
        jf = sorted((runs_root / run_id / sub).glob("*__r1.jsonl"))
        if jf:
            rlist = _load_jsonl(jf[0])
            prev_rows.append(detect_recovery_prevalence(rlist, sub, proto, scope="strict"))
            prev_rows.append(detect_recovery_prevalence(rlist, sub, proto, scope="extended"))
    _write_csv(out_dir / "p13s_recovery_prevalence.csv", prev_rows)

    cross_rows = _scan_cross_runs(runs_root)
    _write_csv(out_dir / "p13s_cross_run_validation.csv", cross_rows)

    # Extra pos=67, pos=72, pos=86 detail snapshots
    def _ep_brief(pos: int) -> dict[str, Any]:
        r = mb_tr[pos]
        tidx = int(r["task_idx"])
        evs = r.get("action_events") or []
        upds = r.get("tage_updates") or {}
        return {
            "pos": pos,
            "task_id": str(r["task_id"]),
            "instruction": m12_texts[tidx],
            "family": str(r["stage_family"]),
            "correct": bool(r["correct"]),
            "steps": int(r["steps"]),
            "r_ref": r.get("tage_r_ref"),
            "n_diff_steps": r.get("tage_diff_steps"),
            "n_probed_steps": r.get("tage_probed_steps"),
            "m_neg_credits": sum(1 for u in upds.values() if u.get("mode") == "credit_neg"),
            "m_pos_credits": sum(1 for u in upds.values() if u.get("mode") == "credit_pos"),
            "quarantined_id": r.get("quarantined_id"),
            "quarantine_reason": r.get("quarantine_reason"),
            "did_heat": any("heat " in str(e.get("command") or "").lower() for e in evs),
            "did_cool": any("cool " in str(e.get("command") or "").lower() for e in evs),
            "took_commands": [str(e.get("command") or "") for e in evs if str(e.get("command") or "").lower().startswith("take ")],
            "g_upd": upds.get(SKILL_G_ID),
            "h_upd": upds.get(SKILL_H_ID),
            "r_upd": upds.get(SKILL_R_ID),
            "mk_fd8e_upd": upds.get("mk_fd8e73f90ccd"),
        }

    # Drop large trajectory dicts before dumping summary JSON
    static_sum_compact = {k: v for k, v in static_sum.items() if k != "trajectories"}

    # Summarize unknown counts cleanly
    unknown_counts = {
        "policy_unknown_loo_steps": {r["policy"]: r["unknown_loo_selected_steps"] for r in sel_rows},
        "exp3_rule_b_unknown": sum(1 for r in rew_rows if r["RuleB_sign"] == "UNKNOWN"),
        "exp3_rule_c_unknown": sum(1 for r in rew_rows if r["RuleC_sign"] == "UNKNOWN"),
        "exp3_rule_d_unknown": sum(1 for r in rew_rows if r["RuleD_local_category"] == "unknown"),
        "exp1_retry_nonrepro_or_unknown": (
            exp1_summary["retry_miss_categories_all19"].get("Cat0_NonReproducible", 0)
            + exp1_summary["retry_miss_categories_all19"].get("Cat1_InvalidOrUnknown", 0)
        ),
    }

    # Post-run integrity checks
    post_exp3b_sha = state_hash(mb_dir, "tage")
    post_protected = {fn: _sha256_file(SCRIPTS_ROOT / fn) for fn in PROTECTED_SCRIPTS}
    post_parity = {fn: _sha256_file(SCRIPTS_ROOT / fn) for fn in AUDIT_PARITY_SCRIPTS}
    if post_exp3b_sha != pre_exp3b_sha or post_protected != pre_protected:
        raise RuntimeError("CRITICAL: Source snapshot or protected script SHA changed during offline audit!")

    audit_summary = {
        "run_dir": str(out_dir),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "join_check": join_check,
        "actions_equal_comparison": ae_cmp,
        "p11_step1_prompt_parity": prompt_parity,
        "exp1": exp1_summary,
        "exp2_policies": sel_rows,
        "exp3": exp3_summary,
        "exp4": exp4_summary,
        "exp5_anchor_bias": {
            "exp3b_mode_b": anc_sum_mb,
            "exp3b_tage": anc_sum_ma,
            "exp3b_openloop": anc_sum_ol,
        },
        "exp5_baseline_a_max_err": {
            "exp3b_mode_b": round(ba_mb_max_err, 6),
            "exp3b_tage": round(ba_ma_max_err, 6),
        },
        "exp5_difficulty_baselines": diff_rows_mb + diff_rows_ma,
        "exp6_credit_mass": {
            "exp3b_mode_b": cm_sum_mb,
            "exp3b_tage": cm_sum_ma,
            "exp3b_openloop": cm_sum_ol,
        },
        "exp6_static_summary": static_sum_compact,
        "exp7_key_episodes": {
            "pos67": _ep_brief(67),
            "pos71": _ep_brief(71),
            "pos72": _ep_brief(72),
            "pos86": _ep_brief(86),
        },
        "exp7_pos71_cross_method": pos71_cmp,
        "exp8_recovery_prevalence": prev_rows,
        "exp8_cross_run_count": len(cross_rows),
        "exp4_competing_explanations": {
            "p11_actor_max_tokens": 128,
            "p13_scorer_greedy_max_tokens": 96,
            "p11_seed_supported": True,
            "p13_seed_supported": True,
            "exp3b_online_uses_batch_no_seed": True,
            "p11_vs_p13_separate_vllm_sessions": True,
            "p13_forward_cache_deduplicates_exact_prompts": True,
        },
    }
    _write_json(out_dir / "audit_summary.json", audit_summary)

    runtime_s = round(time.perf_counter() - t0, 3)
    cost_and_integrity = {
        "llm_calls": 0,
        "embedding_calls": 0,
        "env_episodes": 0,
        "script_version": "p13s_alf_offline_audit_v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "analysis_runtime_s": runtime_s,
        "output_dir": str(out_dir),
        "data_source_paths": {k: str(v) for k, v in source_paths.items()},
        "source_file_sha256": source_file_shas,
        "source_snapshot_sha256_before": pre_exp3b_sha,
        "source_snapshot_sha256_after": post_exp3b_sha,
        "source_snapshot_unchanged": pre_exp3b_sha == post_exp3b_sha,
        "protected_code_sha256_before": pre_protected,
        "protected_code_sha256_after": post_protected,
        "protected_code_unchanged": pre_protected == post_protected,
        "audit_parity_scripts_sha256": post_parity,
        "missing_files": missing_files,
        "unknown_values": unknown_counts,
    }
    _write_json(out_dir / "cost_and_integrity.json", cost_and_integrity)
    print(f"[p13s_audit] DONE in {runtime_s}s | llm_calls=0 embed_calls=0 env_episodes=0 | s0_diff={static_sum['s0_vs_ledger_max_abs_diff']} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
