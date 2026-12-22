#!/usr/bin/env python3
"""Pure-Python + NumPy core utilities for TAGE-Skill P1-3 Supplementary Offline Audit (P1-3s).

Strictly offline: ZERO LLM calls, ZERO embedding calls, ZERO environment episodes,
ZERO mutations to existing ledgers/stores/snapshots.

Implements deterministic, unit-testable routines for Experiments 1 through 8:
  Exp 1: Stage-1 cancellation & mutually exclusive miss classification + joint failure/recovery
  Exp 2: Generic recovery event detector & offline Stage-2 step-selection policy comparison (A-H)
  Exp 3: Terminal-reward vs local-evidence credit mapping rules (A-D)
  Exp 4: Non-reproduction & multi-skill simultaneous flip structure (Cases A-F)
  Exp 5: C8 anchor selection bias & causal (0..t-1) k-NN difficulty baseline comparison (A-F)
  Exp 6: Credit mass concentration & exact 6-decimal static score sensitivity replay (S0-S7)
  Exp 7: G / H / R lifecycle reconstruction & pos=71 cross-method comparison
  Exp 8: Strict vs extended recovery prevalence & cross-run / cross-seed audit
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from p11_alf_core import (
    SKILL_H_ID,
    SKILL_R_ID,
    _norm_obj,
    _parse_cmd_strict,
    parse_heat_episode_strict,
)
from p13_alf_core import (
    actions_equal_alf,
    item_base_type,
    parse_instruction_target_type,
)

SKILL_G_ID = "sk_699da2e704cf"
SKILL_H_NAME = "Microwave State Sequence"
SKILL_R_NAME = "Clear Appliance Before Use"
SKILL_G_NAME = "Heat Item In Appliance"
MK_COMPETITOR_72 = "mk_fd8e73f90ccd"

ANCHOR_ROLES: tuple[str, ...] = ("put", "failed_heat", "open", "take", "retry")


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    nrm = float(np.linalg.norm(arr))
    if nrm <= 1e-12:
        return arr
    return arr / nrm


def actions_equal_tage_raw(a1: str | None, a2: str | None) -> bool:
    """Exact ALFWorld equality from tage_skill/core.py lines 135-148."""
    s1 = (a1 or "").strip().lower()
    s2 = (a2 or "").strip().lower()
    if not s1 or not s2:
        return s1 == s2
    return s1 == s2


def compare_actions_equal_implementations(
    step_rows: list[dict[str, Any]],
    rec_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare tage_core.actions_equal (raw) vs p13_alf_core.actions_equal_alf (_norm_obj)."""
    s2_diffs: list[dict[str, Any]] = []
    s2_pairs = 0
    for s in step_rows:
        checks = [
            ("actual_vs_empty", s.get("actual_action"), s.get("empty_action")),
            ("actual_vs_full", s.get("actual_action"), s.get("full_action")),
        ]
        for loo in s.get("loo") or []:
            checks.append((f"actual_vs_loo_{loo['id']}", s.get("actual_action"), loo.get("parsed_action")))
            checks.append((f"full_vs_loo_{loo['id']}", s.get("full_action"), loo.get("parsed_action")))
        for cname, a1, a2 in checks:
            s2_pairs += 1
            eq_raw = actions_equal_tage_raw(a1, a2)
            eq_alf = actions_equal_alf(a1 or "", a2 or "")
            if eq_raw != eq_alf:
                s2_diffs.append({
                    "scope": "section2",
                    "group": s["group"],
                    "task_id": s["task_id"],
                    "repeat": s["repeat"],
                    "step": s["step"],
                    "pair": cname,
                    "a1": a1,
                    "a2": a2,
                    "eq_tage_raw": eq_raw,
                    "eq_p13_alf": eq_alf,
                })

    s3_diffs: list[dict[str, Any]] = []
    s3_pairs = 0
    for r in rec_rows:
        checks = [
            ("actual_vs_full", r.get("actual_action"), r.get("full_action")),
            (f"actual_vs_{r.get('variant')}", r.get("actual_action"), r.get("parsed_action")),
        ]
        for cname, a1, a2 in checks:
            s3_pairs += 1
            eq_raw = actions_equal_tage_raw(a1, a2)
            eq_alf = actions_equal_alf(a1 or "", a2 or "")
            if eq_raw != eq_alf:
                s3_diffs.append({
                    "scope": "section3",
                    "anchor_role": r["anchor_role"],
                    "task_id": r["task_id"],
                    "repeat": r["repeat"],
                    "step": r["step"],
                    "pair": cname,
                    "a1": a1,
                    "a2": a2,
                    "eq_tage_raw": eq_raw,
                    "eq_p13_alf": eq_alf,
                })

    return {
        "section2_pairs_checked": s2_pairs,
        "section2_disagreements": len(s2_diffs),
        "section3_pairs_checked": s3_pairs,
        "section3_disagreements": len(s3_diffs),
        "examples": (s2_diffs + s3_diffs)[:20],
    }


def history_prefix_fingerprint(
    row: dict[str, Any],
    up_to_step_exclusive: int,
) -> str:
    """Compute exact SHA-256 fingerprint of the full prompt state preceding `up_to_step_exclusive`.

    Includes initial_observation, instruction, all prior (command, observation) pairs,
    override_sha256, and ordered skill/mistake IDs.
    """
    prior = []
    for ev in row.get("action_events") or []:
        sid = int(ev.get("step", 0))
        if sid < up_to_step_exclusive:
            prior.append([sid, str(ev.get("command") or ""), str(ev.get("observation") or "")])
    payload = {
        "instruction": str(row.get("instruction") or ""),
        "initial_observation": str(row.get("initial_observation") or ""),
        "prior": prior,
        "override_sha256": str(row.get("override_sha256") or ""),
        "skills_ids": [str(x) for x in (row.get("orig_skills_ids") or [])],
        "mistakes_ids": [str(x) for x in (row.get("orig_mistakes_ids") or [])],
    }
    import json

    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _safe_mean(vals: list[float]) -> float | None:
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _safe_median(vals: list[float]) -> float | None:
    if not vals:
        return None
    sv = sorted(vals)
    n = len(sv)
    mid = n // 2
    if n % 2 == 1:
        return float(sv[mid])
    return float(0.5 * (sv[mid - 1] + sv[mid]))


def _safe_std(vals: list[float]) -> float | None:
    if not vals:
        return None
    m = sum(vals) / len(vals)
    return float(math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals)))


def _ranks_tie_aware(vals: list[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_corr(xs: list[float], ys: list[float]) -> float | None:
    """Tie-aware Spearman rank correlation without requiring scipy."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx = _ranks_tie_aware(xs)
    ry = _ranks_tie_aware(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-12 or dy <= 1e-12:
        return None
    return float(num / (dx * dy))


def exact_sign_test_p(n_pos: int, n_neg: int) -> float | None:
    """Two-sided exact binomial sign test p-value."""
    n = n_pos + n_neg
    if n <= 0:
        return None
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


# ---------------------------------------------------------------------------
# Experiment 1: Stage-1 Cancellation & Joint Failure/Recovery
# ---------------------------------------------------------------------------

def classify_miss_category(
    *,
    full_repro_ok: bool,
    empty_parse_ok: bool,
    variant_parse_ok: bool,
    variant_action: str | None,
    actual_action: str,
    empty_action: str | None,
    is_stage2_selected: bool,
    has_loo_data: bool = True,
) -> str:
    """Mutually exclusive 6-category classifier matching Section 3.3 priority order."""
    if not has_loo_data:
        return "UNKNOWN"
    if not full_repro_ok:
        return "Cat0_NonReproducible"
    if (not empty_parse_ok) or (not variant_parse_ok) or (not (variant_action or "").strip()) or (not (empty_action or "").strip()):
        return "Cat1_InvalidOrUnknown"
    if actions_equal_alf(variant_action or "", actual_action):
        return "Cat2_NoReliableLocalEffect"
    if actions_equal_alf(actual_action, empty_action or ""):
        return "Cat3_Stage1Cancellation"
    if not is_stage2_selected:
        return "Cat4_Stage2SelectionMiss"
    return "Cat5_SuccessfullySelected"


def validate_p13_p11_joins(
    step_rows: list[dict[str, Any]],
    rec_rows: list[dict[str, Any]],
    hyp_rows: list[dict[str, Any]],
    eval_b_main: list[dict[str, Any]],
    eval_d_main: list[dict[str, Any]],
    corrected_labels: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify strict (group, task_id, repeat, step) join integrity across P1-3 and P1-1."""
    ep_map = {
        ("B", str(r["task_id"]), int(r["repeat"])): r for r in eval_b_main
    }
    ep_map.update({
        ("D", str(r["task_id"]), int(r["repeat"])): r for r in eval_d_main
    })
    ev_map: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for (g, tid, rep), r in ep_map.items():
        for ev in r.get("action_events") or []:
            ev_map[(g, tid, rep, int(ev["step"]))] = ev

    step_idx: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    actual_mismatch = 0
    for s in step_rows:
        key = (str(s["group"]), str(s["task_id"]), int(s["repeat"]), int(s["step"]))
        if key in step_idx:
            raise AssertionError(f"Duplicate Section-II key: {key}")
        step_idx[key] = s
        ev = ev_map.get(key)
        if ev is None or str(ev.get("command") or "") != str(s.get("actual_action") or ""):
            actual_mismatch += 1

    rec_actual_mismatch = 0
    rec_full_mismatch = 0
    rec_repro_mismatch = 0
    rec_missing_s2 = 0
    win_keys = set()
    for r in rec_rows:
        key = ("B", str(r["task_id"]), int(r["repeat"]), int(r["step"]))
        win_keys.add((str(r["task_id"]), int(r["repeat"]), str(r["item"])))
        s = step_idx.get(key)
        if s is None:
            rec_missing_s2 += 1
            continue
        if str(r.get("actual_action") or "") != str(s.get("actual_action") or ""):
            rec_actual_mismatch += 1
        if str(r.get("full_action") or "") != str(s.get("full_action") or ""):
            rec_full_mismatch += 1
        if bool(r.get("full_repro_ok")) != bool(s.get("full_repro_ok")):
            rec_repro_mismatch += 1

    # Goal-aligned counts across the 19 recovery windows
    lab_map = {
        (str(x["group"]), str(x["task_id"]), int(x["repeat"])): x for x in corrected_labels
    }
    n_goal_aligned_win = 0
    n_wrong_item_win = 0
    for tid, rep, item in sorted(win_keys):
        lb = lab_map.get(("B", tid, rep)) or {}
        tmatch = str(lb.get("first_target_type_match", "")).lower() in ("true", "1")
        if tmatch:
            n_goal_aligned_win += 1
        else:
            n_wrong_item_win += 1

    return {
        "n_section2_steps": len(step_rows),
        "n_section3_rows": len(rec_rows),
        "n_b_main_eps": len(eval_b_main),
        "n_d_main_eps": len(eval_d_main),
        "n_hyp_rows": len(hyp_rows),
        "n_recovery_windows": len(win_keys),
        "n_goal_aligned_windows": n_goal_aligned_win,
        "n_wrong_item_windows": n_wrong_item_win,
        "section2_actual_mismatch": actual_mismatch,
        "section3_missing_in_section2": rec_missing_s2,
        "section3_actual_mismatch": rec_actual_mismatch,
        "section3_full_mismatch": rec_full_mismatch,
        "section3_repro_mismatch": rec_repro_mismatch,
        "smoke_mixed_in": any(s.get("is_smoke") for s in step_rows),
        "all_ok": (
            actual_mismatch == 0
            and rec_missing_s2 == 0
            and rec_actual_mismatch == 0
            and rec_full_mismatch == 0
            and rec_repro_mismatch == 0
        ),
    }


def analyze_stage1_cancellation(
    step_rows: list[dict[str, Any]],
    rec_rows: list[dict[str, Any]],
    eval_b_main: list[dict[str, Any]],
    hyp_rows: list[dict[str, Any]],
    corrected_labels: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build per-window x role Stage-1 cancellation rows, joint failure/recovery rows, and summary."""
    step_idx = {
        (str(s["group"]), str(s["task_id"]), int(s["repeat"]), int(s["step"])): s
        for s in step_rows
    }
    ep_b = {(str(r["task_id"]), int(r["repeat"])): r for r in eval_b_main}
    hyp_b = {
        (str(r["task_id"]), int(r["repeat"])): r
        for r in hyp_rows if str(r["group"]) == "B"
    }
    lab_b = {
        (str(r["task_id"]), int(r["repeat"])): r
        for r in corrected_labels if str(r["group"]) == "B"
    }

    # Group recovery rows by (task_id, repeat, item, anchor_role, step)
    grouped: dict[tuple[str, int, str, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rec_rows:
        key = (str(r["task_id"]), int(r["repeat"]), str(r["item"]), str(r["anchor_role"]), int(r["step"]))
        grouped[key][str(r["variant"])] = r

    cancel_rows: list[dict[str, Any]] = []
    win_role_map: dict[tuple[str, int, str], dict[str, dict[str, Any]]] = defaultdict(dict)

    for (tid, rep, item, role, step), vmap in sorted(grouped.items()):
        s2 = step_idx[("B", tid, rep, step)]
        ep = ep_b[(tid, rep)]
        lb = lab_b[(tid, rep)]
        hb = hyp_b[(tid, rep)]
        pfx_sha = history_prefix_fingerprint(ep, step)

        a_actual = str(s2["actual_action"])
        a_full = str(s2["full_action"] or "")
        a_empty = str(s2["empty_action"] or "")
        full_repro = bool(s2["full_repro_ok"])
        empty_ok = bool(s2["empty_parse_ok"])
        stage1_diff = bool(s2["is_diff_step"])
        eq_act_empty_alf = actions_equal_alf(a_actual, a_empty)
        eq_act_empty_raw = actions_equal_tage_raw(a_actual, a_empty)
        s2_sel = bool(s2["is_stage2_selected"])

        def _vinfo(vname: str) -> tuple[str, bool, bool]:
            vr = vmap.get(vname)
            if vr is None:
                return "", False, False
            pa = str(vr.get("parsed_action") or "")
            pok = bool(vr.get("parse_ok"))
            rel = bool(full_repro and pok and pa and not actions_equal_alf(pa, a_actual))
            return pa, pok, rel

        a_dh, ok_dh, rel_dh = _vinfo("drop_H")
        a_rh, ok_rh, rel_rh = _vinfo("replace_H_neutral")
        a_dr, ok_dr, rel_dr = _vinfo("drop_R")
        a_rr, ok_rr, rel_rr = _vinfo("revert_R_orig")

        cancel_h = bool(full_repro and eq_act_empty_alf and rel_dh)
        cancel_r = bool(full_repro and eq_act_empty_alf and rel_dr)

        miss_cat_r = classify_miss_category(
            full_repro_ok=full_repro,
            empty_parse_ok=empty_ok,
            variant_parse_ok=ok_dr,
            variant_action=a_dr,
            actual_action=a_actual,
            empty_action=a_empty,
            is_stage2_selected=s2_sel,
            has_loo_data=("drop_R" in vmap),
        )
        miss_cat_h = classify_miss_category(
            full_repro_ok=full_repro,
            empty_parse_ok=empty_ok,
            variant_parse_ok=ok_dh,
            variant_action=a_dh,
            actual_action=a_actual,
            empty_action=a_empty,
            is_stage2_selected=s2_sel,
            has_loo_data=("drop_H" in vmap),
        )

        # Distinguish 4 Section-I metrics explicitly
        target_type_match = str(lb.get("first_target_type_match", "")).lower() in ("true", "1")
        explicit_action_ok = str(lb.get("final_explicit_action_success", "")).lower() in ("true", "1")
        goal_aligned_ok = str(lb.get("final_goal_aligned_success", "")).lower() in ("true", "1")
        task_ok = bool(ep.get("correct"))

        row = {
            "task_id": tid,
            "repeat": rep,
            "item": item,
            "target_type": str(lb.get("target_type", "")),
            "explicit_action_success": int(explicit_action_ok),
            "target_type_match": int(target_type_match),
            "goal_aligned_success": int(goal_aligned_ok),
            "task_success": int(task_ok),
            "anchor_role": role,
            "step": step,
            "history_prefix_sha": pfx_sha[:16],
            "A_actual": a_actual,
            "A_full": a_full,
            "A_empty": a_empty,
            "A_drop_H": a_dh,
            "A_replace_H_neutral": a_rh,
            "A_drop_R": a_dr,
            "A_revert_R_orig": a_rr,
            "FullRepro": int(full_repro),
            "Stage1Diff": int(stage1_diff),
            "ActualEqEmpty_alf": int(eq_act_empty_alf),
            "ActualEqEmpty_raw": int(eq_act_empty_raw),
            "Stage2Selected": int(s2_sel),
            "B_selected_step": str(hb.get("selected_step", "")),
            "ReliableDropH": int(rel_dh),
            "ReliableReplaceH": int(rel_rh),
            "ReliableDropR": int(rel_dr),
            "ReliableRevertR": int(rel_rr),
            "Cancellation_H": int(cancel_h),
            "Cancellation_R": int(cancel_r),
            "MissCategory_R": miss_cat_r,
            "MissCategory_H": miss_cat_h,
        }
        cancel_rows.append(row)
        win_role_map[(tid, rep, item)][role] = row

    # JointFailureRecovery strictly on same (task_id, repeat, item)
    joint_rows: list[dict[str, Any]] = []
    for (tid, rep, item), rmap in sorted(win_role_map.items()):
        fh = rmap.get("failed_heat")
        rt = rmap.get("retry")
        hb = hyp_b[(tid, rep)]
        ep = ep_b[(tid, rep)]
        h_mode = str(hb.get("H_orig_mode", ""))
        r_mode = str(hb.get("R_orig_mode", ""))
        r_rel_mode = str(hb.get("R_rel_mode", ""))
        rel_h_fh = bool(fh and fh["ReliableDropH"])
        rel_h_rep_fh = bool(fh and fh["ReliableReplaceH"])
        rel_r_rt = bool(rt and rt["ReliableDropR"])
        rel_r_rev_rt = bool(rt and rt["ReliableRevertR"])
        joint = bool(rel_h_fh and rel_r_rt)
        h_pos = h_mode == "credit_pos"
        r_idle = "idle" in r_mode
        r_rel_idle = "idle" in r_rel_mode
        joint_rows.append({
            "task_id": tid,
            "repeat": rep,
            "item": item,
            "target_type_match": int(fh["target_type_match"]) if fh else 0,
            "goal_aligned_success": int(fh["goal_aligned_success"]) if fh else 0,
            "task_success": int(bool(ep.get("correct"))),
            "failed_heat_step": int(fh["step"]) if fh else "",
            "retry_step": int(rt["step"]) if rt else "",
            "failed_heat_prefix_sha": str(fh["history_prefix_sha"]) if fh else "",
            "retry_prefix_sha": str(rt["history_prefix_sha"]) if rt else "",
            "ReliableDropH_failed_heat": int(rel_h_fh),
            "ReliableReplaceH_failed_heat": int(rel_h_rep_fh),
            "ReliableDropR_retry": int(rel_r_rt),
            "ReliableRevertR_retry": int(rel_r_rev_rt),
            "JointFailureRecovery": int(joint),
            "B_selected_step": str(hb.get("selected_step", "")),
            "H_orig_mode": h_mode,
            "R_orig_mode": r_mode,
            "R_rel_mode": r_rel_mode,
            "H_credit_pos": int(h_pos),
            "R_idle_orig": int(r_idle),
            "R_idle_rel": int(r_rel_idle),
            "Joint_and_Hpos": int(joint and h_pos),
            "Joint_and_Ridle_orig": int(joint and r_idle),
            "Joint_and_Hpos_and_Ridle_orig": int(joint and h_pos and r_idle),
            "Joint_and_Hpos_and_Ridle_rel": int(joint and h_pos and r_rel_idle),
        })

    # Summarize scopes & cancellations across all 5 roles
    def _scope_cats(scope_rows: list[dict[str, Any]], col: str) -> dict[str, int]:
        return dict(Counter(r[col] for r in scope_rows))

    retry_rows = [r for r in cancel_rows if r["anchor_role"] == "retry"]
    fh_rows = [r for r in cancel_rows if r["anchor_role"] == "failed_heat"]

    def _role_cancel_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for role in ANCHOR_ROLES:
            sub = [r for r in rows if r["anchor_role"] == role]
            out[role] = {
                "n": len(sub),
                "n_full_repro": sum(r["FullRepro"] for r in sub),
                "n_stage1_diff": sum(r["Stage1Diff"] for r in sub),
                "n_rel_drop_H": sum(r["ReliableDropH"] for r in sub),
                "n_rel_rep_H": sum(r["ReliableReplaceH"] for r in sub),
                "n_rel_drop_R": sum(r["ReliableDropR"] for r in sub),
                "n_rel_rev_R": sum(r["ReliableRevertR"] for r in sub),
                "cancel_H": sum(r["Cancellation_H"] for r in sub),
                "cancel_R": sum(r["Cancellation_R"] for r in sub),
            }
        return out

    # Deduplicated prefix counts for B's failed_heat credit_pos
    b_fh_pos_rows = [
        r for r in fh_rows
        if str(hyp_b[(r["task_id"], r["repeat"])].get("H_orig_mode")) == "credit_pos"
        and str(hyp_b[(r["task_id"], r["repeat"])].get("selected_step")) == str(r["step"])
    ]
    b_fh_pos_unique_pfx = sorted({r["history_prefix_sha"] for r in b_fh_pos_rows})

    def _joint_summary(sub: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_windows": len(sub),
            "n_tasks": len({r["task_id"] for r in sub}),
            "n_unique_fh_prefixes": len({r["failed_heat_prefix_sha"] for r in sub}),
            "n_unique_retry_prefixes": len({r["retry_prefix_sha"] for r in sub}),
            "joint_count": sum(r["JointFailureRecovery"] for r in sub),
            "joint_tasks": sorted({r["task_id"] for r in sub if r["JointFailureRecovery"]}),
            "joint_and_Hpos": sum(r["Joint_and_Hpos"] for r in sub),
            "joint_and_Ridle_orig": sum(r["Joint_and_Ridle_orig"] for r in sub),
            "joint_and_Hpos_and_Ridle_orig": sum(r["Joint_and_Hpos_and_Ridle_orig"] for r in sub),
            "joint_and_Hpos_and_Ridle_rel": sum(r["Joint_and_Hpos_and_Ridle_rel"] for r in sub),
        }

    retry_by_task: dict[str, dict[str, int]] = {}
    for tid in sorted({r["task_id"] for r in retry_rows}):
        ts = [r for r in retry_rows if r["task_id"] == tid]
        retry_by_task[tid] = dict(Counter(r["MissCategory_R"] for r in ts))

    summary = {
        "role_summary_all19": _role_cancel_summary(cancel_rows),
        "role_summary_goal_aligned15": _role_cancel_summary([r for r in cancel_rows if r["target_type_match"] == 1]),
        "role_summary_wrong_item4": _role_cancel_summary([r for r in cancel_rows if r["target_type_match"] == 0]),
        "retry_miss_categories_all19": _scope_cats(retry_rows, "MissCategory_R"),
        "retry_miss_categories_goal_aligned15": _scope_cats([r for r in retry_rows if r["target_type_match"] == 1], "MissCategory_R"),
        "retry_miss_categories_wrong_item4": _scope_cats([r for r in retry_rows if r["target_type_match"] == 0], "MissCategory_R"),
        "retry_miss_categories_by_task": retry_by_task,
        "failed_heat_miss_categories_all19": _scope_cats(fh_rows, "MissCategory_H"),
        "failed_heat_miss_categories_goal_aligned15": _scope_cats([r for r in fh_rows if r["target_type_match"] == 1], "MissCategory_H"),
        "b_failed_heat_H_credit_pos_episodes": len(b_fh_pos_rows),
        "b_failed_heat_H_credit_pos_unique_prefixes": len(b_fh_pos_unique_pfx),
        "b_failed_heat_H_credit_pos_prefix_shas": b_fh_pos_unique_pfx,
        "joint_all19": _joint_summary(joint_rows),
        "joint_goal_aligned15": _joint_summary([r for r in joint_rows if r["target_type_match"] == 1]),
        "joint_wrong_item4": _joint_summary([r for r in joint_rows if r["target_type_match"] == 0]),
    }
    return cancel_rows, joint_rows, summary


# ---------------------------------------------------------------------------
# Experiment 2: Generic Recovery Detector & Step Selection Policy Comparison
# ---------------------------------------------------------------------------

def _explicit_state_change_ok(verb: str, target: str, secondary: str, obs_l: str) -> bool:
    """Strictly verify explicit positive ALFWorld environment feedback on the exact target."""
    if not obs_l or "nothing happens" in obs_l:
        return False
    if verb in ("heat", "cool", "clean"):
        m = re.match(rf"^you {verb} the (.+?) using the (.+?)\.?$", obs_l)
        return bool(m and _norm_obj(m.group(1)) == target and (not secondary or _norm_obj(m.group(2)) == secondary))
    if verb == "use":
        m = re.match(r"^you turn on the (.+?)\.?$", obs_l)
        return bool(m and _norm_obj(m.group(1)) == target)
    return False


def detect_generic_recovery_events(
    action_events: list[dict[str, Any]],
    verbs: tuple[str, ...] = ("heat", "cool", "clean", "use"),
) -> list[dict[str, Any]]:
    """Strictly generic same-(verb, target, secondary) failure->success detector.

    Uses ONLY observed command & observation text. Zero task_id, skill_id, family,
    final reward, or LOO flip leakage.
    """
    pending_fail: dict[tuple[str, str, str], tuple[int, str, str]] = {}
    events: list[dict[str, Any]] = []
    for idx, ev in enumerate(action_events, 1):
        sid = int(ev.get("step") or idx)
        cmd = str(ev.get("command") or "").strip()
        obs = str(ev.get("observation") if ev.get("observation") is not None else "").strip()
        obs_l = obs.lower()
        verb, target, secondary = _parse_cmd_strict(cmd)
        if verb not in verbs or not target:
            continue
        key = (verb, target, secondary)
        nothing = bool(ev.get("nothing_happens")) or ("nothing happens" in obs_l)
        if nothing:
            if key not in pending_fail:
                pending_fail[key] = (sid, cmd, obs)
            continue
        if key in pending_fail and _explicit_state_change_ok(verb, target, secondary, obs_l):
            f_step, f_cmd, f_obs = pending_fail.pop(key)
            events.append({
                "verb": verb,
                "target": target,
                "secondary": secondary,
                "fail_step": f_step,
                "retry_step": sid,
                "delta_steps": sid - f_step,
                "fail_cmd": f_cmd,
                "fail_obs": f_obs,
                "retry_cmd": cmd,
                "retry_obs": obs,
            })
    return events


def _orig_select_steps(
    diff_steps: list[dict[str, Any]],
    reward: float,
    r_ref: float,
    max_steps: int,
) -> list[int]:
    if not diff_steps or max_steps <= 0:
        return []
    if reward < r_ref:
        frics = [d for d in diff_steps if d.get("friction_adj")]
        if frics:
            first = min(frics, key=lambda d: int(d["step"]))
            rem = [d for d in diff_steps if int(d["step"]) != int(first["step"])]
            rem.sort(key=lambda d: int(d["step"]), reverse=True)
            chosen = [first] + rem[: max(0, max_steps - 1)]
        else:
            chosen = sorted(diff_steps, key=lambda d: int(d["step"]), reverse=True)[:max_steps]
    else:
        if len(diff_steps) <= max_steps:
            chosen = list(diff_steps)
        else:
            chosen = [diff_steps[0], diff_steps[-1]][:max_steps]
    return [int(d["step"]) for d in chosen]


def select_steps_for_policy(
    policy: str,
    all_steps: list[dict[str, Any]],
    diff_steps: list[dict[str, Any]],
    reward: float,
    r_ref: float,
    generic_events: list[dict[str, Any]],
    oracle_windows: list[dict[str, Any]] | None = None,
) -> list[int]:
    """Select Stage-2 steps under Policies A-H (strictly deterministic, zero LLM calls)."""
    diff_set = {int(d["step"]) for d in diff_steps}
    rel_diff = [d for d in diff_steps if bool(d.get("full_repro_ok"))]

    if policy == "A_Original":
        return _orig_select_steps(diff_steps, reward, r_ref, max_steps=1)
    if policy == "B_ReproGatedOrig":
        return _orig_select_steps(rel_diff, reward, r_ref, max_steps=1)
    if policy == "C_FirstLast":
        return _orig_select_steps(diff_steps, reward=1.0, r_ref=0.0, max_steps=2)
    if policy == "D_ReliableFirstLast":
        return _orig_select_steps(rel_diff, reward=1.0, r_ref=0.0, max_steps=2)
    if policy == "E_GenericFricRec_InTdiff":
        for ev in generic_events:
            fs, rs = int(ev["fail_step"]), int(ev["retry_step"])
            if fs in diff_set and rs in diff_set:
                return [fs, rs] if fs != rs else [fs]
        # Fallback to original single-step policy if no full pair inside T_diff
        return _orig_select_steps(diff_steps, reward, r_ref, max_steps=1)
    if policy == "F_GenericFricRec_AnyStep":
        if generic_events:
            ev = generic_events[0]
            fs, rs = int(ev["fail_step"]), int(ev["retry_step"])
            return [fs, rs] if fs != rs else [fs]
        return _orig_select_steps(diff_steps, reward, r_ref, max_steps=1)
    if policy == "G_AllTdiff":
        return [int(d["step"]) for d in diff_steps]
    if policy == "H_AllVerifiedRec_Oracle":
        pts: list[int] = []
        for ev in (oracle_windows or generic_events):
            for k in ("fail_step", "retry_step"):
                if ev.get(k) is not None and int(ev[k]) not in pts:
                    pts.append(int(ev[k]))
        return sorted(pts)
    raise ValueError(f"Unknown policy: {policy}")


def evaluate_step_selection_policies(
    step_rows: list[dict[str, Any]],
    cancel_rows: list[dict[str, Any]],
    eval_b_main: list[dict[str, Any]],
    hyp_rows: list[dict[str, Any]],
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Offline coverage & estimated Stage-2 forward call comparison across Policies A-H on B main (20 eps)."""
    policies = [
        ("A_Original", "1"),
        ("B_ReproGatedOrig", "1"),
        ("C_FirstLast", "2"),
        ("D_ReliableFirstLast", "2"),
        ("E_GenericFricRec_InTdiff", "2"),
        ("F_GenericFricRec_AnyStep", "2"),
        ("G_AllTdiff", "unbounded"),
        ("H_AllVerifiedRec_Oracle", "unbounded"),
    ]
    b_steps_by_ep: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for s in step_rows:
        if str(s["group"]) == "B":
            b_steps_by_ep[(str(s["task_id"]), int(s["repeat"]))].append(s)
    for k in b_steps_by_ep:
        b_steps_by_ep[k].sort(key=lambda x: int(x["step"]))

    hyp_b = {(str(r["task_id"]), int(r["repeat"])): r for r in hyp_rows if str(r["group"]) == "B"}
    ep_b = {(str(r["task_id"]), int(r["repeat"])): r for r in eval_b_main}

    # Known anchor steps and reliable H/R effects from Section III
    fh_by_ep: dict[tuple[str, int], dict[str, Any]] = {}
    rt_by_ep: dict[tuple[str, int], dict[str, Any]] = {}
    for c in cancel_rows:
        key = (str(c["task_id"]), int(c["repeat"]))
        if c["anchor_role"] == "failed_heat":
            fh_by_ep[key] = c
        elif c["anchor_role"] == "retry":
            rt_by_ep[key] = c

    total_fh_anchors = len(fh_by_ep)
    total_rt_anchors = len(rt_by_ep)
    total_rel_h = sum(1 for c in fh_by_ep.values() if c["ReliableDropH"])
    total_rel_r = sum(1 for c in rt_by_ep.values() if c["ReliableDropR"])
    total_joint = sum(
        1 for k in set(fh_by_ep) & set(rt_by_ep)
        if fh_by_ep[k]["ReliableDropH"] and rt_by_ep[k]["ReliableDropR"]
    )
    goal_keys = {k for k, c in fh_by_ep.items() if c["target_type_match"] == 1}
    total_rel_r_goal = sum(1 for k in goal_keys if rt_by_ep.get(k, {}).get("ReliableDropR"))

    out: list[dict[str, Any]] = []
    for pname, max_str in policies:
        tot_sel = 0
        nonrepro_sel = 0
        pf_sel = 0
        unknown_loo = 0
        cov_fh = 0
        cov_rt = 0
        cov_rel_h = 0
        cov_rel_r = 0
        cov_rel_r_goal = 0
        cov_joint = 0
        cov_tasks_h: set[str] = set()
        cov_tasks_r: set[str] = set()
        cov_tasks_joint: set[str] = set()
        n_generic_found_eps = 0
        n_fallback_eps = 0
        est_calls = 0

        for key in sorted(ep_b):
            ep = ep_b[key]
            all_s = b_steps_by_ep[key]
            s_by_num = {int(s["step"]): s for s in all_s}
            diff_s = [s for s in all_s if bool(s["is_diff_step"])]
            hb = hyp_b[key]
            rew = 1.0 if ep.get("correct") else 0.0
            r_ref = float(hb["r_ref"])
            gen_evs = detect_generic_recovery_events(ep.get("action_events") or [])
            if gen_evs:
                n_generic_found_eps += 1
            if pname in ("E_GenericFricRec_InTdiff", "F_GenericFricRec_AnyStep"):
                diff_set = {int(d["step"]) for d in diff_s}
                has_pair = (
                    any(int(ev["fail_step"]) in diff_set and int(ev["retry_step"]) in diff_set for ev in gen_evs)
                    if pname == "E_GenericFricRec_InTdiff"
                    else bool(gen_evs)
                )
                if not has_pair:
                    n_fallback_eps += 1

            chosen = select_steps_for_policy(pname, all_s, diff_s, rew, r_ref, gen_evs, oracle_windows=gen_evs)
            tot_sel += len(chosen)
            # Estimated Stage-2 forward calls = top_k LOO calls per selected step
            # (Policy B/D also require 1 full-memory forward per diff step to gate reproducibility!)
            est_calls += len(chosen) * top_k
            if pname in ("B_ReproGatedOrig", "D_ReliableFirstLast"):
                est_calls += len(diff_s)

            for st_num in chosen:
                so = s_by_num.get(st_num)
                if so is None:
                    unknown_loo += 1
                    continue
                if not bool(so["full_repro_ok"]):
                    nonrepro_sel += 1
                if not bool(so["full_parse_ok"]) or not bool(so["empty_parse_ok"]):
                    pf_sel += 1
                # Check if we actually have LOO data for this step (either Section II selected OR Section III anchor)
                has_s2_loo = bool(so.get("loo"))
                fh = fh_by_ep.get(key)
                rt = rt_by_ep.get(key)
                is_known_s3 = (fh and int(fh["step"]) == st_num) or (rt and int(rt["step"]) == st_num)
                if not (has_s2_loo or is_known_s3):
                    unknown_loo += 1

            c_fh = fh_by_ep.get(key)
            c_rt = rt_by_ep.get(key)
            hit_fh = bool(c_fh and int(c_fh["step"]) in chosen)
            hit_rt = bool(c_rt and int(c_rt["step"]) in chosen)
            hit_h_rel = bool(hit_fh and c_fh["ReliableDropH"])
            hit_r_rel = bool(hit_rt and c_rt["ReliableDropR"])
            if hit_fh:
                cov_fh += 1
            if hit_rt:
                cov_rt += 1
            if hit_h_rel:
                cov_rel_h += 1
                cov_tasks_h.add(key[0])
            if hit_r_rel:
                cov_rel_r += 1
                cov_tasks_r.add(key[0])
                if key in goal_keys:
                    cov_rel_r_goal += 1
            if hit_h_rel and hit_r_rel:
                cov_joint += 1
                cov_tasks_joint.add(key[0])

        n_eps = max(1, len(ep_b))
        out.append({
            "policy": pname,
            "max_steps": max_str,
            "n_episodes": len(ep_b),
            "avg_selected_steps": round(tot_sel / n_eps, 3),
            "total_selected_steps": tot_sel,
            "estimated_stage2_forward_calls": est_calls,
            "generic_events_detected_eps": n_generic_found_eps,
            "fallback_to_orig_eps": n_fallback_eps,
            "failed_heat_anchor_cov": f"{cov_fh}/{total_fh_anchors}",
            "failed_heat_anchor_cov_pct": round(100.0 * cov_fh / max(1, total_fh_anchors), 1),
            "retry_anchor_cov": f"{cov_rt}/{total_rt_anchors}",
            "retry_anchor_cov_pct": round(100.0 * cov_rt / max(1, total_rt_anchors), 1),
            "reliable_H_effect_cov": f"{cov_rel_h}/{total_rel_h}",
            "reliable_H_effect_cov_pct": round(100.0 * cov_rel_h / max(1, total_rel_h), 1),
            "reliable_R_effect_cov": f"{cov_rel_r}/{total_rel_r}",
            "reliable_R_effect_cov_pct": round(100.0 * cov_rel_r / max(1, total_rel_r), 1),
            "reliable_R_goal15_cov": f"{cov_rel_r_goal}/{total_rel_r_goal}",
            "joint_effect_cov": f"{cov_joint}/{total_joint}",
            "joint_effect_cov_pct": round(100.0 * cov_joint / max(1, total_joint), 1),
            "selected_nonrepro_rate_pct": round(100.0 * nonrepro_sel / max(1, tot_sel), 1),
            "selected_parse_fail_rate_pct": round(100.0 * pf_sel / max(1, tot_sel), 1),
            "unknown_loo_selected_steps": unknown_loo,
            "indep_tasks_H_cov": len(cov_tasks_h),
            "indep_tasks_R_cov": len(cov_tasks_r),
            "indep_tasks_joint_cov": len(cov_tasks_joint),
            "joint_cov_per_100_est_calls": round(100.0 * (cov_joint / max(1, total_joint)) / max(1.0, est_calls / 100.0), 2),
        })
    return out


# ---------------------------------------------------------------------------
# Experiment 3: Terminal Reward vs Local Evidence Mapping (Rules A-D)
# ---------------------------------------------------------------------------

def evaluate_reward_mapping_rules(
    cancel_rows: list[dict[str, Any]],
    hyp_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate Rules A-D strictly using real Section-III H/R LOO probes on B recovery windows."""
    hyp_b = {(str(r["task_id"]), int(r["repeat"])): r for r in hyp_rows if str(r["group"]) == "B"}
    win_map: dict[tuple[str, int, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for c in cancel_rows:
        win_map[(str(c["task_id"]), int(c["repeat"]), str(c["item"]))][str(c["anchor_role"])] = c

    rows: list[dict[str, Any]] = []
    for (tid, rep, item), rmap in sorted(win_map.items()):
        fh = rmap["failed_heat"]
        rt = rmap["retry"]
        hb = hyp_b[(tid, rep)]
        task_ok = bool(fh["task_success"])
        tmatch = int(fh["target_type_match"])
        rew = 1.0 if task_ok else 0.0
        r_ref = float(hb["r_ref"])

        for skill, col in ((SKILL_H_ID, "ReliableDropH"), (SKILL_R_ID, "ReliableDropR")):
            fh_known = bool(fh["FullRepro"])
            rt_known = bool(rt["FullRepro"])
            fh_eff = bool(fh[col]) if fh_known else None
            rt_eff = bool(rt[col]) if rt_known else None

            # Rule A: Original single-step + terminal reward
            mode_a = str(hb["H_orig_mode"] if skill == SKILL_H_ID else hb["R_orig_mode"])
            du_a = float(hb["H_orig_du"] if skill == SKILL_H_ID else hb["R_orig_du"])
            sign_a = "pos" if mode_a == "credit_pos" else ("neg" if mode_a == "credit_neg" else "idle")

            # Rule B: Failure + Recovery + max_t Excl + Terminal reward
            if not fh_known and not rt_known:
                sign_b, du_b = "UNKNOWN", None
            elif (fh_eff is True) or (rt_eff is True):
                if rew >= r_ref:
                    sign_b, du_b = "pos", round(0.5 * (rew - r_ref), 6)
                else:
                    sign_b, du_b = "neg", round(-1.0 * (r_ref - rew), 6)
            elif (fh_eff is False) and (rt_eff is False):
                sign_b, du_b = "idle", 0.0
            else:
                sign_b, du_b = "UNKNOWN", None

            # Rule C: Failure + Recovery + Positive Credit Veto on explicit failure
            # Only recovery step can produce positive credit; explicit failure step cannot receive pos credit.
            if rt_eff is True and rew >= r_ref:
                sign_c = "mixed_pos_veto_fail" if fh_eff is True else "pos"
                du_c = round(0.5 * (rew - r_ref), 6)
            elif fh_eff is True:
                sign_c = "vetoed_fail_no_pos" if rew >= r_ref else "neg"
                du_c = 0.0 if rew >= r_ref else round(-1.0 * (r_ref - rew), 6)
            elif rt_eff is None or fh_eff is None:
                sign_c, du_c = "UNKNOWN", None
            else:
                sign_c, du_c = "idle", 0.0

            # Rule D: Signed Local Evidence (failure=neg, recovery=pos)
            if fh_eff is True and rt_eff is True:
                local_cat = "mixed_local_effect"
            elif fh_eff is True and rt_eff is False:
                local_cat = "negative_only"
            elif fh_eff is False and rt_eff is True:
                local_cat = "positive_only"
            elif fh_eff is False and rt_eff is False:
                local_cat = "no_local_effect"
            else:
                local_cat = "unknown"

            rows.append({
                "task_id": tid,
                "repeat": rep,
                "item": item,
                "target_type_match": tmatch,
                "task_success": int(task_ok),
                "skill_id": skill,
                "failed_heat_known": int(fh_known),
                "retry_known": int(rt_known),
                "failure_effect": "UNKNOWN" if fh_eff is None else int(fh_eff),
                "recovery_effect": "UNKNOWN" if rt_eff is None else int(rt_eff),
                "RuleA_sign": sign_a,
                "RuleA_du": du_a,
                "RuleB_sign": sign_b,
                "RuleB_du": "" if du_b is None else du_b,
                "RuleC_sign": sign_c,
                "RuleC_du": "" if du_c is None else du_c,
                "RuleD_local_category": local_cat,
                "failed_heat_prefix_sha": fh["history_prefix_sha"],
            })

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        h_sub = [x for x in sub if x["skill_id"] == SKILL_H_ID]
        r_sub = [x for x in sub if x["skill_id"] == SKILL_R_ID]
        by_w_h = {(x["task_id"], x["repeat"], x["item"]): x for x in h_sub}
        by_w_r = {(x["task_id"], x["repeat"], x["item"]): x for x in r_sub}
        both_pos_b = sum(
            1 for k in by_w_h
            if by_w_h[k]["RuleB_sign"] == "pos" and by_w_r[k]["RuleB_sign"] == "pos"
        )
        h_fail_r_rec_both_pos = sum(
            1 for k in by_w_h
            if by_w_h[k]["failure_effect"] == 1
            and by_w_r[k]["recovery_effect"] == 1
            and by_w_h[k]["RuleB_sign"] == "pos"
            and by_w_r[k]["RuleB_sign"] == "pos"
        )
        return {
            "n_windows": len(h_sub),
            "both_H_and_R_pos_RuleB": both_pos_b,
            "H_fail_R_rec_both_pos_RuleB": h_fail_r_rec_both_pos,
            "H_RuleA": dict(Counter(x["RuleA_sign"] for x in h_sub)),
            "H_RuleB": dict(Counter(x["RuleB_sign"] for x in h_sub)),
            "H_RuleC": dict(Counter(x["RuleC_sign"] for x in h_sub)),
            "H_RuleD": dict(Counter(x["RuleD_local_category"] for x in h_sub)),
            "R_RuleA": dict(Counter(x["RuleA_sign"] for x in r_sub)),
            "R_RuleB": dict(Counter(x["RuleB_sign"] for x in r_sub)),
            "R_RuleC": dict(Counter(x["RuleC_sign"] for x in r_sub)),
            "R_RuleD": dict(Counter(x["RuleD_local_category"] for x in r_sub)),
        }

    summary = {
        "all19": _agg(rows),
        "goal_aligned15": _agg([x for x in rows if x["target_type_match"] == 1]),
        "wrong_item4": _agg([x for x in rows if x["target_type_match"] == 0]),
    }
    return rows, summary


# ---------------------------------------------------------------------------
# Experiment 4: Non-Reproduction & Multi-Skill Flip Structure (Cases A-F)
# ---------------------------------------------------------------------------

def analyze_reproduction_flip_structure(
    step_rows: list[dict[str, Any]],
    hyp_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Analyze all 40 Stage-2 selected steps (B/D) for multi-skill simultaneous flip structure."""
    hyp_map = {(str(r["group"]), str(r["task_id"]), int(r["repeat"])): r for r in hyp_rows}
    out_rows: list[dict[str, Any]] = []
    for s in step_rows:
        if not bool(s.get("is_stage2_selected")):
            continue
        loo = list(s.get("loo") or [])
        n_loo = len(loo)
        a_act = str(s.get("actual_action") or "")
        a_full = str(s.get("full_action") or "")
        a_empty = str(s.get("empty_action") or "")
        repro = bool(s.get("full_repro_ok"))
        full_eq_empty = actions_equal_alf(a_full, a_empty)

        m_t = sum(1 for x in loo if not (x.get("parse_ok") and actions_equal_alf(x.get("parsed_action") or "", a_act)))
        m_full_t = sum(1 for x in loo if not (x.get("parse_ok") and actions_equal_alf(x.get("parsed_action") or "", a_full)))

        norm_acts = [_norm_obj(x.get("parsed_action") or "<PARSE_FAIL>") for x in loo]
        cnt = Counter(norm_acts)
        uniq = len(cnt)
        maj_act, maj_cnt = cnt.most_common(1)[0] if cnt else ("", 0)
        maj_ratio = maj_cnt / float(max(1, n_loo))

        n_eq_empty = sum(1 for x in loo if x.get("parse_ok") and actions_equal_alf(x.get("parsed_action") or "", a_empty))
        n_eq_full = sum(1 for x in loo if x.get("parse_ok") and actions_equal_alf(x.get("parsed_action") or "", a_full))
        n_eq_actual = sum(1 for x in loo if x.get("parse_ok") and actions_equal_alf(x.get("parsed_action") or "", a_act))

        all_8_same_alt = (
            n_loo == 8
            and uniq == 1
            and m_t == 8
            and not actions_equal_alf(maj_act, a_act)
        )
        is_8_of_8 = (n_loo == 8 and m_t == 8)
        is_ge5_of_8 = (m_t >= 5)

        # Case flags (not mutually exclusive) + primary classification
        flags = {
            "CaseA": repro and (1 <= m_t <= 4),
            "CaseB": repro and (m_t >= 5),
            "CaseC": (not repro) and full_eq_empty,
            "CaseD": (not repro) and (n_eq_full >= 5),
            "CaseE": (not repro) and (uniq >= 4),
            "CaseF": repro and all_8_same_alt,
        }
        if flags["CaseF"]:
            primary = "CaseF_Repro_All8SameAlt"
        elif flags["CaseB"]:
            primary = "CaseB_Repro_ManyFlip"
        elif flags["CaseA"]:
            primary = "CaseA_Repro_FewFlip"
        elif repro and m_t == 0:
            primary = "Case0_Repro_ZeroFlip"
        elif flags["CaseC"]:
            primary = "CaseC_NonRepro_FullEqEmpty"
        elif flags["CaseD"]:
            primary = "CaseD_NonRepro_LooEqFull"
        elif flags["CaseE"]:
            primary = "CaseE_NonRepro_Dispersed"
        else:
            primary = "CaseOther_NonRepro"

        h = hyp_map.get((str(s["group"]), str(s["task_id"]), int(s["repeat"]))) or {}
        rew = 1.0 if int(h.get("task_success", 0)) else 0.0
        r_ref = float(h.get("r_ref", 0.5))
        orig_pos_cnt = m_t if rew >= r_ref else 0
        orig_neg_cnt = m_t if rew < r_ref else 0
        rel_cnt = m_t if repro else 0
        rel_pos_cnt = rel_cnt if rew >= r_ref else 0
        rel_neg_cnt = rel_cnt if rew < r_ref else 0

        out_rows.append({
            "group": s["group"],
            "task_id": s["task_id"],
            "repeat": s["repeat"],
            "step": s["step"],
            "task_success": int(rew >= 1.0),
            "r_ref": r_ref,
            "full_repro_ok": int(repro),
            "full_eq_empty": int(full_eq_empty),
            "actual_action": a_act,
            "empty_action": a_empty,
            "full_action": a_full,
            "n_loo": n_loo,
            "m_t_vs_actual": m_t,
            "m_full_t_vs_full": m_full_t,
            "loo_unique_count": uniq,
            "loo_majority_action": maj_act,
            "loo_majority_ratio": round(maj_ratio, 4),
            "pct_eq_empty": round(100.0 * n_eq_empty / max(1, n_loo), 1),
            "pct_eq_full": round(100.0 * n_eq_full / max(1, n_loo), 1),
            "pct_eq_actual": round(100.0 * n_eq_actual / max(1, n_loo), 1),
            "all_8_same_alt": int(all_8_same_alt),
            "is_8_of_8": int(is_8_of_8),
            "is_ge5_of_8": int(is_ge5_of_8),
            "CaseA": int(flags["CaseA"]),
            "CaseB": int(flags["CaseB"]),
            "CaseC": int(flags["CaseC"]),
            "CaseD": int(flags["CaseD"]),
            "CaseE": int(flags["CaseE"]),
            "CaseF": int(flags["CaseF"]),
            "primary_case": primary,
            "orig_pos_credits": orig_pos_cnt,
            "orig_neg_credits": orig_neg_cnt,
            "rel_pos_credits": rel_pos_cnt,
            "rel_neg_credits": rel_neg_cnt,
        })

    def _grp_stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "mean_m_t_actual": round(_safe_mean([float(x["m_t_vs_actual"]) for x in sub]) or 0.0, 3),
            "median_m_t_actual": _safe_median([float(x["m_t_vs_actual"]) for x in sub]),
            "mean_m_full_t": round(_safe_mean([float(x["m_full_t_vs_full"]) for x in sub]) or 0.0, 3),
            "rate_8_of_8_pct": round(100.0 * sum(x["is_8_of_8"] for x in sub) / len(sub), 1),
            "rate_ge5_of_8_pct": round(100.0 * sum(x["is_ge5_of_8"] for x in sub) / len(sub), 1),
            "mean_unique_loo_actions": round(_safe_mean([float(x["loo_unique_count"]) for x in sub]) or 0.0, 3),
            "mean_majority_ratio": round(_safe_mean([float(x["loo_majority_ratio"]) for x in sub]) or 0.0, 3),
            "orig_pos_credits_sum": sum(x["orig_pos_credits"] for x in sub),
            "orig_neg_credits_sum": sum(x["orig_neg_credits"] for x in sub),
            "rel_pos_credits_sum": sum(x["rel_pos_credits"] for x in sub),
            "rel_neg_credits_sum": sum(x["rel_neg_credits"] for x in sub),
            "primary_cases": dict(Counter(x["primary_case"] for x in sub)),
            "flag_counts": {k: sum(x[k] for x in sub) for k in ("CaseA", "CaseB", "CaseC", "CaseD", "CaseE", "CaseF")},
        }

    summary = {
        "all_selected": _grp_stats(out_rows),
        "repro_true": _grp_stats([x for x in out_rows if x["full_repro_ok"] == 1]),
        "repro_false": _grp_stats([x for x in out_rows if x["full_repro_ok"] == 0]),
        "by_group": {
            "B_repro_true": _grp_stats([x for x in out_rows if x["group"] == "B" and x["full_repro_ok"] == 1]),
            "B_repro_false": _grp_stats([x for x in out_rows if x["group"] == "B" and x["full_repro_ok"] == 0]),
            "D_repro_true": _grp_stats([x for x in out_rows if x["group"] == "D" and x["full_repro_ok"] == 1]),
            "D_repro_false": _grp_stats([x for x in out_rows if x["group"] == "D" and x["full_repro_ok"] == 0]),
        },
    }
    return out_rows, summary


# ---------------------------------------------------------------------------
# Experiment 5: C8 Anchor Selection Bias & Causal Difficulty Baselines
# ---------------------------------------------------------------------------

def _knn_estimate(
    qvec: np.ndarray,
    hist_qvecs: list[np.ndarray],
    hist_rewards: list[float],
    *,
    knn_j: int = 10,
    knn_w0: float = 3.0,
    beta_smooth: bool = False,
) -> float:
    """Exact TageLedger k-NN reference estimate (strictly over supplied 0..t-1 history)."""
    if not hist_rewards:
        return 0.5
    if beta_smooth:
        r_bar = (1.0 + sum(hist_rewards)) / (2.0 + len(hist_rewards))
    else:
        r_bar = float(np.mean(hist_rewards))
    if not hist_qvecs:
        return round(max(0.05, min(0.95, r_bar)), 4)
    qn = l2_normalize(qvec)
    mat = np.asarray(hist_qvecs, dtype=np.float32)
    sims = np.maximum(mat @ qn, 0.0)
    order = sorted(range(len(sims)), key=lambda i: (round(float(sims[i]), 6), i), reverse=True)[:knn_j]
    num = knn_w0 * r_bar
    den = knn_w0
    for idx in order:
        s = float(sims[int(idx)])
        if s <= 0.0:
            continue
        num += s * float(hist_rewards[int(idx)])
        den += s
    val = num / den if den > 0 else r_bar
    return round(max(0.05, min(0.95, val)), 4)


def analyze_anchor_selection_bias(
    train_rows: list[dict[str, Any]],
    arm_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Recover exact per-episode anchor decisions and compute selection bias P(R=1|anchor) etc."""
    sorted_tr = sorted(train_rows, key=lambda r: int(r.get("global_train_pos", 0)))
    anc_before: list[float] = []
    ep_rows: list[dict[str, Any]] = []
    for pos, r in enumerate(sorted_tr):
        rew = 1.0 if r.get("correct") else 0.0
        n_diff = int(r.get("tage_diff_steps") or 0)
        n_steps = max(1, int(r.get("steps") or len(r.get("action_events") or []) or 1))
        diff_rate = n_diff / float(n_steps)
        anc_added = bool(r.get("tage_anchor_added"))
        fam = str(r.get("stage_family") or r.get("family") or "")
        sr_before = _safe_mean(anc_before)
        ep_rows.append({
            "arm": arm_name,
            "global_train_pos": int(r.get("global_train_pos", pos)),
            "task_id": str(r.get("task_id", "")),
            "family": fam,
            "reward": int(rew),
            "n_diff_steps": n_diff,
            "n_steps": n_steps,
            "diff_rate": round(diff_rate, 4),
            "anchor_added": int(anc_added),
            "anchor_count_before": len(anc_before),
            "anchor_count_after": len(anc_before) + (1 if anc_added else 0),
            "anchor_success_rate_before": "" if sr_before is None else round(sr_before, 4),
            "actual_r_ref": r.get("tage_r_ref"),
        })
        if anc_added:
            anc_before.append(rew)

    def _stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0, "sr": None, "fail_rate": None, "mean_steps": None, "mean_diff": None, "mean_diff_rate": None}
        sr = sum(x["reward"] for x in sub) / float(len(sub))
        return {
            "n": len(sub),
            "sr": round(sr, 4),
            "fail_rate": round(1.0 - sr, 4),
            "mean_steps": round(_safe_mean([float(x["n_steps"]) for x in sub]) or 0.0, 2),
            "mean_diff": round(_safe_mean([float(x["n_diff_steps"]) for x in sub]) or 0.0, 2),
            "mean_diff_rate": round(_safe_mean([float(x["diff_rate"]) for x in sub]) or 0.0, 4),
        }

    anc_yes = [x for x in ep_rows if x["anchor_added"] == 1]
    anc_no = [x for x in ep_rows if x["anchor_added"] == 0]
    wins = [x for x in ep_rows if x["reward"] == 1]
    fails = [x for x in ep_rows if x["reward"] == 0]
    by_fam: dict[str, Any] = {}
    for fam in sorted({x["family"] for x in ep_rows}):
        fsub = [x for x in ep_rows if x["family"] == fam]
        by_fam[fam] = {
            "n": len(fsub),
            "sr": round(sum(x["reward"] for x in fsub) / float(len(fsub)), 4),
            "n_anchors": sum(x["anchor_added"] for x in fsub),
            "anchor_rate": round(sum(x["anchor_added"] for x in fsub) / float(len(fsub)), 4),
            "p_r1_given_anchor": _stats([x for x in fsub if x["anchor_added"] == 1])["sr"],
            "p_r1_given_no_anchor": _stats([x for x in fsub if x["anchor_added"] == 0])["sr"],
        }

    summary = {
        "arm": arm_name,
        "n_train": len(ep_rows),
        "n_anchors": len(anc_yes),
        "n_anchors_success": sum(x["reward"] for x in anc_yes),
        "n_r_ref_095": sum(1 for x in ep_rows if x["actual_r_ref"] is not None and abs(float(x["actual_r_ref"]) - 0.95) < 1e-6),
        "n_r_ref_005": sum(1 for x in ep_rows if x["actual_r_ref"] is not None and abs(float(x["actual_r_ref"]) - 0.05) < 1e-6),
        "anchor_added_true": _stats(anc_yes),
        "anchor_added_false": _stats(anc_no),
        "p_anchor_given_r1": round(sum(x["anchor_added"] for x in wins) / float(max(1, len(wins))), 4),
        "p_anchor_given_r0": round(sum(x["anchor_added"] for x in fails) / float(max(1, len(fails))), 4),
        "cold_start_5_rewards": [x["reward"] for x in ep_rows[:5]],
        "by_family": by_fam,
    }
    return ep_rows, summary


def _ece_10bin(preds: list[float], labels: list[float]) -> float:
    n = len(preds)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(10):
        lo = b / 10.0
        hi = (b + 1) / 10.0
        idxs = [i for i, p in enumerate(preds) if (lo <= p < hi) or (b == 9 and p == 1.0)]
        if not idxs:
            continue
        mp = sum(preds[i] for i in idxs) / len(idxs)
        my = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / float(n)) * abs(mp - my)
    return ece


def evaluate_difficulty_baselines(
    train_rows: list[dict[str, Any]],
    q_vecs_by_tidx: np.ndarray,
    *,
    arm_name: str,
    eta_pos: float = 0.5,
    eta_neg: float = 1.0,
    knn_j: int = 10,
    knn_w0: float = 3.0,
    cold_start_eps: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    """Strictly causal (0..t-1 ONLY) evaluation of Baselines A-F."""
    sorted_tr = sorted(train_rows, key=lambda r: int(r.get("global_train_pos", 0)))
    names = [
        "A_OrigC8_kNN",
        "B_AllHist_kNN",
        "C_AllHist_GlobalMean",
        "D_FixedNeutral_0.5",
        "E_Beta11Smoothed_kNN",
        "F_FamilyHistMean_Oracle",
    ]
    preds_by: dict[str, list[float]] = {k: [] for k in names}
    rewards: list[float] = []
    fams: list[str] = []

    anc_q: list[np.ndarray] = []
    anc_r: list[float] = []
    all_q: list[np.ndarray] = []
    all_r: list[float] = []
    fam_r: dict[str, list[float]] = defaultdict(list)

    for pos, r in enumerate(sorted_tr):
        tidx = int(r["task_idx"])
        qvec = l2_normalize(q_vecs_by_tidx[tidx])
        rew = 1.0 if r.get("correct") else 0.0
        fam = str(r.get("stage_family") or r.get("family") or "")

        p_a = _knn_estimate(qvec, anc_q, anc_r, knn_j=knn_j, knn_w0=knn_w0, beta_smooth=False)
        p_b = _knn_estimate(qvec, all_q, all_r, knn_j=knn_j, knn_w0=knn_w0, beta_smooth=False)
        p_c = round(max(0.05, min(0.95, float(np.mean(all_r)))), 4) if all_r else 0.5
        p_d = 0.5
        p_e = _knn_estimate(qvec, all_q, all_r, knn_j=knn_j, knn_w0=knn_w0, beta_smooth=True)
        fr = fam_r.get(fam) or []
        p_f = round(max(0.05, min(0.95, float(np.mean(fr)))), 4) if fr else 0.5

        preds_by["A_OrigC8_kNN"].append(p_a)
        preds_by["B_AllHist_kNN"].append(p_b)
        preds_by["C_AllHist_GlobalMean"].append(p_c)
        preds_by["D_FixedNeutral_0.5"].append(p_d)
        preds_by["E_Beta11Smoothed_kNN"].append(p_e)
        preds_by["F_FamilyHistMean_Oracle"].append(p_f)
        rewards.append(rew)
        fams.append(fam)

        # Update histories strictly AFTER predicting step t
        n_diff = int(r.get("tage_diff_steps") or 0)
        if pos < cold_start_eps or n_diff == 0:
            anc_q.append(qvec)
            anc_r.append(rew)
        all_q.append(qvec)
        all_r.append(rew)
        fam_r[fam].append(rew)

    out_rows: list[dict[str, Any]] = []
    eps = 1e-6
    for nm in names:
        ps = preds_by[nm]
        brier = sum((p - y) ** 2 for p, y in zip(ps, rewards)) / float(max(1, len(ps)))
        logloss = -sum(
            y * math.log(max(eps, min(1.0 - eps, p))) + (1.0 - y) * math.log(max(eps, min(1.0 - eps, 1.0 - p)))
            for p, y in zip(ps, rewards)
        ) / float(max(1, len(ps)))
        ece = _ece_10bin(ps, rewards)
        du_pos_list = [eta_pos * (1.0 - p) for p in ps]
        du_neg_list = [-eta_neg * p for p in ps]
        ber_list = [(eta_neg * p) / max(eps, eta_pos * (1.0 - p)) for p in ps]
        pstar_list = [(eta_neg * p) / max(eps, eta_pos * (1.0 - p) + eta_neg * p) for p in ps]
        fam_means = {
            f: round(_safe_mean([p for p, fm in zip(ps, fams) if fm == f]) or 0.0, 4)
            for f in sorted(set(fams))
        }
        out_rows.append({
            "arm": arm_name,
            "baseline": nm,
            "n_episodes": len(ps),
            "mean_r_ref": round(_safe_mean(ps) or 0.0, 4),
            "std_r_ref": round(_safe_std(ps) or 0.0, 4),
            "min_r_ref": round(min(ps), 4) if ps else "",
            "max_r_ref": round(max(ps), 4) if ps else "",
            "rate_r_ref_095_pct": round(100.0 * sum(1 for p in ps if abs(p - 0.95) < 1e-6) / max(1, len(ps)), 1),
            "rate_r_ref_005_pct": round(100.0 * sum(1 for p in ps if abs(p - 0.05) < 1e-6) / max(1, len(ps)), 1),
            "brier_score": round(brier, 4),
            "log_loss": round(logloss, 4),
            "ece_10bin": round(ece, 4),
            "mean_du_pos_e1": round(_safe_mean(du_pos_list) or 0.0, 4),
            "mean_du_neg_e1": round(_safe_mean(du_neg_list) or 0.0, 4),
            "median_break_even_ratio": round(_safe_median(ber_list) or 0.0, 2),
            "mean_p_star": round(_safe_mean(pstar_list) or 0.0, 4),
            "median_p_star": round(_safe_median(pstar_list) or 0.0, 4),
            "r_ref_heat_mean": fam_means.get("pick_heat_then_place_in_recep", ""),
            "r_ref_cool_mean": fam_means.get("pick_cool_then_place_in_recep", ""),
            "r_ref_pick_mean": fam_means.get("pick_and_place_simple", ""),
            "r_ref_two_mean": fam_means.get("pick_two_obj_and_place", ""),
        })
    return out_rows, preds_by


# ---------------------------------------------------------------------------
# Experiment 6: Credit Mass Distribution & Exact 6-Decimal Static Replay
# ---------------------------------------------------------------------------

def _m_bucket(m: int) -> str:
    if m == 1:
        return "m=1"
    if m == 2:
        return "m=2"
    if m <= 4:
        return "m=3-4"
    if m <= 7:
        return "m=5-7"
    return "m=8"


def analyze_credit_mass_distribution(
    train_rows: list[dict[str, Any]],
    arm_name: str,
    *,
    is_openloop: bool = False,
    eta_pos: float = 0.5,
    eta_neg: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute episode-level credit mass & m concentration buckets across real train JSONLs."""
    sorted_tr = sorted(train_rows, key=lambda r: int(r.get("global_train_pos", 0)))
    # Pre-index future exposures & credits per node for downstream stats
    future_ret: dict[str, list[int]] = defaultdict(list)
    future_cred: dict[str, list[int]] = defaultdict(list)
    for pos, r in enumerate(sorted_tr):
        for nid, u in (r.get("tage_updates") or {}).items():
            future_ret[nid].append(pos)
            if u.get("mode") in ("credit_pos", "credit_neg"):
                future_cred[nid].append(pos)

    ep_stats: list[dict[str, Any]] = []
    tot_pos_cnt = tot_neg_cnt = tot_idle_cnt = 0
    tot_pos_du = tot_neg_du = tot_idle_du = 0.0
    neg_ge5 = neg_8 = ep_all8_pos = ep_all8_neg = 0

    for pos, r in enumerate(sorted_tr):
        upds = r.get("tage_updates") or {}
        rew = 1.0 if r.get("correct") else 0.0
        r_ref = float(r.get("tage_r_ref") if r.get("tage_r_ref") is not None else 0.5)
        pos_ids = [nid for nid, u in upds.items() if u.get("mode") == "credit_pos"]
        neg_ids = [nid for nid, u in upds.items() if u.get("mode") == "credit_neg"]
        idle_ids = [nid for nid, u in upds.items() if str(u.get("mode", "")).startswith("idle_decay")]
        unp_ids = [nid for nid, u in upds.items() if u.get("mode") == "unprobed_skip"]

        p_du = sum(float(upds[nid].get("du", 0.0)) for nid in pos_ids)
        n_du = sum(float(upds[nid].get("du", 0.0)) for nid in neg_ids)
        i_du = sum(float(upds[nid].get("du", 0.0)) for nid in idle_ids)
        cred_ids = pos_ids + neg_ids
        m = len(cred_ids)
        sum_e = sum(float(upds[nid].get("excl", 0.0)) for nid in cred_ids)

        tot_pos_cnt += len(pos_ids)
        tot_neg_cnt += len(neg_ids)
        tot_idle_cnt += len(idle_ids)
        tot_pos_du += p_du
        tot_neg_du += n_du
        tot_idle_du += i_du
        if len(neg_ids) >= 5:
            neg_ge5 += len(neg_ids)
        if len(neg_ids) == 8:
            neg_8 += len(neg_ids)
            ep_all8_neg += 1
        if len(pos_ids) == 8:
            ep_all8_pos += 1

        q_id = r.get("quarantined_id")
        q_mode = (upds.get(q_id) or {}).get("mode", "") if q_id else ""
        fut_ret_cnt = sum(sum(1 for p in future_ret[nid] if p > pos) for nid in cred_ids)
        fut_cred_cnt = sum(sum(1 for p in future_cred[nid] if p > pos) for nid in cred_ids)

        ep_stats.append({
            "pos": int(r.get("global_train_pos", pos)),
            "rew": int(rew),
            "r_ref": r_ref,
            "m": m,
            "sum_e": sum_e,
            "pos_du": p_du,
            "neg_du": n_du,
            "idle_du": i_du,
            "total_mag": abs(p_du) + abs(n_du),
            "has_quar": 1 if q_id else 0,
            "q_mode": q_mode,
            "fut_ret": fut_ret_cnt,
            "fut_cred": fut_cred_cnt,
            "retrieved_count": len(upds),
            "pos_cnt": len(pos_ids),
            "neg_cnt": len(neg_ids),
            "idle_cnt": len(idle_ids),
            "unp_cnt": len(unp_ids),
        })

    bucket_rows: list[dict[str, Any]] = []
    for bname in ("m=1", "m=2", "m=3-4", "m=5-7", "m=8"):
        sub = [x for x in ep_stats if x["m"] > 0 and _m_bucket(x["m"]) == bname]
        if not sub:
            bucket_rows.append({
                "arm": arm_name,
                "m_bucket": bname,
                "n_episodes": 0,
                "success_rate": "",
                "mean_r_ref": "",
                "mean_sum_e": "",
                "mean_pos_credit_mass": "",
                "mean_neg_credit_mass": "",
                "mean_total_credit_mag": "",
                "quarantine_rate_pct": "",
                "sum_future_retrievals_credited": 0,
                "sum_future_credits_credited": 0,
            })
            continue
        bucket_rows.append({
            "arm": arm_name,
            "m_bucket": bname,
            "n_episodes": len(sub),
            "success_rate": round(sum(x["rew"] for x in sub) / float(len(sub)), 4),
            "mean_r_ref": round(_safe_mean([x["r_ref"] for x in sub]) or 0.0, 4),
            "mean_sum_e": round(_safe_mean([x["sum_e"] for x in sub]) or 0.0, 4),
            "mean_pos_credit_mass": round(_safe_mean([x["pos_du"] for x in sub]) or 0.0, 4),
            "mean_neg_credit_mass": round(_safe_mean([x["neg_du"] for x in sub]) or 0.0, 4),
            "mean_total_credit_mag": round(_safe_mean([x["total_mag"] for x in sub]) or 0.0, 4),
            "quarantine_rate_pct": round(100.0 * sum(x["has_quar"] for x in sub) / len(sub), 1),
            "sum_future_retrievals_credited": sum(x["fut_ret"] for x in sub),
            "sum_future_credits_credited": sum(x["fut_cred"] for x in sub),
        })

    summary = {
        "arm": arm_name,
        "is_openloop": is_openloop,
        "total_pos_credit_count": tot_pos_cnt,
        "total_pos_credit_du": round(tot_pos_du, 4),
        "total_neg_credit_count": tot_neg_cnt,
        "total_neg_credit_du": round(tot_neg_du, 4),
        "total_idle_count": tot_idle_cnt,
        "total_idle_du": round(tot_idle_du, 4),
        "neg_credits_from_ge5_ep": neg_ge5,
        "neg_credits_from_8_ep": neg_8,
        "episodes_all8_pos": ep_all8_pos,
        "episodes_all8_neg": ep_all8_neg,
    }
    return bucket_rows, summary


def _replay_static_variant(
    sorted_tr: list[dict[str, Any]],
    ledger_entries: dict[str, dict[str, Any]],
    *,
    u_init: float = 0.5,
    eta_pos: float = 0.5,
    eta_neg: float = 1.0,
    delta_idle: float = 0.10,
    alt_r_refs: list[float] | None = None,
    mode: str = "S0",
    pos_scale: float = 1.0,
    neg_scale: float = 1.0,
) -> dict[str, Any]:
    """Exact 6-decimal static replay matching tage_skill/core.py rounding."""
    u_map: dict[str, float] = {nid: u_init for nid in ledger_entries}
    first_le0: dict[str, int | None] = {nid: None for nid in ledger_entries}
    first_le_m05: dict[str, int | None] = {nid: None for nid in ledger_entries}
    u_at_true_q: dict[str, float | None] = {nid: None for nid in ledger_entries}
    traj: dict[str, list[dict[str, Any]]] = defaultdict(list)

    sum_pos = 0.0
    sum_neg = 0.0
    sum_idle = 0.0

    for pos, r in enumerate(sorted_tr):
        gpos = int(r.get("global_train_pos", pos))
        rew = 1.0 if r.get("correct") else 0.0
        r_ref = float(alt_r_refs[pos]) if alt_r_refs is not None else float(r.get("tage_r_ref") if r.get("tage_r_ref") is not None else 0.5)
        upds = r.get("tage_updates") or {}
        n_diff = int(r.get("tage_diff_steps") or 0)
        n_probed = int(r.get("tage_probed_steps") or 0)
        if n_diff == 0:
            idle_scale = 1.0
        elif n_probed <= 0:
            idle_scale = 0.0
        else:
            idle_scale = math.sqrt(min(1.0, float(n_probed) / float(n_diff)))

        cred_ids = [nid for nid, u in upds.items() if u.get("mode") in ("credit_pos", "credit_neg")]
        m = len(cred_ids)
        all8_flip = (len(upds) == 8 and m == 8)

        for nid, u in upds.items():
            if nid not in u_map:
                u_map[nid] = u_init
                first_le0[nid] = None
                first_le_m05[nid] = None
            u_b = u_map[nid]
            umode = str(u.get("mode", ""))
            e_i = float(u.get("excl", 0.0))
            du = 0.0
            if umode in ("credit_pos", "credit_neg"):
                if mode == "S3" and all8_flip:
                    du = 0.0
                else:
                    if alt_r_refs is not None:
                        if rew >= r_ref:
                            raw_du = eta_pos * e_i * (rew - r_ref)
                        else:
                            raw_du = -eta_neg * e_i * (r_ref - rew)
                    else:
                        if umode == "credit_pos":
                            raw_du = eta_pos * e_i * (rew - r_ref)
                        else:
                            raw_du = -eta_neg * e_i * (r_ref - rew)
                    if mode in ("S1", "S6"):
                        du = raw_du / float(m)
                    elif mode == "S4":
                        du = raw_du / math.sqrt(float(m))
                    elif mode in ("S2", "S7"):
                        du = raw_du * (pos_scale if raw_du >= 0 else neg_scale)
                    else:
                        du = raw_du
                    if du >= 0:
                        sum_pos += du
                    else:
                        sum_neg += du
            elif umode in ("idle_decay", "idle_decay_partial"):
                du = -round(delta_idle * idle_scale, 6)
                sum_idle += du
            u_a = round(u_b + du, 6)
            u_map[nid] = u_a
            if first_le0[nid] is None and u_a <= 0.0:
                first_le0[nid] = gpos
            if first_le_m05[nid] is None and u_a <= -0.5:
                first_le_m05[nid] = gpos
            if r.get("quarantined_id") == nid:
                u_at_true_q[nid] = u_a
            if nid in (SKILL_G_ID, SKILL_H_ID, SKILL_R_ID):
                traj[nid].append({"pos": gpos, "u_before": u_b, "du": round(du, 6), "u_after": u_a, "r_ref": r_ref, "m": m, "mode": umode})

    return {
        "u_map": u_map,
        "sum_pos": sum_pos,
        "sum_neg": sum_neg,
        "sum_idle": sum_idle,
        "first_le0": first_le0,
        "first_le_m05": first_le_m05,
        "u_at_true_q": u_at_true_q,
        "traj": dict(traj),
    }


def run_static_score_sensitivity(
    train_rows: list[dict[str, Any]],
    ledger_dict: dict[str, Any],
    alt_b_r_refs: list[float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run S0-S7 static replay on Mode B with exact sign-matched scaling for S2/S7."""
    params = ledger_dict.get("params") or {}
    u_init = float(params.get("u_init", 0.5))
    eta_pos = float(params.get("eta_pos", 0.5))
    eta_neg = float(params.get("eta_neg", 1.0))
    delta_idle = float(params.get("delta_idle", 0.10))
    entries = ledger_dict.get("entries") or {}
    sorted_tr = sorted(train_rows, key=lambda r: int(r.get("global_train_pos", 0)))

    s0 = _replay_static_variant(sorted_tr, entries, u_init=u_init, eta_pos=eta_pos, eta_neg=eta_neg, delta_idle=delta_idle, mode="S0")
    s1 = _replay_static_variant(sorted_tr, entries, u_init=u_init, eta_pos=eta_pos, eta_neg=eta_neg, delta_idle=delta_idle, mode="S1")
    ps2 = s1["sum_pos"] / s0["sum_pos"] if abs(s0["sum_pos"]) > 1e-12 else 1.0
    ns2 = s1["sum_neg"] / s0["sum_neg"] if abs(s0["sum_neg"]) > 1e-12 else 1.0
    s2 = _replay_static_variant(sorted_tr, entries, u_init=u_init, eta_pos=eta_pos, eta_neg=eta_neg, delta_idle=delta_idle, mode="S2", pos_scale=ps2, neg_scale=ns2)
    s3 = _replay_static_variant(sorted_tr, entries, u_init=u_init, eta_pos=eta_pos, eta_neg=eta_neg, delta_idle=delta_idle, mode="S3")
    s4 = _replay_static_variant(sorted_tr, entries, u_init=u_init, eta_pos=eta_pos, eta_neg=eta_neg, delta_idle=delta_idle, mode="S4")

    s5 = _replay_static_variant(sorted_tr, entries, u_init=u_init, eta_pos=eta_pos, eta_neg=eta_neg, delta_idle=delta_idle, alt_r_refs=alt_b_r_refs, mode="S5")
    s6 = _replay_static_variant(sorted_tr, entries, u_init=u_init, eta_pos=eta_pos, eta_neg=eta_neg, delta_idle=delta_idle, alt_r_refs=alt_b_r_refs, mode="S6")
    ps7 = s6["sum_pos"] / s5["sum_pos"] if abs(s5["sum_pos"]) > 1e-12 else 1.0
    ns7 = s6["sum_neg"] / s5["sum_neg"] if abs(s5["sum_neg"]) > 1e-12 else 1.0
    s7 = _replay_static_variant(sorted_tr, entries, u_init=u_init, eta_pos=eta_pos, eta_neg=eta_neg, delta_idle=delta_idle, alt_r_refs=alt_b_r_refs, mode="S7", pos_scale=ps7, neg_scale=ns7)

    variants = [
        ("S0_Original", s0, 1.0, 1.0),
        ("S1_EqualCreditMass", s1, 1.0, 1.0),
        ("S2_SignMatchedScale", s2, ps2, ns2),
        ("S3_All8FlipAbstain", s3, 1.0, 1.0),
        ("S4_SqrtNorm", s4, 1.0, 1.0),
        ("S5_AltDiff_kNN_Only", s5, 1.0, 1.0),
        ("S6_AltDiff_EqualMass", s6, 1.0, 1.0),
        ("S7_AltDiff_MatchedScale", s7, ps7, ns7),
    ]

    exposed_ids = sorted(nid for nid, e in entries.items() if int(e.get("retrieved_count", 0)) > 0)
    unexposed_ids = sorted(nid for nid, e in entries.items() if int(e.get("retrieved_count", 0)) == 0)
    all_ids = sorted(entries.keys())
    orig_active = [nid for nid in exposed_ids if entries[nid].get("status") == "active"]
    orig_quar = [nid for nid in exposed_ids if entries[nid].get("status") != "active"]
    base_u_exp = [s0["u_map"][nid] for nid in exposed_ids]

    # Exact verification against real tage_ledger.json
    max_abs_diff = max(abs(s0["u_map"][nid] - float(entries[nid]["u"])) for nid in all_ids)
    worst_nid = max(all_ids, key=lambda nid: abs(s0["u_map"][nid] - float(entries[nid]["u"])))

    rows: list[dict[str, Any]] = []
    for vname, res, ps, ns in variants:
        for scope, ids in (("exposed", exposed_ids), ("unexposed", unexposed_ids), ("all", all_ids)):
            us = [res["u_map"][nid] for nid in ids]
            rho = spearman_corr(base_u_exp, us) if scope == "exposed" else None
            g_u = res["u_map"].get(SKILL_G_ID, 0.0)
            h_u = res["u_map"].get(SKILL_H_ID, 0.0)
            r_u = res["u_map"].get(SKILL_R_ID, 0.0)
            rows.append({
                "variant": vname,
                "scope": scope,
                "n_nodes": len(ids),
                "pos_scale": round(ps, 6),
                "neg_scale": round(ns, 6),
                "sum_pos_du": round(res["sum_pos"], 6),
                "sum_neg_du": round(res["sum_neg"], 6),
                "sum_idle_du": round(res["sum_idle"], 6),
                "u_mean": round(_safe_mean(us) or 0.0, 6),
                "u_median": round(_safe_median(us) or 0.0, 6),
                "u_std": round(_safe_std(us) or 0.0, 6),
                "n_u_le_0": sum(1 for x in us if x <= 0.0),
                "n_u_le_m05": sum(1 for x in us if x <= -0.5),
                "orig_active_u_le_0": sum(1 for nid in orig_active if res["u_map"][nid] <= 0.0) if scope == "exposed" else "",
                "orig_quar_recovered_gt_0": sum(1 for nid in orig_quar if res["u_map"][nid] > 0.0) if scope == "exposed" else "",
                "spearman_vs_S0": "" if rho is None else round(rho, 6),
                "G_final_u": round(g_u, 6),
                "H_final_u": round(h_u, 6),
                "R_orig_final_u": round(r_u, 6),
                "G_minus_H": round(g_u - h_u, 6),
                "G_first_le_0": "" if res["first_le0"].get(SKILL_G_ID) is None else res["first_le0"][SKILL_G_ID],
                "G_first_le_m05": "" if res["first_le_m05"].get(SKILL_G_ID) is None else res["first_le_m05"][SKILL_G_ID],
                "G_u_at_true_q72": "" if res["u_at_true_q"].get(SKILL_G_ID) is None else round(res["u_at_true_q"][SKILL_G_ID], 6),
                "H_first_le_0": "" if res["first_le0"].get(SKILL_H_ID) is None else res["first_le0"][SKILL_H_ID],
                "H_first_le_m05": "" if res["first_le_m05"].get(SKILL_H_ID) is None else res["first_le_m05"][SKILL_H_ID],
            })

    s1_vs_s2_rho = spearman_corr([s1["u_map"][i] for i in exposed_ids], [s2["u_map"][i] for i in exposed_ids])
    s6_vs_s7_rho = spearman_corr([s6["u_map"][i] for i in exposed_ids], [s7["u_map"][i] for i in exposed_ids])
    summary = {
        "s0_vs_ledger_max_abs_diff": round(max_abs_diff, 8),
        "s0_vs_ledger_worst_node": worst_nid,
        "s1_pos_scale": round(ps2, 6),
        "s1_neg_scale": round(ns2, 6),
        "s6_pos_scale": round(ps7, 6),
        "s6_neg_scale": round(ns7, 6),
        "spearman_S1_vs_S2_exposed": None if s1_vs_s2_rho is None else round(s1_vs_s2_rho, 6),
        "spearman_S6_vs_S7_exposed": None if s6_vs_s7_rho is None else round(s6_vs_s7_rho, 6),
        "trajectories": {
            vname: res["traj"] for vname, res, _, _ in variants
        },
        "exposed_count": len(exposed_ids),
        "unexposed_count": len(unexposed_ids),
    }
    return rows, summary


# ---------------------------------------------------------------------------
# Experiment 7: G / H / R Lifecycle & pos=71 Cross-Method Audit
# ---------------------------------------------------------------------------

def build_ghr_lifecycle(
    train_rows: list[dict[str, Any]],
    m12_texts: list[str],
    static_trajs: dict[str, dict[str, list[dict[str, Any]]]],
    ledger_dict: dict[str, Any],
) -> list[dict[str, Any]]:
    """Reconstruct complete real training exposure lifecycles for G, H, and R_original."""
    sorted_tr = sorted(train_rows, key=lambda r: int(r.get("global_train_pos", 0)))
    entries = ledger_dict.get("entries") or {}

    def _lookup_traj(vname: str, nid: str, gpos: int) -> str:
        tlist = (static_trajs.get(vname) or {}).get(nid) or []
        for item in tlist:
            if int(item["pos"]) == gpos:
                return f"{item['u_after']:.6f}"
        return ""

    rows: list[dict[str, Any]] = []
    for sid, sname in ((SKILL_G_ID, SKILL_G_NAME), (SKILL_H_ID, SKILL_H_NAME), (SKILL_R_ID, SKILL_R_NAME)):
        for pos, r in enumerate(sorted_tr):
            upds = r.get("tage_updates") or {}
            if sid not in upds:
                continue
            gpos = int(r.get("global_train_pos", pos))
            tidx = int(r["task_idx"])
            instr = str(m12_texts[tidx]) if tidx < len(m12_texts) else ""
            ttype = parse_instruction_target_type(instr)
            evs = r.get("action_events") or []
            got_target = any(
                _parse_cmd_strict(str(ev.get("command") or ""))[0] == "take"
                and item_base_type(_parse_cmd_strict(str(ev.get("command") or ""))[1]) == ttype
                and "nothing happens" not in str(ev.get("observation") or "").lower()
                and bool(str(ev.get("observation") or "").strip())
                for ev in evs
            ) if ttype else False
            executed_verb = ""
            fam = str(r.get("stage_family") or r.get("family") or "")
            if "heat" in fam:
                executed_verb = "heat"
            elif "cool" in fam:
                executed_verb = "cool"
            elif "clean" in fam:
                executed_verb = "clean"
            did_verb = any(_parse_cmd_strict(str(ev.get("command") or ""))[0] == executed_verb for ev in evs) if executed_verb else False
            explicit_fail = any(bool(ev.get("nothing_happens")) or bool(ev.get("invalid")) for ev in evs)
            gen_recs = detect_generic_recovery_events(evs)
            upd = upds[sid]
            cred_m = sum(1 for u in upds.values() if u.get("mode") in ("credit_pos", "credit_neg"))
            q_id = r.get("quarantined_id")
            lowest_nid = min(upds.keys(), key=lambda nid: float(upds[nid].get("u_after", 0.0)))
            second_sorted = sorted(upds.keys(), key=lambda nid: float(upds[nid].get("u_after", 0.0)))
            comp_nid = second_sorted[1] if (len(second_sorted) > 1 and second_sorted[0] == sid) else lowest_nid
            rows.append({
                "skill_id": sid,
                "skill_name": sname,
                "skill_version": "R_original" if sid == SKILL_R_ID else "original",
                "global_train_pos": gpos,
                "task_id": str(r.get("task_id", "")),
                "instruction": instr,
                "target_type": ttype,
                "family": fam,
                "correct": int(bool(r.get("correct"))),
                "steps": int(r.get("steps", len(evs))),
                "acquired_target_obj": int(got_target),
                "executed_family_verb": executed_verb,
                "did_family_verb": int(did_verb),
                "any_explicit_failure": int(explicit_fail),
                "n_strict_recoveries": len(gen_recs),
                "hist_excl": upd.get("excl"),
                "hist_mode": upd.get("mode"),
                "hist_du_4dec": upd.get("du"),
                "hist_u_before_4dec": upd.get("u_before"),
                "hist_u_after_4dec": upd.get("u_after"),
                "m_credited_skills_in_ep": cred_m,
                "actual_quarantined_id": q_id or "",
                "actual_quarantine_reason": str(r.get("quarantine_reason") or ""),
                "lowest_u_competitor_id": comp_nid,
                "lowest_u_competitor_u_after_4dec": upds[comp_nid].get("u_after"),
                "S0_u_after": _lookup_traj("S0_Original", sid, gpos),
                "S1_u_after": _lookup_traj("S1_EqualCreditMass", sid, gpos),
                "S2_u_after": _lookup_traj("S2_SignMatchedScale", sid, gpos),
                "S3_u_after": _lookup_traj("S3_All8FlipAbstain", sid, gpos),
                "S4_u_after": _lookup_traj("S4_SqrtNorm", sid, gpos),
                "S5_u_after": _lookup_traj("S5_AltDiff_kNN_Only", sid, gpos),
                "S6_u_after": _lookup_traj("S6_AltDiff_EqualMass", sid, gpos),
                "S7_u_after": _lookup_traj("S7_AltDiff_MatchedScale", sid, gpos),
                "final_ledger_status": (entries.get(sid) or {}).get("status", ""),
            })
    return rows


def audit_pos71_cross_method(
    arm_train_rows: dict[str, list[dict[str, Any]]],
    task_id: str,
    m12_texts: list[str],
) -> list[dict[str, Any]]:
    """Compare all Exp3B methods on pos=71 (alfworld_f2be585853c0208f) matching initial_state_sha256."""
    ref_sha = None
    out: list[dict[str, Any]] = []
    for arm, rows in arm_train_rows.items():
        m = [r for r in rows if str(r.get("task_id")) == task_id]
        if not m:
            continue
        r = m[0]
        sha = str(r.get("initial_state_sha256") or "")
        if arm == "exp3b_mode_b":
            ref_sha = sha
        tidx = int(r["task_idx"])
        instr = str(m12_texts[tidx]) if tidx < len(m12_texts) else ""
        evs = r.get("action_events") or []
        sh = parse_heat_episode_strict(evs, correct=bool(r.get("correct")))
        gen_recs = detect_generic_recovery_events(evs, verbs=("heat",))
        rd = r.get("retrieval_debug") or {}
        ids = [str(x["id"]) for x in (rd.get("skills_meta") or []) + (rd.get("mistakes_meta") or [])]
        last_puts = [
            f"s{ev['step']}:{ev['command']}"
            for ev in evs
            if _parse_cmd_strict(str(ev.get("command") or ""))[0] == "put"
            and "nothing happens" not in str(ev.get("observation") or "").lower()
        ]
        out.append({
            "arm": arm,
            "task_id": task_id,
            "instruction": instr,
            "initial_state_sha256": sha[:16],
            "correct": int(bool(r.get("correct"))),
            "steps": int(r.get("steps", len(evs))),
            "heated_items": ",".join(sorted(sh.get("explicit_heat_success_items") or [])),
            "n_heat_recoveries": len(gen_recs),
            "first_heat_fail_retry": f"{gen_recs[0]['fail_step']}->{gen_recs[0]['retry_step']}" if gen_recs else "",
            "last_puts": "; ".join(last_puts[-3:]),
            "has_R": int(SKILL_R_ID in ids),
            "has_G": int(SKILL_G_ID in ids),
            "has_H": int(SKILL_H_ID in ids),
            "quarantined_id": str(r.get("quarantined_id") or ""),
        })
    for row in out:
        row["sha_matches_mode_b"] = int(bool(ref_sha and row["initial_state_sha256"] == ref_sha[:16]))
    return out


# ---------------------------------------------------------------------------
# Experiment 8: Recovery Prevalence & Cross-Run Validation
# ---------------------------------------------------------------------------

def detect_recovery_prevalence(
    train_rows: list[dict[str, Any]],
    arm_name: str,
    protocol: str,
    scope: str = "strict",
) -> dict[str, Any]:
    """Count strict (heat/cool/clean/use) or extended (take/put/open/close/go_to) same-command recoveries."""
    verbs = ("heat", "cool", "clean", "use") if scope == "strict" else ("take", "put", "open", "close", "go_to")
    n_eps = len(train_rows)
    n_ok = sum(1 for r in train_rows if r.get("correct"))
    rec_eps = 0
    rec_ok_eps = 0
    rec_fail_eps = 0
    n_windows = 0
    uniq_tasks: set[str] = set()
    by_fam: Counter[str] = Counter()
    deltas: list[float] = []

    for r in train_rows:
        evs = r.get("action_events") or []
        if scope == "strict":
            wins = detect_generic_recovery_events(evs, verbs=verbs)
        else:
            pending: dict[tuple[str, str, str], int] = {}
            wins = []
            for idx, ev in enumerate(evs, 1):
                sid = int(ev.get("step") or idx)
                cmd = str(ev.get("command") or "").strip()
                obs = str(ev.get("observation") if ev.get("observation") is not None else "").strip()
                obs_l = obs.lower()
                verb, target, secondary = _parse_cmd_strict(cmd)
                if verb not in verbs or not target:
                    continue
                key = (verb, target, secondary)
                if "nothing happens" in obs_l or bool(ev.get("nothing_happens")):
                    pending.setdefault(key, sid)
                elif key in pending and obs and not bool(ev.get("invalid")):
                    fs = pending.pop(key)
                    wins.append({"fail_step": fs, "retry_step": sid, "delta_steps": sid - fs})
        if wins:
            rec_eps += 1
            uniq_tasks.add(str(r.get("task_id", "")))
            fam = str(r.get("stage_family") or r.get("family") or "")
            by_fam[fam] += len(wins)
            n_windows += len(wins)
            deltas.extend(float(w["delta_steps"]) for w in wins)
            if r.get("correct"):
                rec_ok_eps += 1
            else:
                rec_fail_eps += 1

    return {
        "protocol": protocol,
        "arm": arm_name,
        "scope": scope,
        "train_episodes": n_eps,
        "successful_episodes": n_ok,
        "recovery_episodes": rec_eps,
        "recovery_episode_rate_pct": round(100.0 * rec_eps / max(1, n_eps), 2),
        "successful_recovery_episodes": rec_ok_eps,
        "failed_after_recovery_episodes": rec_fail_eps,
        "recovery_windows": n_windows,
        "unique_recovery_tasks": len(uniq_tasks),
        "mean_fail_to_retry_delta": "" if not deltas else round(_safe_mean(deltas) or 0.0, 2),
        "by_family": str(dict(sorted(by_fam.items()))),
    }


def extract_cross_run_metrics(
    train_rows: list[dict[str, Any]],
    ledger_dict: dict[str, Any] | None,
    *,
    run_id: str,
    arm: str,
    protocol: str,
    order_seed: str,
    model_name: str,
    retrieval_k: str,
    attribution_mode: str,
    max_stage2_steps: str,
    c8_config: str,
) -> dict[str, Any]:
    """Compute the 10 standardized cross-run/cross-seed diagnostics without mixing protocols."""
    n = len(train_rows)
    if n == 0:
        return {"run_id": run_id, "arm": arm, "n_tasks": 0}
    has_tage = any("tage_updates" in r for r in train_rows)
    anc_rows = [r for r in train_rows if r.get("tage_anchor_added") is True]
    anc_ok = sum(1 for r in anc_rows if r.get("correct"))
    anc_fail = len(anc_rows) - anc_ok
    heat_anc = sum(1 for r in anc_rows if "heat" in str(r.get("stage_family") or r.get("family") or ""))
    cool_anc = sum(1 for r in anc_rows if "cool" in str(r.get("stage_family") or r.get("family") or ""))
    rref_095 = sum(1 for r in train_rows if r.get("tage_r_ref") is not None and abs(float(r["tage_r_ref"]) - 0.95) < 1e-6)

    pos_du = neg_du = 0.0
    n_ge5 = n_all8 = 0
    n_credited_eps = 0
    pos_then_quar = 0
    q_ids = {str(r["quarantined_id"]) for r in train_rows if r.get("quarantined_id")}
    had_pos_ids: set[str] = set()
    for r in train_rows:
        upds = r.get("tage_updates") or {}
        cm = 0
        for nid, u in upds.items():
            m = u.get("mode")
            if m == "credit_pos":
                pos_du += float(u.get("du", 0.0))
                cm += 1
                had_pos_ids.add(nid)
                if r.get("quarantined_id") == nid:
                    pos_then_quar += 1
            elif m == "credit_neg":
                neg_du += float(u.get("du", 0.0))
                cm += 1
        if cm > 0:
            n_credited_eps += 1
        if cm >= 5:
            n_ge5 += 1
        if len(upds) == 8 and cm == 8:
            n_all8 += 1

    active_elig = ""
    if ledger_dict is not None:
        params = ledger_dict.get("params") or {}
        fku = float(params.get("fast_kill_u", -0.5))
        mdis = int(params.get("min_disagree_for_demote", 2))
        midle = int(params.get("min_idle_retrievals_for_demote", 5))
        cnt_elig = 0
        for e in (ledger_dict.get("entries") or {}).values():
            if e.get("status") != "active":
                continue
            u = float(e.get("u", 0.0))
            if u <= fku or (u <= 0.0 and (int(e.get("disagree_count", 0)) >= mdis or int(e.get("retrieved_count", 0)) >= midle)):
                cnt_elig += 1
        active_elig = str(cnt_elig)

    prev = detect_recovery_prevalence(train_rows, arm, protocol, scope="strict")
    return {
        "run_id": run_id,
        "arm": arm,
        "protocol": protocol,
        "order_seed": order_seed,
        "actor_model": model_name,
        "retrieval_k": retrieval_k,
        "attribution_mode": attribution_mode,
        "max_stage2_steps": max_stage2_steps,
        "c8_config": c8_config,
        "n_tasks": n,
        "train_sr_pct": round(100.0 * sum(1 for r in train_rows if r.get("correct")) / n, 1),
        "anchor_count": len(anc_rows) if has_tage else "",
        "anchor_success_rate_pct": round(100.0 * anc_ok / len(anc_rows), 1) if (has_tage and anc_rows) else "",
        "anchor_failure_count": anc_fail if has_tage else "",
        "heat_cool_anchor_count": f"{heat_anc}/{cool_anc}" if has_tage else "",
        "r_ref_095_rate_pct": round(100.0 * rref_095 / n, 1) if has_tage else "",
        "pos_credit_mass": round(pos_du, 2) if has_tage else "",
        "neg_credit_mass": round(neg_du, 2) if has_tage else "",
        "ge5_simult_credit_eps_pct": round(100.0 * n_ge5 / max(1, n_credited_eps), 1) if has_tage else "",
        "all8_flip_eps": n_all8 if has_tage else "",
        "credit_pos_same_ep_quarantined": pos_then_quar if has_tage else "",
        "eligible_yet_active_nodes": active_elig,
        "strict_recovery_eps": prev["recovery_episodes"],
        "strict_recovery_rate_pct": prev["recovery_episode_rate_pct"],
    }
