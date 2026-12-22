#!/usr/bin/env python3
"""Pure-Python core utilities for TAGE-Skill P1-3 Attribution Audit.

Zero environment side effects, zero hardcoded task_id parsing rules.
Provides:
  - Generic instruction target-type parser & 4-metric corrected labeling (Section I)
  - Strict same-item recovery window 5-step extraction (Section III)
  - Matched B/D pre-divergence pair detection (Section II)
  - Reliable vs original-algorithm flip classification (Section III)
  - Historical Exp3B Mode B ledger & C6 quarantine-competition audit (Section IV)
"""

from __future__ import annotations

import copy
import math
import re
from collections import Counter
from typing import Any

from p11_alf_core import (
    NEUTRAL_H_CONTENT,
    NEUTRAL_H_NAME,
    SKILL_H_ID,
    SKILL_R_ID,
    _norm_obj,
    _parse_cmd_strict,
    parse_heat_episode_strict,
)


def parse_instruction_target_type(instruction: str) -> str:
    """Generically extract the target object base type from an ALFWorld task instruction."""
    s = re.sub(r"\s+", " ", str(instruction or "").strip().lower()).rstrip(".")
    if not s:
        return ""
    patterns = (
        r"(?:put|place)\s+(?:a|an|some|two)\s+(?:hot|warm|heated|cool|cold|cooled|clean|cleaned)\s+([a-z0-9_ ]+?)\s+(?:in|on|into|onto)\b",
        r"(?:heat|cool|clean)\s+(?:a|an|some|the)\s+([a-z0-9_ ]+?)\s+(?:and|then|with)\b",
        r"(?:put|place)\s+(?:a|an|some|two)\s+([a-z0-9_ ]+?)\s+(?:in|on|into|onto)\b",
        r"(?:look at|examine)\s+(?:a|an|some|the)\s+([a-z0-9_ ]+?)\s+(?:under|with|in)\b",
    )
    for pat in patterns:
        m = re.search(pat, s)
        if m:
            return re.sub(r"\s+", " ", m.group(1).strip())
    return ""


def item_base_type(item_instance: str | None) -> str:
    """Strip trailing numeric instance identifier ('mug 3' -> 'mug')."""
    if not item_instance:
        return ""
    return re.sub(r"\s+\d+$", "", str(item_instance).strip().lower()).strip()


def label_p11_episode_corrected(row: dict[str, Any]) -> dict[str, Any]:
    """Compute the 4 corrected Section-I metrics without hardcoded task_id logic."""
    instruction = str(row.get("instruction") or "")
    target_type = parse_instruction_target_type(instruction)
    correct = bool(row.get("correct"))
    sh = parse_heat_episode_strict(
        row.get("action_events") or [],
        correct=correct,
        initial_observation=str(row.get("initial_observation") or ""),
    )
    first_item = sh.get("first_heat_item")
    first_item_type = item_base_type(first_item)
    first_explicit_ok = bool(sh.get("first_attempt_success"))
    first_target_match = bool(target_type and first_item_type == target_type)
    first_goal_aligned_ok = first_explicit_ok and first_target_match

    heated_items = list(sh.get("explicit_heat_success_items") or [])
    final_explicit_ok = bool(sh.get("explicit_heat_success"))
    final_target_match = bool(target_type and any(item_base_type(it) == target_type for it in heated_items))
    final_goal_aligned_ok = final_explicit_ok and final_target_match

    same_item_rec = bool(sh.get("same_item_recovered"))
    target_same_item_rec = same_item_rec and first_target_match
    wrong_item_heat = bool(sh.get("heat_attempted") and target_type and not first_target_match)

    return {
        "task_id": str(row.get("task_id", "")),
        "group": str(row.get("group", "")),
        "repeat": int(row.get("repeat", 0)),
        "is_negative_control": bool(row.get("is_negative_control", False)),
        "instruction": instruction,
        "target_type": target_type,
        "first_heat_item": first_item or "",
        "first_heat_item_type": first_item_type,
        "first_heat_step": sh.get("first_heat_step"),
        "explicit_heat_success_items": heated_items,
        "wrong_item_first_heat": wrong_item_heat,
        # 4 required metrics (first attempt)
        "first_explicit_action_success": first_explicit_ok,
        "first_target_type_match": first_target_match,
        "first_goal_aligned_success": first_goal_aligned_ok,
        # 4 required metrics (episode final)
        "final_explicit_action_success": final_explicit_ok,
        "final_target_type_match": final_target_match,
        "final_goal_aligned_success": final_goal_aligned_ok,
        "task_success": correct,
        # Recovery (strictly same object instance)
        "same_item_recovered": same_item_rec,
        "target_same_item_recovered": target_same_item_rec,
        "recovery_step": sh.get("recovery_step"),
        "recovery_steps_delta": sh.get("recovery_steps_delta"),
        "goal_aligned_heat_then_task_fail": bool(final_goal_aligned_ok and not correct),
        "wrong_item_heat_then_task_fail": bool(final_explicit_ok and not final_target_match and not correct),
        "steps": int(row.get("steps", len(row.get("action_events") or []))),
    }


def extract_b_recovery_window(row: dict[str, Any]) -> dict[str, Any] | None:
    """Extract the 5 recovery-window anchor steps on the SAME object instance.

    Returns dict with keys: item, put_step, failed_heat_step, open_step, take_step, retry_step
    (any step not observed is None), or None if no same-item recovery occurred.
    """
    evs = row.get("action_events") or []
    sh = parse_heat_episode_strict(
        evs,
        correct=bool(row.get("correct")),
        initial_observation=str(row.get("initial_observation") or ""),
    )
    if not sh.get("same_item_recovered"):
        return None
    item = str(sh["first_heat_item"])
    fail_step = int(sh["first_heat_step"])
    retry_step = int(sh["recovery_step"])

    put_step: int | None = None
    open_step: int | None = None
    take_step: int | None = None

    for ev in evs:
        sid = int(ev.get("step", 0))
        cmd = str(ev.get("command") or "").strip()
        obs = str(ev.get("observation") or "").strip().lower()
        verb, target, secondary = _parse_cmd_strict(cmd)
        failed = bool(ev.get("invalid")) or bool(ev.get("nothing_happens")) or ("nothing happens" in obs) or (not obs)
        if failed:
            continue
        if sid < fail_step and verb == "put" and target == item and "microwave" in secondary:
            put_step = sid
        elif fail_step < sid < retry_step:
            if verb == "open" and "microwave" in target and open_step is None:
                open_step = sid
            elif verb == "take" and target == item and "microwave" in secondary and take_step is None:
                take_step = sid

    return {
        "task_id": str(row.get("task_id", "")),
        "repeat": int(row.get("repeat", 0)),
        "group": str(row.get("group", "")),
        "item": item,
        "target_type": parse_instruction_target_type(str(row.get("instruction") or "")),
        "target_type_match": item_base_type(item) == parse_instruction_target_type(str(row.get("instruction") or "")),
        "task_success": bool(row.get("correct")),
        "put_step": put_step,
        "failed_heat_step": fail_step,
        "open_step": open_step,
        "take_step": take_step,
        "retry_step": retry_step,
    }


def find_matched_bd_divergence_pairs(
    b_rows: list[dict[str, Any]],
    d_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Find aligned (task_id, repeat) B/D pairs and classify their first divergence step."""
    b_by = {(str(r["task_id"]), int(r["repeat"])): r for r in b_rows if not r.get("is_negative_control")}
    d_by = {(str(r["task_id"]), int(r["repeat"])): r for r in d_rows if not r.get("is_negative_control")}
    pairs: list[dict[str, Any]] = []
    for key in sorted(set(b_by) & set(d_by)):
        rb, rd = b_by[key], d_by[key]
        eb, ed = rb.get("action_events") or [], rd.get("action_events") or []
        div_step: int | None = None
        b_cmd = b_obs = d_cmd = d_obs = ""
        prefix_len = 0
        for sb, sd in zip(eb, ed):
            if str(sb.get("command") or "") == str(sd.get("command") or "") and str(sb.get("observation") or "") == str(sd.get("observation") or ""):
                prefix_len += 1
                continue
            div_step = int(sb.get("step", prefix_len + 1))
            b_cmd = str(sb.get("command") or "")
            b_obs = str(sb.get("observation") or "")
            d_cmd = str(sd.get("command") or "")
            d_obs = str(sd.get("observation") or "")
            break
        is_heat_vs_open = (
            div_step is not None
            and _parse_cmd_strict(b_cmd)[0] == "heat"
            and "nothing happens" in b_obs.lower()
            and _parse_cmd_strict(d_cmd)[0] == "open"
            and "microwave" in _parse_cmd_strict(d_cmd)[1]
        )
        pairs.append(
            {
                "task_id": key[0],
                "repeat": key[1],
                "shared_prefix_len": prefix_len,
                "first_div_step": div_step,
                "b_cmd": b_cmd,
                "b_obs": b_obs,
                "d_cmd": d_cmd,
                "d_obs": d_obs,
                "b_correct": bool(rb.get("correct")),
                "d_correct": bool(rd.get("correct")),
                "b_steps": int(rb.get("steps", len(eb))),
                "d_steps": int(rd.get("steps", len(ed))),
                "is_heat_fail_vs_open_microwave": is_heat_vs_open,
            }
        )
    return pairs


def actions_equal_alf(a1: str, a2: str) -> bool:
    s1 = _norm_obj(a1)
    s2 = _norm_obj(a2)
    return bool(s1) and (s1 == s2)


def classify_probe_flip(
    raw_reply: str,
    parsed_action: str,
    actual_action: str,
    full_repro_ok: bool,
) -> dict[str, Any]:
    """Separate original tage_core flip logic from strict reliable flips.

    Parse failures count as flip=True in original tage_core.py line 717,
    but MUST NOT count as reliable flips. Non-reproducing full-memory steps
    are also excluded from reliable flips.
    """
    pa = str(parsed_action or "").strip()
    aa = str(actual_action or "").strip()
    parse_ok = bool(pa)
    orig_algo_flip = not (parse_ok and actions_equal_alf(pa, aa))
    raw_diff = parse_ok and (not actions_equal_alf(pa, aa))
    reliable_flip = bool(parse_ok and full_repro_ok and not actions_equal_alf(pa, aa))
    return {
        "parse_ok": parse_ok,
        "full_repro_ok": bool(full_repro_ok),
        "orig_algo_flip": orig_algo_flip,
        "raw_diff_excl_parse_fail": raw_diff,
        "reliable_flip": reliable_flip,
        "raw_reply_empty": not bool(str(raw_reply or "").strip()),
    }


def build_section3_node_variants(
    b_nodes: list[dict[str, Any]],
    orig_r_content: str,
) -> dict[str, list[dict[str, Any]]]:
    """Build exact 4 intervention node lists for Section III recovery-window LOO probes.

    Strictly distinguishes deletion (drop_H, drop_R) from placeholder replacement
    (replace_H_neutral) and original-text reversion (revert_R_orig).
    """
    drop_h = [copy.copy(n) for n in b_nodes if str(n["id"]) != SKILL_H_ID]
    rep_h = []
    for n in b_nodes:
        cp = copy.copy(n)
        if str(cp["id"]) == SKILL_H_ID:
            cp["name"] = NEUTRAL_H_NAME
            cp["content"] = NEUTRAL_H_CONTENT
        rep_h.append(cp)
    drop_r = [copy.copy(n) for n in b_nodes if str(n["id"]) != SKILL_R_ID]
    rev_r = []
    for n in b_nodes:
        cp = copy.copy(n)
        if str(cp["id"]) == SKILL_R_ID:
            cp["content"] = str(orig_r_content)
        rev_r.append(cp)
    return {
        "drop_H": drop_h,
        "replace_H_neutral": rep_h,
        "drop_R": drop_r,
        "revert_R_orig": rev_r,
    }


def audit_exp3b_historical_ledger(
    train_rows: list[dict[str, Any]],
    ledger_dict: dict[str, Any],
    s6_eval_rows: list[dict[str, Any]],
    focus_ids: tuple[str, ...] = (SKILL_H_ID, SKILL_R_ID),
) -> dict[str, Any]:
    """Independently audit all 98 Exp3B Mode B train records and final tage_ledger.json."""
    params = ledger_dict.get("params") or {}
    fast_kill_u = float(params.get("fast_kill_u", -0.5))
    min_dis = int(params.get("min_disagree_for_demote", 2))
    min_idle = int(params.get("min_idle_retrievals_for_demote", 5))
    entries = ledger_dict.get("entries") or {}

    sorted_tr = sorted(train_rows, key=lambda r: int(r.get("global_train_pos", 0)))
    tr_by_pos = {int(r.get("global_train_pos", i)): r for i, r in enumerate(sorted_tr)}

    # S6 retrieval coverage
    s6_slots: Counter[str] = Counter()
    s6_tasks: dict[str, set[str]] = {}
    for r in s6_eval_rows:
        rd = r.get("retrieval_debug") or {}
        for x in (rd.get("skills_meta") or []) + (rd.get("mistakes_meta") or []):
            nid = str(x["id"])
            s6_slots[nid] += 1
            s6_tasks.setdefault(nid, set()).add(str(r["task_id"]))

    # Track per-node exposure history across all 98 train records
    exposures_by_id: dict[str, list[dict[str, Any]]] = {}
    for i, tr in enumerate(sorted_tr):
        pos = int(tr.get("global_train_pos", i))
        fam = str(tr.get("stage_family") or tr.get("family") or "")
        rd = tr.get("retrieval_debug") or {}
        ids = [str(x["id"]) for x in (rd.get("skills_meta") or []) + (rd.get("mistakes_meta") or [])]
        updates = tr.get("tage_updates") or {}
        q_id = tr.get("quarantined_id")
        q_reason = str(tr.get("quarantine_reason") or "")
        q_u = None
        if q_id and q_id in updates:
            q_u = updates[q_id].get("u_after")
        for nid in dict.fromkeys(ids):
            upd = updates.get(nid) or {}
            exposures_by_id.setdefault(nid, []).append(
                {
                    "global_train_pos": pos,
                    "stage": int(tr.get("stage", 0)),
                    "stage_family": fam,
                    "task_id": str(tr.get("task_id", "")),
                    "correct": bool(tr.get("correct")),
                    "steps": int(tr.get("steps", 0)),
                    "r_ref": tr.get("tage_r_ref"),
                    "n_diff_steps": tr.get("tage_diff_steps"),
                    "n_probed_steps": tr.get("tage_probed_steps"),
                    "u_before": upd.get("u_before"),
                    "u_after": upd.get("u_after"),
                    "du": upd.get("du"),
                    "excl": upd.get("excl"),
                    "mode": upd.get("mode"),
                    "actual_quarantined_id": q_id,
                    "actual_quarantined_reason": q_reason,
                    "actual_quarantined_u": q_u,
                }
            )

    focus_summary: dict[str, Any] = {}
    for sid in focus_ids:
        exps = exposures_by_id.get(sid) or []
        by_fam = Counter(e["stage_family"] for e in exps)
        credit_modes = Counter(e["mode"] for e in exps)
        credit_fams = Counter((e["stage_family"], e["mode"]) for e in exps if e["mode"] in ("credit_pos", "credit_neg"))
        focus_summary[sid] = {
            "total_exposures": len(exps),
            "by_family": dict(by_fam),
            "by_mode": dict(credit_modes),
            "credit_updates_by_family_mode": {f"{f}:{m}": c for (f, m), c in credit_fams.items()},
            "final_ledger_entry": entries.get(sid),
            "exposures": exps,
        }

    # Detailed global_train_pos=86 quarantine competition
    pos86 = tr_by_pos.get(86)
    pos86_audit = None
    if pos86 is not None:
        upds = pos86.get("tage_updates") or {}
        cands = []
        for nid, upd in upds.items():
            ent_final = entries.get(nid) or {}
            u_after = float(upd.get("u_after", 0.0))
            is_fk = u_after <= fast_kill_u
            cands.append(
                {
                    "id": nid,
                    "name": ent_final.get("name", ""),
                    "type": ent_final.get("type", ""),
                    "u_before": upd.get("u_before"),
                    "u_after": u_after,
                    "du": upd.get("du"),
                    "excl": upd.get("excl"),
                    "mode": upd.get("mode"),
                    "fast_kill_eligible_at_86": is_fk,
                    "won_quarantine_slot": nid == pos86.get("quarantined_id"),
                }
            )
        cands.sort(key=lambda x: x["u_after"])
        pos86_audit = {
            "global_train_pos": 86,
            "task_id": str(pos86.get("task_id", "")),
            "stage_family": str(pos86.get("stage_family", "")),
            "correct": bool(pos86.get("correct")),
            "quarantined_id": pos86.get("quarantined_id"),
            "quarantine_reason": pos86.get("quarantine_reason"),
            "candidates": cands,
        }

    # Scan ALL active nodes meeting C6 quarantine criteria
    backlog: list[dict[str, Any]] = []
    max_train_pos = max(tr_by_pos.keys()) if tr_by_pos else -1
    for nid, ent in entries.items():
        if ent.get("status") != "active":
            continue
        u_val = float(ent.get("u", 0.0))
        dis = int(ent.get("disagree_count", 0))
        ret = int(ent.get("retrieved_count", 0))
        is_fk = u_val <= fast_kill_u
        is_other = (not is_fk) and (u_val <= 0.0) and (dis >= min_dis or ret >= min_idle)
        if not (is_fk or is_other):
            continue
        exps = exposures_by_id.get(nid) or []
        last_exp = exps[-1] if exps else None
        last_pos = int(last_exp["global_train_pos"]) if last_exp else -1
        # Count train episodes after last_pos
        has_subsequent = last_pos < max_train_pos
        backlog.append(
            {
                "id": nid,
                "name": ent.get("name", ""),
                "type": ent.get("type", ""),
                "eligibility_reason": "fast_kill" if is_fk else "disagree_or_idle_demote",
                "final_u": round(u_val, 6),
                "disagree_count": dis,
                "retrieved_count": ret,
                "last_train_pos": last_pos,
                "last_train_family": last_exp["stage_family"] if last_exp else "",
                "u_at_last_pos": last_exp["u_after"] if last_exp else None,
                "actual_quarantined_id_at_last_pos": last_exp["actual_quarantined_id"] if last_exp else None,
                "actual_quarantined_u_at_last_pos": last_exp["actual_quarantined_u"] if last_exp else None,
                "has_subsequent_train_exposure": has_subsequent,
                "s6_slots": int(s6_slots[nid]),
                "s6_tasks": len(s6_tasks.get(nid, set())),
                "s6_slot_pct": round(100.0 * s6_slots[nid] / max(1, len(s6_eval_rows) * 8), 2),
                "s6_task_pct": round(100.0 * len(s6_tasks.get(nid, set())) / max(1, len(s6_eval_rows)), 2),
            }
        )
    backlog.sort(key=lambda x: x["final_u"])

    fk_ids = [b["id"] for b in backlog if b["eligibility_reason"] == "fast_kill"]
    any_ids = [b["id"] for b in backlog]
    fk_tasks = set().union(*(s6_tasks.get(i, set()) for i in fk_ids)) if fk_ids else set()
    any_tasks = set().union(*(s6_tasks.get(i, set()) for i in any_ids)) if any_ids else set()

    return {
        "n_train_records": len(sorted_tr),
        "n_ledger_entries": len(entries),
        "n_active_entries": sum(1 for e in entries.values() if e.get("status") == "active"),
        "n_quarantined_entries": sum(1 for e in entries.values() if e.get("status") != "active"),
        "params": params,
        "focus_skills": focus_summary,
        "global_train_pos_86": pos86_audit,
        "quarantine_backlog_summary": {
            "fast_kill_active_count": len(fk_ids),
            "fast_kill_s6_slots": sum(s6_slots[i] for i in fk_ids),
            "fast_kill_s6_tasks": len(fk_tasks),
            "any_eligible_active_count": len(any_ids),
            "any_eligible_s6_slots": sum(s6_slots[i] for i in any_ids),
            "any_eligible_s6_tasks": len(any_tasks),
            "total_s6_slots": len(s6_eval_rows) * 8,
            "total_s6_tasks": len(s6_eval_rows),
        },
        "quarantine_backlog": backlog,
    }
