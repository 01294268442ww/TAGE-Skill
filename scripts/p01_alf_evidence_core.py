#!/usr/bin/env python3
"""Pure-Python core utilities for P0-1 ALFWorld Evidence-Grounded Skill Extraction.

Zero environment side effects, zero hardcoded task-family/object/skill-ID rules.
Provides:
  - Deterministic ALFWorld state & local-feedback trajectory parsing
  - Recovery pair & undone-sequence detection
  - Structured audit record validation & G2 revision eligibility gate
  - Read-only content override hook (preserves IDs, names, types, order)
  - Generic local state-change mechanism metrics (4-category breakdown)
"""

from __future__ import annotations

import copy
import re
from typing import Any

VALID_STATUSES = ("supported", "contradicted", "insufficient_evidence", "mixed")
STATE_CHANGE_VERB: dict[str, str] = {
    "pick_heat_then_place_in_recep": "heat",
    "pick_cool_then_place_in_recep": "cool",
    "pick_clean_then_place_in_recep": "clean",
    "look_at_obj_in_light": "use",
}


def _norm_obj(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower()).rstrip(".")


def _parse_verb_obj(cmd: str) -> tuple[str, str]:
    c = _norm_obj(cmd)
    if not c:
        return "", ""
    parts = c.split()
    verb = parts[0]
    if verb in ("go", "move") and len(parts) >= 3 and parts[1] == "to":
        return "go_to", " ".join(parts[2:])
    if verb in ("take", "pick"):
        m = re.match(r"(?:take|pick up)\s+(.+?)\s+from\s+", c)
        return "take", m.group(1).strip() if m else " ".join(parts[1:])
    if verb in ("put", "place"):
        m = re.match(r"(?:put|place)\s+(.+?)\s+(?:in/on|in|on|to)\s+", c)
        return "put", m.group(1).strip() if m else " ".join(parts[1:])
    if verb in ("heat", "cool", "clean"):
        m = re.match(rf"{verb}\s+(.+?)\s+with\s+", c)
        return verb, m.group(1).strip() if m else " ".join(parts[1:])
    if verb in ("open", "close", "use"):
        return verb, " ".join(parts[1:])
    if verb == "examine":
        return "examine", " ".join(parts[1:])
    return verb, " ".join(parts[1:])


def _state_snapshot(
    location: str | None,
    held_item: str | None,
    obj_locs: dict[str, str],
    rec_states: dict[str, str],
    lamp_states: dict[str, str],
) -> dict[str, Any]:
    return {
        "location": location,
        "held_item": held_item,
        "object_locations": dict(obj_locs),
        "receptacle_states": dict(rec_states),
        "lamp_states": dict(lamp_states),
    }


def _diff_states(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    if before.get("location") != after.get("location"):
        diff["location"] = [before.get("location"), after.get("location")]
    if before.get("held_item") != after.get("held_item"):
        diff["held_item"] = [before.get("held_item"), after.get("held_item")]
    for field in ("object_locations", "receptacle_states", "lamp_states"):
        b_map = before.get(field) or {}
        a_map = after.get(field) or {}
        changed = {
            k: [b_map.get(k), a_map.get(k)]
            for k in sorted(set(b_map) | set(a_map))
            if b_map.get(k) != a_map.get(k)
        }
        if changed:
            diff[field] = changed
    return diff


def extract_trajectory_evidence(action_events: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically annotate each step with observable pre/post state & feedback."""
    location: str | None = None
    held_item: str | None = None
    obj_locs: dict[str, str] = {}
    rec_states: dict[str, str] = {}
    lamp_states: dict[str, str] = {}

    steps: list[dict[str, Any]] = []
    failed_step_ids: list[int] = []
    succeeded_step_ids: list[int] = []

    for idx, ev in enumerate(action_events, 1):
        cmd = str(ev.get("command") or "").strip()
        obs = str(ev.get("observation") or "").strip()
        obs_l = obs.lower()
        pre = _state_snapshot(location, held_item, obj_locs, rec_states, lamp_states)
        verb, obj = _parse_verb_obj(cmd)
        nothing = bool(ev.get("nothing_happens")) or ("nothing happens" in obs_l)
        invalid = bool(ev.get("invalid")) or nothing
        failed = invalid or nothing
        outcome = "failed" if failed else "succeeded"

        if not failed:
            m_arr = re.search(r"you arrive at (?:loc \d+.*?on |loc \d+\.?\s*)?", obs_l)
            if verb == "go_to" and m_arr:
                location = obj
            m_rec_open = re.search(r"the ([a-z0-9_ ]+?) is open\b", obs_l)
            if m_rec_open:
                rec_states[_norm_obj(m_rec_open.group(1))] = "open"
            m_rec_closed = re.search(r"the ([a-z0-9_ ]+?) is closed\b", obs_l)
            if m_rec_closed:
                rec_states[_norm_obj(m_rec_closed.group(1))] = "closed"
            m_open = re.match(r"you open the (.+?)\.", obs_l)
            if m_open:
                rec_states[_norm_obj(m_open.group(1))] = "open"
            m_close = re.match(r"you close the (.+?)\.", obs_l)
            if m_close:
                rec_states[_norm_obj(m_close.group(1))] = "closed"
            m_take = re.search(r"you (?:pick up|take) the (.+?) from the (.+?)\.", obs_l)
            if m_take:
                o_name = _norm_obj(m_take.group(1))
                held_item = o_name
                obj_locs[o_name] = "inventory"
            m_put = re.search(r"you (?:put|move) the (.+?) (?:in/on|to) the (.+?)\.", obs_l)
            if m_put:
                o_name, rec = _norm_obj(m_put.group(1)), _norm_obj(m_put.group(2))
                if held_item == o_name:
                    held_item = None
                obj_locs[o_name] = rec
            m_on = re.search(r"you turn on the (.+?)\.", obs_l)
            if m_on:
                lamp_states[_norm_obj(m_on.group(1))] = "on"
            m_off = re.search(r"you turn off the (.+?)\.", obs_l)
            if m_off:
                lamp_states[_norm_obj(m_off.group(1))] = "off"

        post = _state_snapshot(location, held_item, obj_locs, rec_states, lamp_states)
        rec_entry = {
            "step_id": int(ev.get("step") or idx),
            "command": cmd,
            "observation": obs,
            "verb": verb,
            "target": obj,
            "outcome": outcome,
            "nothing_happens": nothing,
            "invalid": invalid,
            "pre_held": pre["held_item"],
            "pre_obj_loc": pre["object_locations"].get(obj) if obj else None,
            "pre_location": pre["location"],
            "pre_state": pre,
            "post_state": post,
        }
        steps.append(rec_entry)
        if failed:
            failed_step_ids.append(rec_entry["step_id"])
        else:
            succeeded_step_ids.append(rec_entry["step_id"])

    recoveries = detect_recoveries(steps)
    undone = detect_undone_sequences(steps)
    return {
        "n_steps": len(steps),
        "steps": steps,
        "failed_step_ids": failed_step_ids,
        "succeeded_step_ids": succeeded_step_ids,
        "recovery_pairs": recoveries,
        "undone_sequences": undone,
    }


def detect_recoveries(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Find failed -> later succeeded pairs for the same verb & overlapping target."""
    pairs: list[dict[str, Any]] = []
    for i, fstep in enumerate(steps):
        if fstep["outcome"] != "failed" or not fstep["verb"]:
            continue
        for j in range(i + 1, len(steps)):
            sstep = steps[j]
            if sstep["outcome"] != "succeeded":
                continue
            same_verb = sstep["verb"] == fstep["verb"]
            same_target = (not fstep["target"]) or (sstep["target"] == fstep["target"])
            if same_verb and same_target:
                sdiff = _diff_states(fstep["pre_state"], sstep["pre_state"])
                pairs.append(
                    {
                        "failed_step_id": fstep["step_id"],
                        "succeeded_step_id": sstep["step_id"],
                        "verb": fstep["verb"],
                        "target": fstep["target"],
                        "intervening_step_ids": [steps[k]["step_id"] for k in range(i + 1, j)],
                        "state_diff": sdiff,
                    }
                )
                break
    return pairs


def detect_undone_sequences(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect put-then-take or open-then-close cycles that restore prior object/receptacle state."""
    cycles: list[dict[str, Any]] = []
    for i, st in enumerate(steps):
        if st["outcome"] != "succeeded":
            continue
        if st["verb"] == "put" and st["target"]:
            obj = st["target"]
            for j in range(i + 1, len(steps)):
                st2 = steps[j]
                if st2["outcome"] == "succeeded" and st2["verb"] == "take" and st2["target"] == obj:
                    cycles.append(
                        {
                            "kind": "put_then_take",
                            "object": obj,
                            "step_ids": [st["step_id"], st2["step_id"]],
                        }
                    )
                    break
        elif st["verb"] == "open" and st["target"]:
            rec = st["target"]
            for j in range(i + 1, len(steps)):
                st2 = steps[j]
                if st2["outcome"] == "succeeded" and st2["verb"] == "close" and st2["target"] == rec:
                    cycles.append(
                        {
                            "kind": "open_then_close",
                            "object": rec,
                            "step_ids": [st["step_id"], st2["step_id"]],
                        }
                    )
                    break
    return cycles


def _filter_valid_step_ids(raw_ids: Any, valid_set: set[int]) -> tuple[list[int], list[Any]]:
    kept: list[int] = []
    dropped: list[Any] = []
    if not isinstance(raw_ids, list):
        return kept, dropped
    seen: set[int] = set()
    for val in raw_ids:
        try:
            iv = int(val)
        except (TypeError, ValueError):
            dropped.append(val)
            continue
        if iv in valid_set:
            if iv not in seen:
                kept.append(iv)
                seen.add(iv)
        else:
            dropped.append(val)
    return kept, dropped


def validate_audit_record(
    raw_json: dict[str, Any],
    node: dict[str, Any],
    traj_evidence: dict[str, Any],
    source_family: str,
    is_active: bool,
) -> dict[str, Any]:
    """Validate structured audit JSON and enforce strict G2 revision eligibility."""
    valid_ids = {int(s["step_id"]) for s in traj_evidence["steps"]}
    supp, drop_s = _filter_valid_step_ids(raw_json.get("supporting_step_ids"), valid_ids)
    cont, drop_c = _filter_valid_step_ids(raw_json.get("contradicting_step_ids"), valid_ids)
    recv, drop_r = _filter_valid_step_ids(raw_json.get("recovery_step_ids"), valid_ids)
    dropped = drop_s + drop_c + drop_r

    status = str(raw_json.get("evidence_status") or "insufficient_evidence").strip().lower()
    if status not in VALID_STATUSES:
        status = "insufficient_evidence"

    orig_content = str(node.get("content") or "").strip()
    cand_revised = str(raw_json.get("revised_content") or "").strip()
    stance = str(raw_json.get("stance") or "unclear").strip().lower()
    if stance not in ("recommend", "warn_against", "mixed", "unclear"):
        stance = "unclear"

    # Strict eligibility gate: revise ONLY contradicted skills with >= 1 valid source step ID.
    is_revised = (
        status == "contradicted"
        and len(cont) >= 1
        and bool(cand_revised)
        and cand_revised != orig_content
    )
    final_revised = cand_revised if is_revised else orig_content

    return {
        "skill_id": str(node["id"]),
        "skill_name": str(node.get("name") or ""),
        "skill_type": str(node.get("type") or ""),
        "source_task_id": str(node.get("source_task_id") or ""),
        "source_family": str(source_family),
        "source_correct": bool(node.get("source_correct")),
        "is_active": bool(is_active),
        "original_content": orig_content,
        "stance": stance,
        "claimed_action": str(raw_json.get("claimed_action") or "").strip(),
        "claimed_precondition": str(raw_json.get("claimed_precondition") or "").strip(),
        "supporting_step_ids": supp,
        "contradicting_step_ids": cont,
        "recovery_step_ids": recv,
        "recovery_misattributed": bool(raw_json.get("recovery_misattributed", False)),
        "observed_effect": str(raw_json.get("observed_effect") or "").strip(),
        "evidence_status": status,
        "contradiction_reason": str(raw_json.get("contradiction_reason") or "").strip(),
        "invalid_step_ids_dropped": dropped,
        "is_revised": is_revised,
        "revised_content": final_revised,
    }


def apply_content_override(
    chosen_skills: list[dict[str, Any]],
    chosen_mistakes: list[dict[str, Any]],
    override_map: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[int]]:
    """Return shallow-copied skill/mistake lists with content-only overrides.

    NEVER modifies IDs, names, types, order, or input dicts.
    """
    sk_out: list[dict[str, Any]] = []
    mk_out: list[dict[str, Any]] = []
    overridden_ids: list[str] = []
    overridden_pos: list[int] = []
    pos = 0
    for nd in chosen_skills:
        cp = copy.copy(nd)
        nid = str(cp["id"])
        if nid in override_map:
            cp["content"] = str(override_map[nid])
            overridden_ids.append(nid)
            overridden_pos.append(pos)
        sk_out.append(cp)
        pos += 1
    for nd in chosen_mistakes:
        cp = copy.copy(nd)
        nid = str(cp["id"])
        if nid in override_map:
            cp["content"] = str(override_map[nid])
            overridden_ids.append(nid)
            overridden_pos.append(pos)
        mk_out.append(cp)
        pos += 1
    return sk_out, mk_out, overridden_ids, overridden_pos


def format_trajectory_for_prompt(traj_evidence: dict[str, Any]) -> str:
    lines: list[str] = []
    for st in traj_evidence["steps"]:
        pre_bits = []
        if st["pre_held"]:
            pre_bits.append(f"holding={st['pre_held']}")
        elif st["pre_obj_loc"]:
            pre_bits.append(f"target_loc={st['pre_obj_loc']}")
        pre_str = ", ".join(pre_bits) if pre_bits else "hands_empty"
        tag = "FAILED" if st["outcome"] == "failed" else "SUCCEEDED"
        lines.append(f"Step {st['step_id']} [{tag}] ({pre_str}): {st['command']} -> {st['observation']}")
    if traj_evidence["recovery_pairs"]:
        lines.append("\nDetected fail->succeed recoveries (deterministic):")
        for rp in traj_evidence["recovery_pairs"]:
            lines.append(
                f"  - verb={rp['verb']} target={rp['target']}: failed@Step{rp['failed_step_id']} -> "
                f"succeeded@Step{rp['succeeded_step_id']}, intervening={rp['intervening_step_ids']}, "
                f"state_diff={rp['state_diff']}"
            )
    if traj_evidence["undone_sequences"]:
        lines.append("\nDetected undone/round-trip sequences (may be incidental):")
        for cyc in traj_evidence["undone_sequences"]:
            lines.append(f"  - {cyc['kind']} on {cyc['object']} at steps {cyc['step_ids']}")
    return "\n".join(lines)


def analyze_state_change_episode(row: dict[str, Any], overridden_ids: list[str]) -> dict[str, Any]:
    """Compute generic local state-change metrics & 4-category outcome breakdown."""
    fam = str(row.get("eval_family") or row.get("family") or "")
    verb = STATE_CHANGE_VERB.get(fam)
    covered = bool(overridden_ids)
    correct = bool(row.get("correct"))
    if not verb:
        return {
            "is_state_change": False,
            "expected_verb": None,
            "covered": covered,
            "attempted": False,
            "executed_in_valid_state": False,
            "explicit_success": False,
            "first_valid_step": None,
            "failed_before_success": False,
            "recovered_after_failure": False,
            "succeeded_then_failed_downstream": False,
            "category": "non_state_change",
        }

    tev = extract_trajectory_evidence(row.get("action_events") or [])
    attempted = False
    exec_valid_state = False
    explicit_success = False
    first_valid_step: int | None = None
    failed_attempts = 0
    failed_before_success = False
    recovered_after_failure = False

    for st in tev["steps"]:
        is_target = (st["verb"] == verb)
        if verb == "use":
            # In look_at_obj_in_light tasks, `use <lamp>` works while holding an object
            valid_pre = st["pre_held"] is not None
        else:
            valid_pre = (st["pre_held"] == st["target"]) and bool(st["target"])
        if is_target:
            attempted = True
            if valid_pre:
                exec_valid_state = True
                if first_valid_step is None:
                    first_valid_step = st["step_id"]
            if st["outcome"] == "failed":
                failed_attempts += 1
                if not explicit_success:
                    failed_before_success = True
            else:
                if not explicit_success and failed_before_success:
                    recovered_after_failure = True
                explicit_success = True

    succ_then_fail = explicit_success and (not correct)
    if explicit_success and correct:
        cat = "local_ok_task_ok"
    elif explicit_success and not correct:
        cat = "local_ok_task_failed"
    elif attempted and not explicit_success:
        cat = "complied_env_failed"
    else:
        cat = "injected_no_comply" if covered else "no_attempt_uncovered"

    return {
        "is_state_change": True,
        "expected_verb": verb,
        "covered": covered,
        "attempted": attempted,
        "executed_in_valid_state": exec_valid_state,
        "explicit_success": explicit_success,
        "first_valid_step": first_valid_step,
        "failed_attempts": failed_attempts,
        "failed_before_success": failed_before_success,
        "recovered_after_failure": recovered_after_failure,
        "succeeded_then_failed_downstream": succ_then_fail,
        "category": cat,
    }
