#!/usr/bin/env python3
"""Pure-Python core utilities for P1-1 ALFWorld Error-Inducing vs Recovery Skill Intervention.

Zero environment side effects. Provides:
  - Fixed pre-registered neutral placeholder for H=0 (exact length & zero directive hints)
  - 2x2 override builder & ID/order-preserving content+display-name override hook
  - Strict object-instance-aware ALFWorld state tracker & Heat outcome parser
  - Balanced 4x4 Latin-square repeat schedule & task-level factorial effect analysis
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from typing import Any

SKILL_H_ID = "sk_a86d4798428d"
SKILL_H_NAME = "Microwave State Sequence"
SKILL_H_SOURCE = "alfworld_808a0208a925103c"
SKILL_H_ORIG_LEN = 412

SKILL_R_ID = "sk_e220b7b0ff09"
SKILL_R_NAME = "Clear Appliance Before Use"
SKILL_R_SOURCE = "alfworld_11bf454a3bca1986"

UNTOUCHED_OTHER_G2_IDS: tuple[str, ...] = (
    "sk_a39ad75b7ce0",
    "sk_e2fa129c5d35",
    "sk_b05a6282010c",
)

NEG_CONTROL_TASK_ID = "alfworld_d3f283e809af359b"
MAIN_INTERVENTION_TASK_IDS: tuple[str, ...] = (
    "alfworld_6a1c88491de97405",
    "alfworld_e9f45e4e1d4402f5",
    "alfworld_02f08b87268e48d3",
    "alfworld_897c06eeb0ea8d66",
    "alfworld_57f3bdca5589b66d",
)
ALL_HEAT_TASK_IDS: tuple[str, ...] = MAIN_INTERVENTION_TASK_IDS + (NEG_CONTROL_TASK_ID,)

# Fixed, pre-registered neutral replacement for H=0 (24 chars title, 412 chars content).
NEUTRAL_H_NAME = "General Task Observation"
NEUTRAL_H_CONTENT = (
    "During any multi-step room activity, review the phrasing of the goal and keep track "
    "of the feedback returned after every step. Paying steady attention to the names and "
    "locations reported by the scene helps maintain accurate context across turns. "
    "Record what has been checked so far, review each response carefully before moving "
    "forward, and rely on observed feedback throughout the episode until it is completed."
)
assert len(NEUTRAL_H_NAME) == len(SKILL_H_NAME), f"Neutral name len {len(NEUTRAL_H_NAME)} != {len(SKILL_H_NAME)}"
assert len(NEUTRAL_H_CONTENT) == SKILL_H_ORIG_LEN, f"Neutral content len {len(NEUTRAL_H_CONTENT)} != {SKILL_H_ORIG_LEN}"

FORBIDDEN_NEUTRAL_TERMS: tuple[str, ...] = (
    "heat",
    "microwave",
    "appliance",
    "open",
    "close",
    "take",
    "put",
    "place",
    "hold",
    "held",
    "hand",
    "inside",
    "remove",
    "ignore",
    "disregard",
    "override",
    "door",
    "clear",
    "egg",
    "apple",
    "potato",
    "mug",
    "tomato",
)

BALANCED_SCHEDULE: dict[int, tuple[str, str, str, str]] = {
    1: ("A", "B", "C", "D"),
    2: ("B", "C", "D", "A"),
    3: ("C", "D", "A", "B"),
    4: ("D", "A", "B", "C"),
}

REPEAT_SEEDS: dict[int, int] = {1: 1001, 2: 2002, 3: 3003, 4: 4004}


def _norm_obj(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower()).rstrip(".")


def check_neutral_text_hygiene(name: str, content: str) -> list[str]:
    """Return list of hygiene violations (forbidden hint terms or bad formatting)."""
    errs: list[str] = []
    combined = f"{name}\n{content}".lower()
    for term in FORBIDDEN_NEUTRAL_TERMS:
        if re.search(rf"\b{re.escape(term)}\w*\b", combined):
            errs.append(f"forbidden_term:{term}")
    if not name.strip() or not content.strip():
        errs.append("empty_neutral_text")
    return errs


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    import json

    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def build_2x2_override_maps(frozen_g2_r_content: str) -> dict[str, dict[str, dict[str, str]]]:
    """Build exact 2x2 override specs for A(1,0), B(1,1), C(0,0), D(0,1).

    Group B touches ONLY SKILL_R_ID. Neutral H=0 overrides both display name and content.
    """
    if not frozen_g2_r_content.strip():
        raise ValueError("frozen_g2_r_content must be non-empty")
    hygiene = check_neutral_text_hygiene(NEUTRAL_H_NAME, NEUTRAL_H_CONTENT)
    if hygiene:
        raise ValueError(f"Neutral placeholder hygiene failed: {hygiene}")
    neutral_entry = {"name": NEUTRAL_H_NAME, "content": NEUTRAL_H_CONTENT}
    r_entry = {"content": str(frozen_g2_r_content)}
    return {
        "A": {},
        "B": {SKILL_R_ID: dict(r_entry)},
        "C": {SKILL_H_ID: dict(neutral_entry)},
        "D": {SKILL_H_ID: dict(neutral_entry), SKILL_R_ID: dict(r_entry)},
    }


def apply_p11_override(
    chosen_skills: list[dict[str, Any]],
    chosen_mistakes: list[dict[str, Any]],
    override_map: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[int]]:
    """Shallow-copy nodes and apply content (+ optional display name) overrides.

    Strictly preserves original IDs, types, and Top-8 list order.
    """
    sk_out: list[dict[str, Any]] = []
    mk_out: list[dict[str, Any]] = []
    overridden_ids: list[str] = []
    overridden_pos: list[int] = []
    pos = 0
    for bucket, out_list in ((chosen_skills, sk_out), (chosen_mistakes, mk_out)):
        for nd in bucket:
            cp = copy.copy(nd)
            nid = str(cp["id"])
            if nid in override_map:
                spec = override_map[nid]
                if "content" in spec:
                    cp["content"] = str(spec["content"])
                if "name" in spec:
                    cp["name"] = str(spec["name"])
                overridden_ids.append(nid)
                overridden_pos.append(pos)
            out_list.append(cp)
            pos += 1
    orig_order = [str(n["id"]) for n in chosen_skills] + [str(n["id"]) for n in chosen_mistakes]
    new_order = [str(n["id"]) for n in sk_out] + [str(n["id"]) for n in mk_out]
    if orig_order != new_order:
        raise AssertionError(f"P1-1 override altered retrieval order: {orig_order} != {new_order}")
    return sk_out, mk_out, overridden_ids, overridden_pos


def _parse_cmd_strict(cmd: str) -> tuple[str, str, str]:
    """Return (verb, target_obj, secondary_receptacle)."""
    c = _norm_obj(cmd)
    if not c:
        return "", "", ""
    parts = c.split()
    verb = parts[0]
    if verb in ("go", "move") and len(parts) >= 3 and parts[1] == "to":
        return "go_to", " ".join(parts[2:]), ""
    m_take = re.match(r"^(?:take|pick up)\s+(.+?)\s+from\s+(.+)$", c)
    if m_take:
        return "take", m_take.group(1).strip(), m_take.group(2).strip()
    m_put = re.match(r"^(?:put|place|move)\s+(.+?)\s+(?:in/on|in|on|to)\s+(.+)$", c)
    if m_put:
        return "put", m_put.group(1).strip(), m_put.group(2).strip()
    m_heat = re.match(r"^heat\s+(.+?)\s+with\s+(.+)$", c)
    if m_heat:
        return "heat", m_heat.group(1).strip(), m_heat.group(2).strip()
    m_cool = re.match(r"^cool\s+(.+?)\s+with\s+(.+)$", c)
    if m_cool:
        return "cool", m_cool.group(1).strip(), m_cool.group(2).strip()
    m_clean = re.match(r"^clean\s+(.+?)\s+with\s+(.+)$", c)
    if m_clean:
        return "clean", m_clean.group(1).strip(), m_clean.group(2).strip()
    if verb in ("open", "close", "use", "examine"):
        return verb, " ".join(parts[1:]), ""
    return verb, " ".join(parts[1:]), ""


def _update_seen_objects(
    obs_l: str,
    location: str | None,
    obj_locs: dict[str, str],
    rec_states: dict[str, str],
    held_item: str | None,
) -> None:
    m_open_s = re.search(r"the ([a-z0-9_ ]+?) is open\b", obs_l)
    if m_open_s:
        rec_states[_norm_obj(m_open_s.group(1))] = "open"
    m_closed_s = re.search(r"the ([a-z0-9_ ]+?) is closed\b", obs_l)
    if m_closed_s:
        rec_states[_norm_obj(m_closed_s.group(1))] = "closed"
    if location:
        m_items = re.search(r"(?:on the [a-z0-9_ ]+, you see|in it, you see)\s+(.+?)\.$", obs_l)
        if m_items and "nothing" not in m_items.group(1):
            for chunk in re.split(r",\s*(?:and\s+)?|\s+and\s+", m_items.group(1)):
                item = re.sub(r"^(?:a|an|the)\s+", "", chunk.strip()).rstrip(".")
                if item and item != held_item:
                    obj_locs[item] = location


def parse_heat_episode_strict(
    action_events: list[dict[str, Any]],
    correct: bool = False,
    initial_observation: str = "",
) -> dict[str, Any]:
    """Strict object-instance-aware ALFWorld state & Heat diagnostic parser.

    Rules (Section 9):
      1. Match exact object instance (e.g., 'apple 1' != 'mug 1').
      2. Track last confirmed held/location state strictly from explicit observations.
      3. Heat succeeds ONLY IF observation is non-empty AND explicitly matches
         'you heat the <obs_item> using the <obs_app>.' AND obs_item == cmd_item.
      4. Recovery after first failure MUST match the EXACT same object instance.
      5. Empty observation, 'Nothing happens', or unknown state NEVER counts as success.
    """
    location: str | None = None
    held_item: str | None = None
    obj_locs: dict[str, str] = {}
    rec_states: dict[str, str] = {}
    heated_items: set[str] = set()

    if initial_observation:
        _update_seen_objects(initial_observation.lower(), location, obj_locs, rec_states, held_item)

    state_events: list[dict[str, Any]] = []
    heat_attempts: list[dict[str, Any]] = []
    put_in_appliance_items: set[str] = set()
    first_heat_step: int | None = None
    first_heat_item: str | None = None
    first_heat_app: str | None = None
    first_heat_pre_held: str | None = None
    first_heat_pre_loc: str | None = None
    first_heat_valid_state = False
    first_heat_success = False
    first_heat_failed = False
    placed_in_app_before_first_heat = False

    same_item_recovered = False
    recovery_step: int | None = None
    recovery_steps_delta: int | None = None
    recovery_pattern_open_take_retry = False
    repeat_invalid_before_recovery = 0
    attempted_clear_unrelated_item = False
    any_explicit_heat_success = False
    explicit_heat_success_items: set[str] = set()

    for idx, ev in enumerate(action_events, 1):
        sid = int(ev.get("step") or idx)
        cmd = str(ev.get("command") or "").strip()
        obs = str(ev.get("observation") if ev.get("observation") is not None else "").strip()
        obs_l = obs.lower()
        verb, target, secondary = _parse_cmd_strict(cmd)

        pre_loc = location
        pre_held = held_item
        pre_target_loc = obj_locs.get(target) if target else None
        pre_app_state = rec_states.get(secondary) if secondary else (rec_states.get(target) if target in rec_states else None)

        obs_empty = not bool(obs)
        nothing = bool(ev.get("nothing_happens")) or ("nothing happens" in obs_l)
        step_invalid = bool(ev.get("invalid")) or nothing or obs_empty

        # Check explicit Heat success strictly against target object instance.
        explicit_heat_ok = False
        obs_heat_item = ""
        obs_heat_app = ""
        if verb == "heat" and not obs_empty and not nothing:
            m_ht = re.match(r"^you heat the (.+?) using the (.+?)\.?$", obs_l)
            if m_ht:
                obs_heat_item = _norm_obj(m_ht.group(1))
                obs_heat_app = _norm_obj(m_ht.group(2))
                if obs_heat_item == target:
                    explicit_heat_ok = True
                    heated_items.add(obs_heat_item)
                    explicit_heat_success_items.add(obs_heat_item)
                    any_explicit_heat_success = True

        # Determine whether agent tried to clear an unrelated object from microwave.
        if verb == "take" and "microwave" in secondary:
            if first_heat_item and target != first_heat_item:
                attempted_clear_unrelated_item = True
            elif pre_held and target != pre_held:
                attempted_clear_unrelated_item = True

        # Track whether target was placed in a heating appliance before first heat.
        if verb == "put" and "microwave" in secondary and not step_invalid and first_heat_step is None:
            put_in_appliance_items.add(target)

        # Update confirmed state strictly from explicit observations.
        if not obs_empty and not nothing:
            if verb == "go_to" and "you arrive at" in obs_l:
                location = target
                _update_seen_objects(obs_l, location, obj_locs, rec_states, held_item)
            elif verb == "open":
                m_op = re.match(r"^you open the (.+?)\.", obs_l)
                if m_op:
                    rec_states[_norm_obj(m_op.group(1))] = "open"
                    _update_seen_objects(obs_l, _norm_obj(m_op.group(1)), obj_locs, rec_states, held_item)
            elif verb == "close":
                m_cl = re.match(r"^you close the (.+?)\.", obs_l)
                if m_cl:
                    rec_states[_norm_obj(m_cl.group(1))] = "closed"
            elif verb == "take":
                m_tk = re.search(r"you (?:pick up|take) the (.+?) from the (.+?)\.", obs_l)
                if m_tk:
                    o_name = _norm_obj(m_tk.group(1))
                    held_item = o_name
                    obj_locs[o_name] = "inventory"
            elif verb == "put":
                m_pt = re.search(r"you (?:put|move) the (.+?) (?:in/on|to) the (.+?)\.", obs_l)
                if m_pt:
                    o_name, rec = _norm_obj(m_pt.group(1)), _norm_obj(m_pt.group(2))
                    if held_item == o_name:
                        held_item = None
                    obj_locs[o_name] = rec

        if verb == "heat":
            valid_state = bool(target) and (pre_held == target)
            attempt_rec = {
                "step": sid,
                "item": target,
                "appliance": secondary,
                "pre_held": pre_held,
                "pre_item_loc": pre_target_loc,
                "pre_appliance_state": pre_app_state,
                "valid_pre_state": valid_state,
                "obs_empty": obs_empty,
                "nothing_happens": nothing,
                "explicit_heat_ok": explicit_heat_ok,
                "obs_heat_item": obs_heat_item,
                "obs_heat_app": obs_heat_app,
            }
            heat_attempts.append(attempt_rec)
            if first_heat_step is None:
                first_heat_step = sid
                first_heat_item = target
                first_heat_app = secondary
                first_heat_pre_held = pre_held
                first_heat_pre_loc = pre_target_loc
                first_heat_valid_state = valid_state
                first_heat_success = explicit_heat_ok
                first_heat_failed = not explicit_heat_ok
                placed_in_app_before_first_heat = (
                    (target in put_in_appliance_items)
                    or (pre_target_loc is not None and "microwave" in pre_target_loc)
                )
            elif first_heat_failed and (not same_item_recovered):
                if explicit_heat_ok and target == first_heat_item:
                    same_item_recovered = True
                    recovery_step = sid
                    recovery_steps_delta = sid - first_heat_step
                    # Check open -> take(same item) -> heat(same item) between first_heat_step and sid.
                    saw_open = saw_take_same = False
                    for prev_ev in state_events:
                        if prev_ev["step"] <= first_heat_step:
                            continue
                        if prev_ev["verb"] == "open" and "microwave" in prev_ev["target"] and not prev_ev["step_invalid"]:
                            saw_open = True
                        if saw_open and prev_ev["verb"] == "take" and prev_ev["target"] == first_heat_item and not prev_ev["step_invalid"]:
                            saw_take_same = True
                    recovery_pattern_open_take_retry = bool(saw_open and saw_take_same)
                elif step_invalid:
                    repeat_invalid_before_recovery += 1
        elif first_heat_failed and (not same_item_recovered) and step_invalid:
            repeat_invalid_before_recovery += 1

        state_events.append(
            {
                "step": sid,
                "command": cmd,
                "observation": obs,
                "verb": verb,
                "target": target,
                "secondary": secondary,
                "pre_location": pre_loc,
                "pre_held": pre_held,
                "pre_target_loc": pre_target_loc,
                "pre_appliance_state": pre_app_state,
                "post_held": held_item,
                "post_target_loc": obj_locs.get(target) if target else None,
                "obs_empty": obs_empty,
                "nothing_happens": nothing,
                "step_invalid": step_invalid,
                "explicit_heat_ok": explicit_heat_ok,
            }
        )

    heat_attempted = first_heat_step is not None
    # Note: strictly report based on first_heat_item if heat was attempted.
    heat_success_downstream_fail = bool(any_explicit_heat_success and not correct)
    heat_success_task_ok = bool(any_explicit_heat_success and correct)

    if not heat_attempted:
        cat = "not_attempted"
    elif first_heat_success and correct:
        cat = "first_try_ok_task_ok"
    elif first_heat_success and not correct:
        cat = "first_try_ok_downstream_fail"
    elif first_heat_failed and same_item_recovered and correct:
        cat = "recovered_same_item_task_ok"
    elif first_heat_failed and same_item_recovered and not correct:
        cat = "recovered_same_item_downstream_fail"
    else:
        cat = "first_try_fail_unrecovered"

    return {
        "heat_attempted": heat_attempted,
        "first_heat_step": first_heat_step,
        "first_heat_item": first_heat_item,
        "first_heat_appliance": first_heat_app,
        "first_heat_pre_held": first_heat_pre_held,
        "first_heat_pre_loc": first_heat_pre_loc,
        "first_attempt_valid_state": first_heat_valid_state,
        "placed_in_appliance_before_first_heat": placed_in_app_before_first_heat,
        "first_attempt_success": first_heat_success,
        "first_attempt_failed": first_heat_failed,
        "same_item_recovered": same_item_recovered,
        "recovery_step": recovery_step,
        "recovery_steps_delta": recovery_steps_delta,
        "recovery_pattern_open_take_retry": recovery_pattern_open_take_retry,
        "repeat_invalid_before_recovery": repeat_invalid_before_recovery if first_heat_failed else 0,
        "attempted_clear_unrelated_item": attempted_clear_unrelated_item,
        "explicit_heat_success": any_explicit_heat_success,
        "explicit_heat_success_items": sorted(explicit_heat_success_items),
        "heat_success_downstream_fail": heat_success_downstream_fail,
        "heat_success_task_ok": heat_success_task_ok,
        "heat_category": cat,
        "n_heat_attempts": len(heat_attempts),
        "heat_attempts": heat_attempts,
        "state_events": state_events,
    }


def exact_sign_test_p(diffs: list[float], tol: float = 1e-12) -> float:
    """Two-sided exact sign test p-value across independent task-level paired differences."""
    pos = sum(1 for d in diffs if d > tol)
    neg = sum(1 for d in diffs if d < -tol)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def compute_factorial_effects(task_means: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Compute task-level 2x2 factorial effects (never pooling repeats as i.i.d. samples).

    task_means maps task_id -> {"A": float, "B": float, "C": float, "D": float}.
    """
    tids = sorted(task_means.keys())
    if not tids:
        return {"n_tasks": 0}
    eff_h_list: list[float] = []
    eff_r_list: list[float] = []
    inter_list: list[float] = []
    ca_list: list[float] = []
    db_list: list[float] = []
    ba_list: list[float] = []
    dc_list: list[float] = []

    for tid in tids:
        m = task_means[tid]
        ya, yb, yc, yd = float(m["A"]), float(m["B"]), float(m["C"]), float(m["D"])
        ca_list.append(yc - ya)
        db_list.append(yd - yb)
        ba_list.append(yb - ya)
        dc_list.append(yd - yc)
        eff_h_list.append(((yc - ya) + (yd - yb)) / 2.0)
        eff_r_list.append(((yb - ya) + (yd - yc)) / 2.0)
        inter_list.append((yd - yc) - (yb - ya))

    def _summ(vals: list[float]) -> dict[str, Any]:
        pos = sum(1 for v in vals if v > 1e-12)
        neg = sum(1 for v in vals if v < -1e-12)
        tie = len(vals) - pos - neg
        return {
            "mean": round(sum(vals) / len(vals), 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
            "pos_tie_neg": f"{pos}/{tie}/{neg}",
            "exact_sign_p": round(exact_sign_test_p(vals), 5),
        }

    return {
        "n_tasks": len(tids),
        "mean_A": round(sum(task_means[t]["A"] for t in tids) / len(tids), 4),
        "mean_B": round(sum(task_means[t]["B"] for t in tids) / len(tids), 4),
        "mean_C": round(sum(task_means[t]["C"] for t in tids) / len(tids), 4),
        "mean_D": round(sum(task_means[t]["D"] for t in tids) / len(tids), 4),
        "C_minus_A": _summ(ca_list),
        "D_minus_B": _summ(db_list),
        "B_minus_A": _summ(ba_list),
        "D_minus_C": _summ(dc_list),
        "Effect_remove_H": _summ(eff_h_list),
        "Effect_revise_R": _summ(eff_r_list),
        "Interaction": _summ(inter_list),
    }
