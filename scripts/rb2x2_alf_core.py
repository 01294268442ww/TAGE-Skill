#!/usr/bin/env python3
"""Core components for Route B Minimal 2x2 on ALFWorld Exp3B (G0 / G1 / G2 / G3).

Zero network, zero environment side effects, zero mutations to base TAGE/HyperSkill code.
Reuses p01_alf_evidence_core and p13s_alf_credit_audit_core.

Components:
  1. Evidence-Grounded Online Write (G1, G3):
     - build_evidence_extraction_prompt()
     - parse_evidence_extraction_json()
     - filter_extracted_items_by_evidence() (hard demotion guardrail + sidecar-only metadata)
  2. Route B Simplified Verified Governance (G2, G3):
     - RouteBTageLedger (fixed neutral r_ref=0.5, zero C8 anchor logic, identical C6 cap)
     - RouteBTageScorer (aligned black-box, repro-gated Policy B/E selection, strict parse guard,
                         Rule C local-failure positive-credit veto)
  3. 2x2 Factorial Interaction & Eval-Stage Helpers:
     - parse_eval_stages()
     - compute_2x2_interaction()
     - classify_2x2_case()
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Callable

import numpy as np

from p01_alf_evidence_core import extract_trajectory_evidence, format_trajectory_for_prompt
from p13s_alf_credit_audit_core import detect_generic_recovery_events

try:
    from tage_core import TageLedger, TageScorer, actions_equal
except ImportError:
    from tage_skill.core import TageLedger, TageScorer, actions_equal

try:
    from run_probe import _extract_content
except ImportError:
    def _extract_content(data: dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "")


PROTOCOL_SCOPE_S456 = "dev_exp3b_s456_exploratory"
PROTOCOL_SCOPE_FULL6 = "dev_exp3b_full6_exploratory"


def _fallback_md5(text: str) -> str:
    return hashlib.md5(str(text).encode("utf-8")).hexdigest()[:12]


def parse_eval_stages(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in str(raw or "").split(",") if p.strip()]
    if not parts:
        raise ValueError("eval_stages must be non-empty")
    stages = sorted({int(p) for p in parts})
    for st in stages:
        if not 1 <= st <= 6:
            raise ValueError(f"Invalid Exp3B eval stage: {st} (must be 1..6)")
    return tuple(stages)


# ---------------------------------------------------------------------------
# 1. Evidence-Grounded Online Write (G1, G3)
# ---------------------------------------------------------------------------

EVIDENCE_SUCCESS_TEMPLATE = """You are extracting reusable procedural memory from a SUCCESSFUL episode.
The final success of an episode does NOT imply that every intermediate action was useful.

Extract as JSON strictly following these evidence rules:
1. Inspect the [SUCCEEDED] / [FAILED] tag and pre-state on every step.
2. NEVER recommend a [FAILED] action ("Nothing happens", invalid, or error) as a successful forward procedure.
3. If a [FAILED] action later succeeded in a detected fail->succeed recovery pair, state the exact changed pre-state condition (or record the failed attempt under "mistakes").
4. Do NOT treat undone/round-trip sequences or incidental steps as necessary preconditions.
5. Generalize instance-specific numeric object IDs (avoid "1", "2", etc.).
6. Keep each "content" concise plain prose (about 250-450 characters, no step IDs in content).
7. Cite exact integer "supporting_step_ids" from the trajectory for every entry.
8. If the episode had [FAILED] steps or recovery pairs, you may emit BOTH "skills" (from [SUCCEEDED] steps) and "mistakes" (from [FAILED] steps).

Task: {query}
Outcome: SUCCESSFUL (score={score})

Annotated Trajectory:
{trajectory}

Respond STRICTLY with ONE JSON object (no markdown prose outside JSON):
{{
  "skills": [
    {{"name": "<concise general name>", "content": "<concise reusable procedure supported ONLY by [SUCCEEDED] steps>", "supporting_step_ids": [<int step IDs>]}}
  ],
  "mistakes": [
    {{"name": "<concise failure pattern name>", "content": "<what failed and how to avoid/recover>", "supporting_step_ids": [<int step IDs>]}}
  ]
}}
"""

EVIDENCE_FAILURE_TEMPLATE = """You are extracting reusable mistake lessons from a FAILED episode.

Extract as JSON strictly following these evidence rules:
1. Inspect the [SUCCEEDED] / [FAILED] tag and pre-state on every step.
2. Ground every mistake lesson in observed [FAILED] actions or unproductive loops; do NOT invent unobserved causes.
3. Generalize instance-specific numeric object IDs (avoid "1", "2", etc.).
4. Keep each "content" concise plain prose (about 250-450 characters, no step IDs in content).
5. Cite exact integer "supporting_step_ids" from the trajectory for every entry.

Task: {query}
Outcome: FAILED (score={score})

Annotated Trajectory:
{trajectory}

Respond STRICTLY with ONE JSON object (no markdown prose outside JSON):
{{
  "mistakes": [
    {{"name": "<concise failure lesson name>", "content": "<what went wrong and what to avoid next time>", "supporting_step_ids": [<int step IDs>]}}
  ]
}}
"""


def build_evidence_extraction_prompt(
    query: str,
    action_events: list[dict[str, Any]],
    is_correct: bool,
    score: float,
) -> tuple[str, dict[str, Any]]:
    """Build deterministic step-evidence-annotated extraction prompt (1 LLM call/ep).

    Preserves 'Extract as JSON' + 'SUCCESSFUL'/'FAILED' markers for mock transport parity.
    """
    tev = extract_trajectory_evidence(action_events)
    traj_text = format_trajectory_for_prompt(tev)
    tmpl = EVIDENCE_SUCCESS_TEMPLATE if is_correct else EVIDENCE_FAILURE_TEMPLATE
    prompt = tmpl.format(query=query, score=float(score), trajectory=traj_text)
    return prompt, tev


def parse_evidence_extraction_json(raw_text: str) -> dict[str, Any] | None:
    raw = str(raw_text or "").strip()
    if not raw:
        return None
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if m:
        raw = m.group(1).strip()
    obj = None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                return None
    if not isinstance(obj, dict):
        return None
    if "skills" not in obj and "mistakes" not in obj:
        return None
    return obj


def _valid_step_ids(raw_ids: Any, valid_set: set[int]) -> list[int]:
    if not isinstance(raw_ids, list):
        return []
    out: list[int] = []
    seen: set[int] = set()
    for val in raw_ids:
        try:
            iv = int(val)
        except (TypeError, ValueError):
            continue
        if iv in valid_set and iv not in seen:
            out.append(iv)
            seen.add(iv)
    return out


def filter_extracted_items_by_evidence(
    parsed: dict[str, Any],
    traj_evidence: dict[str, Any],
    *,
    is_correct: bool,
    id_fn: Callable[[str], str] = _fallback_md5,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply deterministic evidence guardrails to extracted skills & mistakes.

    Hard guardrail:
      - If a 'skill' cites >=1 valid supporting_step_id AND ALL cited steps are [FAILED]
        (zero [SUCCEEDED] steps), automatically demote it to 'mistake'.
      - On FAILED episodes, any extracted 'skill' is also demoted to 'mistake'.
      - Sidecar evidence metadata lives ONLY inside item['metadata'], NEVER in 'content'
        or 'embed_text' (which stays strictly f"{name}. {content}").
    """
    valid_set = {int(s["step_id"]) for s in traj_evidence["steps"]}
    failed_set = set(int(x) for x in traj_evidence["failed_step_ids"])
    succeeded_set = set(int(x) for x in traj_evidence["succeeded_step_ids"])
    n_failed_src = len(failed_set)
    n_recovery_src = len(traj_evidence.get("recovery_pairs") or [])

    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    demoted_skills = 0
    dropped_empty = 0

    for orig_type, key in (("skill", "skills"), ("mistake", "mistakes")):
        raw_list = parsed.get(key) or []
        if not isinstance(raw_list, list):
            continue
        for raw_item in raw_list:
            if not isinstance(raw_item, dict):
                continue
            name = str(raw_item.get("name") or "").strip()
            content = str(raw_item.get("content") or "").strip()
            if not name or not content:
                dropped_empty += 1
                continue
            supp = _valid_step_ids(raw_item.get("supporting_step_ids"), valid_set)
            n_supp_ok = sum(1 for sid in supp if sid in succeeded_set)
            n_supp_fail = sum(1 for sid in supp if sid in failed_set)

            final_type = orig_type
            demoted = False
            if orig_type == "skill":
                if (not is_correct) or (len(supp) > 0 and n_supp_ok == 0 and n_supp_fail > 0):
                    final_type = "mistake"
                    demoted = True
                    demoted_skills += 1

            prefix = "sk" if final_type == "skill" else "mk"
            nid = f"{prefix}_{id_fn(name)}"
            if nid in seen_ids:
                continue
            seen_ids.add(nid)
            embed_text = f"{name}. {content}"
            items.append({
                "type": final_type,
                "id": nid,
                "name": name,
                "content": content,
                "embed_text": embed_text,
                "metadata": {
                    "write_mode": "evidence_grounded",
                    "supporting_step_ids": supp,
                    "n_supp_ok": n_supp_ok,
                    "n_supp_fail": n_supp_fail,
                    "n_failed_src": n_failed_src,
                    "n_recovery_src": n_recovery_src,
                    "demoted_from_skill": demoted,
                },
            })

    stats = {
        "evidence_demoted_skills": demoted_skills,
        "evidence_dropped_empty": dropped_empty,
        "evidence_n_failed_src": n_failed_src,
        "evidence_n_recovery_src": n_recovery_src,
    }
    return items, stats


# ---------------------------------------------------------------------------
# 2. Route B Simplified Verified Governance (G2, G3)
# ---------------------------------------------------------------------------

class RouteBTageLedger(TageLedger):
    """Simplified neutral-reference ledger (no C8 anchor lottery, identical C6 cap & params)."""

    def __init__(self, fixed_r_ref: float = 0.5, **kwargs: Any):
        super().__init__(**kwargs)
        self.fixed_r_ref = float(fixed_r_ref)

    def estimate_r_ref(self, qvec: np.ndarray | None) -> float:
        del qvec
        return self.fixed_r_ref

    def update_episode(
        self,
        retrieved_ids: list[str],
        excl_by_id: dict[str, float],
        reward: float,
        qvec: np.ndarray | None,
        ep_idx: int,
        n_diff_steps: int,
        n_probed_steps: int,
        openloop_mode: bool = False,
        disable_c8_anchor: bool = False,
        node_meta_map: dict[str, dict[str, Any]] | None = None,
        n_steps: int | None = None,
    ) -> dict[str, Any]:
        del qvec, disable_c8_anchor
        # Passing qvec=None cleanly prevents C8 anchor insertion while preserving exact
        # credit update, coverage-scaled idle decay, and C6 single-demotion cap.
        res = super().update_episode(
            retrieved_ids=retrieved_ids,
            excl_by_id=excl_by_id,
            reward=reward,
            qvec=None,
            ep_idx=ep_idx,
            n_diff_steps=n_diff_steps,
            n_probed_steps=n_probed_steps,
            openloop_mode=openloop_mode,
            disable_c8_anchor=False,
            node_meta_map=node_meta_map,
            n_steps=n_steps,
        )
        res["anchor_added"] = False
        res["n_anchors"] = 0
        return res


class RouteBTageScorer(TageScorer):
    """Aligned black-box scorer with:
      1. Reproduction gating (full_repro_ok on Stage-1 diff_steps; re-selects valid step).
      2. Generic friction-triggered 2nd step (Policy E over reproducible diff_steps).
      3. Strict LOO parse guard (parse failure != flip).
      4. Rule C local-failure positive-credit veto (explicitly failed step cannot grant +du).
    """

    def __init__(self, *args: Any, greedy_max_tokens: int = 128, **kwargs: Any):
        kwargs["mode"] = "blackbox"
        super().__init__(*args, greedy_max_tokens=greedy_max_tokens, **kwargs)

    def evaluate_episode_disagreements(
        self,
        step_records: list[dict[str, Any]],
        nodes: list[dict[str, Any]],
        format_prompt_fn: Callable[[dict[str, Any], list[dict[str, Any]]], str],
        parse_action_fn: Callable[[str, dict[str, Any]], str],
        bench: str,
        reward: float,
        r_ref: float,
        max_stage2_steps: int = 2,
        include_naive_and_bb: bool = False,
        action_events: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        del include_naive_and_bb
        self.reset_stats()
        active_mode = self.probe_logprob_capability()
        base_diag: dict[str, Any] = {
            "mode": active_mode,
            "n_steps": len(step_records),
            "n_diff_steps": 0,
            "n_repro_diff_steps": 0,
            "n_nonrepro_diff_steps": 0,
            "n_probed_steps": 0,
            "diff_step_indices": [],
            "repro_diff_step_indices": [],
            "probed_step_indices": [],
            "recovery_pair_selected": False,
            "vetoed_fail_flips": 0,
            "parse_fail_loo_count": 0,
            "excl_by_id": {},
            "excl_naive_by_id": {},
            "excl_bb_by_id": {},
            "step_details": [],
            "tage_calls": 0,
            "tage_input_tokens": 0,
            "tage_output_tokens": 0,
            "tage_reasoning_tokens": 0,
            "tage_latency_s": 0.0,
        }
        if not nodes or not step_records:
            return base_diag

        # Stage-1: empty-memory greedy forward across trajectory
        s1_items: list[tuple[int, dict[str, Any], str]] = []
        s1_payloads: list[dict[str, Any]] = []
        for idx, rec in enumerate(step_records):
            a_t = str(rec.get("action") or "").strip()
            if not a_t:
                continue
            s1_items.append((idx, rec, a_t))
            s1_payloads.append(self._build_greedy_payload(format_prompt_fn(rec, [])))
        s1_datas = self._call_raw_batch(s1_payloads)

        diff_steps: list[dict[str, Any]] = []
        for (idx, rec, a_t), data in zip(s1_items, s1_datas):
            a_alt = parse_action_fn(_extract_content(data), rec)
            if not a_alt or actions_equal(a_t, a_alt, bench):
                continue
            has_friction = bool(rec.get("friction", False))
            if idx + 1 < len(step_records) and step_records[idx + 1].get("friction", False):
                has_friction = True
            diff_steps.append({
                "idx": idx,
                "step": int(rec.get("step", idx + 1)),
                "action": a_t,
                "alt_action": a_alt,
                "friction": has_friction,
                "local_failed": bool(rec.get("local_failed", False)),
            })

        base_diag["n_diff_steps"] = len(diff_steps)
        base_diag["diff_step_indices"] = [d["step"] for d in diff_steps]
        if not diff_steps:
            base_diag["tage_calls"] = self.calls
            base_diag["tage_input_tokens"] = self.input_tokens
            base_diag["tage_output_tokens"] = self.output_tokens
            base_diag["tage_reasoning_tokens"] = self.reasoning_tokens
            base_diag["tage_latency_s"] = round(self.latency_s, 3)
            return base_diag

        # Repro-gating: full-memory greedy forward ONLY on Stage-1 diff_steps
        full_payloads = [
            self._build_greedy_payload(format_prompt_fn(step_records[d["idx"]], nodes))
            for d in diff_steps
        ]
        full_datas = self._call_raw_batch(full_payloads)
        rel_diff: list[dict[str, Any]] = []
        for d, fdata in zip(diff_steps, full_datas):
            rec = step_records[d["idx"]]
            a_full = parse_action_fn(_extract_content(fdata), rec)
            if a_full and actions_equal(a_full, d["action"], bench):
                d["full_repro_ok"] = True
                rel_diff.append(d)
            else:
                d["full_repro_ok"] = False

        base_diag["n_repro_diff_steps"] = len(rel_diff)
        base_diag["n_nonrepro_diff_steps"] = len(diff_steps) - len(rel_diff)
        base_diag["repro_diff_step_indices"] = [d["step"] for d in rel_diff]

        if not rel_diff:
            base_diag["tage_calls"] = self.calls
            base_diag["tage_input_tokens"] = self.input_tokens
            base_diag["tage_output_tokens"] = self.output_tokens
            base_diag["tage_reasoning_tokens"] = self.reasoning_tokens
            base_diag["tage_latency_s"] = round(self.latency_s, 3)
            return base_diag

        # Step selection: generic recovery pair (Policy E) within rel_diff, else 1-step original over rel_diff
        chosen: list[dict[str, Any]] = []
        recovery_pair_selected = False
        if max_stage2_steps >= 2 and action_events:
            rel_by_step = {int(d["step"]): d for d in rel_diff}
            gen_evs = detect_generic_recovery_events(action_events)
            for ev in gen_evs:
                fs, rs = int(ev["fail_step"]), int(ev["retry_step"])
                if fs in rel_by_step and rs in rel_by_step:
                    chosen = [rel_by_step[fs]] if fs == rs else [rel_by_step[fs], rel_by_step[rs]]
                    recovery_pair_selected = True
                    break

        if not chosen:
            if reward < r_ref:
                frics = [d for d in rel_diff if d["friction"]]
                chosen = [min(frics, key=lambda d: d["idx"])] if frics else [max(rel_diff, key=lambda d: d["idx"])]
            else:
                chosen = [rel_diff[0]]

        excl_by_id: dict[str, float] = {str(n["id"]): 0.0 for n in nodes}
        step_details: list[dict[str, Any]] = []
        probed_steps: list[int] = []
        vetoed_fail_flips = 0
        parse_fail_loo_count = 0

        for d in chosen:
            rec = step_records[d["idx"]]
            a_t = d["action"]
            probed_steps.append(int(d["step"]))
            loo_prompts = [
                format_prompt_fn(rec, [x for j, x in enumerate(nodes) if j != pos])
                for pos in range(len(nodes))
            ]
            loo_datas = self._call_raw_batch([self._build_greedy_payload(p) for p in loo_prompts])
            step_vetoed = bool(reward >= r_ref and d["local_failed"])
            per_node: list[dict[str, Any]] = []
            for pos, nd in enumerate(nodes):
                nid = str(nd["id"])
                a_loo = parse_action_fn(_extract_content(loo_datas[pos]), rec)
                if not a_loo:
                    # Strict parse guard: parse failure NEVER counts as an action flip
                    parse_fail_loo_count += 1
                    e_raw = 0.0
                    parse_ok = False
                else:
                    parse_ok = True
                    e_raw = 0.0 if actions_equal(a_loo, a_t, bench) else 1.0
                if step_vetoed and e_raw > 0.0:
                    vetoed_fail_flips += 1
                    e_eff = 0.0
                else:
                    e_eff = e_raw
                excl_by_id[nid] = max(excl_by_id[nid], round(e_eff, 4))
                per_node.append({
                    "id": nid,
                    "slot": pos + 1,
                    "parse_ok": parse_ok,
                    "excl_raw": round(e_raw, 4),
                    "excl": round(e_eff, 4),
                    "vetoed_pos": bool(step_vetoed and e_raw > 0.0),
                })
            step_details.append({
                "step": d["step"],
                "action": a_t,
                "alt_action": d["alt_action"],
                "local_failed": d["local_failed"],
                "full_repro_ok": True,
                "vetoed_for_positive_credit": step_vetoed,
                "nodes": per_node,
            })

        base_diag.update({
            "n_probed_steps": len(probed_steps),
            "probed_step_indices": probed_steps,
            "recovery_pair_selected": recovery_pair_selected,
            "vetoed_fail_flips": vetoed_fail_flips,
            "parse_fail_loo_count": parse_fail_loo_count,
            "excl_by_id": excl_by_id,
            "excl_bb_by_id": dict(excl_by_id),
            "step_details": step_details,
            "tage_calls": self.calls,
            "tage_input_tokens": self.input_tokens,
            "tage_output_tokens": self.output_tokens,
            "tage_reasoning_tokens": self.reasoning_tokens,
            "tage_latency_s": round(self.latency_s, 3),
        })
        return base_diag


# ---------------------------------------------------------------------------
# 3. 2x2 Factorial Interaction & Paired Contrast Utilities
# ---------------------------------------------------------------------------

def exact_mcnemar_p(n_pos: int, n_neg: int) -> float:
    n = n_pos + n_neg
    if n <= 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


def classify_2x2_case(sr_g0: float, sr_g1: float, sr_g2: float, sr_g3: float, tol: float = 0.04) -> str:
    """Classify exploratory outcome against the user's Cases A-E rubric."""
    d_w = sr_g1 - sr_g0
    d_g = sr_g2 - sr_g0
    inter = sr_g3 - sr_g2 - sr_g1 + sr_g0
    if d_w > tol and d_g > tol and (sr_g3 < max(sr_g1, sr_g2) - 0.01 or inter <= -0.08):
        return "Case_E_Interference"
    if inter >= 0.08 and d_w <= 0.08 and d_g <= 0.08:
        return "Case_D_StrongPositiveInteraction"
    if d_w > tol and d_g > tol and sr_g3 >= max(sr_g1, sr_g2) + tol:
        return "Case_A_BothIndependentValue"
    if d_w > tol and (d_g <= tol or (d_g <= 0.5 * d_w and (sr_g3 - sr_g1) <= 0.06)):
        return "Case_B_WriteDominant"
    if d_g > tol and (d_w <= tol or (d_w <= 0.5 * d_g and (sr_g3 - sr_g2) <= 0.06)):
        return "Case_C_GovDominant"
    return "Case_Flat_or_Ambiguous"


def compute_2x2_interaction(sr_g0: float, sr_g1: float, sr_g2: float, sr_g3: float) -> dict[str, Any]:
    """Compute exact 2x2 factorial effects on rates in [0, 1]."""
    eff_w = 0.5 * ((sr_g1 - sr_g0) + (sr_g3 - sr_g2))
    eff_g = 0.5 * ((sr_g2 - sr_g0) + (sr_g3 - sr_g1))
    inter = sr_g3 - sr_g2 - sr_g1 + sr_g0
    return {
        "G0": round(sr_g0, 4),
        "G1": round(sr_g1, 4),
        "G2": round(sr_g2, 4),
        "G3": round(sr_g3, 4),
        "effect_write": round(eff_w, 4),
        "effect_gov": round(eff_g, 4),
        "interaction": round(inter, 4),
        "case": classify_2x2_case(sr_g0, sr_g1, sr_g2, sr_g3),
    }
