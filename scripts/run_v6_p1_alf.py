#!/usr/bin/env python3
"""P1 ALFWorld-134 runner: external baselines (ReAct, ReasoningBank, AdMem),
new component ablations (w/o Margin, w/o Asym, global decay, w/o Cap),
and multi-seed task-order replications.

Does NOT modify any protected v7/tage_core files; extends TageScorer/TageLedger
via clean subclasses.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, "/root/ww/skill_evolution")
sys.path.insert(0, "/root/ww/hyperskill_probes")
sys.path.insert(0, "/root/ww/HyperSkill")

from skill_evolution.alfworld_tasks import DATA_ROOT

os.environ.update(
    ALFWORLD_DATA=str(DATA_ROOT),
    CUDA_VISIBLE_DEVICES="",
    EMBEDDING_DEVICE="cpu",
    EMBEDDING_MODEL_PATH="/root/ww/models/paraphrase-multilingual-MiniLM-L12-v2",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HYPERSKILL_DOMAIN="general",
)

import argparse
import fcntl
import hashlib
import json
import math
import random
import re
from typing import Any

import numpy as np

from causal_retriever import CausalHyperSkillRetriever, DEFAULT_RUN_DIR, RetrievalResult, _format_memory
from probe_v6_tage_offline import _fmt_alf_prompt, _parse_alf_action, _reconstruct_alf_steps
from run_probe import _extract_content, append_jsonl, run_probe_episode
from run_v5_alf_online import (
    ALF_M12_QUERY_CACHE,
    ALF_Q3_CACHE,
    OnlineFlatStore,
    OverheadModelAdapter,
    _l2_normalize,
    _pair_cos_stats,
    load_existing_rows,
)
from tage_core import TageLedger, TageScorer, actions_equal, format_action_json, make_tage_transport

# ReasoningBank prompts adapted from official WebArena/prompts/memory_instruction.py
# (same Markdown schema `# Memory Item i / ## Title / ## Description / ## Content`).
RB_ALF_SUCCESS_PROMPT = """You are an expert in embodied household task solving. You will be given a user task, the corresponding trajectory that represents **how an agent successfully accomplished the task**.

## Guidelines
You need to extract and summarize useful insights in the format of memory items based on the agent's successful trajectory.
The goal of summarized memory items is to be helpful and generalizable for future similar tasks.

## Important notes
  - You must first think why the trajectory is successful, and then summarize the insights.
  - You can extract *at most 3* memory items from the trajectory.
  - You must not repeat similar or overlapping items.
  - Prefer concrete, actionable procedures over abstract principles. Do not embed exact object IDs from the task.

## Output Format
Your output must strictly follow the Markdown format shown below:

# Memory Item i
## Title <the title of the memory item>
## Description <one sentence summary describing when or when NOT to use the memory item>
## Content <1-3 sentences describing the insights learned to successfully accomplish similar tasks in the future>

Task: {query}
Outcome: {outcome}
Trajectory:
{trajectory}
"""

RB_ALF_FAILED_PROMPT = """You are an expert in embodied household task solving. You will be given a user task, the corresponding trajectory that represents **how an agent attempted to resolve the task but failed**.

## Guidelines
You need to extract and summarize useful insights in the format of memory items based on the agent's failed trajectory.
The goal of summarized memory items is to be helpful and generalizable for future similar tasks.

## Important notes
  - You must first reflect and think why the trajectory failed, and then summarize what lessons you have learned or strategies to prevent the failure in the future.
  - You can extract *at most 3* memory items from the trajectory.
  - You must not repeat similar or overlapping items.
  - Prefer concrete, actionable recovery procedures over abstract principles. Do not embed exact object IDs from the task.

## Output Format
Your output must strictly follow the Markdown format shown below:

# Memory Item i
## Title <the title of the memory item>
## Description <one sentence summary describing when or when NOT to use the memory item>
## Content <1-3 sentences describing the insights learned to avoid such failures and successfully accomplish similar tasks in the future>

Task: {query}
Outcome: {outcome}
Trajectory:
{trajectory}
"""

P1_ALF_WORKERS: dict[str, dict[str, Any]] = {
    # 4 new Seed-1 ablations
    "v6_alf_ab_no_margin": {
        "arm": "v6_alf_q3_tage_no_margin",
        "kind": "tage",
        "order_seed": 0,
        "no_margin": True,
    },
    "v6_alf_ab_no_asym": {
        "arm": "v6_alf_q3_tage_no_asym",
        "kind": "tage",
        "order_seed": 0,
        "eta_pos": 0.5,
        "eta_neg": 0.5,
    },
    "v6_alf_ab_global_decay": {
        "arm": "v6_alf_q3_tage_global_decay",
        "kind": "tage",
        "order_seed": 0,
        "decay_mode": "global",
    },
    "v6_alf_ab_no_cap": {
        "arm": "v6_alf_q3_tage_no_cap",
        "kind": "tage",
        "order_seed": 0,
        "quarantine_cap": None,
    },
    # Seed-1 baselines (No Memory + ReasoningBank + AdMem)
    "v6_alf_ext_react": {
        "arm": "v6_alf_ext_react",
        "kind": "react",
        "order_seed": 0,
    },
    "v6_alf_ext_rb": {
        "arm": "v6_alf_ext_rb",
        "kind": "rb",
        "order_seed": 0,
    },
    "v6_alf_ext_admem": {
        "arm": "v6_alf_ext_admem",
        "kind": "admem",
        "order_seed": 0,
    },
    # Seed 2 (order_seed=42)
    "v6_alf_s2_react": {"arm": "v6_alf_s2_react", "kind": "react", "order_seed": 42},
    "v6_alf_s2_pq3": {"arm": "v6_alf_s2_pq3", "kind": "pq3", "order_seed": 42},
    "v6_alf_s2_openloop": {"arm": "v6_alf_s2_openloop", "kind": "tage", "order_seed": 42, "openloop": True},
    "v6_alf_s2_tage": {"arm": "v6_alf_s2_tage", "kind": "tage", "order_seed": 42},
    "v6_alf_s2_mode_b": {"arm": "v6_alf_s2_mode_b", "kind": "tage", "order_seed": 42, "force_mode": "blackbox"},
    "v6_alf_s2_rb": {"arm": "v6_alf_s2_rb", "kind": "rb", "order_seed": 42},
    "v6_alf_s2_admem": {"arm": "v6_alf_s2_admem", "kind": "admem", "order_seed": 42},
    # Seed 3 (order_seed=123)
    "v6_alf_s3_react": {"arm": "v6_alf_s3_react", "kind": "react", "order_seed": 123},
    "v6_alf_s3_pq3": {"arm": "v6_alf_s3_pq3", "kind": "pq3", "order_seed": 123},
    "v6_alf_s3_openloop": {"arm": "v6_alf_s3_openloop", "kind": "tage", "order_seed": 123, "openloop": True},
    "v6_alf_s3_tage": {"arm": "v6_alf_s3_tage", "kind": "tage", "order_seed": 123},
    "v6_alf_s3_mode_b": {"arm": "v6_alf_s3_mode_b", "kind": "tage", "order_seed": 123, "force_mode": "blackbox"},
}


def order_tasks(tasks: list[dict[str, Any]], order_seed: int) -> tuple[list[dict[str, Any]], str]:
    ordered = list(tasks)
    if order_seed != 0:
        rng = random.Random(int(order_seed))
        rng.shuffle(ordered)
    digest = hashlib.sha256(",".join(str(t["task_id"]) for t in ordered).encode("utf-8")).hexdigest()
    return ordered, digest


def parse_rb_items(text: str, max_items: int = 3) -> list[dict[str, str]]:
    """Parse ReasoningBank Markdown `# Memory Item i / ## Title / ## Description / ## Content`."""
    raw = str(text or "").strip()
    if not raw:
        return []
    blocks = re.split(r"(?im)^\s*#\s*Memory\s+Item\s+\d+[^\n]*$", raw)
    blocks = blocks[1:] if len(blocks) > 1 else [raw]
    items: list[dict[str, str]] = []
    seen_titles: set[str] = set()
    for blk in blocks:
        m_title = re.search(r"(?im)^\s*##\s*Title\s*[:\-]?\s*(.+?)\s*$", blk)
        m_desc = re.search(r"(?is)^\s*##\s*Description\s*[:\-]?\s*(.+?)(?=^\s*##\s|\Z)", blk, flags=re.MULTILINE)
        m_cont = re.search(r"(?is)^\s*##\s*Content\s*[:\-]?\s*(.+?)(?=^\s*##\s|^\s*```|\Z)", blk, flags=re.MULTILINE)
        if not (m_title and m_cont):
            continue
        title = m_title.group(1).strip().strip("`*")
        desc = " ".join(m_desc.group(1).strip().splitlines()) if m_desc else ""
        content = " ".join(m_cont.group(1).strip().splitlines())
        if not title or not content or title.lower() in seen_titles:
            continue
        seen_titles.add(title.lower())
        items.append({"title": title[:200], "description": desc[:400], "content": content[:800]})
        if len(items) >= max_items:
            break
    return items


class P1TageScorer(TageScorer):
    """Subclass supporting w/o Margin (C1 ablation: log P(a_t) diff only, no a_alt term)."""

    def __init__(self, *args: Any, no_margin: bool = False, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.no_margin = bool(no_margin)

    def evaluate_episode_disagreements(
        self,
        step_records: list[dict[str, Any]],
        nodes: list[dict[str, Any]],
        format_prompt_fn: Any,
        parse_action_fn: Any,
        bench: str,
        reward: float,
        r_ref: float,
        max_stage2_steps: int = 1,
        include_naive_and_bb: bool = False,
    ) -> dict[str, Any]:
        if not self.no_margin:
            return super().evaluate_episode_disagreements(
                step_records=step_records,
                nodes=nodes,
                format_prompt_fn=format_prompt_fn,
                parse_action_fn=parse_action_fn,
                bench=bench,
                reward=reward,
                r_ref=r_ref,
                max_stage2_steps=max_stage2_steps,
                include_naive_and_bb=include_naive_and_bb,
            )

        self.reset_stats()
        active_mode = self.probe_logprob_capability()
        if not nodes or not step_records:
            return {
                "mode": active_mode,
                "n_steps": len(step_records),
                "n_diff_steps": 0,
                "n_probed_steps": 0,
                "diff_step_indices": [],
                "probed_step_indices": [],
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

        use_lp = active_mode == "vllm_prompt_logprobs"
        empty_prompts = [format_prompt_fn(rec, []) for rec in step_records]
        empty_datas = self._call_raw_batch([self._build_greedy_payload(p) for p in empty_prompts])
        diff_steps: list[dict[str, Any]] = []
        for idx, (rec, ed) in enumerate(zip(step_records, empty_datas)):
            a_t = str(rec.get("action") or "").strip()
            a_alt = parse_action_fn(_extract_content(ed), rec)
            if not a_t or not a_alt or actions_equal(a_t, a_alt, bench):
                continue
            has_friction = bool(rec.get("friction", False)) or (
                idx + 1 < len(step_records) and bool(step_records[idx + 1].get("friction", False))
            )
            diff_steps.append({
                "idx": idx,
                "step": int(rec.get("step", idx + 1)),
                "action": a_t,
                "alt_action": a_alt,
                "friction": has_friction,
                "lp_at_s": None,
                "d_at_tot": None,
            })

        if not diff_steps:
            return {
                "mode": active_mode,
                "n_steps": len(step_records),
                "n_diff_steps": 0,
                "n_probed_steps": 0,
                "diff_step_indices": [],
                "probed_step_indices": [],
                "excl_by_id": {},
                "excl_naive_by_id": {},
                "excl_bb_by_id": {},
                "step_details": [],
                "tage_calls": self.calls,
                "tage_input_tokens": self.input_tokens,
                "tage_output_tokens": self.output_tokens,
                "tage_reasoning_tokens": self.reasoning_tokens,
                "tage_latency_s": round(self.latency_s, 3),
            }

        if reward < r_ref:
            frics = [d for d in diff_steps if d["friction"]]
            if frics:
                chosen = [min(frics, key=lambda d: d["idx"])]
                rem = [d for d in diff_steps if d["idx"] != chosen[0]["idx"]]
                rem.sort(key=lambda d: d["idx"], reverse=True)
                chosen.extend(rem[: max(0, max_stage2_steps - 1)])
            else:
                chosen = sorted(diff_steps, key=lambda d: d["idx"], reverse=True)[:max_stage2_steps]
        else:
            if len(diff_steps) <= max_stage2_steps:
                chosen = list(diff_steps)
            else:
                chosen = [diff_steps[0], diff_steps[-1]][:max_stage2_steps]

        excl_by_id: dict[str, float] = {str(n["id"]): 0.0 for n in nodes}
        step_details: list[dict[str, Any]] = []
        probed_steps: list[int] = []

        for d in chosen:
            rec = step_records[d["idx"]]
            a_t = d["action"]
            j_at = format_action_json(a_t, bench)
            if use_lp:
                full_prompt = format_prompt_fn(rec, nodes)
                empty_prompt = format_prompt_fn(rec, [])
                base_datas = self._call_raw_batch([
                    self._build_logprob_payload(full_prompt, j_at),
                    self._build_logprob_payload(empty_prompt, j_at),
                ])
                lp_at_s = self._parse_logprob_response(base_datas[0], j_at)
                lp_at_0 = self._parse_logprob_response(base_datas[1], j_at)
                if lp_at_s is not None and lp_at_0 is not None:
                    d["lp_at_s"] = lp_at_s
                    d["d_at_tot"] = round(lp_at_s - lp_at_0, 6)
                if d["d_at_tot"] is None or float(d["d_at_tot"]) <= 0.25:
                    step_details.append({
                        "step": d["step"],
                        "action": a_t,
                        "skipped_low_margin": d["d_at_tot"] is not None,
                        "skip_reason": "missing_logprob" if d["d_at_tot"] is None else "low_d_at",
                        "d_at_tot": d["d_at_tot"],
                        "nodes": [],
                    })
                    continue
            probed_steps.append(d["step"])
            loo_prompts = [
                format_prompt_fn(rec, [x for j, x in enumerate(nodes) if j != pos])
                for pos in range(len(nodes))
            ]
            if use_lp and d["d_at_tot"] is not None:
                loo_datas = self._call_raw_batch([self._build_logprob_payload(p, j_at) for p in loo_prompts])
            else:
                loo_datas = self._call_raw_batch([self._build_greedy_payload(p) for p in loo_prompts])

            per_node: list[dict[str, Any]] = []
            for pos, nd in enumerate(nodes):
                nid = str(nd["id"])
                e_main = 0.0
                d_at_i = None
                if use_lp and d["d_at_tot"] is not None:
                    lp_at_m = self._parse_logprob_response(loo_datas[pos], j_at)
                    if lp_at_m is not None:
                        d_at_i = round(d["lp_at_s"] - lp_at_m, 6)
                        d_at_tot = float(d["d_at_tot"])
                        e_main = max(0.0, min(1.0, max(0.0, d_at_i) / max(d_at_tot, 1.0)))
                else:
                    a_loo = parse_action_fn(_extract_content(loo_datas[pos]), rec)
                    e_main = 0.0 if (a_loo and actions_equal(a_loo, a_t, bench)) else 1.0
                excl_by_id[nid] = max(excl_by_id[nid], round(e_main, 4))
                per_node.append({"id": nid, "d_at_i": d_at_i, "excl": round(e_main, 4)})
            step_details.append({"step": d["step"], "action": a_t, "d_at_tot": d["d_at_tot"], "nodes": per_node})

        return {
            "mode": f"{active_mode}_no_margin",
            "n_steps": len(step_records),
            "n_diff_steps": len(diff_steps),
            "n_probed_steps": len(probed_steps),
            "diff_step_indices": [d["step"] for d in diff_steps],
            "probed_step_indices": probed_steps,
            "excl_by_id": excl_by_id,
            "excl_naive_by_id": dict(excl_by_id),
            "excl_bb_by_id": {},
            "step_details": step_details,
            "tage_calls": self.calls,
            "tage_input_tokens": self.input_tokens,
            "tage_output_tokens": self.output_tokens,
            "tage_reasoning_tokens": self.reasoning_tokens,
            "tage_latency_s": round(self.latency_s, 3),
        }


class P1TageLedger(TageLedger):
    """Subclass supporting global time decay (C6 ablation) & uncapped quarantine (C7 ablation)."""

    def __init__(
        self,
        *args: Any,
        decay_mode: str = "exposure",
        quarantine_cap: int | None = 1,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        if decay_mode not in ("exposure", "global"):
            raise ValueError(f"Unsupported decay_mode: {decay_mode}")
        self.decay_mode = decay_mode
        self.quarantine_cap = None if quarantine_cap is None else int(quarantine_cap)

    def update_episode(
        self,
        retrieved_ids: list[str],
        excl_by_id: dict[str, float],
        reward: float,
        qvec: np.ndarray | None,
        ep_idx: int,
        n_diff_steps: int,
        n_probed_steps: int = 0,
        openloop_mode: bool = False,
        disable_c8_anchor: bool = False,
        node_meta_map: dict[str, dict[str, Any]] | None = None,
        n_steps: int | None = None,
    ) -> dict[str, Any]:
        if self.decay_mode == "exposure" and self.quarantine_cap == 1:
            return super().update_episode(
                retrieved_ids=retrieved_ids,
                excl_by_id=excl_by_id,
                reward=reward,
                qvec=qvec,
                ep_idx=ep_idx,
                n_diff_steps=n_diff_steps,
                n_probed_steps=n_probed_steps,
                openloop_mode=openloop_mode,
                disable_c8_anchor=disable_c8_anchor,
                node_meta_map=node_meta_map,
                n_steps=n_steps,
            )

        diff_rate = n_diff_steps / n_steps if n_steps is not None else None
        r_ref = self.estimate_r_ref(qvec)
        rew = float(reward)
        updates: dict[str, dict[str, Any]] = {}
        if openloop_mode:
            idle_scale = 0.0
        elif n_diff_steps == 0:
            idle_scale = 1.0
        elif n_probed_steps <= 0:
            idle_scale = 0.0
        else:
            idle_scale = math.sqrt(min(1.0, float(n_probed_steps) / float(n_diff_steps)))
        allow_idle_decay = (idle_scale > 0.0) and (self.delta_idle > 0.0)

        unique_ids = list(dict.fromkeys(str(x) for x in retrieved_ids))
        credited_ids: set[str] = set()
        for nid in unique_ids:
            meta = (node_meta_map or {}).get(nid) or {}
            ent = self.ensure_node(
                nid,
                created_ep=int(meta.get("created_ep", ep_idx)),
                ntype=str(meta.get("type", "")),
                name=str(meta.get("name", "")),
            )
            ent["retrieved_count"] = int(ent["retrieved_count"]) + 1
            e_i = 1.0 if openloop_mode else float(excl_by_id.get(nid, 0.0))
            u_before = float(ent["u"])
            du = 0.0
            mode = "unprobed_skip"
            if openloop_mode or e_i >= self.tau_excl:
                ent["disagree_count"] = int(ent["disagree_count"]) + 1
                credited_ids.add(nid)
                if rew >= r_ref:
                    du = self.eta_pos * e_i * (rew - r_ref)
                    mode = "credit_pos"
                else:
                    du = -self.eta_neg * e_i * (r_ref - rew)
                    mode = "credit_neg"
            elif self.decay_mode == "exposure" and allow_idle_decay:
                du = -round(self.delta_idle * idle_scale, 6)
                ent["idle_count"] = int(ent["idle_count"]) + 1
                mode = "idle_decay" if idle_scale >= 0.9999 else "idle_decay_partial"
            ent["u"] = round(u_before + du, 6)
            updates[nid] = {
                "u_before": round(u_before, 4),
                "u_after": round(float(ent["u"]), 4),
                "du": round(du, 4),
                "excl": round(e_i, 4),
                "mode": mode,
            }

        # Global time aging (C6 ablation): age EVERY active non-credited node unconditionally.
        global_aged = 0
        if self.decay_mode == "global" and not openloop_mode and self.delta_idle > 0.0:
            for nid, ent in self.entries.items():
                if ent.get("status") != "active" or nid in credited_ids:
                    continue
                u_before = float(ent["u"])
                du = -round(self.delta_idle, 6)
                ent["u"] = round(u_before + du, 6)
                ent["idle_count"] = int(ent["idle_count"]) + 1
                global_aged += 1
                if nid in updates:
                    updates[nid]["u_after"] = round(float(ent["u"]), 4)
                    updates[nid]["du"] = round(du, 4)
                    updates[nid]["mode"] = "global_decay"

        cand_scope = list(self.entries.keys()) if self.decay_mode == "global" else unique_ids
        demote_cands: list[tuple[tuple[float, int, str], str, str]] = []
        for nid in cand_scope:
            ent = self.entries[nid]
            if ent["status"] != "active":
                continue
            u_val = float(ent["u"])
            reason = ""
            if u_val <= self.fast_kill_u:
                reason = "fast_kill"
            elif u_val <= 0.0 and (
                int(ent["disagree_count"]) >= self.min_disagree_for_demote
                or int(ent["retrieved_count"]) >= self.min_idle_retrievals_for_demote
                or (self.decay_mode == "global" and int(ent["idle_count"]) >= self.min_idle_retrievals_for_demote)
            ):
                reason = "global_age_demote" if self.decay_mode == "global" and int(ent["retrieved_count"]) < self.min_idle_retrievals_for_demote else "disagree_or_idle_demote"
            if reason:
                demote_cands.append(((u_val, -int(ent["created_ep"]), nid), nid, reason))

        quarantined_ids: list[str] = []
        quarantine_reason = ""
        if demote_cands:
            demote_cands.sort(key=lambda x: x[0])
            selected = demote_cands if self.quarantine_cap is None else demote_cands[: max(0, self.quarantine_cap)]
            for _, qid, reason in selected:
                q_ent = self.entries[qid]
                q_ent["status"] = "quarantined"
                q_ent["quarantined_ep"] = int(ep_idx)
                q_ent["quarantine_reason"] = reason
                quarantined_ids.append(qid)
                if not quarantine_reason:
                    quarantine_reason = reason
                self.quarantine_log.append({
                    "ep_idx": int(ep_idx),
                    "id": qid,
                    "name": q_ent["name"],
                    "type": q_ent["type"],
                    "u": float(q_ent["u"]),
                    "reason": reason,
                    "retrieved_count": int(q_ent["retrieved_count"]),
                    "disagree_count": int(q_ent["disagree_count"]),
                })

        anchor_added = False
        allowed = n_diff_steps == 0 if diff_rate is None else diff_rate <= self.c8_diff_threshold
        should_anchor = disable_c8_anchor or (ep_idx < self.cold_start_eps) or allowed
        if should_anchor and qvec is not None:
            qn = _l2_normalize(np.asarray(qvec, dtype=np.float32))
            self.anchor_qvecs.append(qn.tolist())
            self.anchor_rewards.append(rew)
            anchor_added = True

        self.episode_count += 1
        return {
            "r_ref": r_ref,
            "anchor_added": anchor_added,
            "c8_diff_rate": diff_rate,
            "n_anchors": len(self.anchor_rewards),
            "allow_idle_decay": allow_idle_decay,
            "global_aged": global_aged,
            "quarantined_id": quarantined_ids[0] if quarantined_ids else None,
            "quarantined_ids": quarantined_ids,
            "quarantine_reason": quarantine_reason,
            "n_active_total": sum(1 for e in self.entries.values() if e["status"] == "active"),
            "n_quarantined_total": sum(1 for e in self.entries.values() if e["status"] == "quarantined"),
            "updates": updates,
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        payload = {
            "params": {
                "u_init": self.u_init,
                "eta_pos": self.eta_pos,
                "eta_neg": self.eta_neg,
                "delta_idle": self.delta_idle,
                "tau_excl": self.tau_excl,
                "fast_kill_u": self.fast_kill_u,
                "min_disagree_for_demote": self.min_disagree_for_demote,
                "min_idle_retrievals_for_demote": self.min_idle_retrievals_for_demote,
                "knn_j": self.knn_j,
                "knn_w0": self.knn_w0,
                "cold_start_eps": self.cold_start_eps,
                "c8_diff_threshold": self.c8_diff_threshold,
            },
            "p1_params": {
                "decay_mode": self.decay_mode,
                "quarantine_cap": self.quarantine_cap,
            },
            "episode_count": self.episode_count,
            "entries": self.entries,
            "anchor_qvecs": self.anchor_qvecs,
            "anchor_rewards": self.anchor_rewards,
            "quarantine_log": self.quarantine_log,
        }
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, **defaults: Any) -> "P1TageLedger":
        path = Path(path)
        if not path.is_file():
            return cls(**defaults)
        payload = json.loads(path.read_text(encoding="utf-8"))
        p1p = payload.get("p1_params") or {}
        merged = dict(payload.get("params") or {})
        merged["decay_mode"] = p1p.get("decay_mode", defaults.get("decay_mode", "exposure"))
        merged["quarantine_cap"] = p1p.get("quarantine_cap", defaults.get("quarantine_cap", 1))
        obj = cls(**merged)
        obj.episode_count = int(payload.get("episode_count") or 0)
        obj.entries = dict(payload.get("entries") or {})
        obj.anchor_qvecs = list(payload.get("anchor_qvecs") or [])
        obj.anchor_rewards = list(payload.get("anchor_rewards") or [])
        obj.quarantine_log = list(payload.get("quarantine_log") or [])
        return obj


class AdMemNoisyORLedger:
    """Episode-level adapted AdMem (Wang et al., arXiv:2611.20605) noisy-OR utility lifecycle.

    Uses the exact paper noisy-OR likelihood P(r=1) = 1 - (1 - q0) * prod(1 - v_i * sim_i),
    with utility-weighted retrieval score v_i * sim_i, initialization v_i=1.0, q0=0.0,
    horizon-calibrated online gradient lr=0.10 (paper uses 1e-3 at step level over long logs),
    eviction after min_evals=5 when v_i < evict_thr=0.20, and co-retrieval suppression
    when pair co-retrieval rate >= 0.80 after >= 5 rounds.
    """

    def __init__(
        self,
        lr: float = 0.10,
        q0: float = 0.0,
        evict_thr: float = 0.20,
        min_evals: int = 5,
        merge_corate: float = 0.80,
        merge_min_rounds: int = 5,
    ):
        self.lr = float(lr)
        self.q0 = float(q0)
        self.evict_thr = float(evict_thr)
        self.min_evals = int(min_evals)
        self.merge_corate = float(merge_corate)
        self.merge_min_rounds = int(merge_min_rounds)
        self.entries: dict[str, dict[str, Any]] = {}
        self.co_counts: dict[str, int] = {}
        self.episode_count = 0
        self.eviction_log: list[dict[str, Any]] = []
        self.merge_log: list[dict[str, Any]] = []

    def ensure_node(self, nid: str, created_ep: int = 0, ntype: str = "", name: str = "") -> dict[str, Any]:
        key = str(nid)
        if key not in self.entries:
            self.entries[key] = {
                "id": key,
                "name": str(name),
                "type": str(ntype),
                "v": 1.0,
                "status": "active",
                "created_ep": int(created_ep),
                "retrieved_count": 0,
                "evicted_ep": None,
                "evict_reason": "",
            }
        return self.entries[key]

    def is_active(self, nid: str) -> bool:
        ent = self.entries.get(str(nid))
        return True if ent is None else ent.get("status", "active") == "active"

    @staticmethod
    def _pair_key(a: str, b: str) -> str:
        return f"{a}||{b}" if a < b else f"{b}||{a}"

    def update_episode(
        self,
        retrieved_with_sims: list[tuple[str, float]],
        reward: float,
        ep_idx: int,
    ) -> dict[str, Any]:
        if not retrieved_with_sims:
            self.episode_count += 1
            return {"p_pred": self.q0, "evicted_ids": [], "merged_ids": [], "updates": {}}

        items = [(str(nid), max(0.0, min(0.999, float(sim)))) for nid, sim in retrieved_with_sims]
        for nid, _ in items:
            ent = self.ensure_node(nid, created_ep=ep_idx)
            ent["retrieved_count"] = int(ent["retrieved_count"]) + 1

        # Track co-retrieval pairs
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                pk = self._pair_key(items[i][0], items[j][0])
                self.co_counts[pk] = int(self.co_counts.get(pk, 0)) + 1

        # Compute noisy-OR P(r=1)
        prod_fail = 1.0 - self.q0
        q_vals: dict[str, float] = {}
        for nid, sim in items:
            v = float(self.entries[nid]["v"])
            q = max(0.0, min(0.999, v * sim))
            q_vals[nid] = q
            prod_fail *= (1.0 - q)
        p_pred = max(1e-6, min(1.0 - 1e-6, 1.0 - prod_fail))

        # Exact stochastic gradient of log-likelihood w.r.t. v_i
        updates: dict[str, dict[str, Any]] = {}
        for nid, sim in items:
            ent = self.entries[nid]
            v_before = float(ent["v"])
            q = q_vals[nid]
            if reward >= 0.5:
                raw_grad = ((1.0 - p_pred) / p_pred) * (sim / max(1e-3, 1.0 - q))
            else:
                raw_grad = -(sim / max(1e-3, 1.0 - q))
            clipped_grad = max(-5.0, min(5.0, raw_grad))
            v_after = max(0.01, min(1.0, v_before + self.lr * clipped_grad))
            ent["v"] = round(v_after, 6)
            updates[nid] = {
                "v_before": round(v_before, 4),
                "v_after": round(v_after, 4),
                "sim": round(sim, 4),
                "grad": round(clipped_grad, 4),
            }

        # Eviction check
        evicted_ids: list[str] = []
        for nid, _ in items:
            ent = self.entries[nid]
            if ent["status"] == "active" and int(ent["retrieved_count"]) >= self.min_evals and float(ent["v"]) < self.evict_thr:
                ent["status"] = "evicted"
                ent["evicted_ep"] = int(ep_idx)
                ent["evict_reason"] = "noisy_or_evict"
                evicted_ids.append(nid)
                self.eviction_log.append({"ep_idx": int(ep_idx), "id": nid, "name": ent["name"], "v": float(ent["v"])})

        # Co-retrieval merge (suppress lower-utility twin)
        merged_ids: list[str] = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i][0], items[j][0]
                ea, eb = self.entries[a], self.entries[b]
                if ea["status"] != "active" or eb["status"] != "active":
                    continue
                ra, rb = int(ea["retrieved_count"]), int(eb["retrieved_count"])
                co = int(self.co_counts.get(self._pair_key(a, b), 0))
                denom = ra + rb - co
                if denom >= self.merge_min_rounds and (co / denom) >= self.merge_corate:
                    loser_id = a if (float(ea["v"]), -int(ea["created_ep"]), a) < (float(eb["v"]), -int(eb["created_ep"]), b) else b
                    winner_id = b if loser_id == a else a
                    self.entries[loser_id]["status"] = "merged"
                    self.entries[loser_id]["evicted_ep"] = int(ep_idx)
                    self.entries[loser_id]["evict_reason"] = f"merged_into:{winner_id}"
                    merged_ids.append(loser_id)
                    self.merge_log.append({"ep_idx": int(ep_idx), "loser": loser_id, "winner": winner_id, "co_rate": round(co / denom, 4)})

        self.episode_count += 1
        return {"p_pred": round(p_pred, 4), "evicted_ids": evicted_ids, "merged_ids": merged_ids, "updates": updates}

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({
            "params": {
                "lr": self.lr,
                "q0": self.q0,
                "evict_thr": self.evict_thr,
                "min_evals": self.min_evals,
                "merge_corate": self.merge_corate,
                "merge_min_rounds": self.merge_min_rounds,
            },
            "episode_count": self.episode_count,
            "entries": self.entries,
            "co_counts": self.co_counts,
            "eviction_log": self.eviction_log,
            "merge_log": self.merge_log,
        }, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "AdMemNoisyORLedger":
        path = Path(path)
        if not path.is_file():
            return cls()
        payload = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(**(payload.get("params") or {}))
        obj.episode_count = int(payload.get("episode_count") or 0)
        obj.entries = dict(payload.get("entries") or {})
        obj.co_counts = dict(payload.get("co_counts") or {})
        obj.eviction_log = list(payload.get("eviction_log") or [])
        obj.merge_log = list(payload.get("merge_log") or [])
        return obj


def _retrieve_active(
    store: OnlineFlatStore,
    active_check_fn: Any,
    qvec: np.ndarray,
    arm: str,
    task_id: str,
    task_idx: int,
    top_k: int = 8,
    utility_fn: Any = None,
) -> tuple[RetrievalResult, list[dict[str, Any]], list[tuple[str, float]]]:
    if not store.nodes or store.vecs.shape[0] == 0:
        return (
            RetrievalResult(
                arm=arm, task_id=task_id, task_idx=task_idx, formatted_memory="", inject_mode="step0",
                debug={"reason": "empty_store", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None},
            ),
            [],
            [],
        )
    active_indices = [i for i, nd in enumerate(store.nodes) if active_check_fn(nd["id"])]
    if not active_indices:
        return (
            RetrievalResult(
                arm=arm, task_id=task_id, task_idx=task_idx, formatted_memory="", inject_mode="step0",
                debug={"reason": "all_inactive", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None},
            ),
            [],
            [],
        )
    qn = _l2_normalize(qvec)
    sims = store.vecs[active_indices] @ qn
    if utility_fn is not None:
        scores = np.array([max(0.0, float(sims[j])) * float(utility_fn(store.nodes[active_indices[j]]["id"])) for j in range(len(active_indices))], dtype=np.float32)
    else:
        scores = sims
    k = min(top_k, len(active_indices))
    top_local = np.argsort(-scores)[:k]
    chosen_sk: list[dict[str, Any]] = []
    chosen_mk: list[dict[str, Any]] = []
    chosen_vecs: list[np.ndarray] = []
    sk_meta: list[dict[str, Any]] = []
    mk_meta: list[dict[str, Any]] = []
    id_sims: list[tuple[str, float]] = []
    for loc in top_local:
        gidx = active_indices[int(loc)]
        nd = store.nodes[gidx]
        sim_val = round(float(max(sims[int(loc)], 0.0)), 4)
        chosen_vecs.append(store.vecs[gidx])
        id_sims.append((str(nd["id"]), sim_val))
        row = {"id": nd["id"], "name": nd["name"], "sim": sim_val, "created_ep": nd["created_ep"]}
        if nd["type"] == "skill":
            chosen_sk.append(nd)
            sk_meta.append(row)
        else:
            chosen_mk.append(nd)
            mk_meta.append(row)
    chosen_ordered = chosen_sk + chosen_mk
    formatted = _format_memory([], chosen_sk, chosen_mk)
    p_mean, p_ge70 = _pair_cos_stats(chosen_vecs)
    res = RetrievalResult(
        arm=arm, task_id=task_id, task_idx=task_idx, formatted_memory=formatted, inject_mode="step0",
        debug={
            "top_k": top_k, "n_active_pool": len(active_indices),
            "skills_meta": sk_meta, "mistakes_meta": mk_meta,
            "pair_cos_mean": p_mean, "pair_cos_ge70": p_ge70, "memory_chars": len(formatted),
        },
    )
    return res, chosen_ordered, id_sims


def _retrieve_rb(
    items: list[dict[str, Any]],
    vecs: np.ndarray,
    qvec: np.ndarray,
    arm: str,
    task_id: str,
    task_idx: int,
    top_k: int = 8,
) -> RetrievalResult:
    if not items or vecs.size == 0:
        return RetrievalResult(
            arm=arm, task_id=task_id, task_idx=task_idx, formatted_memory="", inject_mode="step0",
            debug={"reason": "empty_store", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None},
        )
    qn = _l2_normalize(qvec)
    sims = vecs @ qn
    k = min(top_k, len(items))
    order = np.argsort(-sims)[:k]
    chosen_vecs = [vecs[int(i)] for i in order]
    lines = ["## Relevant Skills"]
    meta = []
    for rank, idx in enumerate(order, 1):
        it = items[int(idx)]
        lines.append(f"{rank}. **{it['title']}**: {it['description']} {it['content']}".strip())
        meta.append({"id": f"rb_{int(idx)}", "name": it["title"], "sim": round(float(max(sims[int(idx)], 0.0)), 4)})
    formatted = "\n".join(lines)
    p_mean, p_ge70 = _pair_cos_stats(chosen_vecs)
    return RetrievalResult(
        arm=arm, task_id=task_id, task_idx=task_idx, formatted_memory=formatted, inject_mode="step0",
        debug={"top_k": top_k, "skills_meta": meta, "mistakes_meta": [], "pair_cos_mean": p_mean, "pair_cos_ge70": p_ge70, "memory_chars": len(formatted)},
    )


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_npz(path: Path, vecs: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp.npz")
    with tmp.open("wb") as f:
        np.savez_compressed(f, vecs=np.asarray(vecs, dtype=np.float32))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="P1 ALFWorld-134 baselines, ablations & multi-seed runner")
    parser.add_argument("--worker", required=True, choices=tuple(P1_ALF_WORKERS.keys()))
    parser.add_argument("--task-set", default="full", choices=("full", "full134", "smoke4"))
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tage-mode", default="auto", choices=("auto", "logprob", "blackbox"))
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--q3-cache", default=str(ALF_Q3_CACHE))
    parser.add_argument("--m12-query-cache", default=str(ALF_M12_QUERY_CACHE))
    args = parser.parse_args()

    cfg = P1_ALF_WORKERS[args.worker]
    arm = str(cfg["arm"])
    kind = str(cfg["kind"])
    order_seed = int(cfg["order_seed"])
    openloop_mode = bool(cfg.get("openloop", False))
    no_margin = bool(cfg.get("no_margin", False))
    eta_pos = float(cfg.get("eta_pos", 0.5))
    eta_neg = float(cfg.get("eta_neg", 1.0))
    decay_mode = str(cfg.get("decay_mode", "exposure"))
    quarantine_cap = cfg.get("quarantine_cap", 1)
    eff_tage_mode = str(cfg.get("force_mode") or args.tage_mode)

    out_dir = Path("/root/ww/hyperskill_probes/runs") / args.run_tag / args.worker
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (out_dir / ".worker.lock").open("a")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    base_ret = CausalHyperSkillRetriever(run_dir=DEFAULT_RUN_DIR)
    raw_tasks = base_ret.select_tasks("smoke4" if args.task_set == "smoke4" else "full134")
    tasks, order_sha = order_tasks(raw_tasks, order_seed)
    task_map = {t["task_id"]: t for t in tasks}

    arm_path = out_dir / f"{arm}__r1.jsonl"
    existing = load_existing_rows(arm_path)
    if [r["task_id"] for r in existing] != [t["task_id"] for t in tasks[: len(existing)]]:
        raise RuntimeError(f"Resume task order mismatch in {arm_path}")

    ep_max_steps = min(args.max_steps, 4) if args.transport == "mock" else args.max_steps
    transport = make_tage_transport(args, bench="alfworld")
    overhead = OverheadModelAdapter(transport, overhead_max_tokens=args.overhead_max_tokens)

    m12_q_texts: list[str] = []
    if Path(args.m12_query_cache).is_file():
        m12_q_texts = [str(x) for x in np.load(args.m12_query_cache, allow_pickle=False)["texts"].tolist()]
    q3_q_vecs: np.ndarray | None = None
    if args.transport != "mock" and Path(args.q3_cache).is_file():
        q3_q_vecs = _l2_normalize(np.asarray(np.load(args.q3_cache, allow_pickle=False)["q_vecs"], dtype=np.float32))

    # Initialize arm-specific state
    flat_store: OnlineFlatStore | None = None
    tage_ledger: P1TageLedger | None = None
    tage_scorer: P1TageScorer | None = None
    admem_ledger: AdMemNoisyORLedger | None = None
    rb_items: list[dict[str, Any]] = []
    rb_vecs: np.ndarray = np.zeros((0, 0), dtype=np.float32)
    rb_store_path = out_dir / "rb_store.json"
    rb_vecs_path = out_dir / "rb_vecs.npz"
    ledger_path = out_dir / "tage_ledger.json"
    admem_path = out_dir / "admem_ledger.json"
    resolved_mode = kind

    if kind in ("tage", "pq3", "admem"):
        flat_store = OnlineFlatStore(out_dir / "flat_store", embed_fn=transport.embed_texts, dedup_threshold=0.90, top_k=args.top_k)
        if flat_store.episode_count != len(existing):
            raise RuntimeError(f"{args.worker} store desync: jsonl={len(existing)} store={flat_store.episode_count}")
    if kind == "tage":
        tage_scorer = P1TageScorer(
            transport=transport, model_id=args.model or "mock-alfworld",
            disable_thinking=args.disable_thinking, mode=eff_tage_mode, greedy_max_tokens=96, no_margin=no_margin,
        )
        tage_ledger = P1TageLedger.load(
            ledger_path, eta_pos=eta_pos, eta_neg=eta_neg, delta_idle=0.10,
            decay_mode=decay_mode, quarantine_cap=quarantine_cap,
        )
        if tage_ledger.episode_count != len(existing):
            raise RuntimeError(f"{args.worker} ledger desync: jsonl={len(existing)} ledger={tage_ledger.episode_count}")
        resolved_mode = "openloop" if openloop_mode else tage_scorer.probe_logprob_capability()
    elif kind == "admem":
        admem_ledger = AdMemNoisyORLedger.load(admem_path)
        if admem_ledger.episode_count != len(existing):
            raise RuntimeError(f"{args.worker} admem desync: jsonl={len(existing)} admem={admem_ledger.episode_count}")
    elif kind == "rb":
        if rb_store_path.is_file():
            rb_payload = json.loads(rb_store_path.read_text(encoding="utf-8"))
            rb_items = list(rb_payload.get("items") or [])
            if int(rb_payload.get("episode_count") or 0) != len(existing):
                raise RuntimeError(f"{args.worker} rb desync: jsonl={len(existing)} rb={rb_payload.get('episode_count')}")
            if rb_vecs_path.is_file():
                rb_vecs = np.asarray(np.load(rb_vecs_path, allow_pickle=False)["vecs"], dtype=np.float32)

    print(
        f"[{args.worker}] arm={arm} kind={kind} order_seed={order_seed} order_sha={order_sha[:12]} "
        f"mode={resolved_mode} no_margin={no_margin} eta=({eta_pos},{eta_neg}) decay={decay_mode} "
        f"qcap={quarantine_cap} tasks={len(tasks)} resume_from={len(existing)}",
        flush=True,
    )

    limit = len(tasks) if args.stop_after <= 0 else min(len(tasks), args.stop_after)
    try:
        for pos in range(len(existing), limit):
            te = tasks[pos]
            tid = te["task_id"]
            tidx = int(te["task_idx"])
            query = str(te.get("instruction") or "").strip()
            overhead.reset_overhead()
            transport.reset_embed_counter()

            q_cache_hit = False
            if kind == "react":
                qvec = None
                retrieval = RetrievalResult(
                    arm=arm, task_id=tid, task_idx=tidx, formatted_memory="", inject_mode="none",
                    debug={"reason": "no_memory", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None},
                )
                chosen_nodes: list[dict[str, Any]] = []
                id_sims: list[tuple[str, float]] = []
            else:
                if q3_q_vecs is not None and tidx < len(m12_q_texts) and m12_q_texts[tidx].strip() == query:
                    qvec = q3_q_vecs[tidx]
                    q_cache_hit = True
                else:
                    qvec = transport.embed_texts([query])[0]
                if kind == "rb":
                    retrieval = _retrieve_rb(rb_items, rb_vecs, qvec, arm, tid, tidx, top_k=args.top_k)
                    chosen_nodes, id_sims = [], []
                elif kind == "pq3":
                    assert flat_store is not None
                    retrieval, chosen_nodes, id_sims = _retrieve_active(flat_store, lambda _id: True, qvec, arm, tid, tidx, top_k=args.top_k)
                elif kind == "admem":
                    assert flat_store is not None and admem_ledger is not None
                    retrieval, chosen_nodes, id_sims = _retrieve_active(
                        flat_store, admem_ledger.is_active, qvec, arm, tid, tidx, top_k=args.top_k,
                        utility_fn=lambda nid: float((admem_ledger.entries.get(str(nid)) or {}).get("v", 1.0)),
                    )
                else:
                    assert flat_store is not None and tage_ledger is not None
                    retrieval, chosen_nodes, id_sims = _retrieve_active(flat_store, tage_ledger.is_active, qvec, arm, tid, tidx, top_k=args.top_k)

            row = run_probe_episode(te, retrieval, transport, ep_max_steps, repeat_idx=1)
            row["benchmark"] = "alfworld"
            row["kind"] = kind
            row["order_seed"] = order_seed
            row["order_sha256"] = order_sha
            row["q_cache_hit"] = q_cache_hit
            if row["status"] == "error":
                raise RuntimeError(f"Episode error on {tid}: {row['error']}")

            extra_meta: dict[str, Any] = {}
            tage_calls = tage_in = tage_out = tage_rt = 0
            tage_lat = 0.0

            if kind == "tage":
                assert flat_store is not None and tage_ledger is not None and tage_scorer is not None and qvec is not None
                r_ref_pre = tage_ledger.estimate_r_ref(qvec)
                if openloop_mode or not chosen_nodes:
                    tage_diag: dict[str, Any] = {
                        "mode": resolved_mode, "n_steps": int(row["steps"]), "n_diff_steps": 0, "n_probed_steps": 0,
                        "excl_by_id": {}, "tage_calls": 0, "tage_input_tokens": 0, "tage_output_tokens": 0,
                        "tage_reasoning_tokens": 0, "tage_latency_s": 0.0,
                    }
                else:
                    recs = _reconstruct_alf_steps(row, task_map, max_steps=ep_max_steps)
                    tage_diag = tage_scorer.evaluate_episode_disagreements(
                        step_records=recs, nodes=chosen_nodes, format_prompt_fn=_fmt_alf_prompt,
                        parse_action_fn=_parse_alf_action, bench="alfworld",
                        reward=1.0 if row["correct"] else 0.0, r_ref=r_ref_pre,
                        max_stage2_steps=1, include_naive_and_bb=False,
                    )
                tage_calls = int(tage_diag["tage_calls"])
                tage_in = int(tage_diag["tage_input_tokens"])
                tage_out = int(tage_diag["tage_output_tokens"])
                tage_rt = int(tage_diag["tage_reasoning_tokens"])
                tage_lat = float(tage_diag["tage_latency_s"])
                node_meta_map = {str(n["id"]): n for n in chosen_nodes}
                lres = tage_ledger.update_episode(
                    retrieved_ids=[str(n["id"]) for n in chosen_nodes],
                    excl_by_id=tage_diag["excl_by_id"],
                    reward=1.0 if row["correct"] else 0.0,
                    qvec=qvec, ep_idx=pos,
                    n_diff_steps=int(tage_diag["n_diff_steps"]),
                    n_probed_steps=int(tage_diag["n_probed_steps"]),
                    openloop_mode=openloop_mode,
                    node_meta_map=node_meta_map,
                )
                ingest_meta = flat_store.ingest(
                    query=query, action_events=row["action_events"], is_correct=bool(row["correct"]),
                    score=float(row["score"]), step_count=int(row["steps"]),
                    task_id=tid, task_idx=tidx, overhead_model=overhead,
                )
                for nd in flat_store.nodes:
                    tage_ledger.ensure_node(nd["id"], created_ep=pos, ntype=str(nd["type"]), name=str(nd["name"]))
                tage_ledger.save(ledger_path)
                extra_meta = {
                    **ingest_meta,
                    "tage_mode": tage_diag["mode"],
                    "tage_calls": tage_calls,
                    "tage_diff_steps": int(tage_diag["n_diff_steps"]),
                    "tage_probed_steps": int(tage_diag["n_probed_steps"]),
                    "tage_r_ref": lres["r_ref"],
                    "tage_anchor_added": lres["anchor_added"],
                    "tage_n_anchors": lres["n_anchors"],
                    "quarantined_id": lres["quarantined_id"],
                    "quarantined_ids": lres.get("quarantined_ids", [lres["quarantined_id"]] if lres["quarantined_id"] else []),
                    "quarantine_reason": lres["quarantine_reason"],
                    "n_active_ledger": lres["n_active_total"],
                    "n_quarantined_ledger": lres["n_quarantined_total"],
                    "tage_updates": lres["updates"],
                }
            elif kind == "pq3":
                assert flat_store is not None
                extra_meta = flat_store.ingest(
                    query=query, action_events=row["action_events"], is_correct=bool(row["correct"]),
                    score=float(row["score"]), step_count=int(row["steps"]),
                    task_id=tid, task_idx=tidx, overhead_model=overhead,
                )
                extra_meta.update({"n_active_ledger": len(flat_store.nodes), "n_quarantined_ledger": 0})
            elif kind == "admem":
                assert flat_store is not None and admem_ledger is not None
                ares = admem_ledger.update_episode(id_sims, 1.0 if row["correct"] else 0.0, ep_idx=pos)
                ingest_meta = flat_store.ingest(
                    query=query, action_events=row["action_events"], is_correct=bool(row["correct"]),
                    score=float(row["score"]), step_count=int(row["steps"]),
                    task_id=tid, task_idx=tidx, overhead_model=overhead,
                )
                for nd in flat_store.nodes:
                    admem_ledger.ensure_node(nd["id"], created_ep=pos, ntype=str(nd["type"]), name=str(nd["name"]))
                admem_ledger.save(admem_path)
                extra_meta = {
                    **ingest_meta,
                    "admem_p_pred": ares["p_pred"],
                    "admem_evicted_ids": ares["evicted_ids"],
                    "admem_merged_ids": ares["merged_ids"],
                    "n_active_ledger": sum(1 for e in admem_ledger.entries.values() if e["status"] == "active"),
                    "n_quarantined_ledger": sum(1 for e in admem_ledger.entries.values() if e["status"] != "active"),
                }
            elif kind == "rb":
                traj_lines = [f"Step {i}: {ev['command']} -> {ev['observation']}" for i, ev in enumerate(row["action_events"], 1)]
                outcome = f"{'PASSED' if row['correct'] else 'FAILED'} (score={row['score']})"
                tpl = RB_ALF_SUCCESS_PROMPT if row["correct"] else RB_ALF_FAILED_PROMPT
                rb_prompt = tpl.format(query=query, outcome=outcome, trajectory="\n".join(traj_lines))
                if args.transport == "mock":
                    raw_rb = f"# Memory Item 1\n## Title Mock RB {pos}\n## Description Use for household task.\n## Content Inspect receptacles systematically.\n"
                    distill_ok = True
                else:
                    try:
                        resp = overhead([{"role": "user", "content": [{"type": "text", "text": rb_prompt}]}])
                        raw_rb = str(resp.content or "")
                        distill_ok = True
                    except Exception:
                        raw_rb = ""
                        distill_ok = False
                new_items = parse_rb_items(raw_rb, max_items=3)
                if new_items:
                    texts = [f"{it['title']}\n{it['description']}\n{it['content']}" for it in new_items]
                    nvecs = _l2_normalize(transport.embed_texts(texts))
                    rb_items.extend(new_items)
                    rb_vecs = nvecs if rb_vecs.size == 0 else np.concatenate([rb_vecs, nvecs], axis=0)
                _atomic_write_json(rb_store_path, {"episode_count": pos + 1, "items": rb_items})
                _atomic_write_npz(rb_vecs_path, rb_vecs)
                extra_meta = {"distill_ok": distill_ok, "added_items": len(new_items), "n_store_items": len(rb_items)}

            row.update(
                overhead_llm_calls=overhead.calls + tage_calls,
                overhead_input_tokens=overhead.input_tokens + tage_in,
                overhead_output_tokens=overhead.output_tokens + tage_out,
                overhead_reasoning_tokens=overhead.reasoning_tokens + tage_rt,
                overhead_latency_s=round(overhead.latency_s + tage_lat, 3),
                extract_llm_calls=overhead.calls,
                pair_cos_mean=retrieval.debug.get("pair_cos_mean"),
                pair_cos_ge70=retrieval.debug.get("pair_cos_ge70"),
                embed_calls=transport.embed_calls,
                total_llm_calls=int(row["actor_llm_calls"]) + overhead.calls + tage_calls,
                total_tokens=int(row["actor_total_tokens"]) + overhead.input_tokens + overhead.output_tokens + tage_in + tage_out,
                **extra_meta,
            )
            append_jsonl(arm_path, row)
            if (pos + 1) == limit or (pos + 1) % 15 == 0 or pos == 0:
                print(f"[{args.worker}] {pos+1}/{len(tasks)} {tid} ok={row['correct']} steps={row['steps']} ovh={row['overhead_llm_calls']}c", flush=True)
    finally:
        if hasattr(transport, "close"):
            transport.close()
        lock_file.close()
    print(f"[{args.worker}] DONE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
