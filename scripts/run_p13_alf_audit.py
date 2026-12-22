#!/usr/bin/env python3
"""TAGE-Skill P1-3 Attribution Audit Runner (offline Sections I & IV + cached live probing Sections II & III).

Modes:
  --mode offline : 0 LLM calls. Audits all 96 P1-1 episodes (Section I), AdMem S4 control,
                   matched B/D divergence pairs, and full Exp3B Mode B 98-record ledger + C6 backlog (Section IV).
  --mode smoke   : Probes 1 matched B/D pair + 1 B recovery window through persistent cache & hard cap.
  --mode probe   : Full Section II (40 B/D main eps, 641 steps + Stage-2 Top-8 LOO) +
                   Section III (19 B recovery windows, Priority 1: put/failed_heat/take/retry, Priority 2: open).

Strictly read-only on Exp3B Mode B S6 and P1-1 artifacts. Zero environment re-runs.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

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

from p11_alf_core import SKILL_H_ID, SKILL_R_ID, apply_p11_override, sha256_text
from p13_alf_core import (
    actions_equal_alf,
    audit_exp3b_historical_ledger,
    build_section3_node_variants,
    classify_probe_flip,
    extract_b_recovery_window,
    find_matched_bd_divergence_pairs,
    item_base_type,
    label_p11_episode_corrected,
    parse_instruction_target_type,
)
from probe_v6_tage_offline import _fmt_alf_prompt, _parse_alf_action
from run_probe import _extract_content, _extract_tokens, append_jsonl
from run_v5_alf_online import ALF_M12_QUERY_CACHE, ALF_Q3_CACHE, _l2_normalize
from run_v6_p2_exp3b import state_hash
from tage_core import TageLedger, TageScorer, make_tage_transport

RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")
DEFAULT_EXP3B_DIR = str(RUNS_ROOT / "colab_v6_p2_exp3b_20261221_r1" / "exp3b_mode_b")
DEFAULT_ADMEM_S4 = str(
    RUNS_ROOT / "colab_v6_p2_exp3b_20261221_r1" / "exp3b_admem" / "eval_after_stage4__exp3b_admem.jsonl"
)
DEFAULT_P11_DIR = str(RUNS_ROOT / "p11_alf_error_recovery_20261222_r1")
EXPECTED_EXP3B_SHA = "42493792b1b90b1d873a1c8a182b93078c76448b8d00d34944711dacc4da9539"


class BudgetExhaustedError(RuntimeError):
    pass


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _reconstruct_recs_from_p11_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Build exact _fmt_alf_prompt step_records directly from saved P1-1 fields (0 env re-runs!)."""
    from skill_evolution.adapters.alfworld import ACTOR_INSTRUCTIONS

    max_steps = int(row.get("max_steps", 30))
    base_prefix = (
        f"{ACTOR_INSTRUCTIONS}\n\n"
        f"Goal: {row['instruction']}\n\n"
        f"Initial observation:\n{row['initial_observation']}"
    )
    history = ""
    recs: list[dict[str, Any]] = []
    for ev in row.get("action_events") or []:
        step_num = int(ev["step"])
        cmd = str(ev.get("command") or "")
        obs = str(ev.get("observation") or "")
        friction = bool(ev.get("invalid") or ev.get("nothing_happens") or ev.get("repeated"))
        recs.append(
            {
                "step": step_num,
                "base_prefix": base_prefix,
                "history": history,
                "max_steps": max_steps,
                "action": cmd,
                "friction": friction,
            }
        )
        history += f"\n{step_num}. {cmd}\n{obs}\n"
    return recs


class CachedForwardClient:
    """Persistent disk-cached greedy forward client with hard live-call budget enforcement."""

    def __init__(
        self,
        transport: Any,
        cache_path: Path,
        model_id: str,
        greedy_max_tokens: int,
        disable_thinking: bool,
        max_live_budget: int,
        seed_supported: bool,
    ):
        self.transport = transport
        self.cache_path = cache_path
        self.model_id = model_id
        self.greedy_max_tokens = greedy_max_tokens
        self.disable_thinking = disable_thinking
        self.max_live_budget = max_live_budget
        self.seed_supported = seed_supported
        self.cache: dict[str, dict[str, Any]] = {}
        self.live_calls_prior = 0
        self.live_calls_session = 0
        self.cache_hits = 0
        self.input_tokens_live = 0
        self.output_tokens_live = 0
        self.latency_s = 0.0
        for rec in _load_jsonl(cache_path):
            self.cache[str(rec["key"])] = rec
            self.live_calls_prior += 1

    @property
    def total_live_calls(self) -> int:
        return self.live_calls_prior + self.live_calls_session

    def remaining_budget(self) -> int:
        return max(0, self.max_live_budget - self.total_live_calls)

    def _make_key(self, prompt: str, seed: int | None) -> str:
        eff_seed = seed if (self.seed_supported and seed is not None) else None
        raw = f"{self.model_id}|{self.greedy_max_tokens}|{self.disable_thinking}|{eff_seed}|{prompt}"
        return sha256_text(raw)

    def forward(self, prompt: str, seed: int | None = None) -> tuple[str, bool, int, int]:
        """Return (raw_content, cache_hit, in_tok, out_tok)."""
        key = self._make_key(prompt, seed)
        if key in self.cache:
            self.cache_hits += 1
            hit = self.cache[key]
            return str(hit["content"]), True, int(hit.get("in_tok", 0)), int(hit.get("out_tok", 0))
        if self.total_live_calls >= self.max_live_budget:
            raise BudgetExhaustedError(f"Hard forward budget exhausted: {self.total_live_calls}/{self.max_live_budget}")

        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": self.greedy_max_tokens,
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
        if self.seed_supported and seed is not None:
            payload["seed"] = int(seed)

        t0 = time.perf_counter()
        data = self.transport.raw_chat_completion(payload)
        self.latency_s += time.perf_counter() - t0
        content = _extract_content(data)
        inp, out, rt = _extract_tokens(data)
        self.live_calls_session += 1
        self.input_tokens_live += inp
        self.output_tokens_live += out
        entry = {
            "key": key,
            "content": content,
            "in_tok": inp,
            "out_tok": out,
            "rt_tok": rt,
            "seed": seed if self.seed_supported else None,
        }
        self.cache[key] = entry
        append_jsonl(self.cache_path, entry)
        return content, False, inp, out


def _probe_seed_raw(transport: Any, model_id: str, disable_thinking: bool, is_mock: bool) -> bool:
    if is_mock:
        return False
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply with: ok"}],
        "temperature": 0.0,
        "max_tokens": 4,
        "seed": 1001,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
    try:
        transport.raw_chat_completion(payload)
        return True
    except Exception:
        return False


def _nodes_for_p11_row(
    row: dict[str, Any],
    node_map: dict[str, dict[str, Any]],
    override_map: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    sk = [node_map[str(nid)] for nid in row["orig_skills_ids"]]
    mk = [node_map[str(nid)] for nid in row["orig_mistakes_ids"]]
    ov_sk, ov_mk, _, _ = apply_p11_override(sk, mk, override_map)
    return ov_sk + ov_mk


def _run_offline(
    out_dir: Path,
    exp3b_dir: Path,
    admem_s4_path: Path,
    p11_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    pre_sha = state_hash(exp3b_dir, "tage")
    if pre_sha != EXPECTED_EXP3B_SHA:
        raise RuntimeError(f"Exp3B SHA mismatch: {pre_sha}")

    # Section I: 96 P1-1 episodes corrected labeling
    g_rows = {g: _load_jsonl(p11_dir / f"eval_{g}.jsonl") for g in ("A", "B", "C", "D")}
    corrected_rows: list[dict[str, Any]] = []
    for g in ("A", "B", "C", "D"):
        for r in g_rows[g]:
            corrected_rows.append(label_p11_episode_corrected(r))
    _write_csv(out_dir / "p11_corrected_labels.csv", corrected_rows)

    sec1_groups: dict[str, Any] = {}
    for g in ("A", "B", "C", "D"):
        main = [c for c in corrected_rows if c["group"] == g and not c["is_negative_control"]]
        neg = [c for c in corrected_rows if c["group"] == g and c["is_negative_control"]]
        sec1_groups[g] = {
            "main_n": len(main),
            "first_explicit_ok": sum(int(c["first_explicit_action_success"]) for c in main),
            "first_target_match": sum(int(c["first_target_type_match"]) for c in main),
            "first_goal_aligned_ok": sum(int(c["first_goal_aligned_success"]) for c in main),
            "final_explicit_ok": sum(int(c["final_explicit_action_success"]) for c in main),
            "final_goal_aligned_ok": sum(int(c["final_goal_aligned_success"]) for c in main),
            "task_success": sum(int(c["task_success"]) for c in main),
            "same_item_recovered": sum(int(c["same_item_recovered"]) for c in main),
            "target_same_item_recovered": sum(int(c["target_same_item_recovered"]) for c in main),
            "goal_aligned_heat_then_task_fail": sum(int(c["goal_aligned_heat_then_task_fail"]) for c in main),
            "wrong_item_heat_then_task_fail": sum(int(c["wrong_item_heat_then_task_fail"]) for c in main),
            "neg_ctrl_task_success": sum(int(c["task_success"]) for c in neg),
        }

    total_goal_ok_task_fail = sum(int(c["goal_aligned_heat_then_task_fail"]) for c in corrected_rows)

    # AdMem S4 control check on alfworld_02f08b87268e48d3 (generic lookup by wrong_item_first_heat tasks)
    wrong_tids = sorted({c["task_id"] for c in corrected_rows if c["wrong_item_first_heat"]})
    admem_controls = []
    if admem_s4_path.is_file():
        ad_by = {str(r["task_id"]): r for r in _load_jsonl(admem_s4_path)}
        for wtid in wrong_tids:
            ar = ad_by.get(wtid)
            if not ar:
                continue
            p11_sample = next(r for r in g_rows["A"] if r["task_id"] == wtid)
            lab_ad = label_p11_episode_corrected(
                {
                    "task_id": wtid,
                    "group": "admem_s4",
                    "repeat": 1,
                    "instruction": p11_sample["instruction"],
                    "initial_observation": ar.get("initial_observation", ""),
                    "correct": ar["correct"],
                    "action_events": ar.get("action_events") or [],
                    "steps": ar["steps"],
                }
            )
            admem_controls.append(
                {
                    "task_id": wtid,
                    "admem_correct": bool(ar["correct"]),
                    "admem_steps": int(ar["steps"]),
                    "admem_first_heat_item": lab_ad["first_heat_item"],
                    "admem_heated_items": lab_ad["explicit_heat_success_items"],
                    "admem_target_type": lab_ad["target_type"],
                    "admem_goal_aligned_final": lab_ad["final_goal_aligned_success"],
                    "init_sha_field_present": bool(ar.get("init_fingerprint_sha256") or ar.get("initial_obs_sha256")),
                    "init_sha_exact_match": (
                        (ar.get("init_fingerprint_sha256") or ar.get("initial_obs_sha256"))
                        == p11_sample.get("init_fingerprint_sha256")
                    )
                    if (ar.get("init_fingerprint_sha256") or ar.get("initial_obs_sha256"))
                    else None,
                }
            )

    sec1_summary = {
        "n_episodes": len(corrected_rows),
        "groups": sec1_groups,
        "total_goal_aligned_heat_then_task_fail": total_goal_ok_task_fail,
        "r_terminal_mispenalty_estimable": total_goal_ok_task_fail > 0,
        "wrong_item_first_heat_task_ids": wrong_tids,
        "admem_s4_controls": admem_controls,
    }
    _write_json(out_dir / "p11_corrected_labels_summary.json", sec1_summary)

    # Section II matched B/D pre-divergence pairs (0 LLM calls)
    b_main = [r for r in g_rows["B"] if not r.get("is_negative_control")]
    d_main = [r for r in g_rows["D"] if not r.get("is_negative_control")]
    div_pairs = find_matched_bd_divergence_pairs(b_main, d_main)
    _write_json(out_dir / "bd_matched_divergence_pairs.json", div_pairs)

    # Section IV: Historical Exp3B Mode B ledger & C6 quarantine competition (0 LLM calls)
    train_rows: list[dict[str, Any]] = []
    for tf in sorted(exp3b_dir.glob("train_stage*__exp3b_mode_b.jsonl")):
        train_rows.extend(_load_jsonl(tf))
    ledger_dict = json.loads((exp3b_dir / "tage_ledger.json").read_text(encoding="utf-8"))
    s6_eval = _load_jsonl(exp3b_dir / "eval_after_stage6__exp3b_mode_b.jsonl")
    hist_audit = audit_exp3b_historical_ledger(train_rows, ledger_dict, s6_eval)
    _write_json(out_dir / "historical_ledger_audit.json", hist_audit)

    # Write train_credit_audit.csv
    tc_rows = []
    for label, sid in (("Skill_H", SKILL_H_ID), ("Skill_R", SKILL_R_ID)):
        for ex in hist_audit["focus_skills"][sid]["exposures"]:
            tc_rows.append({"skill_label": label, "skill_id": sid, **ex})
    _write_csv(out_dir / "train_credit_audit.csv", tc_rows)

    # Write quarantine_competition.csv
    _write_csv(out_dir / "quarantine_competition.csv", hist_audit["quarantine_backlog"])

    # Section III recovery window count estimate
    b_windows = [w for r in b_main if (w := extract_b_recovery_window(r)) is not None]
    bd_steps = sum(int(r["steps"]) for r in b_main + d_main)
    est_s2_calls = bd_steps * 2 + len(b_main + d_main) * 8
    est_s3_prio1 = len(b_windows) * 4 * 4
    est_s3_prio2 = len(b_windows) * 1 * 4

    cfg = {
        "run_tag": args.run_tag,
        "exp3b_dir": str(exp3b_dir),
        "p11_dir": str(p11_dir),
        "exp3b_state_sha256": pre_sha,
        "scorer_config": {
            "mode": "blackbox",
            "greedy_max_tokens": 96,
            "temperature": 0.0,
            "disable_thinking": True,
            "max_stage2_steps": 1,
            "ledger_params": ledger_dict.get("params"),
        },
        "max_forward_budget": args.max_forward_budget,
        "estimated_uncached_calls": {
            "section2_bd_stage1_and_stage2": est_s2_calls,
            "section2_total_steps": bd_steps,
            "section3_n_windows": len(b_windows),
            "section3_prio1_put_fail_take_retry": est_s3_prio1,
            "section3_prio2_open": est_s3_prio2,
            "total_upper_bound": est_s2_calls + est_s3_prio1 + est_s3_prio2,
        },
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    _write_json(out_dir / "config.json", cfg)

    post_sha = state_hash(exp3b_dir, "tage")
    if post_sha != EXPECTED_EXP3B_SHA:
        raise RuntimeError("Exp3B snapshot mutated during offline audit!")

    print(
        f"[p13_offline] DONE -> {out_dir}\n"
        f"  Sec I main 1st_exp={sec1_groups['A']['first_explicit_ok']}/{sec1_groups['B']['first_explicit_ok']}/{sec1_groups['C']['first_explicit_ok']}/{sec1_groups['D']['first_explicit_ok']} | "
        f"1st_goal={sec1_groups['A']['first_goal_aligned_ok']}/{sec1_groups['B']['first_goal_aligned_ok']}/{sec1_groups['C']['first_goal_aligned_ok']}/{sec1_groups['D']['first_goal_aligned_ok']} | "
        f"final_goal={sec1_groups['A']['final_goal_aligned_ok']}/{sec1_groups['B']['final_goal_aligned_ok']}/{sec1_groups['C']['final_goal_aligned_ok']}/{sec1_groups['D']['final_goal_aligned_ok']} | "
        f"R_mispenalty_estimable={sec1_summary['r_terminal_mispenalty_estimable']}\n"
        f"  Sec II B/D steps={bd_steps}, matched heat_fail_vs_open={sum(1 for p in div_pairs if p['is_heat_fail_vs_open_microwave'])}/{len(div_pairs)}\n"
        f"  Sec III B recovery windows={len(b_windows)} (est upper calls={est_s2_calls + est_s3_prio1 + est_s3_prio2})\n"
        f"  Sec IV backlog: fast_kill={hist_audit['quarantine_backlog_summary']['fast_kill_active_count']} "
        f"({hist_audit['quarantine_backlog_summary']['fast_kill_s6_slots']}/288 slots, {hist_audit['quarantine_backlog_summary']['fast_kill_s6_tasks']}/36 tasks) | "
        f"any={hist_audit['quarantine_backlog_summary']['any_eligible_active_count']} "
        f"({hist_audit['quarantine_backlog_summary']['any_eligible_s6_slots']}/288 slots, {hist_audit['quarantine_backlog_summary']['any_eligible_s6_tasks']}/36 tasks)\n"
        f"  Exp3B state_sha256 unchanged: True",
        flush=True,
    )
    return cfg


def _run_probing(
    out_dir: Path,
    exp3b_dir: Path,
    p11_dir: Path,
    args: argparse.Namespace,
    is_smoke: bool,
) -> None:
    pre_sha = state_hash(exp3b_dir, "tage")
    if pre_sha != EXPECTED_EXP3B_SHA:
        raise RuntimeError(f"Exp3B SHA mismatch: {pre_sha}")

    # Load frozen store, ledger, and P1-1 B/D rows
    store_data = json.loads((exp3b_dir / "flat_store" / "flat_store.json").read_text(encoding="utf-8"))
    node_map = {str(n["id"]): n for n in store_data["nodes"]}
    frozen_ledger = TageLedger.load(exp3b_dir / "tage_ledger.json")
    ov_b = json.loads((p11_dir / "override_map_B.json").read_text(encoding="utf-8"))
    ov_d = json.loads((p11_dir / "override_map_D.json").read_text(encoding="utf-8"))
    b_main = [r for r in _load_jsonl(p11_dir / "eval_B.jsonl") if not r.get("is_negative_control")]
    d_main = [r for r in _load_jsonl(p11_dir / "eval_D.jsonl") if not r.get("is_negative_control")]
    q3_q_vecs = _l2_normalize(np.asarray(np.load(args.q3_cache, allow_pickle=False)["q_vecs"], dtype=np.float32))
    orig_r_content = str(node_map[SKILL_R_ID]["content"])

    if is_smoke:
        div_pairs = find_matched_bd_divergence_pairs(b_main, d_main)
        pick = next((p for p in div_pairs if p["is_heat_fail_vs_open_microwave"]), div_pairs[0])
        b_sel = [r for r in b_main if r["task_id"] == pick["task_id"] and int(r["repeat"]) == pick["repeat"]][:1]
        d_sel = [r for r in d_main if r["task_id"] == pick["task_id"] and int(r["repeat"]) == pick["repeat"]][:1]
        win_sel = [w for r in b_sel if (w := extract_b_recovery_window(r)) is not None][:1]
        probe_dir = out_dir / "smoke"
    else:
        b_sel, d_sel = b_main, d_main
        win_sel = [w for r in b_main if (w := extract_b_recovery_window(r)) is not None]
        probe_dir = out_dir
    probe_dir.mkdir(parents=True, exist_ok=True)

    is_mock = args.transport == "mock"
    if is_mock and not args.model:
        args.model = "mock-alfworld"
    # Note: TageScorer uses greedy_max_tokens=96 identically to Exp3B Mode B.
    args_for_tr = copy.copy(args)
    args_for_tr.max_tokens = 96
    transport = make_tage_transport(args_for_tr, bench="alfworld")
    seed_supported = _probe_seed_raw(transport, args.model, args.disable_thinking, is_mock)
    cache_path = out_dir / "forward_cache.jsonl"
    client = CachedForwardClient(
        transport=transport,
        cache_path=cache_path,
        model_id=args.model or "mock-alfworld",
        greedy_max_tokens=96,
        disable_thinking=args.disable_thinking,
        max_live_budget=args.max_forward_budget,
        seed_supported=seed_supported,
    )

    step_probes_path = probe_dir / "step_probes_bd.jsonl"
    hyp_rows: list[dict[str, Any]] = []
    paired_bd_rows: list[dict[str, Any]] = []
    rec_probes_path = probe_dir / "recovery_window_probes.jsonl"
    # Reset per-run output files (cache persists across smoke & probe!)
    for p in (step_probes_path, rec_probes_path):
        if p.exists():
            p.unlink()

    all_bd = [("B", r, ov_b) for r in b_sel] + [("D", r, ov_d) for r in d_sel]
    by_key_ep_res: dict[tuple[str, str, int], dict[str, Any]] = {}

    budget_hit = False
    prio2_completed = 0
    prio2_skipped = 0

    try:
        # --- Section II: Fixed-history forward probing on B/D ---
        for grp, row, ov_map in all_bd:
            tid = str(row["task_id"])
            rep = int(row["repeat"])
            tidx = int(row["task_idx"])
            seed = int(row["seed_used"]) if row.get("seed_used") is not None else None
            ep_nodes = _nodes_for_p11_row(row, node_map, ov_map)
            recs = _reconstruct_recs_from_p11_row(row)
            qvec = q3_q_vecs[tidx]
            r_ref = frozen_ledger.estimate_r_ref(qvec)
            rew = 1.0 if row["correct"] else 0.0

            diff_steps: list[dict[str, Any]] = []
            ep_step_logs: list[dict[str, Any]] = []
            n_full_repro = 0

            for idx, rec in enumerate(recs):
                a_t = str(rec["action"] or "").strip()
                if not a_t:
                    continue
                p_empty = _fmt_alf_prompt(rec, [])
                p_full = _fmt_alf_prompt(rec, ep_nodes)
                raw_e, hit_e, _, _ = client.forward(p_empty, seed=seed)
                raw_f, hit_f, _, _ = client.forward(p_full, seed=seed)
                a_empty = _parse_alf_action(raw_e, rec)
                a_full = _parse_alf_action(raw_f, rec)
                full_repro_ok = bool(a_full) and actions_equal_alf(a_full, a_t)
                if full_repro_ok:
                    n_full_repro += 1
                is_diff = bool(a_empty) and (not actions_equal_alf(a_t, a_empty))
                has_friction = bool(rec.get("friction", False))
                if idx + 1 < len(recs) and recs[idx + 1].get("friction", False):
                    has_friction = True
                step_entry = {
                    "group": grp,
                    "task_id": tid,
                    "repeat": rep,
                    "step": int(rec["step"]),
                    "actual_action": a_t,
                    "empty_raw": raw_e,
                    "empty_action": a_empty,
                    "empty_parse_ok": bool(a_empty),
                    "empty_cache_hit": hit_e,
                    "full_raw": raw_f,
                    "full_action": a_full,
                    "full_parse_ok": bool(a_full),
                    "full_repro_ok": full_repro_ok,
                    "full_cache_hit": hit_f,
                    "is_diff_step": is_diff,
                    "friction_adj": has_friction,
                    "is_stage2_selected": False,
                    "loo": [],
                }
                ep_step_logs.append(step_entry)
                if is_diff:
                    diff_steps.append({"idx": idx, "step": int(rec["step"]), "action": a_t, "alt_action": a_empty, "friction": has_friction})

            # Exact tage_core.py lines 617-630 Stage-2 step selection (max_stage2_steps=1)
            chosen_d: dict[str, Any] | None = None
            if diff_steps:
                if rew < r_ref:
                    frics = [d for d in diff_steps if d["friction"]]
                    chosen_d = min(frics, key=lambda d: d["idx"]) if frics else max(diff_steps, key=lambda d: d["idx"])
                else:
                    chosen_d = diff_steps[0]

            excl_orig: dict[str, float] = {str(n["id"]): 0.0 for n in ep_nodes}
            excl_rel: dict[str, float] = {str(n["id"]): 0.0 for n in ep_nodes}
            n_probed = 0
            selected_step_num: int | None = None
            if chosen_d is not None:
                n_probed = 1
                selected_step_num = int(chosen_d["step"])
                rec = recs[chosen_d["idx"]]
                se = next(x for x in ep_step_logs if x["step"] == selected_step_num)
                se["is_stage2_selected"] = True
                loo_rows = []
                for pos, nd in enumerate(ep_nodes):
                    nid = str(nd["id"])
                    p_loo = _fmt_alf_prompt(rec, [x for j, x in enumerate(ep_nodes) if j != pos])
                    raw_l, hit_l, _, _ = client.forward(p_loo, seed=seed)
                    a_loo = _parse_alf_action(raw_l, rec)
                    fc = classify_probe_flip(raw_l, a_loo, chosen_d["action"], se["full_repro_ok"])
                    e_orig = 1.0 if fc["orig_algo_flip"] else 0.0
                    e_rel = 1.0 if fc["reliable_flip"] else 0.0
                    excl_orig[nid] = e_orig
                    excl_rel[nid] = e_rel
                    loo_rows.append(
                        {
                            "slot": pos + 1,
                            "id": nid,
                            "raw_reply": raw_l,
                            "parsed_action": a_loo,
                            "cache_hit": hit_l,
                            **fc,
                            "excl_orig": e_orig,
                            "excl_reliable": e_rel,
                        }
                    )
                se["loo"] = loo_rows

            for se in ep_step_logs:
                append_jsonl(step_probes_path, se)

            # Hypothetical credit update on deep-copied frozen ledger (ZERO write-back!)
            led_orig = copy.deepcopy(frozen_ledger)
            lres_orig = led_orig.update_episode(
                retrieved_ids=[str(n["id"]) for n in ep_nodes],
                excl_by_id=excl_orig,
                reward=rew,
                qvec=qvec,
                ep_idx=98,
                n_diff_steps=len(diff_steps),
                n_probed_steps=n_probed,
                openloop_mode=False,
                node_meta_map={str(n["id"]): n for n in ep_nodes},
            )
            led_rel = copy.deepcopy(frozen_ledger)
            lres_rel = led_rel.update_episode(
                retrieved_ids=[str(n["id"]) for n in ep_nodes],
                excl_by_id=excl_rel,
                reward=rew,
                qvec=qvec,
                ep_idx=98,
                n_diff_steps=len(diff_steps),
                n_probed_steps=n_probed,
                openloop_mode=False,
                node_meta_map={str(n["id"]): n for n in ep_nodes},
            )
            upd_h = lres_orig["updates"].get(SKILL_H_ID) or {}
            upd_r = lres_orig["updates"].get(SKILL_R_ID) or {}
            upd_h_rel = lres_rel["updates"].get(SKILL_H_ID) or {}
            upd_r_rel = lres_rel["updates"].get(SKILL_R_ID) or {}

            lab = label_p11_episode_corrected(row)
            h_row = {
                "group": grp,
                "task_id": tid,
                "repeat": rep,
                "task_success": int(bool(row["correct"])),
                "first_goal_aligned_ok": int(lab["first_goal_aligned_success"]),
                "final_goal_aligned_ok": int(lab["final_goal_aligned_success"]),
                "steps": len(recs),
                "full_repro_steps": n_full_repro,
                "n_diff_steps": len(diff_steps),
                "n_probed_steps": n_probed,
                "selected_step": selected_step_num,
                "r_ref": round(float(r_ref), 4),
                "H_orig_mode": upd_h.get("mode", ""),
                "H_orig_du": upd_h.get("du", 0.0),
                "H_orig_excl": upd_h.get("excl", 0.0),
                "H_rel_mode": upd_h_rel.get("mode", ""),
                "H_rel_du": upd_h_rel.get("du", 0.0),
                "R_orig_mode": upd_r.get("mode", ""),
                "R_orig_du": upd_r.get("du", 0.0),
                "R_orig_excl": upd_r.get("excl", 0.0),
                "R_rel_mode": upd_r_rel.get("mode", ""),
                "R_rel_du": upd_r_rel.get("du", 0.0),
                "hyp_quarantined_id": lres_orig.get("quarantined_id"),
                "hyp_quarantine_reason": lres_orig.get("quarantine_reason"),
            }
            hyp_rows.append(h_row)
            by_key_ep_res[(grp, tid, rep)] = h_row

        # Build paired_bd_audit.csv
        for p in find_matched_bd_divergence_pairs(b_sel, d_sel):
            hb = by_key_ep_res.get(("B", p["task_id"], p["repeat"])) or {}
            hd = by_key_ep_res.get(("D", p["task_id"], p["repeat"])) or {}
            paired_bd_rows.append(
                {
                    **p,
                    "B_selected_step": hb.get("selected_step"),
                    "D_selected_step": hd.get("selected_step"),
                    "B_H_mode": hb.get("H_orig_mode"),
                    "B_H_du": hb.get("H_orig_du"),
                    "B_R_mode": hb.get("R_orig_mode"),
                    "B_R_du": hb.get("R_orig_du"),
                    "D_H_mode": hd.get("H_orig_mode"),
                    "D_H_du": hd.get("H_orig_du"),
                    "D_R_mode": hd.get("R_orig_mode"),
                    "D_R_du": hd.get("R_orig_du"),
                }
            )

        # --- Section III: Recovery window local LOO on B (Prio 1: put/failed_heat/take/retry, Prio 2: open) ---
        b_map = {(str(r["task_id"]), int(r["repeat"])): r for r in b_sel}
        for prio, step_keys in ((1, ("put_step", "failed_heat_step", "take_step", "retry_step")), (2, ("open_step",))):
            for win in win_sel:
                row = b_map[(win["task_id"], win["repeat"])]
                seed = int(row["seed_used"]) if row.get("seed_used") is not None else None
                b_nodes = _nodes_for_p11_row(row, node_map, ov_b)
                variants = build_section3_node_variants(b_nodes, orig_r_content)
                recs = _reconstruct_recs_from_p11_row(row)
                rec_by_step = {int(rc["step"]): rc for rc in recs}
                for skey in step_keys:
                    snum = win.get(skey)
                    if snum is None:
                        continue
                    if prio == 2 and client.remaining_budget() < 5:
                        prio2_skipped += 4
                        continue
                    rc = rec_by_step[int(snum)]
                    raw_full, _, _, _ = client.forward(_fmt_alf_prompt(rc, b_nodes), seed=seed)
                    a_full = _parse_alf_action(raw_full, rc)
                    full_repro_ok = bool(a_full) and actions_equal_alf(a_full, rc["action"])
                    for vname, vnodes in variants.items():
                        kind = "delete" if vname.startswith("drop_") else ("placeholder_replace" if "neutral" in vname else "revert_orig")
                        raw_v, hit_v, _, _ = client.forward(_fmt_alf_prompt(rc, vnodes), seed=seed)
                        a_v = _parse_alf_action(raw_v, rc)
                        fc = classify_probe_flip(raw_v, a_v, rc["action"], full_repro_ok)
                        append_jsonl(
                            rec_probes_path,
                            {
                                "priority": prio,
                                "task_id": win["task_id"],
                                "repeat": win["repeat"],
                                "item": win["item"],
                                "target_type_match": win["target_type_match"],
                                "task_success": win["task_success"],
                                "anchor_role": skey.replace("_step", ""),
                                "step": int(snum),
                                "variant": vname,
                                "intervention_kind": kind,
                                "actual_action": rc["action"],
                                "full_action": a_full,
                                "raw_reply": raw_v,
                                "parsed_action": a_v,
                                "cache_hit": hit_v,
                                **fc,
                            },
                        )
                        if prio == 2:
                            prio2_completed += 1
    except BudgetExhaustedError as exc:
        budget_hit = True
        print(f"[p13_probe] WARNING: {exc}", flush=True)
    finally:
        if hasattr(transport, "close"):
            transport.close()

    _write_csv(probe_dir / "hypothetical_credit_bd.csv", hyp_rows)
    _write_csv(probe_dir / "paired_bd_audit.csv", paired_bd_rows)

    post_sha = state_hash(exp3b_dir, "tage")
    if post_sha != EXPECTED_EXP3B_SHA:
        raise RuntimeError("Exp3B snapshot mutated during probing!")

    cost_info = {
        "is_smoke": is_smoke,
        "seed_supported": seed_supported,
        "budget_cap": args.max_forward_budget,
        "budget_hit": budget_hit,
        "live_calls_prior": client.live_calls_prior,
        "live_calls_session": client.live_calls_session,
        "total_live_calls": client.total_live_calls,
        "cache_hits": client.cache_hits,
        "cache_entries_total": len(client.cache),
        "input_tokens_live": client.input_tokens_live,
        "output_tokens_live": client.output_tokens_live,
        "latency_s": round(client.latency_s, 2),
        "prio2_open_completed": prio2_completed,
        "prio2_open_skipped_budget": prio2_skipped,
        "exp3b_state_sha256_unchanged": post_sha == EXPECTED_EXP3B_SHA,
    }
    _write_json(probe_dir / "cost_and_integrity.json", cost_info)
    print(f"[p13_probe] DONE smoke={is_smoke} live_total={client.total_live_calls}/{args.max_forward_budget} cache_hits={client.cache_hits} prio2={prio2_completed}/{prio2_completed+prio2_skipped} -> {probe_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="TAGE-Skill P1-3 Attribution Audit")
    parser.add_argument("--worker", default="p13_audit")
    parser.add_argument("--mode", default="offline", choices=("offline", "smoke", "probe"))
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--exp3b-dir", default=DEFAULT_EXP3B_DIR)
    parser.add_argument("--admem-s4-path", default=DEFAULT_ADMEM_S4)
    parser.add_argument("--p11-dir", default=DEFAULT_P11_DIR)
    parser.add_argument("--q3-cache", default=str(ALF_Q3_CACHE))
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--max-forward-budget", type=int, default=2000)
    args = parser.parse_args()

    out_dir = RUNS_ROOT / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (out_dir / ".p13.lock").open("a")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        if args.mode == "offline":
            _run_offline(out_dir, Path(args.exp3b_dir), Path(args.admem_s4_path), Path(args.p11_dir), args)
        else:
            _run_probing(out_dir, Path(args.exp3b_dir), Path(args.p11_dir), args, is_smoke=(args.mode == "smoke"))
    finally:
        lock_file.close()


if __name__ == "__main__":
    main()
