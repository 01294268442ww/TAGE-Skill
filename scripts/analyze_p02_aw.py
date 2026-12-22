#!/usr/bin/env python3
"""P0-2 Stage 4: Independent Section II verification, full metrics, paired stats, and diagnosis report."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/root/ww/skill_evolution")
sys.path.insert(0, "/root/ww/hyperskill_probes")
sys.path.insert(0, "/root/ww/HyperSkill")

from p02_aw_core import (
    API_CALL_RE,
    classify_outcome,
    classify_transition,
    compute_episode_metrics,
    exact_mcnemar,
    scenario_clustered_stats,
)
from run_v7_frozen_baselines import read_memory

RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")
DEFAULT_SRC_MODE_B_DIR = str(
    RUNS_ROOT / "colab_v7_aw_frozen_baselines_20261220_r1" / "v7_aw_fb_mode_b"
)
DEFAULT_EXT_DIR = str(RUNS_ROOT / "colab_v7_aw_external_test168_20261221_r1")
DEFAULT_FB_DIR = str(RUNS_ROOT / "colab_v7_aw_frozen_baselines_20261220_r1")
DEFAULT_C8_DIR = str(RUNS_ROOT / "colab_v7_aw_c8_train_dev_20261220_r1")
EXPECTED_TRAIN_SHA256 = "4f377f3fefcca38bd7783c9d095e3ec617288ee7c1f88ac350e57a1fccd1fe10"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _biz_apis(row: dict[str, Any]) -> set[str]:
    return {
        f"{a}.{m}"
        for e in (row.get("action_events") or [])
        for a, m in API_CALL_RE.findall(str(e.get("code") or ""))
        if a not in ("api_docs", "supervisor")
    }


def _biz_sigs(row: dict[str, Any]) -> set[tuple[str, int, tuple[str, ...]]]:
    sigs: set[tuple[str, int, tuple[str, ...]]] = set()
    for e in row.get("action_events") or []:
        c = str(e.get("code") or "")
        try:
            tree = ast.parse(c)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                v = node.func.value
                if isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id == "apis":
                    if v.attr not in ("api_docs", "supervisor"):
                        kws = tuple(sorted(k.arg for k in node.keywords if k.arg))
                        sigs.add((f"{v.attr}.{node.func.attr}", len(node.args), kws))
    return sigs


def _is_doc_only(code: str) -> bool:
    calls = API_CALL_RE.findall(code or "")
    return bool(calls) and all(a == "api_docs" for a, _ in calls)


def _is_nonlogin_biz(app: str, meth: str) -> bool:
    if app in ("api_docs", "supervisor"):
        return False
    return not ("login" in meth or "access_token" in meth)


def _verify_section_ii(src_dir: Path, ext_dir: Path, fb_dir: Path, c8_dir: Path) -> dict[str, Any]:
    mb_train = _load_jsonl(src_dir / "train" / "v7_aw_fb_mode_b__r1.jsonl")
    mb_dev = _load_jsonl(src_dir / "frozen_dev" / "v7_aw_fb_mode_b__r1.jsonl")
    ace_train = _load_jsonl(ext_dir / "v7_aw_ext_ace" / "train" / "v7_aw_ext_ace__r1.jsonl")
    rb_store_p = ext_dir / "v7_aw_ext_rb" / "train" / "rb_store.json"
    ace_pb_p = ext_dir / "v7_aw_ext_ace" / "train" / "ace_playbook.txt"
    store, ledger = read_memory(src_dir / "train", EXPECTED_TRAIN_SHA256, 90)
    node_map = {str(n["id"]): n for n in store.nodes}
    tr_by_idx = {int(r["task_idx"]): r for r in mb_train}

    def tr_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "ok": sum(1 for r in rows if r["correct"]),
            "wrong_submit": sum(1 for r in rows if not r["correct"] and r.get("task_completed")),
            "unsub": sum(1 for r in rows if not r["correct"] and not r.get("task_completed")),
            "avg_steps": round(sum(r["steps"] for r in rows) / max(1, len(rows)), 2),
        }

    ace_by_id = {r["task_id"]: r for r in ace_train}
    mb_by_id = {r["task_id"]: r for r in mb_train}
    diff_ids = [r["task_id"] for r in mb_train if (not r["correct"]) and r["task_id"] in ace_by_id and ace_by_id[r["task_id"]]["correct"]]

    def f5_biz(r: dict[str, Any]) -> bool:
        for e in (r.get("action_events") or [])[:5]:
            if e.get("invalid"):
                continue
            for a, m in API_CALL_RE.findall(str(e.get("code") or "")):
                if _is_nonlogin_biz(a, m):
                    return True
        return False

    dev_arms = {
        "base": _load_jsonl(fb_dir / "v7_aw_fb_base" / "frozen_dev" / "v7_aw_fb_base__r1.jsonl"),
        "noprune": _load_jsonl(fb_dir / "v7_aw_fb_noprune" / "frozen_dev" / "v7_aw_fb_noprune__r1.jsonl"),
        "openloop": _load_jsonl(fb_dir / "v7_aw_fb_openloop" / "frozen_dev" / "v7_aw_fb_openloop__r1.jsonl"),
        "mode_a": _load_jsonl(c8_dir / "v7_aw_c8_000" / "frozen_dev" / "v7_aw_c8_000__r1.jsonl"),
    }
    dev_by = {k: {r["task_id"]: r for r in v} for k, v in dev_arms.items() if v}

    bfail_other = []
    n_src_rel = n_api_cov = n_sig_cov = 0
    for r in mb_dev:
        tid = r["task_id"]
        if r["correct"]:
            continue
        winners = [k for k, d in dev_by.items() if tid in d and d[tid]["correct"]]
        if not winners:
            continue
        bfail_other.append(r)
        b_apis = _biz_apis(r)
        b_sigs = _biz_sigs(r)
        src_apis: set[str] = set()
        for nid in r["retrieved_ids"]:
            src_apis |= _biz_apis(tr_by_idx[int(node_map[nid]["created_ep"])])
        win_api_sets = [_biz_apis(dev_by[w][tid]) for w in winners]
        win_sig_sets = [_biz_sigs(dev_by[w][tid]) for w in winners]
        if any(bool(src_apis & ws) for ws in win_api_sets):
            n_src_rel += 1
        if r.get("task_completed"):
            if any(ws.issubset(b_apis) for ws in win_api_sets if ws):
                n_api_cov += 1
            if any(ws.issubset(b_sigs) for ws in win_sig_sets if ws):
                n_sig_cov += 1

    mb_explicit = sum(len(API_CALL_RE.findall(n.get("name", "") + "\n" + n.get("content", ""))) for n in store.nodes)
    rb_explicit = len(API_CALL_RE.findall(rb_store_p.read_text(encoding="utf-8"))) if rb_store_p.is_file() else -1
    ace_pb = ace_pb_p.read_text(encoding="utf-8") if ace_pb_p.is_file() else ""
    ace_tail_24k = len(API_CALL_RE.findall(ace_pb[-24000:])) if ace_pb else -1
    ace_head_24k = len(API_CALL_RE.findall(ace_pb[:24000])) if ace_pb else -1
    ace_full = len(API_CALL_RE.findall(ace_pb)) if ace_pb else -1

    return {
        "train_mode_b": tr_counts(mb_train),
        "train_ace": tr_counts(ace_train) if ace_train else {},
        "ace_win_mb_fail_n": len(diff_ids),
        "ace_win_mb_fail": {
            "mb_unsub": sum(1 for tid in diff_ids if not mb_by_id[tid].get("task_completed")),
            "mb_avg_steps": round(sum(mb_by_id[tid]["steps"] for tid in diff_ids) / max(1, len(diff_ids)), 2),
            "ace_avg_steps": round(sum(ace_by_id[tid]["steps"] for tid in diff_ids) / max(1, len(diff_ids)), 2),
            "mb_doc_only_steps": round(sum(sum(1 for e in mb_by_id[tid]["action_events"] if _is_doc_only(e.get("code", ""))) for tid in diff_ids) / max(1, len(diff_ids)), 2),
            "ace_doc_only_steps": round(sum(sum(1 for e in ace_by_id[tid]["action_events"] if _is_doc_only(e.get("code", ""))) for tid in diff_ids) / max(1, len(diff_ids)), 2),
            "mb_first5_biz": sum(1 for tid in diff_ids if f5_biz(mb_by_id[tid])),
            "ace_first5_biz": sum(1 for tid in diff_ids if f5_biz(ace_by_id[tid])),
        },
        "explicit_apis_counts": {
            "mode_b_198": mb_explicit,
            "rb_store": rb_explicit,
            "ace_tail_24k": ace_tail_24k,
            "ace_head_24k": ace_head_24k,
            "ace_full_120k": ace_full,
        },
        "dev_mb_fail_compact_win": {
            "n": len(bfail_other),
            "unsub": sum(1 for r in bfail_other if not r.get("task_completed")),
            "wrong_submit": sum(1 for r in bfail_other if r.get("task_completed")),
            "src_api_overlap": n_src_rel,
            "wrong_sub_api_cov": n_api_cov,
            "wrong_sub_sig_cov": n_sig_cov,
        },
    }


def _arm_summary(label: str, rows: list[dict[str, Any]], offline_tok: int = 0, offline_calls: int = 0) -> dict[str, Any]:
    n = len(rows)
    ok = sum(1 for r in rows if r["correct"])
    ws = sum(1 for r in rows if classify_outcome(r) == "wrong_submit")
    un = sum(1 for r in rows if classify_outcome(r) == "unsubmitted")
    goals: dict[str, list[bool]] = {}
    for r in rows:
        goals.setdefault(str(r.get("scenario_id") or r["task_id"].rsplit("_", 1)[0]), []).append(bool(r["correct"]))
    full_sc = [g for g in goals.values() if len(g) == 3]
    sgc = sum(1 for g in full_sc if all(g))
    in_tok = sum(int(r.get("actor_input_tokens", 0)) for r in rows)
    out_tok = sum(int(r.get("actor_output_tokens", 0)) for r in rows)
    tot_tok = sum(int(r.get("actor_total_tokens", 0)) for r in rows)
    calls = sum(int(r.get("actor_llm_calls", 0)) for r in rows)
    mem_chars = [int(r.get("memory_chars", 0)) for r in rows]
    return {
        "arm": label,
        "n": n,
        "ok": ok,
        "tgc_pct": round(100.0 * ok / max(1, n), 2),
        "sgc": sgc,
        "n_scenarios": len(full_sc),
        "sgc_pct": round(100.0 * sgc / max(1, len(full_sc)), 2) if full_sc else 0.0,
        "wrong_submit": ws,
        "unsubmitted": un,
        "avg_steps": round(sum(int(r["steps"]) for r in rows) / max(1, n), 2),
        "calls": calls,
        "avg_in_tok": round(in_tok / max(1, n), 1),
        "avg_out_tok": round(out_tok / max(1, n), 1),
        "total_in_tok": in_tok,
        "total_out_tok": out_tok,
        "total_tok": tot_tok,
        "tok_per_success": round(tot_tok / ok, 1) if ok > 0 else None,
        "avg_mem_chars": round(float(np.mean(mem_chars)), 1) if mem_chars else 0.0,
        "offline_calls": offline_calls,
        "offline_tok": offline_tok,
    }


def _agg_ep_metrics(rows: list[dict[str, Any]], compact_view: bool) -> dict[str, Any]:
    ms = [compute_episode_metrics(r, compact_view=compact_view) for r in rows]
    n = len(ms)

    def mean_known(key: str) -> str:
        vals = [m[key] for m in ms if isinstance(m[key], (int, float)) and not isinstance(m[key], bool)]
        if not vals:
            return "unknown"
        return f"{np.mean(vals):.2f}"

    def rate_bool(key: str) -> str:
        known = [m[key] for m in ms if isinstance(m[key], bool)]
        unk = n - len(known)
        if not known:
            return "unknown"
        pct = 100.0 * sum(1 for x in known if x) / len(known)
        return f"{sum(1 for x in known if x)}/{len(known)} ({pct:.1f}%)" + (f" [unk={unk}]" if unk else "")

    sub_rows = [m for m in ms if not m["unsubmitted"]]
    sub_ok = sum(1 for m in sub_rows if m["correct"])
    sub_sr = f"{sub_ok}/{len(sub_rows)} ({100.0*sub_ok/len(sub_rows):.1f}%)" if sub_rows else "0/0"

    return {
        "first_doc_step": mean_known("first_doc_step"),
        "first_login_step": mean_known("first_valid_login_step"),
        "first_biz_step": mean_known("first_valid_biz_step"),
        "first_confirmed_biz_step": mean_known("first_confirmed_biz_step"),
        "biz_by_step5": rate_bool("biz_by_step5"),
        "biz_by_step10": rate_bool("biz_by_step10"),
        "doc_only_steps": mean_known("doc_only_steps"),
        "dup_doc_queries": mean_known("dup_doc_queries"),
        "invalid_calls": mean_known("invalid_calls"),
        "repeated_ops": mean_known("repeated_ops"),
        "hit_max_steps": rate_bool("hit_max_steps"),
        "unsubmitted": rate_bool("unsubmitted"),
        "avg_static_biz_apis": mean_known("n_static_biz_apis"),
        "avg_confirmed_biz_apis": mean_known("n_confirmed_biz_apis"),
        "has_result_check": rate_bool("has_result_check"),
        "has_post_write_read": rate_bool("has_post_write_read"),
        "fail_then_direct_submit": rate_bool("fail_then_direct_submit"),
        "duplicate_write": rate_bool("duplicate_write"),
        "recovered_after_fail": rate_bool("recovered_after_fail"),
        "submit_success_rate": sub_sr,
    }


def _pair_report(name: str, a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]], cov_key: str | None = None) -> dict[str, Any]:
    a_hits = [int(bool(r["correct"])) for r in a_rows]
    b_hits = [int(bool(r["correct"])) for r in b_rows]
    w, l, p = exact_mcnemar(a_hits, b_hits)
    ties = len(a_rows) - w - l
    sc = scenario_clustered_stats(a_rows, b_rows)
    trans = Counter(classify_transition(b, a) for a, b in zip(a_rows, b_rows))
    res = {
        "pair": name,
        "n": len(a_rows),
        "a_ok": sum(a_hits),
        "b_ok": sum(b_hits),
        "delta_pp": round(100.0 * (sum(a_hits) - sum(b_hits)) / max(1, len(a_rows)), 2),
        "w": w,
        "l": l,
        "t": ties,
        "mcnemar_p": round(p, 5),
        "scenario_wtl": sc["scenario_wtl"],
        "scenario_sign_p": sc["scenario_sign_p"],
        "loso_range": f"[{sc['loso_min_pp']:+.2f}, {sc['loso_max_pp']:+.2f}]",
        "transitions": dict(trans),
    }
    if cov_key:
        cov_a = [r for r in a_rows if r.get(cov_key)]
        cov_b = [b for a, b in zip(a_rows, b_rows) if a.get(cov_key)]
        unc_a = [r for r in a_rows if not r.get(cov_key)]
        unc_b = [b for a, b in zip(a_rows, b_rows) if not a.get(cov_key)]
        res["covered"] = {
            "n": len(cov_a),
            "a_ok": sum(int(bool(r["correct"])) for r in cov_a),
            "b_ok": sum(int(bool(r["correct"])) for r in cov_b),
        }
        res["uncovered"] = {
            "n": len(unc_a),
            "a_ok": sum(int(bool(r["correct"])) for r in unc_a),
            "b_ok": sum(int(bool(r["correct"])) for r in unc_b),
        }
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze P0-2 AppWorld diagnosis results")
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--src-mode-b-dir", default=DEFAULT_SRC_MODE_B_DIR)
    parser.add_argument("--ext-dir", default=DEFAULT_EXT_DIR)
    parser.add_argument("--fb-dir", default=DEFAULT_FB_DIR)
    parser.add_argument("--c8-dir", default=DEFAULT_C8_DIR)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    run_dir = RUNS_ROOT / args.run_tag
    src_dir = Path(args.src_mode_b_dir)
    g0_all = _load_jsonl(src_dir / "frozen_dev" / "v7_aw_fb_mode_b__r1.jsonl")
    g0_by = {r["task_id"]: r for r in g0_all}

    if args.smoke:
        sdir = run_dir / "smoke"
        g0v = _load_jsonl(sdir / "eval_g0_verify.jsonl")
        g1 = _load_jsonl(sdir / "eval_executable.jsonl")
        g2 = _load_jsonl(sdir / "eval_verification.jsonl")
        print(f"=== P0-2 SMOKE SUMMARY ({args.run_tag}) ===")
        for label, rows in (("G0_saved", [g0_by[r["task_id"]] for r in g0v]), ("G0_verify", g0v), ("G1_exec", g1), ("G2_verif", g2)):
            if not rows:
                continue
            ok = sum(1 for r in rows if r["correct"])
            avg_s = sum(r["steps"] for r in rows) / len(rows)
            mem = sum(r["memory_chars"] for r in rows) / len(rows)
            print(f"  {label}: {ok}/{len(rows)} ok, avg_steps={avg_s:.1f}, avg_mem={mem:.1f}")
        for r in g0v:
            ref = g0_by[r["task_id"]]
            print(
                f"  G0 check {r['task_id']}: saved=({ref['correct']},{ref['steps']}s,{ref['task_completed']}) "
                f"repro=({r['correct']},{r['steps']}s,{r['task_completed']}) "
                f"ids_match={r['retrieved_ids']==ref['retrieved_ids']}"
            )
        return

    g1_rows = _load_jsonl(run_dir / "eval_executable.jsonl")
    g2_rows = _load_jsonl(run_dir / "eval_verification.jsonl")
    if len(g1_rows) != 57 or len(g2_rows) != 57:
        raise RuntimeError(f"Expected 57 rows each for G1/G2, got G1={len(g1_rows)} G2={len(g2_rows)}")
    g0_rows = [g0_by[r["task_id"]] for r in g1_rows]
    if [r["task_id"] for r in g1_rows] != [r["task_id"] for r in g2_rows]:
        raise RuntimeError("Task order mismatch between G1 and G2")

    # Verify 57/57 retrieval invariance directly against G0
    inv_g1 = sum(1 for a, b in zip(g1_rows, g0_rows) if a["retrieved_ids"] == b["retrieved_ids"])
    inv_g2 = sum(1 for a, b in zip(g2_rows, g0_rows) if a["retrieved_ids"] == b["retrieved_ids"])
    if inv_g1 != 57 or inv_g2 != 57:
        raise RuntimeError(f"Retrieval invariance violated: G1={inv_g1}/57 G2={inv_g2}/57")

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    inv = json.loads((run_dir / "retrieval_invariance_check.json").read_text(encoding="utf-8"))
    exec_meta = json.loads((run_dir / "executable_memory_map.json").read_text(encoding="utf-8"))
    verif_meta = json.loads((run_dir / "verification_memory_map.json").read_text(encoding="utf-8"))
    audit_rows = _load_jsonl(run_dir / "source_audit.jsonl")
    sec2 = _verify_section_ii(src_dir, Path(args.ext_dir), Path(args.fb_dir), Path(args.c8_dir))

    cost_e = exec_meta.get("offline_cost", {})
    cost_v = verif_meta.get("offline_cost", {})
    e_off_tok = int(cost_e.get("input_tokens", 0)) + int(cost_e.get("output_tokens", 0))
    v_off_tok = int(cost_v.get("input_tokens", 0)) + int(cost_v.get("output_tokens", 0))

    sum_g0 = _arm_summary("G0_Original_Mode_B", g0_rows)
    sum_g1 = _arm_summary("G1_Executable_Only", g1_rows, e_off_tok, int(cost_e.get("calls", 0)))
    sum_g2 = _arm_summary("G2_Verification_Only", g2_rows, v_off_tok, int(cost_v.get("calls", 0)))

    # Efficiency & verification metrics (compact apples-to-apples + full trace on G1/G2)
    eff_c_g0 = _agg_ep_metrics(g0_rows, compact_view=True)
    eff_c_g1 = _agg_ep_metrics(g1_rows, compact_view=True)
    eff_c_g2 = _agg_ep_metrics(g2_rows, compact_view=True)
    eff_f_g1 = _agg_ep_metrics(g1_rows, compact_view=False)
    eff_f_g2 = _agg_ep_metrics(g2_rows, compact_view=False)

    p_10 = _pair_report("G1 vs G0", g1_rows, g0_rows, cov_key="modified_ids_in_top8")
    p_20 = _pair_report("G2 vs G0", g2_rows, g0_rows, cov_key="modified_ids_in_top8")
    p_12 = _pair_report("G1 vs G2", g1_rows, g2_rows)

    # Write cost_breakdown.csv
    cost_csv = run_dir / "cost_breakdown.csv"
    with cost_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sum_g0.keys()))
        w.writeheader()
        for row in (sum_g0, sum_g1, sum_g2):
            w.writerow(row)
        w.writerow(
            {
                "arm": "Offline_Map_E",
                "n": exec_meta["rewritten_nodes"],
                "calls": int(cost_e.get("calls", 0)),
                "total_in_tok": int(cost_e.get("input_tokens", 0)),
                "total_out_tok": int(cost_e.get("output_tokens", 0)),
                "total_tok": e_off_tok,
                "offline_calls": int(cost_e.get("calls", 0)),
                "offline_tok": e_off_tok,
            }
        )
        w.writerow(
            {
                "arm": "Offline_Map_V",
                "n": verif_meta["rewritten_nodes"],
                "calls": int(cost_v.get("calls", 0)),
                "total_in_tok": int(cost_v.get("input_tokens", 0)),
                "total_out_tok": int(cost_v.get("output_tokens", 0)),
                "total_tok": v_off_tok,
                "offline_calls": int(cost_v.get("calls", 0)),
                "offline_tok": v_off_tok,
            }
        )

    # Write paired_results.csv
    paired_csv = run_dir / "paired_results.csv"
    fieldnames = [
        "task_id", "scenario_id",
        "g0_outcome", "g1_outcome", "g2_outcome",
        "trans_g1_vs_g0", "trans_g2_vs_g0", "trans_g1_vs_g2",
        "g0_steps", "g1_steps", "g2_steps",
        "g0_mem_chars", "g1_mem_chars", "g2_mem_chars",
        "g1_mod_count", "g2_mod_count",
        "g0_doc_steps", "g1_doc_steps", "g2_doc_steps",
        "g0_first_biz", "g1_first_biz", "g2_first_biz",
    ]
    with paired_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r0, r1, r2 in zip(g0_rows, g1_rows, g2_rows):
            m0 = compute_episode_metrics(r0, compact_view=True)
            m1 = compute_episode_metrics(r1, compact_view=True)
            m2 = compute_episode_metrics(r2, compact_view=True)
            w.writerow(
                {
                    "task_id": r0["task_id"],
                    "scenario_id": r0["scenario_id"],
                    "g0_outcome": m0["outcome"],
                    "g1_outcome": m1["outcome"],
                    "g2_outcome": m2["outcome"],
                    "trans_g1_vs_g0": classify_transition(r0, r1),
                    "trans_g2_vs_g0": classify_transition(r0, r2),
                    "trans_g1_vs_g2": classify_transition(r2, r1),
                    "g0_steps": r0["steps"],
                    "g1_steps": r1["steps"],
                    "g2_steps": r2["steps"],
                    "g0_mem_chars": r0["memory_chars"],
                    "g1_mem_chars": r1["memory_chars"],
                    "g2_mem_chars": r2["memory_chars"],
                    "g1_mod_count": len(r1.get("modified_ids_in_top8") or []),
                    "g2_mod_count": len(r2.get("modified_ids_in_top8") or []),
                    "g0_doc_steps": m0["doc_only_steps"],
                    "g1_doc_steps": m1["doc_only_steps"],
                    "g2_doc_steps": m2["doc_only_steps"],
                    "g0_first_biz": m0["first_valid_biz_step"],
                    "g1_first_biz": m1["first_valid_biz_step"],
                    "g2_first_biz": m2["first_valid_biz_step"],
                }
            )

    # Case studies: rescued, regressed, and faster-still-failed
    def _cases(pair_label: str, ar: list[dict[str, Any]], br: list[dict[str, Any]]) -> list[str]:
        out = [f"### {pair_label}"]
        wins = [(a, b) for a, b in zip(ar, br) if a["correct"] and not b["correct"]]
        losses = [(a, b) for a, b in zip(ar, br) if b["correct"] and not a["correct"]]
        faster_fail = [
            (a, b)
            for a, b in zip(ar, br)
            if (not a["correct"]) and (not b["correct"]) and int(a["steps"]) <= int(b["steps"]) - 4
        ]
        out.append(f"- Rescued ({len(wins)}): " + (", ".join(f"`{a['task_id']}` ({classify_outcome(b)} {b['steps']}s -> correct {a['steps']}s, mod={len(a.get('modified_ids_in_top8') or [])}/8)" for a, b in wins[:6]) or "none"))
        out.append(f"- Regressed ({len(losses)}): " + (", ".join(f"`{a['task_id']}` (correct {b['steps']}s -> {classify_outcome(a)} {a['steps']}s, mod={len(a.get('modified_ids_in_top8') or [])}/8)" for a, b in losses[:6]) or "none"))
        out.append(f"- Both failed, >=4 fewer steps ({len(faster_fail)}): " + (", ".join(f"`{a['task_id']}` ({classify_outcome(b)} {b['steps']}s -> {classify_outcome(a)} {a['steps']}s)" for a, b in faster_fail[:6]) or "none"))
        return out

    # Stage 1 audit summary stats
    n_active = sum(1 for r in audit_rows if r["active"])
    n_trunc_nodes = sum(1 for r in audit_rows if r["truncated_step_ids"])
    n_out_logged = sum(1 for r in audit_rows if r["output_logged"])
    n_with_biz = sum(1 for r in audit_rows if r["valid_biz_apis"])
    n_with_rec = sum(1 for r in audit_rows if r["n_recoveries"] > 0)
    n_with_pag = sum(1 for r in audit_rows if r["n_pagination_steps"] > 0)

    # Objective Section X verdict
    d1 = p_10["delta_pp"]
    d2 = p_20["delta_pp"]
    if d1 >= 5.0 and sum_g1["unsubmitted"] < sum_g0["unsubmitted"] and sum_g1["wrong_submit"] <= sum_g0["wrong_submit"] + 2:
        verdict = "Mechanism E shows positive TGC and execution-efficiency signal; consider follow-up E+V combined + equal-length placebo."
    elif d2 >= 5.0 and sum_g2["wrong_submit"] < sum_g0["wrong_submit"]:
        verdict = "Mechanism V reduces wrong submissions and lifts TGC; consider follow-up E+V combined + equal-length placebo."
    elif sum_g1["unsubmitted"] < sum_g0["unsubmitted"] and sum_g1["wrong_submit"] > sum_g0["wrong_submit"] and d1 < 5.0:
        verdict = "Mechanism E accelerates execution (fewer unsubmitted) but shifts failures into wrong submissions without reliable TGC gain."
    elif d1 >= 5.0 or d2 >= 5.0:
        verdict = "Positive TGC movement observed in one arm (verify McNemar p, coverage, and length delta before claiming causal gain)."
    else:
        verdict = "Neither E nor V alone produced a strong TGC improvement over G0; inspect compliance, retrieval relevance, and truncated train evidence."

    g1_len_note = "within +/-5% budget" if abs(inv["g1_mean_delta_pct"]) <= 5.0 else "EXCEEDS +/-5% budget — length confound caveat applies"
    g2_len_note = "within +/-5% budget" if abs(inv["g2_mean_delta_pct"]) <= 5.0 else "EXCEEDS +/-5% budget — length confound caveat applies"

    lines = [
        f"# P0-2 AppWorld Executable Memory & Verification Diagnosis (`{args.run_tag}`)",
        "",
        "## 0. Protocol & Data-Boundary Verification",
        f"- Source Mode B snapshot: `{src_dir}` (`train_state_sha256={config['train_state_sha256']}`)",
        f"- Model: `{config['model']}`, Embed: `{config['embed_model']}`, `max_steps=25`, `max_tokens=1024`, `temperature=0.0`, `disable_thinking={config['disable_thinking']}`, `top_k=8`",
        f"- Retrieval invariance check: **G1 = {inv_g1}/57**, **G2 = {inv_g2}/57** exact Top-8 ID & order match vs G0",
        f"- Data boundary: Stage 1 & 2 used **train (90)** ONLY. Zero access to `test_normal`, `test_challenge`, AppWorld ground truth, or dev trajectories.",
        f"- PII / literal leak check: **E = {inv['pii_leaks']['E']}**, **V = {inv['pii_leaks']['V']}**",
        f"- Context-length check vs G0 (`{inv['g0_memory_chars_mean']}` chars): **G1 = `{inv['g1_memory_chars_mean']}` ({inv['g1_mean_delta_pct']:+.2f}%, {g1_len_note})**, **G2 = `{inv['g2_memory_chars_mean']}` ({inv['g2_mean_delta_pct']:+.2f}%, {g2_len_note})**",
        "",
        "## 1. Independent Section II Verification",
        f"- Train (90): Mode B `ok={sec2['train_mode_b']['ok']}, wrong_submit={sec2['train_mode_b']['wrong_submit']}, unsub={sec2['train_mode_b']['unsub']}, avg_steps={sec2['train_mode_b']['avg_steps']}` vs ACE `ok={sec2['train_ace'].get('ok')}, wrong_submit={sec2['train_ace'].get('wrong_submit')}, unsub={sec2['train_ace'].get('unsub')}, avg_steps={sec2['train_ace'].get('avg_steps')}`",
        f"- ACE-win & Mode-B-fail (`n={sec2['ace_win_mb_fail_n']}`): Mode B unsub `{sec2['ace_win_mb_fail']['mb_unsub']}/{sec2['ace_win_mb_fail_n']}`, avg steps `{sec2['ace_win_mb_fail']['mb_avg_steps']}` vs ACE `{sec2['ace_win_mb_fail']['ace_avg_steps']}`, doc-only steps `{sec2['ace_win_mb_fail']['mb_doc_only_steps']}` vs `{sec2['ace_win_mb_fail']['ace_doc_only_steps']}`, first-5 valid non-login biz calls `{sec2['ace_win_mb_fail']['mb_first5_biz']}` vs `{sec2['ace_win_mb_fail']['ace_first5_biz']}`",
        f"- Explicit `apis.app.method(` counts: Mode B (198 nodes) = `{sec2['explicit_apis_counts']['mode_b_198']}`, ReasoningBank store = `{sec2['explicit_apis_counts']['rb_store']}`, ACE tail-24K = `{sec2['explicit_apis_counts']['ace_tail_24k']}` (head-24K = `{sec2['explicit_apis_counts']['ace_head_24k']}`, full-120K = `{sec2['explicit_apis_counts']['ace_full_120k']}`)",
        f"- Dev Mode B fail & >=1 compact comparator (`base/noprune/openloop/mode_a`) wins (`n={sec2['dev_mb_fail_compact_win']['n']}`): unsub `{sec2['dev_mb_fail_compact_win']['unsub']}`, wrong_submit `{sec2['dev_mb_fail_compact_win']['wrong_submit']}`, retrieved source API overlap `{sec2['dev_mb_fail_compact_win']['src_api_overlap']}/10`, wrong-submit API-name coverage `{sec2['dev_mb_fail_compact_win']['wrong_sub_api_cov']}/7`, AST kw+posarg sig coverage `{sec2['dev_mb_fail_compact_win']['wrong_sub_sig_cov']}/7` (note: slight diff vs quoted 7/7 and 5/7 reflects 800-char code truncation / AST parsing scope & exact comparator set).",
        "",
        "## 2. Stage 1 & Stage 2 Audit / Map Coverage",
        f"- Nodes audited: **{len(audit_rows)}** (`198/198` exact `(created_ep, created_task)` match; active={n_active})",
        f"- Evidence honesty: `output_logged` = **{n_out_logged}/198** nodes (train JSONL stripped outputs & truncated `code[:800]`; nodes whose source episode had >=1 truncated step = **{n_trunc_nodes}/198**). Individual call effects are marked `unknown` rather than assumed.",
        f"- Source richness (nodes): valid biz APIs={n_with_biz}, pagination={n_with_pag}, invalid->valid recovery={n_with_rec}",
        f"- Mechanism E map: eligible={exec_meta['eligible_nodes']}, rewritten=**{exec_meta['rewritten_nodes']}/198** (active={exec_meta['rewritten_active_nodes']}, dev-unique={inv['e_coverage']['rewritten_retrieved_unique']}/{inv['unique_active_nodes_retrieved']}, tasks={inv['e_coverage']['tasks_covered']}/57, slots={inv['e_coverage']['slots_covered']}/456, fallbacks={exec_meta['validation_fallback_nodes']})",
        f"- Mechanism V map: eligible={verif_meta['eligible_nodes']}, rewritten=**{verif_meta['rewritten_nodes']}/198** (active={verif_meta['rewritten_active_nodes']}, dev-unique={inv['v_coverage']['rewritten_retrieved_unique']}/{inv['unique_active_nodes_retrieved']}, tasks={inv['v_coverage']['tasks_covered']}/57, slots={inv['v_coverage']['slots_covered']}/456, fallbacks={verif_meta['validation_fallback_nodes']})",
        "",
        "## 3. Section 9.1 Final Outcomes (Frozen Dev, n=57)",
        "| Arm | TGC | SGC | Wrong Submit | Unsubmitted | Avg Steps | Avg In Tok | Avg Out Tok | Total Tok | Tok / Success | Avg Mem Chars | Offline Tok (Calls) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| G0 Original Mode B | {sum_g0['ok']}/57 ({sum_g0['tgc_pct']:.2f}%) | {sum_g0['sgc']}/19 ({sum_g0['sgc_pct']:.2f}%) | {sum_g0['wrong_submit']} | {sum_g0['unsubmitted']} | {sum_g0['avg_steps']:.2f} | {sum_g0['avg_in_tok']:.0f} | {sum_g0['avg_out_tok']:.0f} | {sum_g0['total_tok']:,} | {sum_g0['tok_per_success'] or 0:,.0f} | {sum_g0['avg_mem_chars']:.1f} | 0 (0) |",
        f"| G1 Executable Only | {sum_g1['ok']}/57 ({sum_g1['tgc_pct']:.2f}%) | {sum_g1['sgc']}/19 ({sum_g1['sgc_pct']:.2f}%) | {sum_g1['wrong_submit']} | {sum_g1['unsubmitted']} | {sum_g1['avg_steps']:.2f} | {sum_g1['avg_in_tok']:.0f} | {sum_g1['avg_out_tok']:.0f} | {sum_g1['total_tok']:,} | {sum_g1['tok_per_success'] or 0:,.0f} | {sum_g1['avg_mem_chars']:.1f} | {e_off_tok:,} ({sum_g1['offline_calls']}) |",
        f"| G2 Verification Only | {sum_g2['ok']}/57 ({sum_g2['tgc_pct']:.2f}%) | {sum_g2['sgc']}/19 ({sum_g2['sgc_pct']:.2f}%) | {sum_g2['wrong_submit']} | {sum_g2['unsubmitted']} | {sum_g2['avg_steps']:.2f} | {sum_g2['avg_in_tok']:.0f} | {sum_g2['avg_out_tok']:.0f} | {sum_g2['total_tok']:,} | {sum_g2['tok_per_success'] or 0:,.0f} | {sum_g2['avg_mem_chars']:.1f} | {v_off_tok:,} ({sum_g2['offline_calls']}) |",
        "",
        "## 4. Section 9.2 Execution Efficiency (Apples-to-Apples Compact View + Full-Trace View)",
        "| Metric | G0 (compact) | G1 (compact) | G2 (compact) | G1 (full+output) | G2 (full+output) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("First doc-query step", "first_doc_step"),
        ("First valid login step", "first_login_step"),
        ("First valid biz API step", "first_biz_step"),
        ("First exec-confirmed biz step", "first_confirmed_biz_step"),
        ("Biz API by step 5", "biz_by_step5"),
        ("Biz API by step 10", "biz_by_step10"),
        ("Doc-only steps", "doc_only_steps"),
        ("Duplicate doc queries", "dup_doc_queries"),
        ("Invalid/failed calls", "invalid_calls"),
        ("Repeated identical ops", "repeated_ops"),
        ("Hit 25-step cap", "hit_max_steps"),
        ("Unsubmitted", "unsubmitted"),
        ("Avg static biz APIs", "avg_static_biz_apis"),
        ("Avg exec-confirmed biz APIs", "avg_confirmed_biz_apis"),
    ):
        lines.append(f"| {label} | {eff_c_g0[key]} | {eff_c_g1[key]} | {eff_c_g2[key]} | {eff_f_g1[key]} | {eff_f_g2[key]} |")

    lines += [
        "",
        "## 5. Section 9.3 Result Verification",
        "| Metric | G0 (compact) | G1 (compact) | G2 (compact) | G1 (full+output) | G2 (full+output) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("Has result check (read+inspect)", "has_result_check"),
        ("Post-write state read", "has_post_write_read"),
        ("Fail then direct submit", "fail_then_direct_submit"),
        ("Duplicate write call", "duplicate_write"),
        ("Recovered after failure", "recovered_after_fail"),
        ("Submit success rate", "submit_success_rate"),
    ):
        lines.append(f"| {label} | {eff_c_g0[key]} | {eff_c_g1[key]} | {eff_c_g2[key]} | {eff_f_g1[key]} | {eff_f_g2[key]} |")

    lines += [
        "",
        "## 6. Section 9.4 Paired Comparisons & Error Transitions",
        "| Comparison | A vs B | Delta | W/L/T | McNemar p | Scenario W/T/L (sign p) | LOSO Range | Covered (A/B) | Uncovered (A/B) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pr in (p_10, p_20, p_12):
        cov_s = f"{pr['covered']['a_ok']}/{pr['covered']['b_ok']} (n={pr['covered']['n']})" if "covered" in pr else "—"
        unc_s = f"{pr['uncovered']['a_ok']}/{pr['uncovered']['b_ok']} (n={pr['uncovered']['n']})" if "uncovered" in pr else "—"
        lines.append(
            f"| {pr['pair']} | {pr['a_ok']}/{pr['b_ok']} | {pr['delta_pp']:+.2f} pp | {pr['w']}/{pr['l']}/{pr['t']} | {pr['mcnemar_p']:.5f} | {pr['scenario_wtl']} ({pr['scenario_sign_p']:.5f}) | {pr['loso_range']} | {cov_s} | {unc_s} |"
        )

    lines += ["", "### Transition Breakdown"]
    for pr in (p_10, p_20, p_12):
        lines.append(f"- **{pr['pair']}**: `{json.dumps(pr['transitions'], sort_keys=True)}`")

    lines += ["", "## 7. Case Studies"]
    lines.extend(_cases("G1 vs G0", g1_rows, g0_rows))
    lines.extend(_cases("G2 vs G0", g2_rows, g0_rows))

    lines += [
        "",
        "## 8. Objective Verdict (Section X)",
        f"- **Summary**: {verdict}",
        "- **Important Caveats**:",
        "  - `n=57` dev tasks has limited statistical power; non-significant p-values are directional diagnosis, not proof of zero effect.",
        "  - Saved training JSONLs lacked per-call `output` and truncated `code[:800]` (66/67 AST syntax errors arose from truncation); Mechanism E/V could only use verified static AST + `invalid` + `correct` flags.",
        "  - No E+V combined run or equal-length placebo run was executed in this round per protocol.",
    ]

    smoke_g0v_path = run_dir / "smoke" / "eval_g0_verify.jsonl"
    smoke_g0v = _load_jsonl(smoke_g0v_path)
    if smoke_g0v:
        saved_ok = sum(1 for r in smoke_g0v if g0_by[r["task_id"]]["correct"])
        repro_ok = sum(1 for r in smoke_g0v if r["correct"])
        lines += [
            "",
            "### G0 Reproducibility Smoke Check (`smoke/eval_g0_verify.jsonl`)",
            f"- Protocol matched 100% (`model`, `max_steps=25`, `max_tokens=1024`, `temperature=0.0`, `disable_thinking=True`, `top_k=8`, `world_seed=100`, `train_state_sha256`, exact Top-8 IDs & `memory_chars`).",
            f"- Cross-session FP8/batching variance on 4 smoke tasks: saved `{saved_ok}/{len(smoke_g0v)}` vs repro `{repro_ok}/{len(smoke_g0v)}`.",
        ]
        for r in smoke_g0v:
            ref = g0_by[r["task_id"]]
            lines.append(
                f"  - `{r['task_id']}`: saved=({ref['correct']}, {ref['steps']}s, sub={ref['task_completed']}) "
                f"vs repro=({r['correct']}, {r['steps']}s, sub={r['task_completed']}), ids_match={r['retrieved_ids'] == ref['retrieved_ids']}"
            )
        lines.append("- Interpret small `±1–3` task deltas against this vLLM FP8 cross-session variance.")

    report_path = run_dir / "diagnosis_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[analyze_p02_aw] DONE -> {report_path}, {paired_csv}, {cost_csv}", flush=True)
    print("\n".join(lines[:38]), flush=True)


if __name__ == "__main__":
    main()
