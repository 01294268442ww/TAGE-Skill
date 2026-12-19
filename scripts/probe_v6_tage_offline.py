#!/usr/bin/env python3
"""Stage-1 (v6) offline TAGE-Skill v2 diagnostic probe over saved v5 ALFWorld & WebShop trajectories."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/root/ww/skill_evolution")
sys.path.insert(0, "/root/ww/hyperskill_probes")

from causal_retriever import CausalHyperSkillRetriever, DEFAULT_RUN_DIR, _format_memory
from run_probe import append_jsonl
from run_v3 import DEFAULT_WEBSHOP_SOCKET, WebShopSocketClient, _parse_webshop_action, _public_clickables, _webshop_messages
from run_v5_ws import V5WebShopRetriever
from skill_evolution.adapters.alfworld import ACTOR_INSTRUCTIONS, open_game, reset_game
from skill_evolution.adapters.scienceworld_exec import parse_command, wrap_memory_guidance
from skill_evolution.alfworld_tasks import ALFWorldTask
from tage_core import TageScorer, make_tage_transport

V5_BASE = Path("/root/ww/hyperskill_probes/runs/colab_v5_dual_pro6000")
ALF_V5_JSONL = V5_BASE / "v5_alf_pq3" / "v5_alf_online_pruned_q3__r1.jsonl"
ALF_V5_STORE = V5_BASE / "v5_alf_pq3" / "flat_store" / "flat_store.json"
ALF_V5_VECS = V5_BASE / "v5_alf_pq3" / "flat_store" / "flat_vecs.npz"
WS_V5_JSONL = V5_BASE / "v5_ws_w2" / "v5_ws_flat_k4_t256__r1.jsonl"


def _fmt_mem_from_nodes(nodes: list[dict[str, Any]]) -> str:
    if not nodes:
        return ""
    sk = [n for n in nodes if n.get("type") == "skill"]
    mk = [n for n in nodes if n.get("type") == "mistake"]
    return _format_memory([], sk, mk)


def _node_max_cos(nid: str, all_ids: list[str], emb_map: dict[str, np.ndarray]) -> float | None:
    if nid not in emb_map:
        return None
    v = emb_map[nid]
    best = None
    for other in all_ids:
        if other == nid or other not in emb_map:
            continue
        c = float(np.dot(v, emb_map[other]))
        best = c if best is None else max(best, c)
    return best


def _select_alf_cohort(task_set: str) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in ALF_V5_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    elig = [r for r in rows if int(r.get("task_idx", 0)) >= 5 and r.get("memory_injected")]
    ph_fail = [r for r in elig if r["family"] == "pick_heat_then_place_in_recep" and not r["correct"]]
    ph_ok = [r for r in elig if r["family"] == "pick_heat_then_place_in_recep" and r["correct"]]
    other_ok = [r for r in elig if r["family"] != "pick_heat_then_place_in_recep" and r["correct"]]
    if task_set == "smoke4":
        return (ph_fail[:1] + other_ok[:1])
    cohort = ph_fail[:14] + ph_ok[:6] + other_ok[:10]
    if len(cohort) < 30:
        seen = {r["task_id"] for r in cohort}
        for r in elig:
            if r["task_id"] not in seen:
                cohort.append(r)
                seen.add(r["task_id"])
            if len(cohort) >= 30:
                break
    return cohort[:30]


def _select_ws_cohort(task_set: str) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in WS_V5_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    elig = [r for r in rows if int(r.get("task_idx", 0)) >= 5 and r.get("memory_injected")]
    wins = [r for r in elig if r["correct"]]
    nb = [r for r in elig if not r["bought"]]
    fails = [r for r in elig if not r["correct"] and r["bought"]]
    if task_set == "smoke4":
        return (wins[:1] + (nb[:1] or fails[:1]))
    bad = (nb + fails)[:15]
    good = wins[:15]
    if len(good) < 15:
        seen = {r["task_id"] for r in bad + good}
        for r in sorted(elig, key=lambda x: -float(x["reward"])):
            if r["task_id"] not in seen:
                good.append(r)
                seen.add(r["task_id"])
            if len(good) >= 15:
                break
    return (good + bad)[:30]


def _reconstruct_alf_steps(row: dict[str, Any], task_map: dict[str, dict[str, Any]], max_steps: int = 30) -> list[dict[str, Any]]:
    te = task_map[row["task_id"]]
    task = ALFWorldTask(te["task_id"], te["family"], Path(te["game_path"]), te["game_sha256"])
    evs = row.get("action_events") or []
    recs: list[dict[str, Any]] = []
    with open_game(task, max_steps) as env:
        initial = reset_game(env, task)
        base_prefix = (
            f"{ACTOR_INSTRUCTIONS}\n\n"
            f"Goal: {initial.instruction}\n\n"
            f"Initial observation:\n{initial.observation}"
        )
        history = ""
        for ev in evs:
            step_num = int(ev["step"])
            cmd = str(ev.get("command") or "")
            obs = str(ev.get("observation") or "")
            friction = bool(ev.get("invalid") or ev.get("nothing_happens") or ev.get("repeated"))
            recs.append({
                "step": step_num,
                "base_prefix": base_prefix,
                "history": history,
                "max_steps": max_steps,
                "action": cmd,
                "friction": friction,
            })
            history += f"\n{step_num}. {cmd}\n{obs}\n"
    return recs


def _fmt_alf_prompt(rec: dict[str, Any], nodes: list[dict[str, Any]]) -> str:
    prompt = rec["base_prefix"]
    mem = _fmt_mem_from_nodes(nodes)
    if mem:
        prompt += "\n\n" + wrap_memory_guidance(mem)
    return f"{prompt}\n{rec['history']}\nAction {rec['step']}/{rec['max_steps']}:"


def _parse_alf_action(text: str, _rec: dict[str, Any]) -> str:
    return parse_command(text)


def _reconstruct_ws_steps(ws_client: WebShopSocketClient, row: dict[str, Any]) -> list[dict[str, Any]]:
    raw_reset = ws_client.reset(int(row["session_id"]))
    instruction = str(raw_reset.get("instruction") or "")
    state = {
        "observation": str(raw_reset.get("observation") or ""),
        "available_actions": list(raw_reset.get("available_actions") or []),
        "has_search_bar": bool(raw_reset.get("has_search_bar")),
    }
    history: list[str] = []
    recs: list[dict[str, Any]] = []
    prev_action: str | None = None
    for ev in row.get("action_events") or []:
        step_num = int(ev["step"])
        act = str(ev.get("action") or "")
        valid = bool(ev.get("valid", True))
        repeated = prev_action is not None and act == prev_action
        recs.append({
            "step": step_num,
            "instruction": instruction,
            "state": dict(state),
            "history": list(history),
            "action": act,
            "friction": (not valid) or repeated,
        })
        if act and bool(state.get("has_search_bar")) and act.strip().lower() == "click[search]":
            obs = "Invalid action: click[search] does not submit a query. Output search[...] with your query terms."
        elif act:
            sr = ws_client.step(act)
            state = {
                "observation": str(sr.get("observation") or ""),
                "available_actions": list(sr.get("available_actions") or []),
                "has_search_bar": bool(sr.get("has_search_bar")),
            }
            obs = state["observation"]
        else:
            obs = "No executable action was supplied."
        history.append(f"{step_num}: {act or '<invalid>'} -> {obs[:1600]}")
        prev_action = act
    return recs


def _fmt_ws_prompt(rec: dict[str, Any], nodes: list[dict[str, Any]]) -> str:
    mem = _fmt_mem_from_nodes(nodes)
    return _webshop_messages(rec["instruction"], rec["state"], rec["history"], mem)[0]["content"]


def _parse_ws_action(text: str, rec: dict[str, Any]) -> str:
    return _parse_webshop_action(text, rec["state"])


def _naive_3step_set(n_steps: int, recs: list[dict[str, Any]]) -> set[int]:
    if n_steps <= 0:
        return set()
    picked: set[int] = set()
    for r in recs:
        if r.get("friction"):
            picked.add(int(r["step"]))
            break
    picked.add(int(recs[-1]["step"]))
    if len(picked) < 3:
        picked.add(int(recs[len(recs) // 2]["step"]))
    if len(picked) < 3 and len(recs) >= 2:
        picked.add(int(recs[-2]["step"]))
    return picked


def _med(vals: list[float]) -> float | None:
    return round(float(np.median(vals)), 4) if vals else None


def _avg(vals: list[float]) -> float | None:
    return round(float(np.mean(vals)), 4) if vals else None


def _summarize_bench(ep_logs: list[dict[str, Any]], mode_key: str) -> dict[str, Any]:
    if not ep_logs:
        return {"n": 0}
    n_diff_eps = sum(1 for e in ep_logs if e["n_diff_steps"] > 0)
    frac_diff = [e["n_diff_steps"] / float(max(e["n_steps"], 1)) for e in ep_logs]
    missed_early = sum(1 for e in ep_logs if e["naive_3step_missed"])
    syn_vals: list[float] = []
    uniq_vals: list[float] = []
    mk_tot = mk_hit = 0
    slot1_vals: list[float] = []
    other_slot_vals: list[float] = []
    node_pos: dict[str, int] = defaultdict(int)
    node_neg: dict[str, int] = defaultdict(int)

    for e in ep_logs:
        if int(e.get("n_diff_steps", 0)) <= 0:
            continue
        win = bool(e["correct"])
        for ninfo in e["node_stats"]:
            v = float(ninfo[mode_key])
            mc = ninfo.get("max_cos")
            if mc is not None:
                if mc >= 0.80:
                    syn_vals.append(v)
                elif mc < 0.60:
                    uniq_vals.append(v)
            if ninfo.get("type") == "mistake":
                mk_tot += 1
                if v >= 0.15:
                    mk_hit += 1
            if int(ninfo.get("slot", 0)) == 1:
                slot1_vals.append(v)
            elif int(ninfo.get("slot", 0)) > 1:
                other_slot_vals.append(v)
            if v >= 0.15:
                if win:
                    node_pos[ninfo["id"]] += 1
                else:
                    node_neg[ninfo["id"]] += 1

    active_ids = set(node_pos) | set(node_neg)
    mixed = sum(1 for nid in active_ids if node_pos[nid] >= 1 and node_neg[nid] >= 1)
    return {
        "n": len(ep_logs),
        "n_diff_eps": n_diff_eps,
        "diff_ep_pct": round(100.0 * n_diff_eps / len(ep_logs), 1),
        "mean_diff_frac": round(100.0 * float(np.mean(frac_diff)), 1),
        "naive_miss_pct": round(100.0 * missed_early / max(n_diff_eps, 1), 1),
        "syn_n": len(syn_vals),
        "syn_med": _med(syn_vals),
        "syn_mean": _avg(syn_vals),
        "uniq_n": len(uniq_vals),
        "uniq_med": _med(uniq_vals),
        "uniq_mean": _avg(uniq_vals),
        "mk_hit_pct": round(100.0 * mk_hit / max(mk_tot, 1), 1) if mk_tot else None,
        "mk_tot": mk_tot,
        "slot1_mean": _avg(slot1_vals),
        "slot_other_mean": _avg(other_slot_vals),
        "mixed_polarity_pct": round(100.0 * mixed / max(len(active_ids), 1), 1) if active_ids else 0.0,
        "mean_calls": round(float(np.mean([e["tage_calls"] for e in ep_logs])), 1),
        "mean_lat_s": round(float(np.mean([e["tage_latency_s"] for e in ep_logs])), 2),
    }


def _write_stage1_summary(
    out_dir: Path,
    run_tag: str,
    resolved_mode: str,
    alf_logs: list[dict[str, Any]],
    ws_logs: list[dict[str, Any]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "run_tag": run_tag,
        "resolved_mode": resolved_mode,
        "alfworld": {
            "mode_a_did": _summarize_bench(alf_logs, "excl_a"),
            "mode_a_naive": _summarize_bench(alf_logs, "excl_naive"),
            "mode_b_bb": _summarize_bench(alf_logs, "excl_bb"),
        },
        "webshop": {
            "mode_a_did": _summarize_bench(ws_logs, "excl_a"),
            "mode_a_naive": _summarize_bench(ws_logs, "excl_naive"),
            "mode_b_bb": _summarize_bench(ws_logs, "excl_bb"),
        },
    }

    def _fmt(v: Any) -> str:
        return "-" if v is None else str(v)

    md = [
        f"# Stage-1 Offline TAGE-Skill v2 Probe (`{run_tag}`)",
        "",
        f"> Resolved scorer mode: `{resolved_mode}` | ALFWorld N={len(alf_logs)} | WebShop N={len(ws_logs)} (syn/uniq/mk/slot conditioned on diff eps)",
        "",
        "| Benchmark & Operator | `diff_ep%` (`step%`) | `naive3_miss%` (`C2`) | syn(`cos>=0.8`) med/mean (n) | uniq(`cos<0.6`) med/mean (n) | `mk_hit%` (`C1`) | `slot1 / other` | `mixed_pol%` (`C5`) | `calls / lat(s)` |",
        "|---|---:|---:|---|---|---:|---|---:|---:|",
    ]
    for bname, bkey in (("ALFWorld", "alfworld"), ("WebShop", "webshop")):
        for label, mkey in (
            ("Mode A (DiD Margin)", "mode_a_did"),
            ("Mode A-naive (log p(a_t))", "mode_a_naive"),
            ("Mode B (discrete flip)", "mode_b_bb"),
        ):
            s = summary[bkey][mkey]
            if s.get("n", 0) == 0:
                md.append(f"| {bname} · {label} | - | - | - | - | - | - | - | - |")
                continue
            md.append(
                f"| {bname} · {label} | {s['diff_ep_pct']}% ({s['mean_diff_frac']}%) | {s['naive_miss_pct']}% | "
                f"{_fmt(s['syn_med'])}/{_fmt(s['syn_mean'])} ({s['syn_n']}) | "
                f"{_fmt(s['uniq_med'])}/{_fmt(s['uniq_mean'])} ({s['uniq_n']}) | "
                f"{_fmt(s['mk_hit_pct'])}% ({s['mk_tot']}) | "
                f"{_fmt(s['slot1_mean'])} / {_fmt(s['slot_other_mean'])} | "
                f"{s['mixed_polarity_pct']}% | {s['mean_calls']} / {s['mean_lat_s']}s |"
            )

    text = "\n".join(md) + "\n"
    (out_dir / "stage1_probe_summary.md").write_text(text, encoding="utf-8")
    (out_dir / "stage1_probe_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(text, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 offline TAGE-Skill v2 diagnostic probe")
    parser.add_argument("--worker", default="v6_stage1")
    parser.add_argument("--task-set", default="full", choices=("full", "full134", "smoke4"))
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--tage-mode", default="auto", choices=("auto", "logprob", "blackbox"))
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--webshop-socket", default=DEFAULT_WEBSHOP_SOCKET)
    parser.add_argument("--bench", default="both", choices=("both", "alfworld", "webshop"))
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path("/root/ww/hyperskill_probes/runs") / args.run_tag
    if args.summarize_only:
        dedup: dict[tuple[str, str], dict[str, Any]] = {}
        resolved_mode = "unknown"
        for jp in sorted(out_dir.glob("*/stage1_episodes.jsonl")):
            for line in jp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if resolved_mode == "unknown" and row.get("mode"):
                    resolved_mode = str(row["mode"])
                dedup[(str(row.get("bench", "")), str(row.get("task_id", "")))] = row
        alf_logs = [r for (b, _), r in dedup.items() if b == "alfworld"]
        ws_logs = [r for (b, _), r in dedup.items() if b == "webshop"]
        _write_stage1_summary(out_dir, args.run_tag, resolved_mode, alf_logs, ws_logs)
        return

    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(f"Invalid shard {args.shard_idx}/{args.num_shards}")

    wk_dir = out_dir / args.worker
    wk_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (wk_dir / ".worker.lock").open("a")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    log_path = wk_dir / "stage1_episodes.jsonl"
    alf_logs: list[dict[str, Any]] = []
    ws_logs: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str]] = set()
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (str(r.get("bench", "")), str(r.get("task_id", "")))
            done_keys.add(key)
            if key[0] == "alfworld":
                alf_logs.append(r)
            elif key[0] == "webshop":
                ws_logs.append(r)

    alf_cohort = (
        _select_alf_cohort(args.task_set)[args.shard_idx :: args.num_shards]
        if args.bench in ("both", "alfworld")
        else []
    )
    ws_cohort = (
        _select_ws_cohort(args.task_set)[args.shard_idx :: args.num_shards]
        if args.bench in ("both", "webshop")
        else []
    )

    init_bench = "webshop" if args.bench == "webshop" else "alfworld"
    transport = make_tage_transport(args, bench=init_bench)
    scorer = TageScorer(
        transport=transport,
        model_id=args.model or "mock-tage",
        disable_thinking=args.disable_thinking,
        mode=args.tage_mode,
        greedy_max_tokens=96,
    )
    resolved_mode = scorer.probe_logprob_capability()
    print(
        f"[{args.worker}] TAGE resolved_mode={resolved_mode} bench={args.bench} shard={args.shard_idx}/{args.num_shards} "
        f"task_set={args.task_set} transport={args.transport} alf_n={len(alf_cohort)} ws_n={len(ws_cohort)}",
        flush=True,
    )

    try:
        # 1. ALFWorld cohort
        if alf_cohort:
            alf_ret = CausalHyperSkillRetriever(DEFAULT_RUN_DIR)
            alf_task_map = {t["task_id"]: t for t in alf_ret.select_tasks("full134")}
            alf_store_json = json.loads(ALF_V5_STORE.read_text(encoding="utf-8"))
            alf_nodes_by_id = {str(n["id"]): n for n in alf_store_json["nodes"]}
            alf_vecs_arr = np.load(ALF_V5_VECS, allow_pickle=False)["vecs"].astype(np.float32)
            alf_emb_map: dict[str, np.ndarray] = {}
            for nd, vec in zip(alf_store_json["nodes"], alf_vecs_arr):
                nrm = float(np.linalg.norm(vec))
                alf_emb_map[str(nd["id"])] = vec / (nrm if nrm > 1e-12 else 1.0)

            for idx, row in enumerate(alf_cohort, 1):
                if ("alfworld", str(row["task_id"])) in done_keys:
                    continue
                rd = row.get("retrieval_debug") or {}
                ret_ids = [str(x["id"]) for x in (rd.get("skills_meta") or []) + (rd.get("mistakes_meta") or [])]
                nodes = [alf_nodes_by_id[nid] for nid in ret_ids if nid in alf_nodes_by_id]
                recs = _reconstruct_alf_steps(row, alf_task_map, max_steps=30)
                if args.transport == "mock":
                    recs = recs[:4]
                    transport.bench = "alfworld"
                res = scorer.evaluate_episode_disagreements(
                    step_records=recs,
                    nodes=nodes,
                    format_prompt_fn=_fmt_alf_prompt,
                    parse_action_fn=_parse_alf_action,
                    bench="alfworld",
                    reward=1.0 if row["correct"] else 0.0,
                    r_ref=0.78,
                    max_stage2_steps=2,
                    include_naive_and_bb=True,
                )
                naive_set = _naive_3step_set(len(recs), recs)
                missed = bool(res["diff_step_indices"]) and not (set(res["diff_step_indices"]) & naive_set)
                all_ids = [str(n["id"]) for n in nodes]
                node_stats = []
                for pos, n in enumerate(nodes, 1):
                    nid = str(n["id"])
                    node_stats.append({
                        "id": nid,
                        "type": n.get("type", ""),
                        "slot": pos,
                        "max_cos": _node_max_cos(nid, all_ids, alf_emb_map),
                        "excl_a": float(res["excl_by_id"].get(nid, 0.0)),
                        "excl_naive": float(res["excl_naive_by_id"].get(nid, 0.0)),
                        "excl_bb": float(res["excl_bb_by_id"].get(nid, 0.0)),
                    })
                entry = {
                    "bench": "alfworld",
                    "task_id": row["task_id"],
                    "family": row["family"],
                    "correct": bool(row["correct"]),
                    "reward": 1.0 if row["correct"] else 0.0,
                    "naive_3step_missed": missed,
                    "node_stats": node_stats,
                    **res,
                }
                alf_logs.append(entry)
                done_keys.add(("alfworld", str(row["task_id"])))
                append_jsonl(log_path, entry)
                if idx == len(alf_cohort) or idx % 5 == 0:
                    print(
                        f"[{args.worker}] ALF {idx}/{len(alf_cohort)} {row['task_id']} "
                        f"diff={res['n_diff_steps']}/{res['n_steps']} calls={res['tage_calls']} lat={res['tage_latency_s']:.1f}s",
                        flush=True,
                    )

        # 2. WebShop cohort
        if ws_cohort:
            ws_ret = V5WebShopRetriever()
            ws_emb_map = ws_ret.m12_nd_emb
            with WebShopSocketClient(args.webshop_socket) as ws_client:
                for idx, row in enumerate(ws_cohort, 1):
                    if ("webshop", str(row["task_id"])) in done_keys:
                        continue
                    rd = row.get("retrieval_debug") or {}
                    ret_ids = [str(x["id"]) for x in (rd.get("skills_meta") or []) + (rd.get("mistakes_meta") or [])]
                    nodes = []
                    for nid in ret_ids:
                        if nid in ws_ret.nodes:
                            nd = dict(ws_ret.nodes[nid])
                            nd["id"] = nid
                            nodes.append(nd)
                    recs = _reconstruct_ws_steps(ws_client, row)
                    if args.transport == "mock":
                        recs = recs[:4]
                        transport.bench = "webshop"
                    res = scorer.evaluate_episode_disagreements(
                        step_records=recs,
                        nodes=nodes,
                        format_prompt_fn=_fmt_ws_prompt,
                        parse_action_fn=_parse_ws_action,
                        bench="webshop",
                        reward=float(row["reward"]),
                        r_ref=0.60,
                        max_stage2_steps=2,
                        include_naive_and_bb=True,
                    )
                    naive_set = _naive_3step_set(len(recs), recs)
                    missed = bool(res["diff_step_indices"]) and not (set(res["diff_step_indices"]) & naive_set)
                    all_ids = [str(n["id"]) for n in nodes]
                    node_stats = []
                    for pos, n in enumerate(nodes, 1):
                        nid = str(n["id"])
                        node_stats.append({
                            "id": nid,
                            "type": n.get("type", ""),
                            "slot": pos,
                            "max_cos": _node_max_cos(nid, all_ids, ws_emb_map),
                            "excl_a": float(res["excl_by_id"].get(nid, 0.0)),
                            "excl_naive": float(res["excl_naive_by_id"].get(nid, 0.0)),
                            "excl_bb": float(res["excl_bb_by_id"].get(nid, 0.0)),
                        })
                    entry = {
                        "bench": "webshop",
                        "task_id": row["task_id"],
                        "correct": bool(row["correct"]),
                        "bought": bool(row["bought"]),
                        "reward": float(row["reward"]),
                        "naive_3step_missed": missed,
                        "node_stats": node_stats,
                        **res,
                    }
                    ws_logs.append(entry)
                    done_keys.add(("webshop", str(row["task_id"])))
                    append_jsonl(log_path, entry)
                    if idx == len(ws_cohort) or idx % 5 == 0:
                        print(
                            f"[{args.worker}] WS {idx}/{len(ws_cohort)} {row['task_id']} "
                            f"diff={res['n_diff_steps']}/{res['n_steps']} calls={res['tage_calls']} lat={res['tage_latency_s']:.1f}s",
                            flush=True,
                        )
    finally:
        if hasattr(transport, "close"):
            transport.close()
        lock_file.close()

    if args.bench == "both" and args.num_shards == 1:
        _write_stage1_summary(out_dir, args.run_tag, resolved_mode, alf_logs, ws_logs)


if __name__ == "__main__":
    main()
