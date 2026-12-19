#!/usr/bin/env python3
"""Stage-2 (v6) WebShop-100 raw unfiltered acid-test runner with TAGE-Skill v2."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/root/ww/skill_evolution")
sys.path.insert(0, "/root/ww/hyperskill_probes")

from causal_retriever import RetrievalResult, _format_memory
from probe_v6_tage_offline import _fmt_ws_prompt, _parse_ws_action
from run_probe import ZeroTokenBreakerError, append_jsonl
from run_v3 import DEFAULT_WEBSHOP_SOCKET, WebShopSocketClient, _parse_webshop_action, _public_clickables, _webshop_messages
from run_v4_ws import WEBSHOP_Q3_CACHE
from run_v5_ws import V5WebShopRetriever, _pair_cos_stats
from tage_core import TageLedger, TageScorer, make_tage_transport
from v3_retriever import _compact_nodes

V6_WS_WORKERS: dict[str, tuple[str, bool]] = {
    "v6_ws_q3": ("v6_ws_q3_raw_tage", True),
    "v6_ws_m12": ("v6_ws_m12_raw_tage", False),
}
V6_WS_ALL_ARMS: tuple[str, ...] = tuple(v[0] for v in V6_WS_WORKERS.values())


def _retrieve_ws_active(
    ret: V5WebShopRetriever,
    ledger: TageLedger,
    task_id: str,
    arm: str,
    use_q3: bool,
    top_k: int = 4,
) -> tuple[RetrievalResult, list[dict[str, Any]], np.ndarray]:
    task_idx = ret.task_id_to_idx[task_id]
    nd_emb, q_vecs, emb_space = ret._active_space(use_q3)
    qvec = q_vecs[task_idx]
    if task_idx == 0:
        return (
            RetrievalResult(
                arm=arm,
                task_id=task_id,
                task_idx=task_idx,
                formatted_memory="",
                inject_mode="step0",
                debug={"reason": "t0", "emb_space": emb_space, "memory_chars": 0},
            ),
            [],
            qvec,
        )

    prior_eps = ret.base._prefix_episodes(task_idx)
    prior_ep_set = set(prior_eps)
    max_ep_idx_seen = max((ret.base.ep_to_idx[he] for he in prior_eps), default=None)
    if max_ep_idx_seen is not None and max_ep_idx_seen >= task_idx:
        raise AssertionError(f"Causal leak: ep_idx={max_ep_idx_seen} >= task_idx={task_idx}")

    scored: list[dict[str, Any]] = []
    n_quar_skipped = 0
    for nid, attrs in ret.nodes.items():
        ntype = attrs.get("type")
        if ntype not in ("skill", "mistake") or nid not in nd_emb:
            continue
        pdeg = ret.base._prefix_deg(nid, prior_ep_set)
        if pdeg <= 0:
            continue
        if not ledger.is_active(nid):
            n_quar_skipped += 1
            continue
        _, n_real_succ, mean_real_rew = ret._prefix_real_stats(nid, prior_ep_set)
        rec = dict(attrs)
        rec["id"] = nid
        rec["_sim"] = round(max(float(np.dot(qvec, nd_emb[nid])), 0.0), 4)
        rec["_kappa"] = 0
        rec["_prefix_deg"] = pdeg
        rec["_utility"] = round(float(attrs.get("utility") or 0.5), 4)
        rec["_prefix_ep_sr"] = round(ret.base._prefix_ep_sr(nid, prior_ep_set), 4)
        rec["_prefix_real_succ"] = n_real_succ
        rec["_prefix_real_rew"] = mean_real_rew
        rec["created_ep"] = min(ret.base.ep_to_idx[nb] for nb in ret.base.adj[nid] if nb in prior_ep_set)
        scored.append(rec)

    scored.sort(key=lambda n: n["_sim"], reverse=True)
    chosen = scored[:top_k]
    skills = [n for n in chosen if n.get("type") == "skill"]
    mistakes = [n for n in chosen if n.get("type") == "mistake"]
    chosen_ordered = skills + mistakes
    formatted = _format_memory([], skills, mistakes)

    def _aug_meta(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        base_m = _compact_nodes(items)
        for row, src in zip(base_m, items):
            # Read-only audit fields (never passed to TAGE-Skill!)
            row["prefix_real_succ"] = src["_prefix_real_succ"]
            row["prefix_real_rew"] = src["_prefix_real_rew"]
            row["u"] = round(float(ledger.entries.get(src["id"], {}).get("u", ledger.u_init)), 4)
        return base_m

    all_ids = [n["id"] for n in chosen_ordered]
    sk_ids = [n["id"] for n in skills]
    debug: dict[str, Any] = {
        "emb_space": emb_space,
        "top_k": top_k,
        "filter_mode": "raw_unfiltered_tage",
        "n_quar_skipped": n_quar_skipped,
        "max_ep_idx_retrieved": max_ep_idx_seen,
        "skills_meta": _aug_meta(skills),
        "mistakes_meta": _aug_meta(mistakes),
        "pair_cos_m12": _pair_cos_stats(all_ids, ret.m12_nd_emb),
        "pair_cos_q3": _pair_cos_stats(all_ids, ret.q3_nd_emb) if ret.q3_loaded else None,
        "pair_cos_q3_sk": _pair_cos_stats(sk_ids, ret.q3_nd_emb) if ret.q3_loaded else None,
        "memory_chars": len(formatted),
    }
    return (
        RetrievalResult(
            arm=arm,
            task_id=task_id,
            task_idx=task_idx,
            formatted_memory=formatted,
            debug=debug,
            inject_mode="step0",
        ),
        chosen_ordered,
        qvec,
    )


def _run_ws_ep_with_records(
    env: WebShopSocketClient,
    task_entry: dict[str, Any],
    retrieval: RetrievalResult,
    transport: Any,
    max_steps: int,
    repeat_idx: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    transport.reset_counters()
    started = time.perf_counter()
    raw_reset = env.reset(int(task_entry["session_id"]))
    instruction = str(raw_reset.get("instruction") or task_entry["instruction"])
    state = {
        "observation": str(raw_reset.get("observation") or ""),
        "available_actions": list(raw_reset.get("available_actions") or []),
        "has_search_bar": bool(raw_reset.get("has_search_bar")),
    }
    history: list[str] = []
    events: list[dict[str, Any]] = []
    step_records: list[dict[str, Any]] = []
    error: str | None = None
    reward = 0.0
    done = False
    bought = False
    searches = 0
    invalid_actions = 0
    consec_repeats = 0
    prev_action: str | None = None

    for step in range(1, max_steps + 1):
        clickables = _public_clickables(state)
        msgs = _webshop_messages(instruction, state, history, retrieval.formatted_memory)
        try:
            reply = transport.complete(msgs, admissible=clickables)
        except ZeroTokenBreakerError:
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            break

        action = _parse_webshop_action(reply, state)
        state_before = dict(state)
        hist_before = list(history)
        if action and bool(state.get("has_search_bar")) and action.strip().lower() == "click[search]":
            valid = False
            done = False
            step_reward = 0.0
            obs = "Invalid action: click[search] does not submit a query. Output search[...] with your query terms."
        elif action:
            step_res = env.step(action)
            state = {
                "observation": str(step_res.get("observation") or ""),
                "available_actions": list(step_res.get("available_actions") or []),
                "has_search_bar": bool(step_res.get("has_search_bar")),
            }
            valid = bool(step_res.get("valid"))
            done = bool(step_res.get("done"))
            step_reward = float(step_res.get("reward") or 0.0)
            obs = state["observation"]
        else:
            valid = False
            done = False
            step_reward = 0.0
            obs = "No executable action was supplied."

        repeated = prev_action is not None and action == prev_action
        if not valid:
            invalid_actions += 1
        if action.lower().startswith("search["):
            searches += 1
        if action.strip().lower() == "click[buy now]" and done:
            bought = True
        if repeated:
            consec_repeats += 1
        prev_action = action

        step_records.append({
            "step": step,
            "instruction": instruction,
            "state": state_before,
            "history": hist_before,
            "action": action,
            "friction": (not valid) or repeated,
        })
        ev: dict[str, Any] = {
            "step": step,
            "action": action,
            "valid": valid,
            "done": done,
            "reward": step_reward,
        }
        if not valid:
            ev["raw_reply"] = str(reply)[:240]
        events.append(ev)
        history.append(f"{step}: {action or '<invalid>'} -> {obs[:1600]}")
        if done:
            reward = step_reward
            break

    status = "error" if error else "success"
    correct = (reward >= 1.0 - 1e-6) and error is None
    row = {
        "benchmark": "webshop",
        "arm": retrieval.arm,
        "task_id": task_entry["task_id"],
        "session_id": task_entry["session_id"],
        "task_idx": task_entry["task_idx"],
        "repeat": repeat_idx,
        "status": status,
        "error": error,
        "correct": correct,
        "reward": reward,
        "bought": bought,
        "terminated": done,
        "steps": len(events),
        "searches": searches,
        "invalid_actions": invalid_actions,
        "consec_repeats": consec_repeats,
        "actor_llm_calls": transport.calls,
        "actor_input_tokens": transport.input_tokens,
        "actor_output_tokens": transport.output_tokens,
        "actor_reasoning_tokens": transport.reasoning_tokens,
        "actor_total_tokens": transport.input_tokens + transport.output_tokens,
        "memory_injected": bool(retrieval.formatted_memory),
        "memory_chars": retrieval.debug.get("memory_chars", 0),
        "retrieval_debug": retrieval.debug,
        "action_events": events,
        "latency_s": round(time.perf_counter() - started, 3),
        "model": transport.model_id,
    }
    return row, step_records


def _load_existing_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 WebShop-100 raw acid-test TAGE-Skill v2 runner")
    parser.add_argument("--worker", required=True, choices=tuple(V6_WS_WORKERS.keys()))
    parser.add_argument("--task-set", default="full", choices=("full", "full100", "smoke4"))
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--q3-cache", default=str(WEBSHOP_Q3_CACHE))
    parser.add_argument("--webshop-socket", default=DEFAULT_WEBSHOP_SOCKET)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--repeat-only", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--tage-mode", default="auto", choices=("auto", "logprob", "blackbox"))
    parser.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()

    arm, use_q3 = V6_WS_WORKERS[args.worker]
    out_dir = Path("/root/ww/hyperskill_probes/runs") / args.run_tag / args.worker
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_name = f".worker_r{args.repeat_only}.lock" if args.repeat_only > 0 else ".worker.lock"
    lock_file = (out_dir / lock_name).open("a")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    q3_path = Path(args.q3_cache) if args.q3_cache else None
    ret = V5WebShopRetriever(q3_cache_path=q3_path)
    tasks = ret.select_tasks(args.task_set)
    ep_max_steps = min(args.max_steps, 4) if args.transport == "mock" else min(args.max_steps, 15)

    transport = make_tage_transport(args, bench="webshop")
    scorer = TageScorer(
        transport=transport,
        model_id=args.model or "mock-webshop",
        disable_thinking=args.disable_thinking,
        mode=args.tage_mode,
        greedy_max_tokens=96,
    )
    resolved_mode = scorer.probe_logprob_capability()
    wk_log = f"{args.worker}_r{args.repeat_only}" if args.repeat_only > 0 else args.worker
    print(
        f"[{wk_log}] arm={arm} use_q3={use_q3} q3_loaded={ret.q3_loaded} tage_mode={resolved_mode} "
        f"task_set={args.task_set}({len(tasks)}) repeats={args.repeats} max_steps={ep_max_steps} max_tokens={args.max_tokens}",
        flush=True,
    )

    try:
        with WebShopSocketClient(args.webshop_socket) as ws_client:
            rep_list = [args.repeat_only] if args.repeat_only > 0 else list(range(1, args.repeats + 1))
            for rep in rep_list:
                arm_path = out_dir / f"{arm}__r{rep}.jsonl"
                ledger_path = out_dir / f"tage_ledger__r{rep}.json"
                existing = _load_existing_rows(arm_path)
                if [r["task_id"] for r in existing] != [t["task_id"] for t in tasks[: len(existing)]]:
                    raise RuntimeError(f"Resume task order mismatch in {arm_path}")
                ledger = TageLedger.load(ledger_path) if ledger_path.is_file() else TageLedger()
                if ledger.episode_count != len(existing):
                    raise RuntimeError(f"{args.worker} r={rep} desync: jsonl={len(existing)} ledger={ledger.episode_count}")

                limit = len(tasks) if args.stop_after <= 0 else min(len(tasks), args.stop_after)
                print(f"[{wk_log}] r={rep}/{args.repeats} arm={arm} resume_from={len(existing)} target={limit}", flush=True)
                for pos in range(len(existing), limit):
                    te = tasks[pos]
                    tid = te["task_id"]
                    tidx = int(te["task_idx"])
                    retrieval, chosen_nodes, qvec = _retrieve_ws_active(ret, ledger, tid, arm, use_q3, top_k=4)
                    row, step_recs = _run_ws_ep_with_records(ws_client, te, retrieval, transport, ep_max_steps, repeat_idx=rep)
                    if row["status"] == "error":
                        raise RuntimeError(f"Episode error on {tid}: {row['error']}")

                    r_ref_pre = ledger.estimate_r_ref(qvec)
                    if chosen_nodes:
                        tage_diag = scorer.evaluate_episode_disagreements(
                            step_records=step_recs,
                            nodes=chosen_nodes,
                            format_prompt_fn=_fmt_ws_prompt,
                            parse_action_fn=_parse_ws_action,
                            bench="webshop",
                            reward=float(row["reward"]),
                            r_ref=r_ref_pre,
                            max_stage2_steps=1,
                            include_naive_and_bb=False,
                        )
                    else:
                        tage_diag = {
                            "mode": resolved_mode,
                            "n_steps": len(step_recs),
                            "n_diff_steps": 0,
                            "n_probed_steps": 0,
                            "excl_by_id": {},
                            "tage_calls": 0,
                            "tage_input_tokens": 0,
                            "tage_output_tokens": 0,
                            "tage_reasoning_tokens": 0,
                            "tage_latency_s": 0.0,
                        }

                    # Pass ONLY public metadata to ledger (never prefix_real_succ!)
                    clean_meta_map = {
                        str(n["id"]): {"created_ep": int(n.get("created_ep", tidx)), "type": str(n.get("type", "")), "name": str(n.get("name", ""))}
                        for n in chosen_nodes
                    }
                    ledger_res = ledger.update_episode(
                        retrieved_ids=[str(n["id"]) for n in chosen_nodes],
                        excl_by_id=tage_diag["excl_by_id"],
                        reward=float(row["reward"]),
                        qvec=qvec,
                        ep_idx=pos,
                        n_diff_steps=int(tage_diag["n_diff_steps"]),
                        n_probed_steps=int(tage_diag["n_probed_steps"]),
                        openloop_mode=False,
                        node_meta_map=clean_meta_map,
                    )
                    ledger.save(ledger_path)

                    # Read-only post-hoc audit: was the quarantined node actually zero-real-success?
                    q_id = ledger_res["quarantined_id"]
                    q_was_zero_real: bool | None = None
                    if q_id is not None:
                        q_node = next((n for n in chosen_nodes if str(n["id"]) == q_id), None)
                        if q_node is not None and q_node.get("type") == "skill":
                            q_was_zero_real = (int(q_node.get("_prefix_real_succ", 1)) == 0)

                    row.update(
                        overhead_llm_calls=int(tage_diag["tage_calls"]),
                        overhead_input_tokens=int(tage_diag["tage_input_tokens"]),
                        overhead_output_tokens=int(tage_diag["tage_output_tokens"]),
                        overhead_reasoning_tokens=int(tage_diag["tage_reasoning_tokens"]),
                        overhead_latency_s=round(float(tage_diag["tage_latency_s"]), 3),
                        tage_mode=tage_diag["mode"],
                        tage_calls=int(tage_diag["tage_calls"]),
                        tage_diff_steps=int(tage_diag["n_diff_steps"]),
                        tage_probed_steps=int(tage_diag["n_probed_steps"]),
                        tage_r_ref=ledger_res["r_ref"],
                        tage_anchor_added=ledger_res["anchor_added"],
                        quarantined_id=q_id,
                        quarantine_reason=ledger_res["quarantine_reason"],
                        quarantined_was_zero_real_succ=q_was_zero_real,
                        n_quarantined_ledger=ledger_res["n_quarantined_total"],
                        tage_updates=ledger_res["updates"],
                    )
                    append_jsonl(arm_path, row)
                    if (pos + 1) == limit or (pos + 1) % 10 == 0 or pos == 0:
                        print(
                            f"[{args.worker}] r={rep} {pos+1}/{len(tasks)} {tid} ok={row['correct']} "
                            f"rew={row['reward']:.2f} diff={row['tage_diff_steps']}/{row['steps']} "
                            f"q={q_id} n_quar={row['n_quarantined_ledger']} ovh={row['tage_calls']}c",
                            flush=True,
                        )
    finally:
        if hasattr(transport, "close"):
            transport.close()
        lock_file.close()
    print(f"[{args.worker}] DONE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
