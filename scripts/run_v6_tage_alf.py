#!/usr/bin/env python3
"""Stage-2 (v6) ALFWorld-134 online evolution runner: Pruned-Q3 + TAGE-Skill v2 vs open-loop prune."""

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
import json
from typing import Any

import numpy as np

from causal_retriever import CausalHyperSkillRetriever, DEFAULT_RUN_DIR, RetrievalResult, _format_memory
from probe_v6_tage_offline import _fmt_alf_prompt, _parse_alf_action, _reconstruct_alf_steps
from run_probe import append_jsonl, run_probe_episode
from run_v5_alf_online import (
    ALF_M12_QUERY_CACHE,
    ALF_Q3_CACHE,
    OnlineFlatStore,
    OverheadModelAdapter,
    _l2_normalize,
    _pair_cos_stats,
    load_existing_rows,
)
from tage_core import TageLedger, TageScorer, make_tage_transport

V6_ALF_WORKERS: dict[str, tuple[str, bool]] = {
    "v6_alf_tage": ("v6_alf_q3_tage", False),
    "v6_alf_openloop": ("v6_alf_q3_openloop_prune", True),
}
V6_ALF_ALL_ARMS: tuple[str, ...] = tuple(v[0] for v in V6_ALF_WORKERS.values())
V6_ALF_ABLATION_WORKERS: dict[str, dict[str, Any]] = {
    "v6_alf_ab_no_c8": {"arm": "v6_alf_q3_tage_no_c8", "openloop": False, "disable_c8": True, "delta_idle": 0.10, "force_mode": None},
    "v6_alf_ab_no_idle": {"arm": "v6_alf_q3_tage_no_idle", "openloop": False, "disable_c8": False, "delta_idle": 0.0, "force_mode": None},
    "v6_alf_ab_mode_b": {"arm": "v6_alf_q3_tage_mode_b", "openloop": False, "disable_c8": False, "delta_idle": 0.10, "force_mode": "blackbox"},
}


def _retrieve_active(
    store: OnlineFlatStore,
    ledger: TageLedger,
    qvec: np.ndarray,
    arm: str,
    task_id: str,
    task_idx: int,
    top_k: int = 8,
) -> tuple[RetrievalResult, list[dict[str, Any]]]:
    if not store.nodes or store.vecs.shape[0] == 0:
        return (
            RetrievalResult(
                arm=arm,
                task_id=task_id,
                task_idx=task_idx,
                formatted_memory="",
                inject_mode="step0",
                debug={"reason": "empty_store", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None},
            ),
            [],
        )
    active_indices = [i for i, nd in enumerate(store.nodes) if ledger.is_active(nd["id"])]
    if not active_indices:
        return (
            RetrievalResult(
                arm=arm,
                task_id=task_id,
                task_idx=task_idx,
                formatted_memory="",
                inject_mode="step0",
                debug={"reason": "all_quarantined", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None},
            ),
            [],
        )
    qn = _l2_normalize(qvec)
    sub_vecs = store.vecs[active_indices]
    sims = sub_vecs @ qn
    k = min(top_k, len(active_indices))
    top_local = np.argsort(-sims)[:k]
    chosen_sk: list[dict[str, Any]] = []
    chosen_mk: list[dict[str, Any]] = []
    chosen_vecs: list[np.ndarray] = []
    sk_meta: list[dict[str, Any]] = []
    mk_meta: list[dict[str, Any]] = []
    for loc in top_local:
        gidx = active_indices[int(loc)]
        nd = store.nodes[gidx]
        sim_val = round(float(max(sims[int(loc)], 0.0)), 4)
        chosen_vecs.append(store.vecs[gidx])
        ent = ledger.entries.get(str(nd["id"])) or {}
        row = {
            "id": nd["id"],
            "name": nd["name"],
            "sim": sim_val,
            "created_ep": nd["created_ep"],
            "u": round(float(ent.get("u", ledger.u_init)), 4),
        }
        if nd["type"] == "skill":
            chosen_sk.append(nd)
            sk_meta.append(row)
        else:
            chosen_mk.append(nd)
            mk_meta.append(row)
    # Match _format_memory ordering: skills first, then mistakes
    chosen_ordered = chosen_sk + chosen_mk
    formatted = _format_memory([], chosen_sk, chosen_mk)
    p_mean, p_ge70 = _pair_cos_stats(chosen_vecs)
    res = RetrievalResult(
        arm=arm,
        task_id=task_id,
        task_idx=task_idx,
        formatted_memory=formatted,
        inject_mode="step0",
        debug={
            "top_k": top_k,
            "n_active_pool": len(active_indices),
            "skills_meta": sk_meta,
            "mistakes_meta": mk_meta,
            "pair_cos_mean": p_mean,
            "pair_cos_ge70": p_ge70,
            "memory_chars": len(formatted),
        },
    )
    return res, chosen_ordered


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 ALFWorld-134 online TAGE-Skill v2 runner")
    parser.add_argument("--worker", required=True, choices=tuple(V6_ALF_WORKERS.keys()) + tuple(V6_ALF_ABLATION_WORKERS.keys()))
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

    if args.worker in V6_ALF_WORKERS:
        arm, openloop_mode = V6_ALF_WORKERS[args.worker]
        disable_c8 = False
        delta_idle = 0.10
        eff_tage_mode = args.tage_mode
    else:
        cfg = V6_ALF_ABLATION_WORKERS[args.worker]
        arm = str(cfg["arm"])
        openloop_mode = bool(cfg["openloop"])
        disable_c8 = bool(cfg["disable_c8"])
        delta_idle = float(cfg["delta_idle"])
        eff_tage_mode = str(cfg["force_mode"] or args.tage_mode)
    if args.repeats != 1:
        print(f"[{args.worker}] Note: ALFWorld online forces repeats=1 (got {args.repeats})", flush=True)

    out_dir = Path("/root/ww/hyperskill_probes/runs") / args.run_tag / args.worker
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (out_dir / ".worker.lock").open("a")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    base_ret = CausalHyperSkillRetriever(run_dir=DEFAULT_RUN_DIR)
    tasks = base_ret.select_tasks("smoke4" if args.task_set == "smoke4" else "full134")
    task_map = {t["task_id"]: t for t in tasks}

    arm_path = out_dir / f"{arm}__r1.jsonl"
    ledger_path = out_dir / "tage_ledger.json"
    existing = load_existing_rows(arm_path)
    if [r["task_id"] for r in existing] != [t["task_id"] for t in tasks[: len(existing)]]:
        raise RuntimeError(f"Resume task order mismatch in {arm_path}")

    ep_max_steps = min(args.max_steps, 4) if args.transport == "mock" else args.max_steps
    transport = make_tage_transport(args, bench="alfworld")
    overhead = OverheadModelAdapter(transport, overhead_max_tokens=args.overhead_max_tokens)
    scorer = TageScorer(
        transport=transport,
        model_id=args.model or "mock-alfworld",
        disable_thinking=args.disable_thinking,
        mode=eff_tage_mode,
        greedy_max_tokens=96,
    )

    m12_q_texts: list[str] = []
    if Path(args.m12_query_cache).is_file():
        m12_q_texts = [str(x) for x in np.load(args.m12_query_cache, allow_pickle=False)["texts"].tolist()]
    q3_q_vecs: np.ndarray | None = None
    if args.transport != "mock" and Path(args.q3_cache).is_file():
        q3_q_vecs = _l2_normalize(np.asarray(np.load(args.q3_cache, allow_pickle=False)["q_vecs"], dtype=np.float32))

    flat_store = OnlineFlatStore(
        out_dir / "flat_store", embed_fn=transport.embed_texts, dedup_threshold=0.90, top_k=args.top_k
    )
    ledger = TageLedger.load(ledger_path) if ledger_path.is_file() else TageLedger(delta_idle=delta_idle)
    if flat_store.episode_count != len(existing) or ledger.episode_count != len(existing):
        raise RuntimeError(
            f"{args.worker} resume desync: jsonl={len(existing)} store={flat_store.episode_count} ledger={ledger.episode_count}"
        )

    resolved_mode = "openloop" if openloop_mode else scorer.probe_logprob_capability()
    print(
        f"[{args.worker}] arm={arm} openloop={openloop_mode} disable_c8={disable_c8} delta_idle={delta_idle} tage_mode={resolved_mode} "
        f"q3_cache_loaded={q3_q_vecs is not None} tasks={len(tasks)} resume_from={len(existing)} "
        f"top_k={args.top_k} transport={args.transport} max_steps={ep_max_steps}",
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

            # Compute query vector (always needed for k-NN R_ref even if store empty)
            q_cache_hit = False
            if (
                q3_q_vecs is not None
                and tidx < len(m12_q_texts)
                and m12_q_texts[tidx].strip() == query
            ):
                qvec = q3_q_vecs[tidx]
                q_cache_hit = True
            else:
                qvec = transport.embed_texts([query])[0]

            retrieval, chosen_nodes = _retrieve_active(
                flat_store, ledger, qvec, arm, tid, tidx, top_k=args.top_k
            )
            row = run_probe_episode(te, retrieval, transport, ep_max_steps, repeat_idx=1)
            row["benchmark"] = "alfworld"
            row["q_cache_hit"] = q_cache_hit
            if row["status"] == "error":
                raise RuntimeError(f"Episode error on {tid}: {row['error']}")

            r_ref_pre = ledger.estimate_r_ref(qvec)
            if openloop_mode or not chosen_nodes:
                tage_diag: dict[str, Any] = {
                    "mode": resolved_mode,
                    "n_steps": int(row["steps"]),
                    "n_diff_steps": 0,
                    "n_probed_steps": 0,
                    "diff_step_indices": [],
                    "probed_step_indices": [],
                    "excl_by_id": {},
                    "tage_calls": 0,
                    "tage_input_tokens": 0,
                    "tage_output_tokens": 0,
                    "tage_reasoning_tokens": 0,
                    "tage_latency_s": 0.0,
                }
            else:
                recs = _reconstruct_alf_steps(row, task_map, max_steps=ep_max_steps)
                tage_diag = scorer.evaluate_episode_disagreements(
                    step_records=recs,
                    nodes=chosen_nodes,
                    format_prompt_fn=_fmt_alf_prompt,
                    parse_action_fn=_parse_alf_action,
                    bench="alfworld",
                    reward=1.0 if row["correct"] else 0.0,
                    r_ref=r_ref_pre,
                    max_stage2_steps=1,
                    include_naive_and_bb=False,
                )

            node_meta_map = {str(n["id"]): n for n in chosen_nodes}
            ledger_res = ledger.update_episode(
                retrieved_ids=[str(n["id"]) for n in chosen_nodes],
                excl_by_id=tage_diag["excl_by_id"],
                reward=1.0 if row["correct"] else 0.0,
                qvec=qvec,
                ep_idx=pos,
                n_diff_steps=int(tage_diag["n_diff_steps"]),
                n_probed_steps=int(tage_diag["n_probed_steps"]),
                openloop_mode=openloop_mode,
                disable_c8_anchor=disable_c8,
                node_meta_map=node_meta_map,
            )

            # Online extraction & insertion into flat_store + register new nodes in ledger
            ingest_meta = flat_store.ingest(
                query=query,
                action_events=row["action_events"],
                is_correct=bool(row["correct"]),
                score=float(row["score"]),
                step_count=int(row["steps"]),
                task_id=tid,
                task_idx=tidx,
                overhead_model=overhead,
            )
            for nd in flat_store.nodes:
                ledger.ensure_node(nd["id"], created_ep=int(nd["created_ep"]), ntype=str(nd["type"]), name=str(nd["name"]))
            ledger.save(ledger_path)

            row.update(
                overhead_llm_calls=overhead.calls + int(tage_diag["tage_calls"]),
                overhead_input_tokens=overhead.input_tokens + int(tage_diag["tage_input_tokens"]),
                overhead_output_tokens=overhead.output_tokens + int(tage_diag["tage_output_tokens"]),
                overhead_reasoning_tokens=overhead.reasoning_tokens + int(tage_diag["tage_reasoning_tokens"]),
                overhead_latency_s=round(overhead.latency_s + float(tage_diag["tage_latency_s"]), 3),
                extract_llm_calls=overhead.calls,
                tage_mode=tage_diag["mode"],
                tage_calls=int(tage_diag["tage_calls"]),
                tage_diff_steps=int(tage_diag["n_diff_steps"]),
                tage_probed_steps=int(tage_diag["n_probed_steps"]),
                tage_r_ref=ledger_res["r_ref"],
                tage_anchor_added=ledger_res["anchor_added"],
                tage_n_anchors=ledger_res["n_anchors"],
                quarantined_id=ledger_res["quarantined_id"],
                quarantine_reason=ledger_res["quarantine_reason"],
                n_active_ledger=sum(1 for e in ledger.entries.values() if e["status"] == "active"),
                n_quarantined_ledger=sum(1 for e in ledger.entries.values() if e["status"] == "quarantined"),
                tage_updates=ledger_res["updates"],
                pair_cos_mean=retrieval.debug.get("pair_cos_mean"),
                pair_cos_ge70=retrieval.debug.get("pair_cos_ge70"),
                embed_calls=transport.embed_calls,
                total_llm_calls=int(row["actor_llm_calls"]) + overhead.calls + int(tage_diag["tage_calls"]),
                total_tokens=(
                    int(row["actor_total_tokens"])
                    + overhead.input_tokens + overhead.output_tokens
                    + int(tage_diag["tage_input_tokens"]) + int(tage_diag["tage_output_tokens"])
                ),
                **ingest_meta,
            )
            append_jsonl(arm_path, row)
            if (pos + 1) == limit or (pos + 1) % 10 == 0 or pos == 0:
                print(
                    f"[{args.worker}] {pos+1}/{len(tasks)} {tid} ok={row['correct']} "
                    f"diff={row['tage_diff_steps']}/{row['steps']} q={row['quarantined_id']} "
                    f"act/quar={row['n_active_ledger']}/{row['n_quarantined_ledger']} "
                    f"ovh={row['overhead_llm_calls']}c",
                    flush=True,
                )
    finally:
        if hasattr(transport, "close"):
            transport.close()
        lock_file.close()
    print(f"[{args.worker}] DONE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
