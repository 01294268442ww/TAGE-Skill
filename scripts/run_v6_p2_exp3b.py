#!/usr/bin/env python3
"""P2 Experiment 3B: ALFWorld 6-Stage Sequential Forgetting & BWT runner.

Evolves across ALFWorld's 6 task families sequentially (T1 -> ... -> T6):
  1. pick_and_place_simple          (18 train / 6 eval)
  2. look_at_obj_in_light           (12 train / 6 eval)
  3. pick_clean_then_place_in_recep (25 train / 6 eval)
  4. pick_heat_then_place_in_recep  (17 train / 6 eval)
  5. pick_cool_then_place_in_recep  (15 train / 6 eval)
  6. pick_two_obj_and_place         (11 train / 6 eval)
Total: 98 online train episodes + 36 balanced frozen eval tasks = 134 tasks (zero overlap).

After each stage s=1..6, freezes memory store & ledger (writeable=False + SHA-256 verified
before/after every eval episode) and evaluates all 36 held-out tasks to form the 6x6
transfer matrix R_{s, j}. Does NOT modify any protected files.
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
import random
from typing import Any

import numpy as np

from causal_retriever import CausalHyperSkillRetriever, DEFAULT_RUN_DIR, RetrievalResult
from probe_v6_tage_offline import _fmt_alf_prompt, _parse_alf_action, _reconstruct_alf_steps
from run_probe import append_jsonl, run_probe_episode
from run_v5_alf_online import (
    ALF_M12_QUERY_CACHE,
    ALF_Q3_CACHE,
    OnlineFlatStore,
    OverheadModelAdapter,
    _l2_normalize,
    load_existing_rows,
)
from run_v6_p1_alf import AdMemNoisyORLedger, _atomic_write_json, _retrieve_active
from tage_core import TageLedger, TageScorer, make_tage_transport

EXP3B_STAGES: tuple[str, ...] = (
    "pick_and_place_simple",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place",
)

EXP3B_WORKERS: dict[str, dict[str, Any]] = {
    "exp3b_react": {"arm": "exp3b_react", "kind": "react"},
    "exp3b_pq3": {"arm": "exp3b_pq3", "kind": "pq3"},
    "exp3b_openloop": {"arm": "exp3b_openloop", "kind": "tage", "openloop": True},
    "exp3b_admem": {"arm": "exp3b_admem", "kind": "admem"},
    "exp3b_tage": {"arm": "exp3b_tage", "kind": "tage", "force_mode": "logprob"},
    "exp3b_mode_b": {"arm": "exp3b_mode_b", "kind": "tage", "force_mode": "blackbox"},
}


def build_exp3b_split(
    raw_tasks: list[dict[str, Any]],
    eval_per_family: int = 6,
    split_seed: int = 2026,
    max_train_per_stage: int = 0,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], str]:
    """Deterministic stratified family split with zero train/eval leakage."""
    by_fam: dict[str, list[dict[str, Any]]] = {fam: [] for fam in EXP3B_STAGES}
    for t in raw_tasks:
        fam = str(t.get("family") or "")
        if fam not in by_fam:
            raise ValueError(f"Unexpected ALFWorld family: {fam}")
        by_fam[fam].append(t)

    train_by_fam: dict[str, list[dict[str, Any]]] = {}
    eval_tasks: list[dict[str, Any]] = []
    for stage_idx, fam in enumerate(EXP3B_STAGES):
        fam_sorted = sorted(by_fam[fam], key=lambda x: int(x["task_idx"]))
        if len(fam_sorted) <= eval_per_family:
            raise ValueError(f"Family {fam} has {len(fam_sorted)} tasks, cannot hold out {eval_per_family}")
        shuffled = list(fam_sorted)
        random.Random(split_seed + stage_idx).shuffle(shuffled)
        eval_sel = sorted(shuffled[:eval_per_family], key=lambda x: int(x["task_idx"]))
        eval_id_set = {str(x["task_id"]) for x in eval_sel}
        train_sel = [x for x in fam_sorted if str(x["task_id"]) not in eval_id_set]
        if max_train_per_stage > 0:
            train_sel = train_sel[:max_train_per_stage]
        train_by_fam[fam] = train_sel
        eval_tasks.extend(eval_sel)

    all_train_ids = [str(x["task_id"]) for fam in EXP3B_STAGES for x in train_by_fam[fam]]
    all_eval_ids = [str(x["task_id"]) for x in eval_tasks]
    if set(all_train_ids) & set(all_eval_ids):
        raise AssertionError("Exp 3B train/eval overlap detected")
    if len(set(all_train_ids)) != len(all_train_ids) or len(set(all_eval_ids)) != len(all_eval_ids):
        raise AssertionError("Exp 3B duplicate task_id detected")

    manifest_obj = {
        "split_seed": split_seed,
        "eval_per_family": eval_per_family,
        "max_train_per_stage": max_train_per_stage,
        "stages": list(EXP3B_STAGES),
        "train_ids": {fam: [str(x["task_id"]) for x in train_by_fam[fam]] for fam in EXP3B_STAGES},
        "eval_ids": all_eval_ids,
    }
    digest = hashlib.sha256(json.dumps(manifest_obj, sort_keys=True).encode("utf-8")).hexdigest()
    return train_by_fam, eval_tasks, digest


def state_hash(out_dir: Path, kind: str) -> str:
    """Hash persisted store + ledger files to enforce strict frozen-eval immutability."""
    files: list[Path] = [out_dir / "flat_store" / "flat_store.json", out_dir / "flat_store" / "flat_vecs.npz"]
    if kind == "tage":
        files.append(out_dir / "tage_ledger.json")
    elif kind == "admem":
        files.append(out_dir / "admem_ledger.json")
    h = hashlib.sha256()
    for fp in files:
        h.update(fp.name.encode("utf-8"))
        if fp.is_file():
            h.update(hashlib.sha256(fp.read_bytes()).digest())
        else:
            h.update(b"<MISSING>")
    return h.hexdigest()


def _set_store_writeable(store: OnlineFlatStore | None, writeable: bool) -> None:
    if store is not None and store.vecs.size > 0:
        store.vecs.flags.writeable = bool(writeable)


def _get_query_vec(
    query: str,
    tidx: int,
    q3_q_vecs: np.ndarray | None,
    m12_q_texts: list[str],
    transport: Any,
) -> tuple[np.ndarray, bool]:
    if q3_q_vecs is not None and tidx < len(m12_q_texts) and m12_q_texts[tidx].strip() == query:
        return q3_q_vecs[tidx], True
    return np.asarray(transport.embed_texts([query])[0], dtype=np.float32), False


def _retrieve_for_kind(
    kind: str,
    arm: str,
    tid: str,
    tidx: int,
    qvec: np.ndarray | None,
    flat_store: OnlineFlatStore | None,
    tage_ledger: TageLedger | None,
    admem_ledger: AdMemNoisyORLedger | None,
    top_k: int,
) -> tuple[RetrievalResult, list[dict[str, Any]], list[tuple[str, float]]]:
    if kind == "react" or qvec is None:
        return (
            RetrievalResult(
                arm=arm,
                task_id=tid,
                task_idx=tidx,
                formatted_memory="",
                inject_mode="none",
                debug={"reason": "no_memory", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None},
            ),
            [],
            [],
        )
    assert flat_store is not None
    if kind == "pq3":
        return _retrieve_active(flat_store, lambda _id: True, qvec, arm, tid, tidx, top_k=top_k)
    if kind == "admem":
        assert admem_ledger is not None
        return _retrieve_active(
            flat_store,
            admem_ledger.is_active,
            qvec,
            arm,
            tid,
            tidx,
            top_k=top_k,
            utility_fn=lambda nid: float((admem_ledger.entries.get(str(nid)) or {}).get("v", 1.0)),
        )
    assert tage_ledger is not None
    return _retrieve_active(flat_store, tage_ledger.is_active, qvec, arm, tid, tidx, top_k=top_k)


def _run_eval_phase(
    *,
    stage: int,
    stage_fam: str,
    arm: str,
    worker: str,
    kind: str,
    eval_tasks: list[dict[str, Any]],
    out_dir: Path,
    eval_path: Path,
    flat_store: OnlineFlatStore | None,
    tage_ledger: TageLedger | None,
    admem_ledger: AdMemNoisyORLedger | None,
    transport: Any,
    q3_q_vecs: np.ndarray | None,
    m12_q_texts: list[str],
    ep_max_steps: int,
    top_k: int,
    split_sha: str,
) -> None:
    existing = load_existing_rows(eval_path)
    if [r["task_id"] for r in existing] != [t["task_id"] for t in eval_tasks[: len(existing)]]:
        raise RuntimeError(f"{worker} stage={stage} eval resume task order mismatch in {eval_path}")

    if len(existing) >= len(eval_tasks):
        shas = {r.get("state_sha256") for r in existing}
        if len(shas) != 1:
            raise RuntimeError(f"{worker} stage={stage} completed eval has inconsistent state_sha256 values!")
        return

    pre_sha = state_hash(out_dir, kind) if kind != "react" else "react_no_memory"
    if existing and any(r.get("state_sha256") != pre_sha for r in existing):
        raise RuntimeError(f"{worker} stage={stage} eval resume state_sha256 mismatch!")

    _set_store_writeable(flat_store, False)
    n_active = (
        sum(1 for e in tage_ledger.entries.values() if e["status"] == "active")
        if kind == "tage" and tage_ledger is not None
        else (
            sum(1 for e in admem_ledger.entries.values() if e["status"] == "active")
            if kind == "admem" and admem_ledger is not None
            else (len(flat_store.nodes) if flat_store is not None else 0)
        )
    )
    n_quar = (
        sum(1 for e in tage_ledger.entries.values() if e["status"] != "active")
        if kind == "tage" and tage_ledger is not None
        else (
            sum(1 for e in admem_ledger.entries.values() if e["status"] != "active")
            if kind == "admem" and admem_ledger is not None
            else 0
        )
    )

    try:
        for i in range(len(existing), len(eval_tasks)):
            te = eval_tasks[i]
            tid = str(te["task_id"])
            tidx = int(te["task_idx"])
            query = str(te.get("instruction") or "").strip()
            transport.reset_embed_counter()
            if kind == "react":
                qvec, q_hit = None, False
            else:
                qvec, q_hit = _get_query_vec(query, tidx, q3_q_vecs, m12_q_texts, transport)
            retrieval, _, _ = _retrieve_for_kind(
                kind, arm, tid, tidx, qvec, flat_store, tage_ledger, admem_ledger, top_k
            )
            row = run_probe_episode(te, retrieval, transport, ep_max_steps, repeat_idx=1)
            if row["status"] == "error":
                raise RuntimeError(f"Eval episode error on stage={stage} {tid}: {row['error']}")
            if kind != "react":
                post_sha = state_hash(out_dir, kind)
                if post_sha != pre_sha:
                    raise RuntimeError(f"{worker}: frozen store mutated during stage={stage} eval {tid}!")
            row.update(
                benchmark="alfworld_exp3b",
                kind=kind,
                phase="eval",
                stage=stage,
                stage_family=stage_fam,
                eval_family=str(te["family"]),
                split_sha256=split_sha,
                state_sha256=pre_sha,
                q_cache_hit=q_hit,
                overhead_llm_calls=0,
                overhead_input_tokens=0,
                overhead_output_tokens=0,
                overhead_reasoning_tokens=0,
                embed_calls=int(getattr(transport, "embed_calls", 0)),
                total_llm_calls=int(row["actor_llm_calls"]),
                total_tokens=int(row["actor_total_tokens"]),
                pair_cos_mean=retrieval.debug.get("pair_cos_mean"),
                pair_cos_ge70=retrieval.debug.get("pair_cos_ge70"),
                n_active_ledger=n_active,
                n_quarantined_ledger=n_quar,
            )
            append_jsonl(eval_path, row)
        print(
            f"[{worker}] EVAL stage={stage}({stage_fam}) done {len(eval_tasks)}/{len(eval_tasks)} "
            f"active={n_active} quar={n_quar}",
            flush=True,
        )
    finally:
        _set_store_writeable(flat_store, True)


def _run_train_stage(
    *,
    stage: int,
    stage_fam: str,
    stage_tasks: list[dict[str, Any]],
    offset: int,
    arm: str,
    worker: str,
    kind: str,
    openloop_mode: bool,
    resolved_mode: str,
    out_dir: Path,
    train_path: Path,
    flat_store: OnlineFlatStore,
    tage_ledger: TageLedger | None,
    tage_scorer: TageScorer | None,
    admem_ledger: AdMemNoisyORLedger | None,
    ledger_path: Path,
    admem_path: Path,
    transport: Any,
    overhead: OverheadModelAdapter,
    q3_q_vecs: np.ndarray | None,
    m12_q_texts: list[str],
    task_map: dict[str, dict[str, Any]],
    ep_max_steps: int,
    top_k: int,
    split_sha: str,
) -> None:
    existing = load_existing_rows(train_path)
    if [r["task_id"] for r in existing] != [t["task_id"] for t in stage_tasks[: len(existing)]]:
        raise RuntimeError(f"{worker} stage={stage} train resume task order mismatch in {train_path}")
    if len(existing) >= len(stage_tasks):
        return

    expected_ep = offset + len(existing)
    if flat_store.episode_count != expected_ep:
        raise RuntimeError(f"{worker} stage={stage} store desync: expected={expected_ep} got={flat_store.episode_count}")
    if kind == "tage" and tage_ledger is not None and tage_ledger.episode_count != expected_ep:
        raise RuntimeError(f"{worker} stage={stage} tage desync: expected={expected_ep} got={tage_ledger.episode_count}")
    if kind == "admem" and admem_ledger is not None and admem_ledger.episode_count != expected_ep:
        raise RuntimeError(f"{worker} stage={stage} admem desync: expected={expected_ep} got={admem_ledger.episode_count}")

    _set_store_writeable(flat_store, True)
    for i in range(len(existing), len(stage_tasks)):
        te = stage_tasks[i]
        tid = str(te["task_id"])
        tidx = int(te["task_idx"])
        pos = offset + i
        query = str(te.get("instruction") or "").strip()
        overhead.reset_overhead()
        transport.reset_embed_counter()

        qvec, q_hit = _get_query_vec(query, tidx, q3_q_vecs, m12_q_texts, transport)
        retrieval, chosen_nodes, id_sims = _retrieve_for_kind(
            kind, arm, tid, tidx, qvec, flat_store, tage_ledger, admem_ledger, top_k
        )
        row = run_probe_episode(te, retrieval, transport, ep_max_steps, repeat_idx=1)
        if row["status"] == "error":
            raise RuntimeError(f"Train episode error on stage={stage} {tid}: {row['error']}")

        extra_meta: dict[str, Any] = {}
        tage_calls = tage_in = tage_out = tage_rt = 0
        tage_lat = 0.0

        if kind == "tage":
            assert tage_ledger is not None and tage_scorer is not None
            r_ref_pre = tage_ledger.estimate_r_ref(qvec)
            if openloop_mode or not chosen_nodes:
                tage_diag: dict[str, Any] = {
                    "mode": resolved_mode,
                    "n_steps": int(row["steps"]),
                    "n_diff_steps": 0,
                    "n_probed_steps": 0,
                    "excl_by_id": {},
                    "tage_calls": 0,
                    "tage_input_tokens": 0,
                    "tage_output_tokens": 0,
                    "tage_reasoning_tokens": 0,
                    "tage_latency_s": 0.0,
                }
            else:
                recs = _reconstruct_alf_steps(row, task_map, max_steps=ep_max_steps)
                tage_diag = tage_scorer.evaluate_episode_disagreements(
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
                qvec=qvec,
                ep_idx=pos,
                n_diff_steps=int(tage_diag["n_diff_steps"]),
                n_probed_steps=int(tage_diag["n_probed_steps"]),
                openloop_mode=openloop_mode,
                node_meta_map=node_meta_map,
            )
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
                "quarantine_reason": lres["quarantine_reason"],
                "n_active_ledger": lres["n_active_total"],
                "n_quarantined_ledger": lres["n_quarantined_total"],
                "tage_updates": lres["updates"],
            }
        elif kind == "pq3":
            extra_meta = flat_store.ingest(
                query=query,
                action_events=row["action_events"],
                is_correct=bool(row["correct"]),
                score=float(row["score"]),
                step_count=int(row["steps"]),
                task_id=tid,
                task_idx=tidx,
                overhead_model=overhead,
            )
            extra_meta.update({"n_active_ledger": len(flat_store.nodes), "n_quarantined_ledger": 0})
        elif kind == "admem":
            assert admem_ledger is not None
            ares = admem_ledger.update_episode(id_sims, 1.0 if row["correct"] else 0.0, ep_idx=pos)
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

        row.update(
            benchmark="alfworld_exp3b",
            kind=kind,
            phase="train",
            stage=stage,
            stage_family=stage_fam,
            global_train_pos=pos,
            split_sha256=split_sha,
            q_cache_hit=q_hit,
            overhead_llm_calls=overhead.calls + tage_calls,
            overhead_input_tokens=overhead.input_tokens + tage_in,
            overhead_output_tokens=overhead.output_tokens + tage_out,
            overhead_reasoning_tokens=overhead.reasoning_tokens + tage_rt,
            overhead_latency_s=round(overhead.latency_s + tage_lat, 3),
            extract_llm_calls=overhead.calls,
            embed_calls=int(getattr(transport, "embed_calls", 0)),
            total_llm_calls=int(row["actor_llm_calls"]) + overhead.calls + tage_calls,
            total_tokens=int(row["actor_total_tokens"])
            + overhead.input_tokens
            + overhead.output_tokens
            + tage_in
            + tage_out,
            pair_cos_mean=retrieval.debug.get("pair_cos_mean"),
            pair_cos_ge70=retrieval.debug.get("pair_cos_ge70"),
            **extra_meta,
        )
        append_jsonl(train_path, row)
        if i == 0 or (i + 1) == len(stage_tasks) or (i + 1) % 10 == 0:
            print(
                f"[{worker}] TRAIN s={stage}({stage_fam}) {i+1}/{len(stage_tasks)} {tid} "
                f"ok={row['correct']} steps={row['steps']} ovh={row['overhead_llm_calls']}c",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="P2 Exp 3B: ALFWorld 6-Stage Sequential Forgetting/BWT")
    parser.add_argument("--worker", required=True, choices=tuple(EXP3B_WORKERS.keys()))
    parser.add_argument("--task-set", default="full134", choices=("full", "full134", "smoke4"))
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--eval-per-family", type=int, default=6)
    parser.add_argument("--max-train-per-stage", type=int, default=0)
    parser.add_argument("--tage-mode", default="auto", choices=("auto", "logprob", "blackbox"))
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--q3-cache", default=str(ALF_Q3_CACHE))
    parser.add_argument("--m12-query-cache", default=str(ALF_M12_QUERY_CACHE))
    args = parser.parse_args()

    cfg = EXP3B_WORKERS[args.worker]
    arm = str(cfg["arm"])
    kind = str(cfg["kind"])
    openloop_mode = bool(cfg.get("openloop", False))
    eff_tage_mode = str(cfg.get("force_mode") or args.tage_mode)

    is_smoke = args.task_set == "smoke4"
    eval_per_fam = 1 if is_smoke else args.eval_per_family
    max_tr_stage = 1 if is_smoke else args.max_train_per_stage
    ep_max_steps = min(args.max_steps, 4) if args.transport == "mock" else args.max_steps

    out_dir = Path("/root/ww/hyperskill_probes/runs") / args.run_tag / args.worker
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (out_dir / ".worker.lock").open("a")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    base_ret = CausalHyperSkillRetriever(run_dir=DEFAULT_RUN_DIR)
    raw_tasks = base_ret.select_tasks("full134")
    train_by_fam, eval_tasks, split_sha = build_exp3b_split(
        raw_tasks,
        eval_per_family=eval_per_fam,
        split_seed=args.split_seed,
        max_train_per_stage=max_tr_stage,
    )
    task_map = {str(t["task_id"]): t for t in raw_tasks}

    manifest_path = out_dir / "split_manifest.json"
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved.get("split_sha256") != split_sha:
            raise RuntimeError(f"{args.worker}: split_sha256 mismatch on resume")
    else:
        _atomic_write_json(
            manifest_path,
            {
                "split_sha256": split_sha,
                "split_seed": args.split_seed,
                "eval_per_family": eval_per_fam,
                "max_train_per_stage": max_tr_stage,
                "stages": list(EXP3B_STAGES),
                "train_counts": {fam: len(train_by_fam[fam]) for fam in EXP3B_STAGES},
                "eval_count": len(eval_tasks),
                "train_ids": {fam: [str(x["task_id"]) for x in train_by_fam[fam]] for fam in EXP3B_STAGES},
                "eval_ids": [str(x["task_id"]) for x in eval_tasks],
            },
        )

    transport = make_tage_transport(args, bench="alfworld")
    overhead = OverheadModelAdapter(transport, overhead_max_tokens=args.overhead_max_tokens)

    m12_q_texts: list[str] = []
    if Path(args.m12_query_cache).is_file():
        m12_q_texts = [str(x) for x in np.load(args.m12_query_cache, allow_pickle=False)["texts"].tolist()]
    q3_q_vecs: np.ndarray | None = None
    if args.transport != "mock" and Path(args.q3_cache).is_file():
        q3_q_vecs = _l2_normalize(np.asarray(np.load(args.q3_cache, allow_pickle=False)["q_vecs"], dtype=np.float32))

    flat_store: OnlineFlatStore | None = None
    tage_ledger: TageLedger | None = None
    tage_scorer: TageScorer | None = None
    admem_ledger: AdMemNoisyORLedger | None = None
    ledger_path = out_dir / "tage_ledger.json"
    admem_path = out_dir / "admem_ledger.json"
    resolved_mode = kind

    if kind != "react":
        flat_store = OnlineFlatStore(
            out_dir / "flat_store",
            embed_fn=transport.embed_texts,
            dedup_threshold=0.90,
            top_k=args.top_k,
        )
    if kind == "tage":
        tage_scorer = TageScorer(
            transport=transport,
            model_id=args.model or "mock-alfworld",
            disable_thinking=args.disable_thinking,
            mode=eff_tage_mode,
            greedy_max_tokens=96,
        )
        tage_ledger = (
            TageLedger.load(ledger_path)
            if ledger_path.is_file()
            else TageLedger(eta_pos=0.5, eta_neg=1.0, delta_idle=0.10)
        )
        resolved_mode = "openloop" if openloop_mode else tage_scorer.probe_logprob_capability()
    elif kind == "admem":
        admem_ledger = AdMemNoisyORLedger.load(admem_path) if admem_path.is_file() else AdMemNoisyORLedger()

    print(
        f"[{args.worker}] arm={arm} kind={kind} mode={resolved_mode} split_sha={split_sha[:12]} "
        f"train={sum(len(v) for v in train_by_fam.values())} eval={len(eval_tasks)}/stage "
        f"max_steps={ep_max_steps} top_k={args.top_k}",
        flush=True,
    )

    try:
        if kind == "react":
            _run_eval_phase(
                stage=0,
                stage_fam="no_memory",
                arm=arm,
                worker=args.worker,
                kind=kind,
                eval_tasks=eval_tasks,
                out_dir=out_dir,
                eval_path=out_dir / "eval_react__r1.jsonl",
                flat_store=None,
                tage_ledger=None,
                admem_ledger=None,
                transport=transport,
                q3_q_vecs=None,
                m12_q_texts=m12_q_texts,
                ep_max_steps=ep_max_steps,
                top_k=0,
                split_sha=split_sha,
            )
        else:
            assert flat_store is not None
            offset = 0
            for stage, fam in enumerate(EXP3B_STAGES, 1):
                stage_tasks = train_by_fam[fam]
                _run_train_stage(
                    stage=stage,
                    stage_fam=fam,
                    stage_tasks=stage_tasks,
                    offset=offset,
                    arm=arm,
                    worker=args.worker,
                    kind=kind,
                    openloop_mode=openloop_mode,
                    resolved_mode=resolved_mode,
                    out_dir=out_dir,
                    train_path=out_dir / f"train_stage{stage}__{arm}.jsonl",
                    flat_store=flat_store,
                    tage_ledger=tage_ledger,
                    tage_scorer=tage_scorer,
                    admem_ledger=admem_ledger,
                    ledger_path=ledger_path,
                    admem_path=admem_path,
                    transport=transport,
                    overhead=overhead,
                    q3_q_vecs=q3_q_vecs,
                    m12_q_texts=m12_q_texts,
                    task_map=task_map,
                    ep_max_steps=ep_max_steps,
                    top_k=args.top_k,
                    split_sha=split_sha,
                )
                offset += len(stage_tasks)
                _run_eval_phase(
                    stage=stage,
                    stage_fam=fam,
                    arm=arm,
                    worker=args.worker,
                    kind=kind,
                    eval_tasks=eval_tasks,
                    out_dir=out_dir,
                    eval_path=out_dir / f"eval_after_stage{stage}__{arm}.jsonl",
                    flat_store=flat_store,
                    tage_ledger=tage_ledger,
                    admem_ledger=admem_ledger,
                    transport=transport,
                    q3_q_vecs=q3_q_vecs,
                    m12_q_texts=m12_q_texts,
                    ep_max_steps=ep_max_steps,
                    top_k=args.top_k,
                    split_sha=split_sha,
                )
    finally:
        if hasattr(transport, "close"):
            transport.close()
        lock_file.close()
    print(f"[{args.worker}] DONE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
