#!/usr/bin/env python3
"""Matched AppWorld train(90) -> frozen dev(57) mechanistic baseline runner.

Evaluates four independent controls under the same AppWorld isolation, prompt,
retrieval, and frozen-dev protocol used by run_v7_frozen_dev.py, without
modifying any protected C8 source file:
  - v7_aw_fb_base     : No-Memory baseline (dev only, 0 train)
  - v7_aw_fb_noprune  : Append-only Q3 flat store (no scoring, no quarantine)
  - v7_aw_fb_openloop : Open-loop pruning (e_i=1, same ledger & quarantine)
  - v7_aw_fb_mode_b   : TAGE Mode B (black-box flip, C8 threshold 0.0)
"""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
from math import comb
from pathlib import Path
import re
import shutil
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

import appworld_c8 as c8
import run_v7_appworld as aw

DEFAULT_COMPARE_TAGE_RUN = "colab_v7_aw_c8_train_dev_20261220_r1"

BASELINE_WORKERS: dict[str, dict[str, Any]] = {
    "v7_aw_fb_base": {
        "kind": "base",
        "use_memory": False,
        "has_train": False,
        "openloop": False,
        "noprune": False,
        "tage_mode": "none",
        "c8_diff_threshold": 0.0,
    },
    "v7_aw_fb_noprune": {
        "kind": "noprune",
        "use_memory": True,
        "has_train": True,
        "openloop": False,
        "noprune": True,
        "tage_mode": "noprune",
        "c8_diff_threshold": 0.0,
    },
    "v7_aw_fb_openloop": {
        "kind": "openloop",
        "use_memory": True,
        "has_train": True,
        "openloop": True,
        "noprune": False,
        "tage_mode": "openloop",
        "c8_diff_threshold": 0.0,
    },
    "v7_aw_fb_mode_b": {
        "kind": "mode_b",
        "use_memory": True,
        "has_train": True,
        "openloop": False,
        "noprune": False,
        "tage_mode": "blackbox",
        "c8_diff_threshold": 0.0,
    },
}


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compact_events(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "step": a["step"],
            "action_type": a["action_type"],
            "code": a["code"][:800],
            "invalid": a["invalid"],
            "task_completed": a["task_completed"],
            **({"raw_head": a["raw_head"]} if "raw_head" in a else {}),
        }
        for a in actions
    ]


def _source_hashes() -> dict[str, str]:
    files = (
        Path(__file__),
        Path(aw.__file__),
        Path(sys.modules[aw.TageLedger.__module__].__file__),
        Path(c8.__file__),
        Path(sys.modules[aw.OnlineFlatStore.__module__].__file__),
    )
    return {p.name: digest(p) for p in files}


def _build_worker_config(
    args: argparse.Namespace,
    spec: dict[str, Any],
    phases: dict[str, list[str]],
) -> dict[str, Any]:
    ep_max_steps = min(args.max_steps, 3) if args.transport == "mock" else args.max_steps
    # Never store endpoint URLs or API keys in run_config.json.
    return {
        "worker": args.worker,
        "arm": args.worker,
        "kind": spec["kind"],
        "use_memory": spec["use_memory"],
        "has_train": spec["has_train"],
        "openloop": spec["openloop"],
        "noprune": spec["noprune"],
        "split": args.split,
        "model": args.model,
        "embed_model": args.embed_model,
        "max_steps": ep_max_steps,
        "max_tokens": args.max_tokens,
        "overhead_max_tokens": args.overhead_max_tokens,
        "temperature": args.temperature,
        "disable_thinking": args.disable_thinking,
        "world_seed": aw.WORLD_SEED,
        "top_k": args.top_k,
        "dedup_threshold": 0.90,
        "max_stage2_steps": 1,
        "transport": args.transport,
        "tage_mode": spec["tage_mode"],
        "c8_diff_threshold": 0.0,
        "phase_counts": {k: len(v) for k, v in phases.items()},
        "phase_order_sha256": {k: c8.order_hash(v) for k, v in phases.items()},
        "dev_policy": "frozen",
        "source_sha256": _source_hashes(),
    }


def _build_dev_config(
    folder: Path,
    base_cfg: dict[str, Any],
    phases: dict[str, list[str]],
    train_rows: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    cfg_path = folder / "run_config.json"
    dev_cfg = dict(
        base_cfg,
        split="dev",
        n_tasks=len(phases["dev"]),
        order_sha256=c8.order_hash(phases["dev"]),
        dev_policy="frozen",
        train_config_sha256=digest(cfg_path),
    )
    if base_cfg["has_train"]:
        assert train_rows is not None
        train_dir = folder / "train"
        train_log = train_dir / f"{base_cfg['worker']}__r1.jsonl"
        n_train = len(phases["train"])
        require(len(train_rows) == n_train, f"{base_cfg['worker']}: incomplete train history ({len(train_rows)}/{n_train})")
        c8.check_phase(train_dir, base_cfg, phases["train"], train_rows, 0)
        dev_cfg["train_log_sha256"] = digest(train_log)
        dev_cfg["train_state_sha256"] = c8.state_hash(train_dir)
    else:
        dev_cfg["train_log_sha256"] = None
        dev_cfg["train_state_sha256"] = None
    return dev_cfg


def read_memory(train_dir: Path, expected_state_sha256: str, expected_episodes: int) -> tuple[SimpleNamespace, TageLedger]:
    # Fresh read-only snapshot per dev task; vectors are marked non-writeable.
    require(c8.state_hash(train_dir) == expected_state_sha256, "Training state changed")
    ledger = aw.TageLedger.load(train_dir / "tage_ledger.json")
    meta = json.loads((train_dir / "flat_store/flat_store.json").read_text(encoding="utf-8"))
    with np.load(train_dir / "flat_store/flat_vecs.npz", allow_pickle=False) as f:
        vectors = f["vecs"]
    vectors.flags.writeable = False
    require(
        meta["episode_count"] == ledger.episode_count == expected_episodes
        and ledger.c8_diff_threshold == 0.0
        and len(meta["nodes"]) == len(vectors)
        and {x["id"] for x in meta["nodes"]} == set(ledger.entries),
        "Inconsistent frozen memory",
    )
    return SimpleNamespace(nodes=meta["nodes"], vecs=vectors), ledger


def check_frozen_dev_rows(
    rows: list[dict[str, Any]],
    dev_cfg: dict[str, Any],
    dev_ids: list[str],
    offset: int,
) -> None:
    require([r["task_id"] for r in rows] == dev_ids[: len(rows)], "Missing, repeated or reordered dev task")
    has_train = bool(dev_cfg["has_train"])
    for i, r in enumerate(rows):
        require(
            r["arm"] == dev_cfg["worker"]
            and r["split"] == "dev"
            and r["split_idx"] == i
            and r["task_idx"] == offset + i
            and r["status"] == "success"
            and not r["error"]
            and r["model"] == dev_cfg["model"]
            and r["max_steps"] == dev_cfg["max_steps"]
            and r["max_tokens"] == dev_cfg["max_tokens"]
            and r["c8_diff_threshold"] == 0.0
            and r["dev_policy"] == "frozen"
            and r["train_state_sha256"] == dev_cfg["train_state_sha256"]
            and r["correct"] == (r["fail_count"] == 0)
            and r["pass_count"] + r["fail_count"] > 0
            and 0 < r["steps"] == len(r["action_events"]) == r["actor_llm_calls"] == r["total_llm_calls"] <= dev_cfg["max_steps"]
            and r["total_tokens"] == r["actor_input_tokens"] + r["actor_output_tokens"]
            and r["overhead_llm_calls"] == r["extract_llm_calls"] == r["tage_calls"] == 0
            and not r["tage_updates"]
            and not r["tage_anchor_added"]
            and not r["quarantined_id"],
            f"{dev_cfg['worker']}: invalid frozen dev row {i}",
        )
        if has_train:
            require(r["embed_calls"] == 1, f"{dev_cfg['worker']}: expected 1 embed call on dev row {i}")
        else:
            require(
                r["embed_calls"] == 0
                and not r["memory_injected"]
                and r["retrieved_ids"] == [],
                f"{dev_cfg['worker']}: base row {i} must not use memory",
            )


def _run_train_phase(
    args: argparse.Namespace,
    spec: dict[str, Any],
    base_cfg: dict[str, Any],
    train_dir: Path,
    train_ids: list[str],
    transport: Any,
) -> list[dict[str, Any]]:
    train_dir.mkdir(parents=True, exist_ok=True)
    wk = base_cfg["worker"]
    ep_max_steps = base_cfg["max_steps"]
    log_path = train_dir / f"{wk}__r1.jsonl"
    ledger_path = train_dir / "tage_ledger.json"
    existing = aw.load_existing_rows(log_path)
    c8.check_phase(train_dir, base_cfg, train_ids, existing, 0)

    expected_ep = len(existing)
    flat_store = aw.AppWorldOnlineFlatStore(
        train_dir / "flat_store",
        embed_fn=transport.embed_texts,
        dedup_threshold=base_cfg["dedup_threshold"],
        top_k=args.top_k,
    )
    ledger = (
        aw.TageLedger.load(ledger_path)
        if ledger_path.is_file()
        else aw.TageLedger(c8_diff_threshold=0.0)
    )
    require(ledger.c8_diff_threshold == 0.0, f"{wk}: ledger C8 threshold must be 0.0")
    require(
        flat_store.episode_count == expected_ep and ledger.episode_count == expected_ep,
        f"{wk} train resume desync: expected={expected_ep} store={flat_store.episode_count} ledger={ledger.episode_count}",
    )

    if len(existing) >= len(train_ids):
        return existing

    overhead = aw.OverheadModelAdapter(transport, overhead_max_tokens=args.overhead_max_tokens)
    scorer: aw.TageScorer | None = None
    if spec["noprune"]:
        resolved_mode = "noprune"
    elif spec["openloop"]:
        resolved_mode = "openloop"
    else:
        scorer = aw.TageScorer(
            transport=transport,
            model_id=args.model or "mock-appworld",
            disable_thinking=args.disable_thinking,
            mode="blackbox",
            greedy_max_tokens=args.max_tokens,
        )
        resolved_mode = scorer.probe_logprob_capability()
        require(resolved_mode == "blackbox_flip", f"{wk}: expected blackbox_flip, got {resolved_mode}")

    print(
        f"[{wk}] train resume={len(existing)}/{len(train_ids)} mode={resolved_mode} "
        f"max_steps={ep_max_steps} max_tokens={args.max_tokens} transport={args.transport}",
        flush=True,
    )
    world_root = train_dir / "aw_worlds"
    try:
        for i in range(len(existing), len(train_ids)):
            tid = train_ids[i]
            overhead.reset_overhead()
            transport.reset_embed_counter()

            task_meta = aw.Task.load(tid, load_ground_truth=False)
            qvec = transport.embed_texts([str(task_meta.instruction).strip()])[0]
            retrieval, chosen_nodes = aw._retrieve_active(flat_store, ledger, qvec, wk, tid, i, top_k=args.top_k)

            row, step_recs = aw._run_aw_episode(
                tid, i, retrieval, transport, ep_max_steps, args.run_tag, wk, world_root
            )
            if row["status"] == "error":
                raise RuntimeError(f"Episode error on {tid}: {row['error']}")

            if spec["noprune"]:
                tage_diag: dict[str, Any] = {
                    "mode": "noprune",
                    "n_steps": len(step_recs),
                    "n_diff_steps": 0,
                    "n_probed_steps": 0,
                    "excl_by_id": {},
                    "tage_calls": 0,
                    "tage_input_tokens": 0,
                    "tage_output_tokens": 0,
                    "tage_reasoning_tokens": 0,
                    "tage_latency_s": 0.0,
                    "step_details": [],
                }
                ingest_meta = flat_store.ingest(
                    query=row["query"],
                    action_events=row["action_events"],
                    is_correct=bool(row["correct"]),
                    score=float(row["score"]),
                    step_count=int(row["steps"]),
                    task_id=tid,
                    task_idx=i,
                    overhead_model=overhead,
                )
                for nd in flat_store.nodes:
                    ledger.ensure_node(
                        nd["id"],
                        created_ep=int(nd["created_ep"]),
                        ntype=str(nd["type"]),
                        name=str(nd["name"]),
                    )
                ledger.episode_count += 1
                ledger.save(ledger_path)
                ledger_res = {
                    "r_ref": None,
                    "anchor_added": False,
                    "c8_diff_rate": 0.0,
                    "n_anchors": 0,
                    "quarantined_id": None,
                    "quarantine_reason": "",
                    "updates": {},
                }
            else:
                if spec["openloop"] or not chosen_nodes:
                    tage_diag = {
                        "mode": resolved_mode,
                        "n_steps": len(step_recs),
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
                        "step_details": [],
                    }
                else:
                    assert scorer is not None
                    tage_diag = scorer.evaluate_episode_disagreements(
                        step_records=step_recs,
                        nodes=chosen_nodes,
                        format_prompt_fn=aw._fmt_aw_prompt,
                        parse_action_fn=aw._parse_aw_action_only,
                        bench="appworld",
                        reward=1.0 if row["correct"] else 0.0,
                        r_ref=ledger.estimate_r_ref(qvec),
                        max_stage2_steps=base_cfg["max_stage2_steps"],
                        include_naive_and_bb=False,
                    )
                node_meta_map = {str(n["id"]): n for n in chosen_nodes}
                ledger_res = ledger.update_episode(
                    retrieved_ids=[str(n["id"]) for n in chosen_nodes],
                    excl_by_id=tage_diag["excl_by_id"],
                    reward=1.0 if row["correct"] else 0.0,
                    qvec=qvec,
                    ep_idx=i,
                    n_steps=int(row["steps"]),
                    n_diff_steps=int(tage_diag["n_diff_steps"]),
                    n_probed_steps=int(tage_diag["n_probed_steps"]),
                    openloop_mode=bool(spec["openloop"]),
                    node_meta_map=node_meta_map,
                )
                ingest_meta = flat_store.ingest(
                    query=row["query"],
                    action_events=row["action_events"],
                    is_correct=bool(row["correct"]),
                    score=float(row["score"]),
                    step_count=int(row["steps"]),
                    task_id=tid,
                    task_idx=i,
                    overhead_model=overhead,
                )
                for nd in flat_store.nodes:
                    ledger.ensure_node(
                        nd["id"],
                        created_ep=int(nd["created_ep"]),
                        ntype=str(nd["type"]),
                        name=str(nd["name"]),
                    )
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
                c8_diff_rate=ledger_res["c8_diff_rate"],
                tage_skip_reason=next(
                    (d["skip_reason"] for d in tage_diag.get("step_details", []) if "skip_reason" in d),
                    None,
                ),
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
                    + overhead.input_tokens
                    + overhead.output_tokens
                    + int(tage_diag["tage_input_tokens"])
                    + int(tage_diag["tage_output_tokens"])
                ),
                **ingest_meta,
            )
            row_to_save = dict(
                row,
                split="train",
                split_idx=i,
                max_tokens=args.max_tokens,
                max_steps=ep_max_steps,
                c8_diff_threshold=0.0,
                state_sha256=c8.state_hash(train_dir),
            )
            row_to_save["action_events"] = _compact_events(row["action_events"])
            aw.append_jsonl(log_path, row_to_save)
            existing.append(row_to_save)
            if i == 0 or (i + 1) % 5 == 0 or (i + 1) == len(train_ids):
                print(
                    f"[{wk}] train {i+1}/{len(train_ids)} {tid} ok={row['correct']} "
                    f"steps={row['steps']} calls={row['total_llm_calls']} "
                    f"diff={row['tage_diff_steps']}/{row['steps']} q={row['quarantined_id']}",
                    flush=True,
                )
    finally:
        shutil.rmtree(world_root, ignore_errors=True)
    return existing


def _run_frozen_dev_phase(
    args: argparse.Namespace,
    folder: Path,
    base_cfg: dict[str, Any],
    phases: dict[str, list[str]],
    train_rows: list[dict[str, Any]] | None,
    transport: Any,
) -> None:
    wk = base_cfg["worker"]
    has_train = bool(base_cfg["has_train"])
    dev_ids = phases["dev"]
    offset = len(phases["train"]) if has_train else 0
    dev_cfg = _build_dev_config(folder, base_cfg, phases, train_rows)

    frozen = folder / "frozen_dev"
    frozen.mkdir(exist_ok=True)
    aw._check_run_config(frozen, dev_cfg, any(frozen.iterdir()))
    log_path = frozen / f"{wk}__r1.jsonl"
    rows = aw.load_existing_rows(log_path)
    check_frozen_dev_rows(rows, dev_cfg, dev_ids, offset)
    if len(rows) >= len(dev_ids):
        return

    train_dir = folder / "train"
    print(f"[{wk}] frozen dev resume={len(rows)}/{len(dev_ids)} has_train={has_train}", flush=True)
    world_root = frozen / "aw_worlds"
    try:
        for i in range(len(rows), len(dev_ids)):
            tid = dev_ids[i]
            pos = offset + i
            transport.reset_embed_counter()
            if has_train:
                store, ledger = read_memory(train_dir, dev_cfg["train_state_sha256"], offset)
                instruction = str(aw.Task.load(tid, load_ground_truth=False).instruction).strip()
                q = transport.embed_texts([instruction])[0]
                require(np.isfinite(q).all() and len(q) == store.vecs.shape[1], "Invalid dev embedding")
                retrieval, nodes = aw._retrieve_active(store, ledger, q, wk, tid, pos, args.top_k)
                q_list: list[float] | None = q.tolist()
                n_anchors = len(ledger.anchor_rewards)
                embed_calls = transport.embed_calls
            else:
                retrieval = aw.RetrievalResult(
                    arm=wk,
                    task_id=tid,
                    task_idx=pos,
                    formatted_memory="",
                    inject_mode="none",
                    debug={"reason": "no_memory", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None},
                )
                nodes = []
                q_list = None
                n_anchors = 0
                embed_calls = 0

            row, _ = aw._run_aw_episode(
                tid, pos, retrieval, transport, dev_cfg["max_steps"], args.run_tag, wk, world_root
            )
            if row["error"] or row["status"] != "success":
                raise RuntimeError(f"Dev error {tid}: {row['error']}")

            row.update(
                split="dev",
                split_idx=i,
                dev_policy="frozen",
                c8_diff_threshold=0.0,
                train_state_sha256=dev_cfg["train_state_sha256"],
                max_tokens=dev_cfg["max_tokens"],
                max_steps=dev_cfg["max_steps"],
                embed_calls=embed_calls,
                actor_query_vector=q_list,
                retrieved_ids=[n["id"] for n in nodes],
                pair_cos_mean=retrieval.debug.get("pair_cos_mean"),
                pair_cos_ge70=retrieval.debug.get("pair_cos_ge70"),
                total_llm_calls=row["actor_llm_calls"],
                total_tokens=row["actor_total_tokens"],
                overhead_llm_calls=0,
                extract_llm_calls=0,
                tage_calls=0,
                tage_mode=dev_cfg["tage_mode"],
                tage_updates={},
                tage_anchor_added=False,
                tage_n_anchors=n_anchors,
                quarantined_id=None,
                quarantine_reason="",
            )
            row["action_events"] = _compact_events(row["action_events"])
            rows.append(row)
            check_frozen_dev_rows(rows, dev_cfg, dev_ids, offset)
            if has_train:
                require(c8.state_hash(train_dir) == dev_cfg["train_state_sha256"], "Unexpected train mutation")
            aw.append_jsonl(log_path, row)
            if i == 0 or (i + 1) % 5 == 0 or (i + 1) == len(dev_ids):
                print(
                    f"[{wk}] dev {i+1}/{len(dev_ids)} {tid} ok={row['correct']} steps={row['steps']}",
                    flush=True,
                )
    finally:
        shutil.rmtree(world_root, ignore_errors=True)


def _exact_mcnemar(a_hits: list[int], b_hits: list[int]) -> tuple[int, int, float]:
    wins = sum(1 for x, y in zip(a_hits, b_hits) if x and not y)
    losses = sum(1 for x, y in zip(a_hits, b_hits) if y and not x)
    n = wins + losses
    if n == 0:
        return 0, 0, 1.0
    p = min(1.0, 2.0 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / (2**n))
    return wins, losses, p


def _loso_delta_range(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> tuple[float, float]:
    sc_ids = sorted({r["task_id"].rsplit("_", 1)[0] for r in a_rows})
    deltas = []
    for drop_sc in sc_ids:
        sub_a = [int(r["correct"]) for r in a_rows if r["task_id"].rsplit("_", 1)[0] != drop_sc]
        sub_b = [int(r["correct"]) for r in b_rows if r["task_id"].rsplit("_", 1)[0] != drop_sc]
        deltas.append(100.0 * (sum(sub_a) / len(sub_a) - sum(sub_b) / len(sub_b)))
    return round(min(deltas), 2), round(max(deltas), 2)


def _scenario_wl(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> str:
    by_a: dict[str, int] = {}
    by_b: dict[str, int] = {}
    for ra, rb in zip(a_rows, b_rows):
        sc = ra["task_id"].rsplit("_", 1)[0]
        by_a[sc] = by_a.get(sc, 0) + int(ra["correct"])
        by_b[sc] = by_b.get(sc, 0) + int(rb["correct"])
    w = sum(1 for sc in by_a if by_a[sc] > by_b[sc])
    t = sum(1 for sc in by_a if by_a[sc] == by_b[sc])
    l = sum(1 for sc in by_a if by_a[sc] < by_b[sc])
    return f"{w}/{t}/{l}"


def _summarize_arm_rows(
    label: str,
    dev_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]] | None,
    store: SimpleNamespace | None,
    ledger: aw.TageLedger | None,
) -> dict[str, Any]:
    n = len(dev_rows)
    tgc_hits = sum(int(r["correct"]) for r in dev_rows)
    goals: dict[str, list[bool]] = {}
    for r in dev_rows:
        goals.setdefault(r["task_id"].rsplit("_", 1)[0], []).append(bool(r["correct"]))
    require(all(len(g) == 3 for g in goals.values()), f"{label}: incomplete scenario")
    n_sc = len(goals)
    sgc_hits = sum(1 for g in goals.values() if all(g))
    dev_steps = sum(int(r["steps"]) for r in dev_rows) / n
    dev_calls = sum(int(r["total_llm_calls"]) for r in dev_rows) / n
    dev_tokens = sum(int(r["total_tokens"]) for r in dev_rows)
    empty_steps = sum(int(r.get("empty_code_actions", 0)) for r in dev_rows)
    err_count = sum(1 for r in dev_rows if r.get("error"))

    train_n = len(train_rows) if train_rows else 0
    train_tgc_hits = sum(int(r["correct"]) for r in train_rows) if train_rows else 0
    train_calls_ep = (sum(int(r["total_llm_calls"]) for r in train_rows) / train_n) if train_rows else 0.0
    train_empty = sum(int(r.get("empty_code_actions", 0)) for r in train_rows) if train_rows else 0

    active_nodes = 0
    quar_total = 0
    quar_fk = 0
    quar_idle = 0
    dev_skill_pct: float | None = None
    dev_from_fail_pct: float | None = None
    if store is not None and ledger is not None and train_rows is not None:
        active_nodes = sum(1 for e in ledger.entries.values() if e["status"] == "active")
        quar_total = len(ledger.quarantine_log)
        quar_fk = sum(1 for q in ledger.quarantine_log if q["reason"] == "fast_kill")
        quar_idle = quar_total - quar_fk
        node_map = {nd["id"]: nd for nd in store.nodes}
        tr_ok_by_ep = {i: bool(r["correct"]) for i, r in enumerate(train_rows)}
        ret_ids = [nid for r in dev_rows for nid in r["retrieved_ids"]]
        if ret_ids:
            n_skill = sum(1 for nid in ret_ids if node_map[nid]["type"] == "skill")
            n_fail = sum(1 for nid in ret_ids if not tr_ok_by_ep.get(int(node_map[nid]["created_ep"]), True))
            dev_skill_pct = round(100.0 * n_skill / len(ret_ids), 1)
            dev_from_fail_pct = round(100.0 * n_fail / len(ret_ids), 1)

    return {
        "arm": label,
        "n_dev": n,
        "tgc_hits": tgc_hits,
        "tgc_pct": round(100.0 * tgc_hits / n, 2),
        "n_scenarios": n_sc,
        "sgc_hits": sgc_hits,
        "sgc_pct": round(100.0 * sgc_hits / n_sc, 2),
        "dev_steps": round(dev_steps, 2),
        "train_n": train_n,
        "train_tgc_hits": train_tgc_hits,
        "train_calls_ep": round(train_calls_ep, 2),
        "dev_calls_ep": round(dev_calls, 2),
        "dev_mtok": round(dev_tokens / 1e6, 2),
        "active_nodes": active_nodes,
        "quar_total": quar_total,
        "quar_fk": quar_fk,
        "quar_idle": quar_idle,
        "dev_skill_pct": dev_skill_pct,
        "dev_from_fail_pct": dev_from_fail_pct,
        "dev_empty_steps": empty_steps,
        "train_empty_steps": train_empty,
        "err_count": err_count,
        "dev_updates": 0,
    }


def collect(
    root: Path,
    compare_tage_run: str = DEFAULT_COMPARE_TAGE_RUN,
) -> tuple[dict[str, Any], str]:
    ignore_keys = {
        "worker",
        "arm",
        "kind",
        "use_memory",
        "has_train",
        "openloop",
        "noprune",
        "tage_mode",
        "split",
        "train_config_sha256",
        "train_log_sha256",
        "train_state_sha256",
    }
    common: dict[str, Any] | None = None
    arms: list[dict[str, Any]] = []
    dev_rows_by_arm: dict[str, list[dict[str, Any]]] = {}

    for wk, spec in BASELINE_WORKERS.items():
        folder = root / wk
        base_cfg = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
        require(base_cfg["worker"] == wk and base_cfg["kind"] == spec["kind"], f"{wk}: config mismatch")
        phases = c8.train_dev_tasks(
            aw._select_aw_task_ids("train"),
            aw._select_aw_task_ids("dev"),
            base_cfg["transport"] == "mock",
        )
        train_rows: list[dict[str, Any]] | None = None
        store: SimpleNamespace | None = None
        ledger: aw.TageLedger | None = None
        if spec["has_train"]:
            train_rows = aw.load_existing_rows(folder / "train" / f"{wk}__r1.jsonl")
        dev_cfg = _build_dev_config(folder, base_cfg, phases, train_rows)
        frozen = folder / "frozen_dev"
        saved_dev_cfg = json.loads((frozen / "run_config.json").read_text(encoding="utf-8"))
        require(saved_dev_cfg == dev_cfg, f"{wk}: frozen_dev config mismatch")
        shared = {k: v for k, v in dev_cfg.items() if k not in ignore_keys}
        if common is None:
            common = shared
        require(shared == common, f"{wk}: unequal shared settings vs peers")

        dev_rows = aw.load_existing_rows(frozen / f"{wk}__r1.jsonl")
        require(len(dev_rows) == len(phases["dev"]), f"{wk}: incomplete frozen dev")
        offset = len(phases["train"]) if spec["has_train"] else 0
        check_frozen_dev_rows(dev_rows, dev_cfg, phases["dev"], offset)
        if spec["has_train"]:
            store, ledger = read_memory(folder / "train", dev_cfg["train_state_sha256"], offset)
            for r in dev_rows:
                q = np.asarray(r["actor_query_vector"], dtype=np.float32)
                retrieval, nodes = aw._retrieve_active(store, ledger, q, wk, r["task_id"], r["task_idx"], dev_cfg["top_k"])
                require(
                    [n["id"] for n in nodes] == r["retrieved_ids"]
                    and r["memory_injected"] == bool(retrieval.formatted_memory)
                    and r["tage_n_anchors"] == len(ledger.anchor_rewards),
                    f"{wk}: retrieval replay mismatch on {r['task_id']}",
                )
        entry = _summarize_arm_rows(wk, dev_rows, train_rows, store, ledger)
        entry["train_state_sha256"] = dev_cfg["train_state_sha256"]
        arms.append(entry)
        dev_rows_by_arm[wk] = dev_rows

    assert common is not None
    contrasts: list[dict[str, Any]] = []
    ref_arm: dict[str, Any] | None = None
    if common["transport"] != "mock" and compare_tage_run:
        tage_dir = aw.RUNS_ROOT / compare_tage_run / "v7_aw_c8_000"
        tage_dev_log = tage_dir / "frozen_dev" / "v7_aw_c8_000__r1.jsonl"
        tage_tr_log = tage_dir / "train" / "v7_aw_c8_000__r1.jsonl"
        if tage_dev_log.is_file() and tage_tr_log.is_file():
            t_dev_rows = aw.load_existing_rows(tage_dev_log)
            t_tr_rows = aw.load_existing_rows(tage_tr_log)
            t_cfg = json.loads((tage_dir / "frozen_dev" / "run_config.json").read_text(encoding="utf-8"))
            if len(t_dev_rows) == 57 and [r["task_id"] for r in t_dev_rows] == [r["task_id"] for r in dev_rows_by_arm["v7_aw_fb_base"]]:
                t_store, t_ledger = read_memory(tage_dir / "train", t_cfg["train_state_sha256"], len(t_tr_rows))
                ref_arm = _summarize_arm_rows("v7_aw_c8_000 (ref)", t_dev_rows, t_tr_rows, t_store, t_ledger)
                ref_arm["train_state_sha256"] = t_cfg["train_state_sha256"]
                t_hits = [int(r["correct"]) for r in t_dev_rows]
                for wk in BASELINE_WORKERS:
                    b_rows = dev_rows_by_arm[wk]
                    b_hits = [int(r["correct"]) for r in b_rows]
                    wins, losses, pval = _exact_mcnemar(t_hits, b_hits)
                    lo, hi = _loso_delta_range(t_dev_rows, b_rows)
                    contrasts.append({
                        "reference": "v7_aw_c8_000",
                        "baseline": wk,
                        "delta_pp": round(100.0 * (sum(t_hits) - sum(b_hits)) / len(t_hits), 2),
                        "wins": wins,
                        "losses": losses,
                        "mcnemar_p": round(pval, 6),
                        "scenario_wtl": _scenario_wl(t_dev_rows, b_rows),
                        "loso_delta_range_pp": [lo, hi],
                    })

    all_rows = arms + ([ref_arm] if ref_arm is not None else [])
    lines = [
        f"# AppWorld Frozen Dev Mechanistic Baselines (`{root.name}`)",
        "",
        "| Arm | Train TGC | Frozen Dev TGC (SR) | SGC | `#Steps` | `#Calls (tr/dv)` | `dev_Mtok` | `active` | `quar (fk/idle)` | `dev_skill%` | `from_fail%` | `emp (tr/dv)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in all_rows:
        tr_str = f"{a['train_tgc_hits']}/{a['train_n']}" if a["train_n"] else "0/0"
        sk_str = f"{a['dev_skill_pct']:.1f}%" if a["dev_skill_pct"] is not None else "-"
        ff_str = f"{a['dev_from_fail_pct']:.1f}%" if a["dev_from_fail_pct"] is not None else "-"
        q_str = f"{a['quar_total']} ({a['quar_fk']}/{a['quar_idle']})" if a["train_n"] else "-"
        act_str = str(a["active_nodes"]) if a["train_n"] else "-"
        lines.append(
            f"| `{a['arm']}` | {tr_str} | **{a['tgc_hits']}/{a['n_dev']} ({a['tgc_pct']:.2f}%)** "
            f"| {a['sgc_hits']}/{a['n_scenarios']} ({a['sgc_pct']:.2f}%) | {a['dev_steps']:.2f} "
            f"| {a['train_calls_ep']:.1f}/{a['dev_calls_ep']:.1f} | {a['dev_mtok']:.2f} "
            f"| {act_str} | {q_str} | {sk_str} | {ff_str} | {a['train_empty_steps']}/{a['dev_empty_steps']} |"
        )

    if contrasts:
        lines.extend([
            "",
            f"## Paired Contrasts vs `{compare_tage_run}/v7_aw_c8_000` (Read-Only Reference)",
            "",
            "| Baseline | Δpp (`TAGE0 − Base`) | `+/−` | exact McNemar p | Scenario W/T/L | LOSO Δpp range |",
            "|---|---:|---|---:|---|---|",
        ])
        for c in contrasts:
            lo, hi = c["loso_delta_range_pp"]
            lines.append(
                f"| `{c['baseline']}` | {c['delta_pp']:+.2f} | +{c['wins']}/−{c['losses']} "
                f"| {c['mcnemar_p']:.6f} | {c['scenario_wtl']} | [{lo:+.2f}, {hi:+.2f}] |"
            )

    report = {
        "run_tag": root.name,
        "compare_tage_run": compare_tage_run if ref_arm is not None else None,
        "config": common,
        "arms": arms,
        "reference_tage_000": ref_arm,
        "contrasts": contrasts,
    }
    return report, "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--compare-tage-run", default=DEFAULT_COMPARE_TAGE_RUN)
    parser.add_argument("--worker", choices=tuple(BASELINE_WORKERS))
    parser.add_argument("--split", choices=("train_dev", "dev"), default="train_dev")
    parser.add_argument("--transport", choices=("stdio", "mock", "direct"), default="stdio")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=c8.AW_MAX_TOKENS)
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--repeats", type=int, choices=(1,), default=1)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    require(bool(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.run_tag)), "Invalid tag")
    root = aw.RUNS_ROOT / args.run_tag
    if args.summarize_only:
        report, md = collect(root, compare_tage_run=args.compare_tage_run)
        if report["config"]["transport"] != "mock":
            json_path = root / "v7_aw_frozen_baselines_summary.json"
            md_path = root / "v7_aw_frozen_baselines_summary.md"
            tmp_j = json_path.with_suffix(".json.tmp")
            tmp_j.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            tmp_j.replace(json_path)
            tmp_m = md_path.with_suffix(".md.tmp")
            tmp_m.write_text(md, encoding="utf-8")
            tmp_m.replace(md_path)
            print(md, flush=True)
        else:
            print("Frozen baselines checks passed with mock transport", flush=True)
        return

    if args.worker is None:
        parser.error("--worker is required unless --summarize-only is set")
    if args.transport == "mock" and not args.model:
        args.model = "mock-appworld"

    spec = BASELINE_WORKERS[args.worker]
    phases = c8.train_dev_tasks(
        aw._select_aw_task_ids("train"),
        aw._select_aw_task_ids("dev"),
        args.transport == "mock",
    )
    folder = root / args.worker
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".worker.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.split == "train_dev":
            base_cfg = _build_worker_config(args, spec, phases)
            aw._check_run_config(folder, base_cfg, any(p.name != ".worker.lock" for p in folder.iterdir()))
        else:
            cfg_path = folder / "run_config.json"
            require(cfg_path.is_file(), f"{args.worker}: missing run_config.json for --split dev")
            base_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            expected_cfg = _build_worker_config(args, spec, phases)
            for key in (
                "worker", "kind", "model", "embed_model", "max_steps", "max_tokens",
                "overhead_max_tokens", "temperature", "disable_thinking", "world_seed",
                "top_k", "dedup_threshold", "max_stage2_steps", "transport", "tage_mode",
                "c8_diff_threshold", "phase_counts", "phase_order_sha256", "source_sha256",
            ):
                require(base_cfg.get(key) == expected_cfg[key], f"{args.worker}: changed {key} since train")
        transport = aw.make_tage_transport(args, bench="appworld")
        try:
            train_rows: list[dict[str, Any]] | None = None
            if spec["has_train"]:
                train_dir = folder / "train"
                if args.split == "train_dev":
                    train_rows = _run_train_phase(args, spec, base_cfg, train_dir, phases["train"], transport)
                else:
                    train_rows = aw.load_existing_rows(train_dir / f"{args.worker}__r1.jsonl")
                    require(
                        len(train_rows) == len(phases["train"]),
                        f"{args.worker}: incomplete train history ({len(train_rows)}/{len(phases['train'])})",
                    )
                    c8.check_phase(train_dir, base_cfg, phases["train"], train_rows, 0)
            _run_frozen_dev_phase(args, folder, base_cfg, phases, train_rows, transport)
        finally:
            if hasattr(transport, "close"):
                transport.close()
    print(f"[{args.worker}] DONE -> {folder}", flush=True)


if __name__ == "__main__":
    main()
