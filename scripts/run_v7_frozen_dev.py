#!/usr/bin/env python3
"""Evaluate AppWorld dev against fixed, per-threshold TAGE training checkpoints."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

import appworld_c8 as c8
import run_v7_appworld as aw


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(worker_dir, wk):
    cfg_path = worker_dir / "run_config.json"
    train_cfg = json.loads(cfg_path.read_text())
    require(train_cfg["worker"] == train_cfg["arm"] == wk and train_cfg["split"] == "train_dev"
            and train_cfg["c8_diff_threshold"] == c8.C8_WORKERS[wk] and train_cfg["tage_mode"] == "logprob",
            f"{wk}: unexpected training configuration")
    for name, sha in train_cfg["source_sha256"].items():
        require(digest(Path(aw.__file__).with_name(name)) == sha, f"{wk}: changed training source {name}")
    phases = c8.train_dev_tasks(aw._select_aw_task_ids("train"), aw._select_aw_task_ids("dev"),
                                train_cfg["transport"] == "mock")
    for part, ids in phases.items():
        require(train_cfg["phase_order_sha256"][part] == c8.order_hash(ids) and
                train_cfg["phase_counts"][part] == len(ids), f"{wk}: changed {part} order")
    train = worker_dir / "train"
    log = train / f"{wk}__r1.jsonl"
    rows = aw.load_existing_rows(log)
    n = len(phases["train"])
    require(len(rows) == n, f"{wk}: incomplete train history ({len(rows)}/{n})")
    c8.check_phase(train, train_cfg, phases["train"], rows, 0)
    require(not rows[0]["memory_injected"] and rows[0]["tage_r_ref"] == .5, f"{wk}: initial store not empty")
    for i, row in enumerate(rows):
        require(row["tage_anchor_added"] == (i < 5 or row["tage_diff_steps"] / row["steps"] <= c8.C8_WORKERS[wk])
                and row["model"] == train_cfg["model"] and row["tage_mode"] == "vllm_prompt_logprobs",
                f"{wk}: invalid train row {i}")
    old = worker_dir / "dev"
    if old.exists():
        require({p.name for p in old.iterdir()} == {"handoff.json"}, f"{wk}: unexpected online dev output")
        plan = json.loads((old / "handoff.json").read_text())
        require(plan["worker"] == wk and plan["dev_policy"] == "frozen"
                and plan["train_config_sha256"] == digest(cfg_path), f"{wk}: inconsistent dev policy")
    dev_cfg = dict(train_cfg, split="dev", n_tasks=len(phases["dev"]), order_sha256=c8.order_hash(phases["dev"]),
                   dev_policy="frozen", train_config_sha256=digest(cfg_path), train_log_sha256=digest(log),
                   train_state_sha256=c8.state_hash(train), frozen_runner_sha256=digest(Path(__file__)))
    return dev_cfg, phases["dev"], rows


def read_memory(train, cfg):
    # Each task gets a fresh read. Neither the retriever nor the actor receives a writable store.
    require(c8.state_hash(train) == cfg["train_state_sha256"], "Training state changed")
    ledger = aw.TageLedger.load(train / "tage_ledger.json")
    meta = json.loads((train / "flat_store/flat_store.json").read_text())
    with np.load(train / "flat_store/flat_vecs.npz", allow_pickle=False) as f:
        vectors = f["vecs"]
    from types import SimpleNamespace
    vectors.flags.writeable = False
    require(meta["episode_count"] == ledger.episode_count == cfg["phase_counts"]["train"] and
            ledger.c8_diff_threshold == cfg["c8_diff_threshold"] and len(meta["nodes"]) == len(vectors)
            and {x["id"] for x in meta["nodes"]} == set(ledger.entries), "Inconsistent frozen memory")
    return SimpleNamespace(nodes=meta["nodes"], vecs=vectors), ledger


def check_rows(rows, cfg, ids):
    require([r["task_id"] for r in rows] == ids[:len(rows)], "Missing, repeated or reordered dev task")
    for i, r in enumerate(rows):
        require(r["arm"] == cfg["worker"] and r["split"] == "dev" and r["split_idx"] == i
                and r["task_idx"] == cfg["phase_counts"]["train"] + i and r["status"] == "success"
                and not r["error"] and r["model"] == cfg["model"] and r["max_steps"] == cfg["max_steps"]
                and r["max_tokens"] == cfg["max_tokens"] and r["c8_diff_threshold"] == cfg["c8_diff_threshold"]
                and r["dev_policy"] == "frozen" and r["train_state_sha256"] == cfg["train_state_sha256"]
                and r["correct"] == (r["fail_count"] == 0) and r["pass_count"] + r["fail_count"] > 0
                and 0 < r["steps"] == len(r["action_events"]) == r["actor_llm_calls"] == r["total_llm_calls"] <= cfg["max_steps"]
                and r["total_tokens"] == r["actor_input_tokens"] + r["actor_output_tokens"]
                and r["embed_calls"] == 1 and r["overhead_llm_calls"] == r["extract_llm_calls"] == r["tage_calls"] == 0
                and not r["tage_updates"] and not r["tage_anchor_added"] and not r["quarantined_id"],
                f"{cfg['worker']}: invalid dev row {i}")


def evaluate(args, folder):
    wk = args.worker
    cfg, ids, train_rows = checkpoint(folder, wk)
    for key in ("model", "embed_model", "transport", "max_tokens", "max_steps", "temperature",
                "disable_thinking", "overhead_max_tokens", "c8_diff_threshold", "top_k"):
        require(cfg[key] == getattr(args, key), f"Changed {key} since training")
    frozen = folder / "frozen_dev"
    frozen.mkdir(exist_ok=True)
    aw._check_run_config(frozen, cfg, any(frozen.iterdir()))
    log = frozen / f"{wk}__r1.jsonl"
    rows = aw.load_existing_rows(log)
    check_rows(rows, cfg, ids)
    train = folder / "train"
    offset = len(train_rows)
    print(f"[{wk}] frozen dev resume={len(rows)} train={offset} anchors={train_rows[-1]['tage_n_anchors']}", flush=True)
    world = frozen / "aw_worlds"
    transport = aw.make_tage_transport(args, bench="appworld")
    try:
        for i in range(len(rows), len(ids)):
            store, ledger = read_memory(train, cfg)
            tid = ids[i]
            pos = offset + i
            transport.reset_embed_counter()
            instruction = str(aw.Task.load(tid, load_ground_truth=False).instruction).strip()
            q = transport.embed_texts([instruction])[0]
            require(np.isfinite(q).all() and len(q) == store.vecs.shape[1], "Invalid dev embedding")
            retrieval, nodes = aw._retrieve_active(store, ledger, q, wk, tid, pos, cfg["top_k"])
            row, _ = aw._run_aw_episode(tid, pos, retrieval, transport, cfg["max_steps"], args.run_tag, wk, world)
            if row["error"] or row["status"] != "success":
                raise RuntimeError(f"Dev error {tid}: {row['error']}")
            # Record outcomes for scoring only. No extraction, scoring probes, ledger or store writes.
            row.update(split="dev", split_idx=i, dev_policy="frozen", c8_diff_threshold=c8.C8_WORKERS[wk],
                       train_state_sha256=cfg["train_state_sha256"], max_tokens=cfg["max_tokens"],
                       max_steps=cfg["max_steps"], embed_calls=transport.embed_calls,
                       actor_query_vector=q.tolist(), retrieved_ids=[n["id"] for n in nodes],
                       total_llm_calls=row["actor_llm_calls"], total_tokens=row["actor_total_tokens"],
                       overhead_llm_calls=0, extract_llm_calls=0, tage_calls=0, tage_updates={},
                       tage_anchor_added=False, tage_n_anchors=len(ledger.anchor_rewards), quarantined_id=None)
            row["action_events"] = [dict(step=a["step"], action_type=a["action_type"], code=a["code"][:800],
                                         invalid=a["invalid"], task_completed=a["task_completed"]) for a in row["action_events"]]
            rows.append(row)
            check_rows(rows, cfg, ids)
            require(c8.state_hash(train) == cfg["train_state_sha256"], "Unexpected train mutation")
            aw.append_jsonl(log, row)
            if i == 0 or (i+1) % 5 == 0 or i+1 == len(ids):
                print(f"[{wk}] dev {i+1}/{len(ids)} fixed=1 steps={row['steps']}", flush=True)
    finally:
        shutil.rmtree(world, ignore_errors=True)
        if hasattr(transport, "close"):
            transport.close()


def collect(root):
    common = None
    arms = []
    for wk, tau in c8.C8_WORKERS.items():
        folder = root / wk
        cfg, ids, train_rows = checkpoint(folder, wk)
        frozen = folder / "frozen_dev"
        require(json.loads((frozen / "run_config.json").read_text()) == cfg, f"{wk}: dev source mismatch")
        fixed = {k:v for k,v in cfg.items() if k not in
                 ("worker","arm","c8_diff_threshold","train_config_sha256","train_log_sha256","train_state_sha256")}
        if common is None:
            common = fixed
        require(fixed == common, "Unequal settings across thresholds")
        rows = aw.load_existing_rows(frozen / f"{wk}__r1.jsonl")
        require(len(rows) == len(ids), f"{wk}: incomplete frozen dev")
        check_rows(rows, cfg, ids)
        store, ledger = read_memory(folder / "train", cfg)
        goals = {}
        for r in rows:
            q = np.asarray(r["actor_query_vector"], dtype=np.float32)
            retrieval, nodes = aw._retrieve_active(store, ledger, q, wk, r["task_id"], r["task_idx"], cfg["top_k"])
            require([n["id"] for n in nodes] == r["retrieved_ids"] and
                    r["memory_injected"] == bool(retrieval.formatted_memory) and
                    r["tage_n_anchors"] == len(ledger.anchor_rewards), f"{wk}: changed memory")
            goals.setdefault(r["task_id"].rsplit("_",1)[0], []).append(r["correct"])
        require(all(len(g)==3 for g in goals.values()), f"{wk}: incomplete scenario")
        arms.append(dict(threshold=tau, n=len(rows), tgc_hits=sum(r["correct"] for r in rows),
                         sgc_hits=sum(all(g) for g in goals.values()), train_anchors=len(ledger.anchor_rewards),
                         train_nodes=len(store.nodes), train_quarantined=len(ledger.quarantine_log),
                         train_calls=sum(r["total_llm_calls"] for r in train_rows),
                         dev_calls=sum(r["total_llm_calls"] for r in rows), dev_tokens=sum(r["total_tokens"] for r in rows),
                         dev_updates=0, state_sha256=cfg["train_state_sha256"]))
    return dict(run_tag=root.name, config=common, arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--worker", choices=c8.C8_WORKERS)
    parser.add_argument("--split", choices=("train_dev", "dev"), default="dev")
    parser.add_argument("--transport", choices=("stdio","mock","direct"), default="stdio")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--repeats", type=int, choices=(1,), default=1)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tage-mode", choices=("logprob",), default="logprob")
    parser.add_argument("--c8-diff-threshold", type=c8.threshold)
    args = parser.parse_args()
    require(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.run_tag), "Invalid tag")
    root = aw.RUNS_ROOT / args.run_tag
    if args.summarize_only:
        report = collect(root)
        if report["config"]["transport"] != "mock":
            path = root / "v7_aw_c8_frozen_sensitivity.json"
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(report, indent=2)+"\n")
            tmp.replace(path)
            print([(a["threshold"], a["tgc_hits"], a["sgc_hits"]) for a in report["arms"]])
        else:
            print("Frozen dev checks passed with mock transport")
        return
    if args.worker is None or args.c8_diff_threshold != c8.C8_WORKERS[args.worker]:
        parser.error("A matching worker and threshold are required")
    if args.split == "train_dev":
        # Stop the legacy runner at the train boundary even for a brand-new run.
        stop = c8.C8_MOCK_TASKS if args.transport == "mock" else 90
        subprocess.run([sys.executable, "-Bu", aw.__file__, *sys.argv[1:], "--stop-after", str(stop)], check=True)
    if args.transport == "mock":
        args.max_steps = min(args.max_steps, 3)
        args.model = args.model or "mock-appworld"
    folder = root / args.worker
    with (folder / ".worker.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args, folder)


if __name__ == "__main__":
    main()
