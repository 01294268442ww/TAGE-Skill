#!/usr/bin/env python3
"""P0-2 Stage 3: Strictly controlled frozen-retrieval dev evaluation (G1 Executable / G2 Verification / G0 Verify).

Guarantees:
  - Mounts v7_aw_fb_mode_b/train/ read-only (vecs.flags.writeable=False + SHA-256 verified before & after EVERY episode).
  - Reuses saved actor_query_vector from frozen_dev/v7_aw_fb_mode_b__r1.jsonl (0 re-embedding, 0 re-ranking).
  - Asserts exact Top-8 retrieval IDs, order, and original memory_chars match G0 on every task.
  - Saves FULL untruncated code and output[:2000] in action_events for full-trace verification metrics.
  - Writes smoke runs strictly inside <run_dir>/smoke/ so formal eval_*.jsonl stay clean in exact 57-task order.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("APPWORLD_ROOT", "/root/ww/appworld_data")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

sys.path.insert(0, "/root/ww/skill_evolution")
sys.path.insert(0, "/root/ww/hyperskill_probes")
sys.path.insert(0, "/root/ww/HyperSkill")

import appworld_c8 as c8
import run_v7_appworld as aw
import run_v7_frozen_baselines as fb
from causal_retriever import RetrievalResult, _format_memory
from p02_aw_core import classify_outcome, format_overridden_memory
from run_probe import append_jsonl
from run_v5_alf_online import load_existing_rows
from tage_core import make_tage_transport

RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")
DEFAULT_SRC_MODE_B_DIR = str(
    RUNS_ROOT / "colab_v7_aw_frozen_baselines_20261220_r1" / "v7_aw_fb_mode_b"
)
EXPECTED_TRAIN_SHA256 = "4f377f3fefcca38bd7783c9d095e3ec617288ee7c1f88ac350e57a1fccd1fe10"

WORKER_SPEC: dict[str, tuple[str, str | None, str]] = {
    "p02_g0_verify": ("g0_verify", None, "eval_g0_verify.jsonl"),
    "p02_g1_executable": ("executable", "executable_memory_map.json", "eval_executable.jsonl"),
    "p02_g2_verification": ("verification", "verification_memory_map.json", "eval_verification.jsonl"),
}


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _select_smoke_rows(g0_rows: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    ok_rows = [r for r in g0_rows if classify_outcome(r) == "correct"]
    ws_rows = [r for r in g0_rows if classify_outcome(r) == "wrong_submit"]
    un_rows = [r for r in g0_rows if classify_outcome(r) == "unsubmitted"]
    picked: list[dict[str, Any]] = []
    for bucket, n in ((ok_rows, 1), (ws_rows, 1), (un_rows, 2)):
        picked.extend(bucket[:n])
    if len(picked) < k:
        seen = {r["task_id"] for r in picked}
        picked.extend(r for r in g0_rows if r["task_id"] not in seen)
    return picked[:k]


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-2 Stage 3 frozen-retrieval dev evaluator")
    parser.add_argument("--worker", required=True, choices=tuple(WORKER_SPEC))
    parser.add_argument("--src-mode-b-dir", default=DEFAULT_SRC_MODE_B_DIR)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--smoke-tasks", type=int, default=0, help="If >0, run diverse subset under smoke/")
    parser.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()

    arm_name, map_file, out_filename = WORKER_SPEC[args.worker]
    run_dir = RUNS_ROOT / args.run_tag
    if args.smoke_tasks > 0:
        out_dir = run_dir / "smoke"
    else:
        if args.worker == "p02_g0_verify":
            parser.error("p02_g0_verify is reserved for --smoke-tasks > 0 verification")
        out_dir = run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / f".{args.worker}.lock"
    lock_file = lock_path.open("a")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    src_dir = Path(args.src_mode_b_dir)
    train_dir = src_dir / "train"
    dev_log = src_dir / "frozen_dev" / "v7_aw_fb_mode_b__r1.jsonl"
    g0_rows = [json.loads(l) for l in dev_log.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(g0_rows) != 57:
        raise RuntimeError(f"Expected 57 G0 frozen dev rows, got {len(g0_rows)}")

    store, ledger = fb.read_memory(train_dir, EXPECTED_TRAIN_SHA256, 90)

    if map_file is None:
        override_map: dict[str, str] = {}
    else:
        payload = json.loads((run_dir / map_file).read_text(encoding="utf-8"))
        override_map = {str(k): str(v) for k, v in (payload.get("override_map") or {}).items()}
    override_sha = _sha256_json(override_map)

    target_rows = _select_smoke_rows(g0_rows, args.smoke_tasks) if args.smoke_tasks > 0 else list(g0_rows)
    ep_max_steps = min(args.max_steps, 3) if args.transport == "mock" else args.max_steps
    log_path = out_dir / out_filename
    existing = load_existing_rows(log_path)

    if [r["task_id"] for r in existing] != [r["task_id"] for r in target_rows[: len(existing)]]:
        raise RuntimeError(f"{args.worker}: resume task order mismatch in {log_path}")
    if existing:
        for r in existing:
            if r.get("override_sha256") != override_sha:
                raise RuntimeError(f"{args.worker}: resume override_sha256 mismatch!")
            if r.get("max_steps") != ep_max_steps or r.get("max_tokens") != args.max_tokens:
                raise RuntimeError(f"{args.worker}: resume budget mismatch!")

    if len(existing) >= len(target_rows):
        print(f"[{args.worker}] already complete ({len(existing)}/{len(target_rows)}) -> {log_path}", flush=True)
        return

    if args.transport == "mock" and not args.model:
        args.model = "mock-appworld"
    transport = make_tage_transport(args, bench="appworld")
    world_root = out_dir / f"aw_worlds_{args.worker}"

    print(
        f"[{args.worker}] arm={arm_name} tasks={len(target_rows)} resume={len(existing)} "
        f"override_keys={len(override_map)} override_sha={override_sha[:12]} "
        f"max_steps={ep_max_steps} max_tokens={args.max_tokens} temp={args.temperature} "
        f"smoke={args.smoke_tasks > 0} out={log_path}",
        flush=True,
    )

    try:
        for i in range(len(existing), len(target_rows)):
            g0 = target_rows[i]
            tid = str(g0["task_id"])
            pos = int(g0["task_idx"])
            qvec = np.asarray(g0["actor_query_vector"], dtype=np.float32)

            # Re-check read-only training snapshot before every episode.
            pre_sha = c8.state_hash(train_dir)
            if pre_sha != EXPECTED_TRAIN_SHA256:
                raise RuntimeError(f"Train snapshot mutated before {tid}: {pre_sha}")

            ret_orig, orig_nodes = aw._retrieve_active(
                store, ledger, qvec, args.worker, tid, pos, top_k=args.top_k
            )
            orig_ids = [str(n["id"]) for n in orig_nodes]
            if orig_ids != list(g0["retrieved_ids"]):
                raise RuntimeError(f"Retrieval ID mismatch on {tid}: {orig_ids} != {g0['retrieved_ids']}")
            if len(ret_orig.formatted_memory) != int(g0["memory_chars"]):
                raise RuntimeError(
                    f"Original memory_chars mismatch on {tid}: {len(ret_orig.formatted_memory)} != {g0['memory_chars']}"
                )

            formatted_mem, out_ids, mod_ids = format_overridden_memory(
                orig_nodes, override_map, format_fn=_format_memory
            )
            if out_ids != orig_ids:
                raise RuntimeError(f"Override changed ID order on {tid}: {out_ids} != {orig_ids}")

            new_debug = dict(ret_orig.debug)
            new_debug["memory_chars"] = len(formatted_mem)
            new_debug["orig_memory_chars"] = int(g0["memory_chars"])
            new_debug["modified_ids_in_top8"] = mod_ids
            retrieval = RetrievalResult(
                arm=args.worker,
                task_id=tid,
                task_idx=pos,
                formatted_memory=formatted_mem,
                inject_mode="step0",
                debug=new_debug,
            )

            row, _ = aw._run_aw_episode(
                tid, pos, retrieval, transport, ep_max_steps, args.run_tag, args.worker, world_root
            )
            if row["status"] == "error" or row["error"]:
                raise RuntimeError(f"Episode error on {tid}: {row['error']}")

            post_sha = c8.state_hash(train_dir)
            if post_sha != EXPECTED_TRAIN_SHA256:
                raise RuntimeError(f"Train snapshot mutated after {tid}: {post_sha}")

            # Save FULL untruncated code + output[:2000] in action_events (do NOT call _compact_events).
            row.update(
                arm=arm_name,
                worker=args.worker,
                split="dev",
                split_idx=int(g0["split_idx"]),
                dev_policy="frozen_content_override",
                c8_diff_threshold=0.0,
                train_state_sha256=post_sha,
                override_sha256=override_sha,
                max_steps=ep_max_steps,
                max_tokens=args.max_tokens,
                embed_calls=0,
                retrieved_ids=out_ids,
                orig_memory_chars=int(g0["memory_chars"]),
                memory_chars=len(formatted_mem),
                modified_ids_in_top8=mod_ids,
                pair_cos_mean=ret_orig.debug.get("pair_cos_mean"),
                pair_cos_ge70=ret_orig.debug.get("pair_cos_ge70"),
                overhead_llm_calls=0,
                extract_llm_calls=0,
                tage_calls=0,
                tage_mode="frozen_override",
                tage_updates={},
                tage_anchor_added=False,
                tage_n_anchors=len(ledger.anchor_rewards),
                quarantined_id=None,
                quarantine_reason="",
                total_llm_calls=int(row["actor_llm_calls"]),
                total_tokens=int(row["actor_total_tokens"]),
            )
            append_jsonl(log_path, row)
            print(
                f"[{args.worker}] {i+1}/{len(target_rows)} {tid} ok={row['correct']} "
                f"sub={row['task_completed']} steps={row['steps']} mod={len(mod_ids)}/8 "
                f"mem={len(formatted_mem)}/{g0['memory_chars']}c g0_ok={g0['correct']}",
                flush=True,
            )
    finally:
        shutil.rmtree(world_root, ignore_errors=True)
        if hasattr(transport, "close"):
            transport.close()
    print(f"[{args.worker}] DONE -> {log_path}", flush=True)


if __name__ == "__main__":
    main()
