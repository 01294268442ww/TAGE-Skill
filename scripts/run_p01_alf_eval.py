#!/usr/bin/env python3
"""P0-1 Stage 3: Strictly controlled frozen-retrieval evaluation (G0 / G1 / G2).

Locks the exact Exp 3B Mode B S6 snapshot read-only (writeable=False + SHA-256
checked before/after every episode), reproduces exact Top-8 retrieval IDs and order,
and applies a read-only content-only override right before formatting memory text.
Never recomputes embeddings, never re-ranks, never updates u/ledger/store.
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
from typing import Any

import numpy as np

from causal_retriever import CausalHyperSkillRetriever, DEFAULT_RUN_DIR, RetrievalResult, _format_memory
from p01_alf_evidence_core import apply_content_override
from run_probe import append_jsonl, run_probe_episode
from run_v5_alf_online import ALF_M12_QUERY_CACHE, ALF_Q3_CACHE, OnlineFlatStore, _l2_normalize, load_existing_rows
from run_v6_p1_alf import _retrieve_active
from run_v6_p2_exp3b import state_hash
from tage_core import TageLedger, make_tage_transport

DEFAULT_SRC_DIR = "/root/ww/hyperskill_probes/runs/colab_v6_p2_exp3b_20261221_r1/exp3b_mode_b"
RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")
EXPECTED_STATE_SHA = "42493792b1b90b1d873a1c8a182b93078c76448b8d00d34944711dacc4da9539"
EXPECTED_SPLIT_SHA = "44d79f6a4aa448cebd2b82ed7d8098e07838ea7050a67267ca798486d66cab14"

P01_EVAL_WORKERS: dict[str, str] = {
    "p01_g0_verify": "none",
    "p01_g1_placebo": "g1",
    "p01_g2_evidence": "g2",
}


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-1 frozen-retrieval evaluation runner (G0/G1/G2)")
    parser.add_argument("--worker", required=True, choices=tuple(P01_EVAL_WORKERS.keys()))
    parser.add_argument("--src-exp3b-dir", default=DEFAULT_SRC_DIR)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--limit-tasks", type=int, default=0, help="Optional cap for smoke test (0 = all 36)")
    parser.add_argument("--smoke-heat-first", action="store_true", help="Put heat tasks first when --limit-tasks > 0")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--q3-cache", default=str(ALF_Q3_CACHE))
    parser.add_argument("--m12-query-cache", default=str(ALF_M12_QUERY_CACHE))
    args = parser.parse_args()

    mode_key = P01_EVAL_WORKERS[args.worker]
    src_dir = Path(args.src_exp3b_dir)
    run_root = RUNS_ROOT / args.run_tag
    out_dir = run_root / args.worker
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (out_dir / ".worker.lock").open("a")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    pre_sha = state_hash(src_dir, "tage")
    if pre_sha != EXPECTED_STATE_SHA:
        raise RuntimeError(f"Source snapshot SHA mismatch: expected={EXPECTED_STATE_SHA} got={pre_sha}")

    manifest = json.loads((src_dir / "split_manifest.json").read_text(encoding="utf-8"))
    if manifest["split_sha256"] != EXPECTED_SPLIT_SHA:
        raise RuntimeError(f"Source split SHA mismatch: {manifest['split_sha256']}")

    override_map: dict[str, str] = {}
    if mode_key == "g1":
        override_map = json.loads((run_root / "override_map_g1.json").read_text(encoding="utf-8"))
    elif mode_key == "g2":
        override_map = json.loads((run_root / "override_map_g2.json").read_text(encoding="utf-8"))
    override_sha = _sha256_json(override_map)

    g0_rows = [json.loads(l) for l in (src_dir / "eval_after_stage6__exp3b_mode_b.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(g0_rows) != 36:
        raise RuntimeError(f"Expected 36 G0 reference eval rows, got {len(g0_rows)}")
    if args.smoke_heat_first and args.limit_tasks > 0:
        heat_rows = [r for r in g0_rows if r["eval_family"] == "pick_heat_then_place_in_recep"]
        other_rows = [r for r in g0_rows if r["eval_family"] != "pick_heat_then_place_in_recep"]
        ordered_refs = heat_rows[:2] + other_rows[:2] + heat_rows[2:] + other_rows[2:]
    else:
        ordered_refs = list(g0_rows)
    if args.limit_tasks > 0:
        ordered_refs = ordered_refs[: args.limit_tasks]

    base_ret = CausalHyperSkillRetriever(run_dir=DEFAULT_RUN_DIR)
    raw_tasks = {str(t["task_id"]): t for t in base_ret.select_tasks("full134")}
    m12_q_texts = [str(x) for x in np.load(args.m12_query_cache, allow_pickle=False)["texts"].tolist()]
    q3_q_vecs = _l2_normalize(np.asarray(np.load(args.q3_cache, allow_pickle=False)["q_vecs"], dtype=np.float32))

    # Load frozen store & ledger strictly read-only
    flat_store = OnlineFlatStore(
        src_dir / "flat_store",
        embed_fn=lambda _texts: (_ for _ in ()).throw(AssertionError("Embedding calls forbidden during frozen eval!")),
        dedup_threshold=0.90,
        top_k=args.top_k,
    )
    if flat_store.vecs.size > 0:
        flat_store.vecs.flags.writeable = False
    ledger = TageLedger.load(src_dir / "tage_ledger.json")

    ep_max_steps = min(args.max_steps, 4) if args.transport == "mock" else args.max_steps
    transport = make_tage_transport(args, bench="alfworld")
    log_path = out_dir / f"{args.worker}__r1.jsonl"
    existing = load_existing_rows(log_path)
    if [r["task_id"] for r in existing] != [r["task_id"] for r in ordered_refs[: len(existing)]]:
        raise RuntimeError(f"{args.worker}: resume task order mismatch in {log_path}")
    if existing and any(r.get("override_sha256") != override_sha for r in existing):
        raise RuntimeError(f"{args.worker}: resume override_sha256 mismatch!")

    print(
        f"[{args.worker}] arm={mode_key} tasks={len(ordered_refs)} resume={len(existing)} "
        f"override_keys={len(override_map)} override_sha={override_sha[:12]} "
        f"max_steps={ep_max_steps} max_tokens={args.max_tokens} temp={args.temperature}",
        flush=True,
    )

    try:
        for i in range(len(existing), len(ordered_refs)):
            ref_row = ordered_refs[i]
            tid = str(ref_row["task_id"])
            te = raw_tasks[tid]
            tidx = int(te["task_idx"])
            q = str(te.get("instruction") or "").strip()
            if tidx >= len(m12_q_texts) or m12_q_texts[tidx].strip() != q:
                raise RuntimeError(f"Q3 query cache mismatch on {tid}")

            base_res, chosen_nodes, _ = _retrieve_active(
                flat_store, ledger.is_active, q3_q_vecs[tidx], args.worker, tid, tidx, top_k=args.top_k
            )
            orig_sk_ids = [x["id"] for x in base_res.debug["skills_meta"]]
            orig_mk_ids = [x["id"] for x in base_res.debug["mistakes_meta"]]
            ref_sk_ids = [x["id"] for x in ref_row["retrieval_debug"]["skills_meta"]]
            ref_mk_ids = [x["id"] for x in ref_row["retrieval_debug"]["mistakes_meta"]]
            if orig_sk_ids != ref_sk_ids or orig_mk_ids != ref_mk_ids:
                raise RuntimeError(
                    f"Retrieval ID/order mismatch vs G0 on {tid}: "
                    f"got={orig_sk_ids+orig_mk_ids} expected={ref_sk_ids+ref_mk_ids}"
                )

            chosen_sk = [n for n in chosen_nodes if n.get("type") == "skill"]
            chosen_mk = [n for n in chosen_nodes if n.get("type") == "mistake"]
            ov_sk, ov_mk, ov_ids, ov_pos = apply_content_override(chosen_sk, chosen_mk, override_map)
            fmt_mem = _format_memory([], ov_sk, ov_mk)

            # Double-check ID & order preserved identically after override
            if [n["id"] for n in ov_sk] != orig_sk_ids or [n["id"] for n in ov_mk] != orig_mk_ids:
                raise AssertionError(f"Override mutated ID/order on {tid}!")

            if not override_map and len(fmt_mem) != int(ref_row["retrieval_debug"]["memory_chars"]):
                raise AssertionError(
                    f"Unmodified memory_chars mismatch on {tid}: {len(fmt_mem)} vs {ref_row['retrieval_debug']['memory_chars']}"
                )

            debug_copy = dict(base_res.debug)
            debug_copy["memory_chars_orig"] = int(ref_row["retrieval_debug"]["memory_chars"])
            debug_copy["memory_chars"] = len(fmt_mem)
            debug_copy["override_mode"] = mode_key
            debug_copy["overridden_ids"] = ov_ids
            debug_copy["overridden_positions"] = ov_pos
            retrieval = RetrievalResult(
                arm=args.worker,
                task_id=tid,
                task_idx=tidx,
                formatted_memory=fmt_mem,
                debug=debug_copy,
                inject_mode="step0",
            )

            row = run_probe_episode(te, retrieval, transport, ep_max_steps, repeat_idx=1)
            if row["status"] == "error":
                raise RuntimeError(f"Episode error on {tid}: {row['error']}")

            post_sha = state_hash(src_dir, "tage")
            if post_sha != pre_sha:
                raise RuntimeError(f"Source snapshot mutated during frozen eval on {tid}!")

            row.update(
                benchmark="p01_alf_evidence",
                override_mode=mode_key,
                override_sha256=override_sha,
                eval_family=str(te["family"]),
                split_sha256=EXPECTED_SPLIT_SHA,
                state_sha256=pre_sha,
                orig_skills_ids=orig_sk_ids,
                orig_mistakes_ids=orig_mk_ids,
                overridden_ids=ov_ids,
                overridden_positions=ov_pos,
                memory_chars_orig=int(ref_row["retrieval_debug"]["memory_chars"]),
                memory_chars_used=len(fmt_mem),
                max_steps=ep_max_steps,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                overhead_llm_calls=0,
                total_llm_calls=int(row["actor_llm_calls"]),
                total_tokens=int(row["actor_total_tokens"]),
            )
            append_jsonl(log_path, row)
            if i == 0 or (i + 1) % 6 == 0 or (i + 1) == len(ordered_refs):
                print(
                    f"[{args.worker}] {i+1}/{len(ordered_refs)} {tid} ({te['family'][:10]}) "
                    f"ok={row['correct']} steps={row['steps']} ov={len(ov_ids)} mem={len(fmt_mem)}c",
                    flush=True,
                )
    finally:
        if hasattr(transport, "close"):
            transport.close()
        lock_file.close()
    print(f"[{args.worker}] DONE -> {log_path}", flush=True)


if __name__ == "__main__":
    main()
