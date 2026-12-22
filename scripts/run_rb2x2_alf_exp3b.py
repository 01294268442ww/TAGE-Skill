#!/usr/bin/env python3
"""Route B Minimal 2x2 Runner on ALFWorld Exp3B (G0 / G1 / G2 / G3).

Exact 2x2 matrix (all black-box Mode B, aligned Actor & Scorer max_tokens=128):
  - rb2x2_g0_orig  (G0): Original write + Original Mode B (C8=0, max_stage2_steps=1)
  - rb2x2_g1_write (G1): Evidence-Grounded Online Write + Original Mode B
  - rb2x2_g2_gov   (G2): Original write + Route B Simplified Verified Governance
  - rb2x2_g3_full  (G3): Evidence-Grounded Online Write + Route B Simplified Verified Governance

Default eval schedule: S4, S5, S6 (--eval-stages 4,5,6) to observe Heat forgetting at half eval cost;
all 6 train stages (98 episodes) always run sequentially. Tagged dev_exp3b_s456_exploratory.
Strictly ZERO modifications to run_v6_p2_exp3b.py, run_v5_alf_online.py, or tage_core.py.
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
import json
from typing import Any

import numpy as np

from causal_retriever import CausalHyperSkillRetriever, DEFAULT_RUN_DIR
from hyperskill.hypergraph_core import _md5
from probe_v6_tage_offline import _fmt_alf_prompt, _parse_alf_action, _reconstruct_alf_steps
from rb2x2_alf_core import (
    PROTOCOL_SCOPE_FULL6,
    PROTOCOL_SCOPE_S456,
    RouteBTageLedger,
    RouteBTageScorer,
    build_evidence_extraction_prompt,
    filter_extracted_items_by_evidence,
    parse_eval_stages,
    parse_evidence_extraction_json,
)
from run_probe import ZeroTokenBreakerError, append_jsonl, run_probe_episode
from run_v5_alf_online import (
    ALF_M12_QUERY_CACHE,
    ALF_Q3_CACHE,
    OnlineFlatStore,
    OverheadModelAdapter,
    _l2_normalize,
    load_existing_rows,
)
from run_v6_p2_exp3b import (
    EXP3B_STAGES,
    _get_query_vec,
    _retrieve_for_kind,
    _run_eval_phase,
    _set_store_writeable,
    build_exp3b_split,
)
from run_v6_p1_alf import _atomic_write_json
from tage_core import TageLedger, TageScorer, make_tage_transport

RB2X2_WORKERS: dict[str, dict[str, Any]] = {
    "rb2x2_g0_orig": {"arm": "rb2x2_g0_orig", "evidence_write": False, "simple_gov": False},
    "rb2x2_g1_write": {"arm": "rb2x2_g1_write", "evidence_write": True, "simple_gov": False},
    "rb2x2_g2_gov": {"arm": "rb2x2_g2_gov", "evidence_write": False, "simple_gov": True},
    "rb2x2_g3_full": {"arm": "rb2x2_g3_full", "evidence_write": True, "simple_gov": True},
}


class EvidenceGroundedOnlineFlatStore(OnlineFlatStore):
    """OnlineFlatStore subclass using deterministic step-evidence annotations + demotion guardrail."""

    def ingest(
        self,
        query: str,
        action_events: list[dict[str, Any]],
        is_correct: bool,
        score: float,
        step_count: int,
        task_id: str,
        task_idx: int,
        overhead_model: OverheadModelAdapter,
    ) -> dict[str, Any]:
        prompt, tev = build_evidence_extraction_prompt(query, action_events, is_correct, score)
        extraction_ok = False
        parsed: dict[str, Any] | None = None
        try:
            resp = overhead_model([{"role": "user", "content": [{"type": "text", "text": prompt}]}])
            parsed = parse_evidence_extraction_json(str(resp.content or ""))
            extraction_ok = parsed is not None
        except ZeroTokenBreakerError:
            raise
        except Exception:
            parsed = None
            extraction_ok = False

        added_sk = added_mk = dedup_hits = 0
        ev_stats = {
            "evidence_demoted_skills": 0,
            "evidence_dropped_empty": 0,
            "evidence_n_failed_src": len(tev["failed_step_ids"]),
            "evidence_n_recovery_src": len(tev.get("recovery_pairs") or []),
        }
        if parsed:
            cands, ev_stats = filter_extracted_items_by_evidence(
                parsed, tev, is_correct=bool(is_correct), id_fn=_md5
            )
            filtered = []
            for item in cands:
                if item["id"] in self.node_ids:
                    dedup_hits += 1
                    continue
                filtered.append(item)
            if filtered:
                cand_vecs = _l2_normalize(self.embed_fn([it["embed_text"] for it in filtered]))
                new_vecs_list: list[np.ndarray] = []
                existing_by_type: dict[str, list[np.ndarray]] = {"skill": [], "mistake": []}
                for i, nd in enumerate(self.nodes):
                    existing_by_type[nd["type"]].append(self.vecs[i])
                for item, vec in zip(filtered, cand_vecs):
                    ntype = item["type"]
                    same_type_vecs = existing_by_type[ntype]
                    if same_type_vecs and self.dedup_threshold > 0:
                        mat = np.stack(same_type_vecs, axis=0)
                        max_cos = float(np.max(mat @ vec))
                        if max_cos >= self.dedup_threshold:
                            dedup_hits += 1
                            continue
                    self.nodes.append({
                        "id": item["id"],
                        "name": item["name"],
                        "content": item["content"],
                        "type": ntype,
                        "created_ep": task_idx,
                        "source_task_id": task_id,
                        "source_correct": bool(is_correct),
                        "source_steps": int(step_count),
                        "metadata": item["metadata"],
                    })
                    self.node_ids.add(item["id"])
                    existing_by_type[ntype].append(vec)
                    new_vecs_list.append(vec)
                    if ntype == "skill":
                        added_sk += 1
                    else:
                        added_mk += 1
                if new_vecs_list:
                    add_arr = np.stack(new_vecs_list, axis=0).astype(np.float32)
                    if self.vecs.size == 0:
                        self.vecs = add_arr
                    else:
                        self.vecs = np.concatenate([self.vecs, add_arr], axis=0)

        self.episode_count += 1
        self.dedup_hits_total += dedup_hits
        self.save()
        return {
            "extraction_ok": extraction_ok,
            "extracted_skills": added_sk,
            "extracted_mistakes": added_mk,
            "dedup_hits": dedup_hits,
            "maintenance_detail": "",
            **ev_stats,
            **self.stats(),
        }


def _reconstruct_alf_steps_with_local_fail(
    row: dict[str, Any],
    task_map: dict[str, dict[str, Any]],
    max_steps: int,
) -> list[dict[str, Any]]:
    recs = _reconstruct_alf_steps(row, task_map, max_steps=max_steps)
    evs = row.get("action_events") or []
    for rec, ev in zip(recs, evs):
        obs_l = str(ev.get("observation") or "").lower()
        rec["local_failed"] = bool(ev.get("nothing_happens") or ev.get("invalid") or ("nothing happens" in obs_l))
    return recs


def _run_rb2x2_train_stage(
    *,
    stage: int,
    stage_fam: str,
    stage_tasks: list[dict[str, Any]],
    offset: int,
    arm: str,
    worker: str,
    evidence_write: bool,
    simple_gov: bool,
    protocol_scope: str,
    eval_stages_str: str,
    train_path: Path,
    flat_store: OnlineFlatStore,
    ledger: TageLedger,
    scorer: TageScorer,
    ledger_path: Path,
    transport: Any,
    overhead: OverheadModelAdapter,
    q3_q_vecs: np.ndarray | None,
    m12_q_texts: list[str],
    task_map: dict[str, dict[str, Any]],
    ep_max_steps: int,
    actor_max_tokens: int,
    top_k: int,
    split_sha: str,
) -> None:
    existing = load_existing_rows(train_path)
    if [r["task_id"] for r in existing] != [t["task_id"] for t in stage_tasks[: len(existing)]]:
        raise RuntimeError(f"{worker} stage={stage} train resume task order mismatch in {train_path}")
    if len(existing) >= len(stage_tasks):
        return

    expected_ep = offset + len(existing)
    if flat_store.episode_count != expected_ep or ledger.episode_count != expected_ep:
        raise RuntimeError(
            f"{worker} stage={stage} desync: expected={expected_ep} store={flat_store.episode_count} ledger={ledger.episode_count}"
        )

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
        retrieval, chosen_nodes, _ = _retrieve_for_kind(
            "tage", arm, tid, tidx, qvec, flat_store, ledger, None, top_k
        )
        row = run_probe_episode(te, retrieval, transport, ep_max_steps, repeat_idx=1)
        if row["status"] == "error":
            raise RuntimeError(f"Train episode error on stage={stage} {tid}: {row['error']}")

        r_ref_pre = ledger.estimate_r_ref(qvec)
        if not chosen_nodes:
            tage_diag: dict[str, Any] = {
                "mode": "blackbox_flip",
                "n_steps": int(row["steps"]),
                "n_diff_steps": 0,
                "n_repro_diff_steps": 0,
                "n_nonrepro_diff_steps": 0,
                "n_probed_steps": 0,
                "recovery_pair_selected": False,
                "vetoed_fail_flips": 0,
                "parse_fail_loo_count": 0,
                "excl_by_id": {},
                "tage_calls": 0,
                "tage_input_tokens": 0,
                "tage_output_tokens": 0,
                "tage_reasoning_tokens": 0,
                "tage_latency_s": 0.0,
            }
        else:
            recs = _reconstruct_alf_steps_with_local_fail(row, task_map, max_steps=ep_max_steps)
            if simple_gov:
                assert isinstance(scorer, RouteBTageScorer)
                tage_diag = scorer.evaluate_episode_disagreements(
                    step_records=recs,
                    nodes=chosen_nodes,
                    format_prompt_fn=_fmt_alf_prompt,
                    parse_action_fn=_parse_alf_action,
                    bench="alfworld",
                    reward=1.0 if row["correct"] else 0.0,
                    r_ref=r_ref_pre,
                    max_stage2_steps=2,
                    action_events=row["action_events"],
                )
            else:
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
        lres = ledger.update_episode(
            retrieved_ids=[str(n["id"]) for n in chosen_nodes],
            excl_by_id=tage_diag["excl_by_id"],
            reward=1.0 if row["correct"] else 0.0,
            qvec=qvec,
            ep_idx=pos,
            n_diff_steps=int(tage_diag["n_diff_steps"]),
            n_probed_steps=int(tage_diag["n_probed_steps"]),
            openloop_mode=False,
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
            ledger.ensure_node(nd["id"], created_ep=pos, ntype=str(nd["type"]), name=str(nd["name"]))
        ledger.save(ledger_path)

        tage_calls = int(tage_diag["tage_calls"])
        tage_in = int(tage_diag["tage_input_tokens"])
        tage_out = int(tage_diag["tage_output_tokens"])
        tage_rt = int(tage_diag["tage_reasoning_tokens"])
        tage_lat = float(tage_diag["tage_latency_s"])
        row.update(
            benchmark="alfworld_exp3b_rb2x2",
            protocol_scope=protocol_scope,
            eval_stages=eval_stages_str,
            evidence_write=evidence_write,
            simple_gov=simple_gov,
            actor_max_tokens=actor_max_tokens,
            scorer_max_tokens=int(scorer.greedy_max_tokens),
            kind="tage",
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
            total_tokens=int(row["actor_total_tokens"]) + overhead.input_tokens + overhead.output_tokens + tage_in + tage_out,
            pair_cos_mean=retrieval.debug.get("pair_cos_mean"),
            pair_cos_ge70=retrieval.debug.get("pair_cos_ge70"),
            tage_mode=tage_diag["mode"],
            tage_calls=tage_calls,
            tage_diff_steps=int(tage_diag["n_diff_steps"]),
            tage_repro_diff_steps=tage_diag.get("n_repro_diff_steps", ""),
            tage_nonrepro_diff_steps=tage_diag.get("n_nonrepro_diff_steps", ""),
            tage_probed_steps=int(tage_diag["n_probed_steps"]),
            tage_recovery_pair_selected=bool(tage_diag.get("recovery_pair_selected", False)),
            tage_vetoed_fail_flips=int(tage_diag.get("vetoed_fail_flips", 0)),
            tage_parse_fail_loo_count=int(tage_diag.get("parse_fail_loo_count", 0)),
            tage_r_ref=lres["r_ref"],
            tage_anchor_added=lres["anchor_added"],
            tage_n_anchors=lres["n_anchors"],
            quarantined_id=lres["quarantined_id"],
            quarantine_reason=lres["quarantine_reason"],
            n_active_ledger=lres["n_active_total"],
            n_quarantined_ledger=lres["n_quarantined_total"],
            tage_updates=lres["updates"],
            **ingest_meta,
        )
        append_jsonl(train_path, row)
        if i == 0 or (i + 1) == len(stage_tasks) or (i + 1) % 10 == 0:
            print(
                f"[{worker}] TRAIN s={stage}({stage_fam}) {i+1}/{len(stage_tasks)} {tid} "
                f"ok={row['correct']} steps={row['steps']} rref={lres['r_ref']} "
                f"p={tage_diag['n_probed_steps']} veto={row['tage_vetoed_fail_flips']}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Route B Minimal 2x2 on ALFWorld Exp3B")
    parser.add_argument("--worker", required=True, choices=tuple(RB2X2_WORKERS.keys()))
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
    parser.add_argument("--eval-stages", default="4,5,6")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--q3-cache", default=str(ALF_Q3_CACHE))
    parser.add_argument("--m12-query-cache", default=str(ALF_M12_QUERY_CACHE))
    args = parser.parse_args()

    cfg = RB2X2_WORKERS[args.worker]
    arm = str(cfg["arm"])
    evidence_write = bool(cfg["evidence_write"])
    simple_gov = bool(cfg["simple_gov"])
    eval_stages = parse_eval_stages(args.eval_stages)
    eval_stages_str = ",".join(str(x) for x in eval_stages)
    protocol_scope = PROTOCOL_SCOPE_FULL6 if eval_stages == (1, 2, 3, 4, 5, 6) else PROTOCOL_SCOPE_S456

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
                "protocol_scope": protocol_scope,
                "eval_stages": list(eval_stages),
                "evidence_write": evidence_write,
                "simple_gov": simple_gov,
                "actor_max_tokens": args.max_tokens,
                "scorer_max_tokens": args.max_tokens,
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

    store_cls = EvidenceGroundedOnlineFlatStore if evidence_write else OnlineFlatStore
    flat_store = store_cls(
        out_dir / "flat_store",
        embed_fn=transport.embed_texts,
        dedup_threshold=0.90,
        top_k=args.top_k,
    )
    ledger_path = out_dir / "tage_ledger.json"
    if simple_gov:
        scorer: TageScorer = RouteBTageScorer(
            transport=transport,
            model_id=args.model or "mock-alfworld",
            disable_thinking=args.disable_thinking,
            greedy_max_tokens=args.max_tokens,
        )
        ledger: TageLedger = (
            RouteBTageLedger.load(ledger_path)
            if ledger_path.is_file()
            else RouteBTageLedger(fixed_r_ref=0.5, u_init=0.5, eta_pos=0.5, eta_neg=1.0, delta_idle=0.10)
        )
    else:
        scorer = TageScorer(
            transport=transport,
            model_id=args.model or "mock-alfworld",
            disable_thinking=args.disable_thinking,
            mode="blackbox",
            greedy_max_tokens=args.max_tokens,
        )
        ledger = (
            TageLedger.load(ledger_path)
            if ledger_path.is_file()
            else TageLedger(u_init=0.5, eta_pos=0.5, eta_neg=1.0, delta_idle=0.10)
        )

    assert scorer.greedy_max_tokens == args.max_tokens, "Actor and Scorer max_tokens must match!"
    print(
        f"[{args.worker}] ev_write={evidence_write} simple_gov={simple_gov} "
        f"eval_stages={eval_stages} scope={protocol_scope} actor_mt={args.max_tokens} "
        f"scorer_mt={scorer.greedy_max_tokens} split={split_sha[:12]}",
        flush=True,
    )

    try:
        offset = 0
        for stage, fam in enumerate(EXP3B_STAGES, 1):
            stage_tasks = train_by_fam[fam]
            _run_rb2x2_train_stage(
                stage=stage,
                stage_fam=fam,
                stage_tasks=stage_tasks,
                offset=offset,
                arm=arm,
                worker=args.worker,
                evidence_write=evidence_write,
                simple_gov=simple_gov,
                protocol_scope=protocol_scope,
                eval_stages_str=eval_stages_str,
                train_path=out_dir / f"train_stage{stage}__{arm}.jsonl",
                flat_store=flat_store,
                ledger=ledger,
                scorer=scorer,
                ledger_path=ledger_path,
                transport=transport,
                overhead=overhead,
                q3_q_vecs=q3_q_vecs,
                m12_q_texts=m12_q_texts,
                task_map=task_map,
                ep_max_steps=ep_max_steps,
                actor_max_tokens=args.max_tokens,
                top_k=args.top_k,
                split_sha=split_sha,
            )
            offset += len(stage_tasks)
            if stage in eval_stages:
                _run_eval_phase(
                    stage=stage,
                    stage_fam=fam,
                    arm=arm,
                    worker=args.worker,
                    kind="tage",
                    eval_tasks=eval_tasks,
                    out_dir=out_dir,
                    eval_path=out_dir / f"eval_after_stage{stage}__{arm}.jsonl",
                    flat_store=flat_store,
                    tage_ledger=ledger,
                    admem_ledger=None,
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
