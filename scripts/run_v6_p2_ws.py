#!/usr/bin/env python3
"""P2 WebShop-100 raw unfiltered baseline runner (ReAct, Pruned-HS, OpenLoop, Mode B, RB, AdMem).

Runs strictly apples-to-apples against the verified anchor:
  colab_v6_main_pro6000/v6_ws_q3/v6_ws_q3_raw_tage__r{1,2}.jsonl
using the exact same V5WebShopRetriever causal prefix pool (use_q3=True, top_k=4,
no real-success filter, no MMR), max_steps=15, max_tokens=256, temperature=0.0,
and 2 independent repeats (r1, r2). Does NOT modify any protected files.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/root/ww/skill_evolution")
sys.path.insert(0, "/root/ww/hyperskill_probes")

from causal_retriever import RetrievalResult, _format_memory
from probe_v6_tage_offline import _fmt_ws_prompt, _parse_ws_action
from run_probe import append_jsonl
from run_v3 import DEFAULT_WEBSHOP_SOCKET, WebShopSocketClient
from run_v4_ws import WEBSHOP_Q3_CACHE
from run_v5_ws import V5WebShopRetriever, _pair_cos_stats
from run_v6_p1_alf import AdMemNoisyORLedger, parse_rb_items
from run_v6_tage_ws import _load_existing_rows, _run_ws_ep_with_records
from tage_core import TageLedger, TageScorer, make_tage_transport
from v3_retriever import _compact_nodes

# ReasoningBank prompts adapted for e-commerce shopping tasks (same Markdown schema).
RB_WS_SUCCESS_PROMPT = """You are an expert in online shopping web navigation. You will be given a user shopping request and a trajectory that represents **how an agent successfully purchased a matching product (reward=1.0)**.

## Guidelines
Extract and summarize useful, generalizable shopping insights as memory items based on the successful trajectory.

## Important notes
  - First reflect on why the search, filtering, option selection, and purchase sequence succeeded.
  - Extract *at most 3* distinct memory items. Do not repeat overlapping advice.
  - Prefer concrete, actionable procedures over abstract principles. Do not memorize exact product ASINs or one-off prices.

## Output Format
Your output must strictly follow the Markdown format shown below:

# Memory Item i
## Title <the title of the memory item>
## Description <one sentence summary describing when or when NOT to use the memory item>
## Content <1-3 sentences describing the insights learned to successfully accomplish similar shopping requests>

Task: {query}
Outcome: {outcome}
Trajectory:
{trajectory}
"""

RB_WS_FAILED_PROMPT = """You are an expert in online shopping web navigation. You will be given a user shopping request and a trajectory where the agent **failed to achieve reward=1.0** (either missed constraints, wrong option, or ran out of steps).

## Guidelines
Extract and summarize corrective lessons as memory items to prevent similar mistakes in future shopping tasks.

## Important notes
  - First diagnose why the search, browsing, option selection, or buy decision fell short.
  - Extract *at most 3* distinct memory items. Do not repeat overlapping advice.
  - Prefer concrete, actionable recovery rules over abstract principles. Do not memorize exact product ASINs or one-off prices.

## Output Format
Your output must strictly follow the Markdown format shown below:

# Memory Item i
## Title <the title of the memory item>
## Description <one sentence summary describing when or when NOT to use the memory item>
## Content <1-3 sentences describing the insights learned to avoid this failure mode>

Task: {query}
Outcome: {outcome}
Trajectory:
{trajectory}
"""

V6_P2_WS_WORKERS: dict[str, dict[str, Any]] = {
    "v6_ws_p2_react": {"arm": "v6_ws_p2_react", "kind": "react"},
    "v6_ws_p2_pq3": {"arm": "v6_ws_p2_pq3", "kind": "pq3"},
    "v6_ws_p2_openloop": {"arm": "v6_ws_p2_openloop", "kind": "tage", "openloop": True},
    "v6_ws_p2_mode_b": {"arm": "v6_ws_p2_mode_b", "kind": "tage", "force_mode": "blackbox"},
    "v6_ws_p2_admem": {"arm": "v6_ws_p2_admem", "kind": "admem"},
    "v6_ws_p2_rb": {"arm": "v6_ws_p2_rb", "kind": "rb"},
}


def _l2_normalize_2d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(norms > 1e-12, norms, 1.0)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_npz(path: Path, vecs: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    with tmp.open("wb") as f:
        np.savez_compressed(f, vecs=np.asarray(vecs, dtype=np.float32))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _pair_cos_from_vecs(vecs: list[np.ndarray]) -> dict[str, Any]:
    if len(vecs) < 2:
        return {"n_pairs": 0, "mean": None, "ge70": None}
    mat = np.stack([_l2_normalize_2d(v)[0] for v in vecs], axis=0)
    gram = mat @ mat.T
    vals = gram[np.triu_indices(len(vecs), k=1)]
    return {
        "n_pairs": int(vals.size),
        "mean": round(float(np.mean(vals)), 4),
        "ge70": round(float(np.mean(vals >= 0.70)), 4),
    }


class WSAdMemLedger(AdMemNoisyORLedger):
    """AdMem noisy-OR lifecycle with exact continuous Bernoulli log-likelihood gradient.

    For noisy-OR p = 1 - (1 - q0) * prod_i (1 - v_i * sim_i), the exact derivative of
      L = r * log(p) + (1 - r) * log(1 - p)
    w.r.t. v_i simplifies to:
      dL/dv_i = ((r - p) / p) * (sim_i / (1 - v_i * sim_i))
    which matches the binary AdMem gradient identically at r in {0, 1} and utilizes
    WebShop's continuous reward in [0, 1] without discarding partial-credit signal.
    """

    def update_episode(
        self,
        retrieved_with_sims: list[tuple[str, float]],
        reward: float,
        ep_idx: int,
    ) -> dict[str, Any]:
        if not retrieved_with_sims:
            self.episode_count += 1
            return {"p_pred": self.q0, "evicted_ids": [], "merged_ids": [], "updates": {}}

        rew = max(0.0, min(1.0, float(reward)))
        items = [(str(nid), max(0.0, min(0.999, float(sim)))) for nid, sim in retrieved_with_sims]
        for nid, _ in items:
            ent = self.ensure_node(nid, created_ep=ep_idx)
            ent["retrieved_count"] = int(ent["retrieved_count"]) + 1

        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                pk = self._pair_key(items[i][0], items[j][0])
                self.co_counts[pk] = int(self.co_counts.get(pk, 0)) + 1

        prod_fail = 1.0 - self.q0
        q_vals: dict[str, float] = {}
        for nid, sim in items:
            v = float(self.entries[nid]["v"])
            q = max(0.0, min(0.999, v * sim))
            q_vals[nid] = q
            prod_fail *= 1.0 - q
        p_pred = max(1e-6, min(1.0 - 1e-6, 1.0 - prod_fail))

        updates: dict[str, dict[str, Any]] = {}
        for nid, sim in items:
            ent = self.entries[nid]
            v_before = float(ent["v"])
            q = q_vals[nid]
            raw_grad = ((rew - p_pred) / p_pred) * (sim / max(1e-3, 1.0 - q))
            clipped_grad = max(-5.0, min(5.0, raw_grad))
            v_after = max(0.01, min(1.0, v_before + self.lr * clipped_grad))
            ent["v"] = round(v_after, 6)
            updates[nid] = {
                "v_before": round(v_before, 4),
                "v_after": round(v_after, 4),
                "sim": round(sim, 4),
                "grad": round(clipped_grad, 4),
            }

        evicted_ids: list[str] = []
        for nid, _ in items:
            ent = self.entries[nid]
            if (
                ent["status"] == "active"
                and int(ent["retrieved_count"]) >= self.min_evals
                and float(ent["v"]) < self.evict_thr
            ):
                ent["status"] = "evicted"
                ent["evicted_ep"] = int(ep_idx)
                ent["evict_reason"] = "noisy_or_evict"
                evicted_ids.append(nid)
                self.eviction_log.append(
                    {"ep_idx": int(ep_idx), "id": nid, "name": ent["name"], "v": float(ent["v"])}
                )

        merged_ids: list[str] = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i][0], items[j][0]
                ea, eb = self.entries[a], self.entries[b]
                if ea["status"] != "active" or eb["status"] != "active":
                    continue
                ra, rb = int(ea["retrieved_count"]), int(eb["retrieved_count"])
                co = int(self.co_counts.get(self._pair_key(a, b), 0))
                denom = ra + rb - co
                if denom >= self.merge_min_rounds and (co / denom) >= self.merge_corate:
                    loser_id = (
                        a
                        if (float(ea["v"]), -int(ea["created_ep"]), a)
                        < (float(eb["v"]), -int(eb["created_ep"]), b)
                        else b
                    )
                    winner_id = b if loser_id == a else a
                    self.entries[loser_id]["status"] = "merged"
                    self.entries[loser_id]["evicted_ep"] = int(ep_idx)
                    self.entries[loser_id]["evict_reason"] = f"merged_into:{winner_id}"
                    merged_ids.append(loser_id)
                    self.merge_log.append(
                        {
                            "ep_idx": int(ep_idx),
                            "loser": loser_id,
                            "winner": winner_id,
                            "co_rate": round(co / denom, 4),
                        }
                    )

        self.episode_count += 1
        return {
            "p_pred": round(p_pred, 4),
            "evicted_ids": evicted_ids,
            "merged_ids": merged_ids,
            "updates": updates,
        }


def retrieve_ws_prefix(
    ret: V5WebShopRetriever,
    task_id: str,
    arm: str,
    top_k: int = 4,
    active_check_fn: Any = None,
    utility_fn: Any = None,
    u_value_fn: Any = None,
) -> tuple[RetrievalResult, list[dict[str, Any]], list[tuple[str, float]], np.ndarray]:
    """Raw unfiltered Q3 causal prefix retrieval matching run_v6_tage_ws._retrieve_ws_active."""
    task_idx = ret.task_id_to_idx[task_id]
    nd_emb, q_vecs, emb_space = ret._active_space(True)
    qvec = q_vecs[task_idx]
    if top_k <= 0:
        return (
            RetrievalResult(
                arm=arm,
                task_id=task_id,
                task_idx=task_idx,
                formatted_memory="",
                inject_mode="none",
                debug={
                    "reason": "no_memory",
                    "emb_space": emb_space,
                    "memory_chars": 0,
                    "pair_cos_q3": {"n_pairs": 0, "mean": None, "ge70": None},
                },
            ),
            [],
            [],
            qvec,
        )
    if task_idx == 0:
        return (
            RetrievalResult(
                arm=arm,
                task_id=task_id,
                task_idx=task_idx,
                formatted_memory="",
                inject_mode="step0",
                debug={
                    "reason": "t0",
                    "emb_space": emb_space,
                    "memory_chars": 0,
                    "pair_cos_q3": {"n_pairs": 0, "mean": None, "ge70": None},
                },
            ),
            [],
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
        if active_check_fn is not None and not active_check_fn(nid):
            n_quar_skipped += 1
            continue
        _, n_real_succ, mean_real_rew = ret._prefix_real_stats(nid, prior_ep_set)
        raw_sim = max(float(np.dot(qvec, nd_emb[nid])), 0.0)
        rank_score = raw_sim * float(utility_fn(nid)) if utility_fn is not None else raw_sim
        rec = dict(attrs)
        rec["id"] = nid
        rec["_sim"] = round(raw_sim, 4)
        rec["_rank_score"] = round(rank_score, 6)
        rec["_kappa"] = 0
        rec["_prefix_deg"] = pdeg
        rec["_utility"] = round(float(attrs.get("utility") or 0.5), 4)
        rec["_prefix_ep_sr"] = round(ret.base._prefix_ep_sr(nid, prior_ep_set), 4)
        rec["_prefix_real_succ"] = n_real_succ
        rec["_prefix_real_rew"] = mean_real_rew
        rec["created_ep"] = min(ret.base.ep_to_idx[nb] for nb in ret.base.adj[nid] if nb in prior_ep_set)
        scored.append(rec)

    scored.sort(key=lambda n: (n["_rank_score"], n["_sim"]), reverse=True)
    chosen = scored[:top_k]
    skills = [n for n in chosen if n.get("type") == "skill"]
    mistakes = [n for n in chosen if n.get("type") == "mistake"]
    chosen_ordered = skills + mistakes
    formatted = _format_memory([], skills, mistakes)

    def _aug_meta(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        base_m = _compact_nodes(items)
        for row, src in zip(base_m, items):
            row["prefix_real_succ"] = src["_prefix_real_succ"]
            row["prefix_real_rew"] = src["_prefix_real_rew"]
            if u_value_fn is not None:
                row["u"] = round(float(u_value_fn(src["id"])), 4)
        return base_m

    all_ids = [n["id"] for n in chosen_ordered]
    sk_ids = [n["id"] for n in skills]
    id_sims = [(str(n["id"]), float(n["_sim"])) for n in chosen_ordered]
    debug: dict[str, Any] = {
        "emb_space": emb_space,
        "top_k": top_k,
        "filter_mode": "raw_unfiltered_p2",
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
        id_sims,
        qvec,
    )


def retrieve_ws_rb(
    items: list[dict[str, Any]],
    vecs: np.ndarray,
    qvec: np.ndarray,
    arm: str,
    task_id: str,
    task_idx: int,
    top_k: int = 4,
) -> RetrievalResult:
    if not items or vecs.size == 0:
        return RetrievalResult(
            arm=arm,
            task_id=task_id,
            task_idx=task_idx,
            formatted_memory="",
            inject_mode="step0",
            debug={
                "reason": "empty_store",
                "memory_chars": 0,
                "pair_cos_q3": {"n_pairs": 0, "mean": None, "ge70": None},
            },
        )
    qn = _l2_normalize_2d(qvec)[0]
    vn = _l2_normalize_2d(vecs)
    sims = vn @ qn
    k = min(top_k, len(items))
    order = np.argsort(-sims)[:k]
    chosen_vecs = [vn[int(i)] for i in order]
    lines = ["## Relevant Skills"]
    meta = []
    for rank, idx in enumerate(order, 1):
        it = items[int(idx)]
        lines.append(f"{rank}. **{it['title']}**: {it['description']} {it['content']}".strip())
        meta.append(
            {
                "id": f"rb_{int(idx)}",
                "name": it["title"],
                "sim": round(float(max(sims[int(idx)], 0.0)), 4),
            }
        )
    formatted = "\n".join(lines)
    return RetrievalResult(
        arm=arm,
        task_id=task_id,
        task_idx=task_idx,
        formatted_memory=formatted,
        inject_mode="step0",
        debug={
            "top_k": top_k,
            "n_store_items": len(items),
            "skills_meta": meta,
            "mistakes_meta": [],
            "pair_cos_q3": _pair_cos_from_vecs(chosen_vecs),
            "memory_chars": len(formatted),
        },
    )


def _call_rb_distill(
    transport: Any,
    prompt: str,
    max_tokens: int,
    pos: int,
    is_mock: bool,
) -> tuple[str, bool, int, int, int, int, float]:
    if is_mock:
        text = (
            f"# Memory Item 1\n"
            f"## Title Mock WS Strategy {pos}\n"
            f"## Description Use when searching shopping items.\n"
            f"## Content Include core attributes in search query and verify options before clicking buy.\n"
        )
        return text, True, 1, max(10, len(prompt) // 4), 24, 0, 0.0
    t0 = time.perf_counter()
    try:
        reply, inp, out, rt = transport.complete_with_usage(
            [{"role": "user", "content": prompt}],
            max_tokens_override=max_tokens,
        )
        return str(reply or ""), True, 1, int(inp), int(out), int(rt), time.perf_counter() - t0
    except Exception:
        return "", False, 1, 0, 0, 0, time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description="P2 WebShop-100 raw unfiltered baseline runner")
    parser.add_argument("--worker", required=True, choices=tuple(V6_P2_WS_WORKERS.keys()))
    parser.add_argument("--task-set", default="full100", choices=("full", "full100", "smoke4"))
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--q3-cache", default=str(WEBSHOP_Q3_CACHE))
    parser.add_argument("--webshop-socket", default=DEFAULT_WEBSHOP_SOCKET)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--repeat-only", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--tage-mode", default="auto", choices=("auto", "logprob", "blackbox"))
    parser.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()

    cfg = V6_P2_WS_WORKERS[args.worker]
    arm = str(cfg["arm"])
    kind = str(cfg["kind"])
    openloop_mode = bool(cfg.get("openloop", False))
    eff_tage_mode = str(cfg.get("force_mode") or args.tage_mode)

    out_dir = Path("/root/ww/hyperskill_probes/runs") / args.run_tag / args.worker
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_name = f".worker_r{args.repeat_only}.lock" if args.repeat_only > 0 else ".worker.lock"
    lock_file = (out_dir / lock_name).open("a")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    q3_path = Path(args.q3_cache) if args.q3_cache else None
    ret = V5WebShopRetriever(q3_cache_path=q3_path)
    if args.transport != "mock" and not ret.q3_loaded:
        raise RuntimeError(f"WebShop Q3 embedding cache missing: {args.q3_cache}")
    tasks = ret.select_tasks(args.task_set)
    ep_max_steps = min(args.max_steps, 4) if args.transport == "mock" else min(args.max_steps, 15)

    transport = make_tage_transport(args, bench="webshop")
    scorer: TageScorer | None = None
    resolved_mode = kind
    if kind == "tage":
        scorer = TageScorer(
            transport=transport,
            model_id=args.model or "mock-webshop",
            disable_thinking=args.disable_thinking,
            mode=eff_tage_mode,
            greedy_max_tokens=96,
        )
        resolved_mode = "openloop" if openloop_mode else scorer.probe_logprob_capability()

    wk_log = f"{args.worker}_r{args.repeat_only}" if args.repeat_only > 0 else args.worker
    print(
        f"[{wk_log}] arm={arm} kind={kind} mode={resolved_mode} q3_loaded={ret.q3_loaded} "
        f"task_set={args.task_set}({len(tasks)}) top_k={args.top_k} repeats={args.repeats} "
        f"max_steps={ep_max_steps} max_tokens={args.max_tokens}",
        flush=True,
    )

    try:
        with WebShopSocketClient(args.webshop_socket) as ws_client:
            rep_list = [args.repeat_only] if args.repeat_only > 0 else list(range(1, args.repeats + 1))
            for rep in rep_list:
                arm_path = out_dir / f"{arm}__r{rep}.jsonl"
                existing = _load_existing_rows(arm_path)
                if [r["task_id"] for r in existing] != [t["task_id"] for t in tasks[: len(existing)]]:
                    raise RuntimeError(f"Resume task order mismatch in {arm_path}")

                ledger: TageLedger | None = None
                admem: WSAdMemLedger | None = None
                rb_items: list[dict[str, Any]] = []
                rb_vecs: np.ndarray = np.zeros((0, 0), dtype=np.float32)
                ledger_path = out_dir / f"tage_ledger__r{rep}.json"
                admem_path = out_dir / f"admem_ledger__r{rep}.json"
                rb_store_path = out_dir / f"rb_store__r{rep}.json"
                rb_vecs_path = out_dir / f"rb_vecs__r{rep}.npz"

                if kind == "tage":
                    ledger = TageLedger.load(ledger_path) if ledger_path.is_file() else TageLedger()
                    if ledger.episode_count != len(existing):
                        raise RuntimeError(f"{wk_log} r={rep} tage desync: jsonl={len(existing)} ledger={ledger.episode_count}")
                elif kind == "admem":
                    admem = WSAdMemLedger.load(admem_path) if admem_path.is_file() else WSAdMemLedger()
                    if admem.episode_count != len(existing):
                        raise RuntimeError(f"{wk_log} r={rep} admem desync: jsonl={len(existing)} ledger={admem.episode_count}")
                elif kind == "rb":
                    if rb_store_path.is_file():
                        payload = json.loads(rb_store_path.read_text(encoding="utf-8"))
                        rb_items = list(payload.get("items") or [])
                        if int(payload.get("episode_count") or 0) != len(existing):
                            raise RuntimeError(
                                f"{wk_log} r={rep} rb desync: jsonl={len(existing)} rb={payload.get('episode_count')}"
                            )
                        if rb_vecs_path.is_file():
                            rb_vecs = np.asarray(np.load(rb_vecs_path, allow_pickle=False)["vecs"], dtype=np.float32)

                limit = len(tasks) if args.stop_after <= 0 else min(len(tasks), args.stop_after)
                print(f"[{wk_log}] r={rep}/{args.repeats} arm={arm} resume_from={len(existing)} target={limit}", flush=True)

                for pos in range(len(existing), limit):
                    te = tasks[pos]
                    tid = te["task_id"]
                    tidx = int(te["task_idx"])
                    transport.reset_embed_counter()

                    chosen_nodes: list[dict[str, Any]] = []
                    id_sims: list[tuple[str, float]] = []
                    if kind == "react":
                        retrieval, chosen_nodes, id_sims, qvec = retrieve_ws_prefix(ret, tid, arm, top_k=0)
                    elif kind == "pq3":
                        retrieval, chosen_nodes, id_sims, qvec = retrieve_ws_prefix(ret, tid, arm, top_k=args.top_k)
                    elif kind == "tage":
                        assert ledger is not None
                        retrieval, chosen_nodes, id_sims, qvec = retrieve_ws_prefix(
                            ret,
                            tid,
                            arm,
                            top_k=args.top_k,
                            active_check_fn=ledger.is_active,
                            u_value_fn=lambda nid: ledger.entries.get(str(nid), {}).get("u", ledger.u_init),
                        )
                    elif kind == "admem":
                        assert admem is not None
                        retrieval, chosen_nodes, id_sims, qvec = retrieve_ws_prefix(
                            ret,
                            tid,
                            arm,
                            top_k=args.top_k,
                            active_check_fn=admem.is_active,
                            utility_fn=lambda nid: float((admem.entries.get(str(nid)) or {}).get("v", 1.0)),
                            u_value_fn=lambda nid: float((admem.entries.get(str(nid)) or {}).get("v", 1.0)),
                        )
                    else:  # rb
                        if ret.q3_loaded and ret.q3_q_vecs is not None and args.transport != "mock":
                            qvec = ret.q3_q_vecs[tidx]
                        else:
                            qvec = _l2_normalize_2d(np.asarray(transport.embed_texts([str(te["instruction"])]), dtype=np.float32))[0]
                        retrieval = retrieve_ws_rb(rb_items, rb_vecs, qvec, arm, tid, tidx, top_k=args.top_k)

                    row, step_recs = _run_ws_ep_with_records(ws_client, te, retrieval, transport, ep_max_steps, repeat_idx=rep)
                    if row["status"] == "error":
                        raise RuntimeError(f"Episode error on {tid}: {row['error']}")

                    ovh_calls = ovh_in = ovh_out = ovh_rt = 0
                    ovh_lat = 0.0
                    extra_meta: dict[str, Any] = {
                        "kind": kind,
                        "max_steps": ep_max_steps,
                        "max_tokens": args.max_tokens,
                        "n_quarantined_ledger": 0,
                    }

                    if kind == "tage":
                        assert ledger is not None and scorer is not None
                        r_ref_pre = ledger.estimate_r_ref(qvec)
                        if openloop_mode or not chosen_nodes:
                            tage_diag: dict[str, Any] = {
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
                        else:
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
                        clean_meta_map = {
                            str(n["id"]): {
                                "created_ep": int(n.get("created_ep", tidx)),
                                "type": str(n.get("type", "")),
                                "name": str(n.get("name", "")),
                            }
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
                            openloop_mode=openloop_mode,
                            node_meta_map=clean_meta_map,
                        )
                        ledger.save(ledger_path)
                        ovh_calls = int(tage_diag["tage_calls"])
                        ovh_in = int(tage_diag["tage_input_tokens"])
                        ovh_out = int(tage_diag["tage_output_tokens"])
                        ovh_rt = int(tage_diag["tage_reasoning_tokens"])
                        ovh_lat = float(tage_diag["tage_latency_s"])
                        q_id = ledger_res["quarantined_id"]
                        q_was_zero_real: bool | None = None
                        if q_id is not None:
                            q_node = next((n for n in chosen_nodes if str(n["id"]) == q_id), None)
                            if q_node is not None and q_node.get("type") == "skill":
                                q_was_zero_real = int(q_node.get("_prefix_real_succ", 1)) == 0
                        extra_meta.update(
                            tage_mode=tage_diag["mode"],
                            tage_calls=ovh_calls,
                            tage_diff_steps=int(tage_diag["n_diff_steps"]),
                            tage_probed_steps=int(tage_diag["n_probed_steps"]),
                            tage_r_ref=ledger_res["r_ref"],
                            tage_anchor_added=ledger_res["anchor_added"],
                            quarantined_id=q_id,
                            quarantine_reason=ledger_res["quarantine_reason"],
                            quarantined_was_zero_real_succ=q_was_zero_real,
                            n_quarantined_ledger=int(ledger_res["n_quarantined_total"]),
                            tage_updates=ledger_res["updates"],
                        )
                    elif kind == "admem":
                        assert admem is not None
                        for n in chosen_nodes:
                            admem.ensure_node(
                                str(n["id"]),
                                created_ep=int(n.get("created_ep", tidx)),
                                ntype=str(n.get("type", "")),
                                name=str(n.get("name", "")),
                            )
                        ares = admem.update_episode(id_sims, float(row["reward"]), ep_idx=pos)
                        admem.save(admem_path)
                        n_evict = sum(1 for e in admem.entries.values() if e["status"] != "active")
                        extra_meta.update(
                            admem_p_pred=ares["p_pred"],
                            admem_evicted_ids=ares["evicted_ids"],
                            admem_merged_ids=ares["merged_ids"],
                            n_quarantined_ledger=n_evict,
                        )
                    elif kind == "rb":
                        traj_lines = [
                            f"Step {ev['step']}: {ev['action']} (valid={ev['valid']}, rew={ev['reward']})"
                            for ev in row["action_events"]
                        ]
                        outcome = f"{'PASSED' if row['correct'] else 'FAILED'} (reward={row['reward']:.3f})"
                        tpl = RB_WS_SUCCESS_PROMPT if row["correct"] else RB_WS_FAILED_PROMPT
                        rb_prompt = tpl.format(
                            query=str(te["instruction"]),
                            outcome=outcome,
                            trajectory="\n".join(traj_lines),
                        )
                        raw_rb, distill_ok, ovh_calls, ovh_in, ovh_out, ovh_rt, ovh_lat = _call_rb_distill(
                            transport, rb_prompt, args.overhead_max_tokens, pos, args.transport == "mock"
                        )
                        new_items = parse_rb_items(raw_rb, max_items=3)
                        if new_items:
                            texts = [f"{it['title']}\n{it['description']}\n{it['content']}" for it in new_items]
                            nvecs = _l2_normalize_2d(np.asarray(transport.embed_texts(texts), dtype=np.float32))
                            rb_items.extend(new_items)
                            rb_vecs = nvecs if rb_vecs.size == 0 else np.concatenate([rb_vecs, nvecs], axis=0)
                        _atomic_write_json(rb_store_path, {"episode_count": pos + 1, "items": rb_items})
                        _atomic_write_npz(rb_vecs_path, rb_vecs)
                        extra_meta.update(
                            distill_ok=distill_ok,
                            added_items=len(new_items),
                            n_store_items=len(rb_items),
                        )

                    pair_cos_q3 = retrieval.debug.get("pair_cos_q3") or {}
                    row.update(
                        overhead_llm_calls=ovh_calls,
                        overhead_input_tokens=ovh_in,
                        overhead_output_tokens=ovh_out,
                        overhead_reasoning_tokens=ovh_rt,
                        overhead_latency_s=round(ovh_lat, 3),
                        embed_calls=int(getattr(transport, "embed_calls", 0)),
                        total_llm_calls=int(row["actor_llm_calls"]) + ovh_calls,
                        total_tokens=int(row["actor_total_tokens"]) + ovh_in + ovh_out,
                        pair_cos_mean=pair_cos_q3.get("mean"),
                        pair_cos_ge70=pair_cos_q3.get("ge70"),
                        **extra_meta,
                    )
                    append_jsonl(arm_path, row)
                    if (pos + 1) == limit or (pos + 1) % 20 == 0 or pos == 0:
                        print(
                            f"[{wk_log}] r={rep} {pos+1}/{len(tasks)} {tid} ok={row['correct']} "
                            f"rew={row['reward']:.2f} steps={row['steps']} q={extra_meta['n_quarantined_ledger']} "
                            f"ovh={ovh_calls}c",
                            flush=True,
                        )
    finally:
        if hasattr(transport, "close"):
            transport.close()
        lock_file.close()
    print(f"[{wk_log}] DONE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
