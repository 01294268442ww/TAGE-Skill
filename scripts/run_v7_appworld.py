#!/usr/bin/env python3
"""Phase 1 (v7) AppWorld online evolution runner: Base vs Open-Loop vs TAGE-Skill v2 (Mode A / Mode B)."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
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
from appworld import AppWorld
from appworld.task import Task, load_task_ids
from causal_retriever import DEFAULT_RUN_DIR, RetrievalResult, _format_memory
from run_probe import _extract_content, append_jsonl
from run_v5_alf_online import (
    OnlineFlatStore,
    OverheadModelAdapter,
    ZeroTokenBreakerError,
    _l2_normalize,
    _md5,
    _pair_cos_stats,
    load_existing_rows,
)
from tage_core import TageLedger, TageScorer, make_tage_transport

try:
    from hyperskill.prompts import get_failure_extraction_prompt, get_success_extraction_prompt
    from hyperskill.provider import HyperSkillProvider
except Exception:
    get_failure_extraction_prompt = None
    get_success_extraction_prompt = None
    HyperSkillProvider = None

WORLD_SEED = 100
RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")

V7_AW_WORKERS: dict[str, dict[str, Any]] = {
    "v7_aw_base": {"arm": "v7_aw_base", "use_memory": False, "openloop": False, "force_mode": None},
    "v7_aw_openloop": {"arm": "v7_aw_q3_openloop_prune", "use_memory": True, "openloop": True, "force_mode": None},
    "v7_aw_tage": {"arm": "v7_aw_q3_tage", "use_memory": True, "openloop": False, "force_mode": None},
    "v7_aw_mode_b": {"arm": "v7_aw_q3_tage_mode_b", "use_memory": True, "openloop": False, "force_mode": "blackbox"},
}
V7_AW_ALL_ARMS: tuple[str, ...] = tuple(v["arm"] for v in V7_AW_WORKERS.values())

APPWORLD_SYSTEM_PROMPT = """Complete the user's task in the local AppWorld simulation.
You can run Python with the prebound apis object. Discover interfaces using:
- print(apis.api_docs.show_app_descriptions())
- print(apis.api_docs.show_api_descriptions(app_name="..."))
- print(apis.api_docs.show_api_doc(app_name="...", api_name="..."))
Call app APIs using the documented arguments. Print values you need to inspect.
Check observable state after making changes. Continue until the requested work is complete.
Submit through apis.supervisor.complete_task(answer=...) if the task asks for an answer,
or apis.supervisor.complete_task() for an action-only task.
Return strictly one JSON object with keys "action_type" ("execute" or "verify_read") and "code" (Python string).
Example: {"action_type": "execute", "code": "print(apis.api_docs.show_app_descriptions())"}
"""


class IsolatedAppWorld(AppWorld):
    """Namespace in-memory SQLite URIs by experiment basename so parallel workers never collide."""

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "output_db_home_path_in_memory":
            value = f"{value}-{Path(self.experiment_name).name}"
        super().__setattr__(name, value)


def _strip_fences(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```") and s.endswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return s


def _parse_appworld_code(text: str) -> tuple[str, str]:
    raw = (text or "").strip()
    if not raw:
        return "execute", ""
    # 1. Direct JSON object
    candidates = [raw]
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL | re.IGNORECASE)
    if m_fence:
        candidates.append(m_fence.group(1))
    m_brace = re.search(r"\{.*\}", raw, re.DOTALL)
    if m_brace:
        candidates.append(m_brace.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("code"), str):
            atype = "verify_read" if obj.get("action_type") == "verify_read" else "execute"
            return atype, _strip_fences(obj["code"])
    # 2. Fenced Python fallback
    m_py = re.search(r"```python\s*(.*?)\s*```", raw, re.DOTALL | re.IGNORECASE)
    if m_py:
        return "execute", m_py.group(1).strip()
    return "execute", ""


def _build_aw_prompt(
    task_info: dict[str, Any],
    step: int,
    history: list[dict[str, Any]],
    memory_text: str,
) -> str:
    payload: dict[str, Any] = {
        "task_id": task_info["task_id"],
        "instruction": task_info["instruction"],
        "supervisor": task_info["supervisor"],
        "datetime": task_info["datetime"],
        "step": step,
        "history": history[-8:],
    }
    if memory_text.strip():
        payload["memory_guidance"] = memory_text.strip()
    return APPWORLD_SYSTEM_PROMPT + "\n" + json.dumps(payload, ensure_ascii=False)


def _fmt_aw_prompt(rec: dict[str, Any], nodes: list[dict[str, Any]]) -> str:
    if not nodes:
        mem = ""
    else:
        sk = [n for n in nodes if n.get("type") == "skill"]
        mk = [n for n in nodes if n.get("type") == "mistake"]
        mem = _format_memory([], sk, mk)
    return _build_aw_prompt(rec["task_info"], int(rec["step"]), rec["history"], mem)


def _parse_aw_action_only(text: str, _rec: dict[str, Any]) -> str:
    _, code = _parse_appworld_code(text)
    return code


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


class AppWorldOnlineFlatStore(OnlineFlatStore):
    """Flat Q3-embedded skill/mistake store formatting AppWorld Python trajectories compactly."""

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
        del step_count
        parts = [f"Task: {query}", ""]
        for i, ev in enumerate(action_events, 1):
            code_snip = str(ev.get("code") or "")[:600]
            out_snip = str(ev.get("output") or "")[:400]
            parts.append(f"Step {i} (appworld.execute): {code_snip} -> {out_snip}")
        result_obj = {"correct": bool(is_correct), "score": float(score)}
        parts.append(f"\nFinal Result: {result_obj}")
        traj_text = "\n".join(parts)

        template = (
            get_success_extraction_prompt("general")
            if is_correct
            else get_failure_extraction_prompt("general")
        )
        prompt = template.format(
            query=query,
            trajectory=traj_text,
            result=result_obj,
            outcome="CORRECT" if is_correct else "INCORRECT",
        )
        extraction_ok = False
        parsed: dict[str, Any] | None = None
        try:
            resp = overhead_model([{"role": "user", "content": [{"type": "text", "text": prompt}]}])
            parsed = HyperSkillProvider._parse_extraction(None, str(resp.content or ""))
            extraction_ok = parsed is not None
        except ZeroTokenBreakerError:
            raise
        except Exception:
            parsed = None
            extraction_ok = False

        added_sk = added_mk = dedup_hits = 0
        if parsed:
            cands: list[tuple[str, str, str, str, dict[str, Any]]] = []
            seen_batch_ids: set[str] = set()
            for ntype, key, prefix in (("skill", "skills", "sk"), ("mistake", "mistakes", "mk")):
                for item in parsed.get(key) or []:
                    name = str(item.get("name") or "").strip()
                    content = str(item.get("content") or "").strip()
                    if not name:
                        continue
                    nid = f"{prefix}_{_md5(name)}"
                    if nid in self.node_ids or nid in seen_batch_ids:
                        dedup_hits += 1
                        continue
                    seen_batch_ids.add(nid)
                    meta = item.get("metadata") or {}
                    eparts = [name]
                    if content:
                        eparts.append(content)
                    for mv in meta.values():
                        if isinstance(mv, str) and mv:
                            eparts.append(mv)
                    cands.append((ntype, nid, name, content, {"full_text": ". ".join(eparts), "meta": meta}))

            if cands:
                cand_vecs = _l2_normalize(self.embed_fn([c[4]["full_text"] for c in cands]))
                new_vecs_list: list[np.ndarray] = []
                existing_by_type: dict[str, list[np.ndarray]] = {"skill": [], "mistake": []}
                for i, nd in enumerate(self.nodes):
                    existing_by_type[nd["type"]].append(self.vecs[i])
                for (ntype, nid, name, content, extra), vec in zip(cands, cand_vecs):
                    same_type = existing_by_type[ntype]
                    if same_type and self.dedup_threshold < 1.0:
                        mat = np.asarray(same_type, dtype=np.float32)
                        if float(np.max(mat @ vec)) >= self.dedup_threshold:
                            dedup_hits += 1
                            continue
                    self.nodes.append({
                        "id": nid,
                        "type": ntype,
                        "name": name,
                        "content": content,
                        "full_text": extra["full_text"],
                        "created_ep": int(task_idx),
                        "created_task": str(task_id),
                    })
                    self.node_ids.add(nid)
                    existing_by_type[ntype].append(vec)
                    new_vecs_list.append(vec)
                    if ntype == "skill":
                        added_sk += 1
                    else:
                        added_mk += 1
                if new_vecs_list:
                    new_mat = np.asarray(new_vecs_list, dtype=np.float32)
                    self.vecs = new_mat if self.vecs.size == 0 else np.vstack([self.vecs, new_mat])

        self.episode_count += 1
        self.dedup_hits_total += dedup_hits
        self.save()
        return {
            "extraction_ok": extraction_ok,
            "added_skills": added_sk,
            "added_mistakes": added_mk,
            "dedup_hits": dedup_hits,
            **self.stats(),
        }


def _select_aw_task_ids(split: str) -> list[str]:
    if split == "smoke4":
        return list(load_task_ids("dev"))[:3]
    return list(load_task_ids(split))


def _run_aw_episode(
    task_id: str,
    task_idx: int,
    retrieval: RetrievalResult,
    transport: Any,
    max_steps: int,
    run_tag: str,
    worker: str,
    world_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    task = Task.load(task_id, load_ground_truth=False)
    task_info = {
        "task_id": task_id,
        "instruction": str(task.instruction),
        "supervisor": dict(task.supervisor),
        "datetime": str(task.datetime),
    }
    safe_tag = re.sub(r"[^A-Za-z0-9_-]", "_", f"{run_tag}_{worker}_{task_id}")
    exp_path = world_root / safe_tag
    if exp_path.exists():
        shutil.rmtree(exp_path, ignore_errors=True)
    world_root.mkdir(parents=True, exist_ok=True)

    transport.reset_counters()
    started = time.perf_counter()
    act_calls = act_in = act_out = act_rt = 0
    actions: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    step_recs: list[dict[str, Any]] = []
    completed = False
    error: str | None = None
    ev_success = False
    pass_count = 0
    fail_count = 0

    try:
        with IsolatedAppWorld(
            task_id=task_id,
            experiment_name=str(exp_path),
            random_seed=WORLD_SEED,
            max_interactions=max_steps,
            load_ground_truth=True,
        ) as world:
            for step in range(1, max_steps + 1):
                hist_before = list(history)
                user_prompt = _build_aw_prompt(task_info, step, hist_before, retrieval.formatted_memory)
                try:
                    reply, c_inp, c_out, c_rt = transport.complete_with_usage(
                        [{"role": "user", "content": user_prompt}]
                    )
                    act_calls += 1
                    act_in += int(c_inp)
                    act_out += int(c_out)
                    act_rt += int(c_rt)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    break
                action_type, code = _parse_appworld_code(reply)
                if code:
                    output = str(world.execute(code))
                    completed = bool(world.task_completed())
                else:
                    output = "No executable Python supplied."
                invalid = (not code) or output.startswith("Execution failed.")
                step_recs.append({
                    "step": step,
                    "task_info": task_info,
                    "history": hist_before,
                    "action": code,
                    "friction": invalid,
                })
                act_entry: dict[str, Any] = {
                    "step": step,
                    "action_type": action_type,
                    "code": code,
                    "output": output[:2000],
                    "invalid": invalid,
                    "task_completed": completed,
                }
                if not code:
                    act_entry["raw_head"] = str(reply)[:240]
                actions.append(act_entry)
                history.append({"step": step, "code": code, "output": output[:4000]})
                if completed:
                    break
            ev = world.evaluate(suppress_errors=True)
            ev_success = bool(ev.success)
            pass_count = int(ev.pass_count)
            fail_count = int(ev.fail_count)
    finally:
        shutil.rmtree(exp_path, ignore_errors=True)

    correct = ev_success and (error is None)
    row: dict[str, Any] = {
        "benchmark": "appworld",
        "arm": retrieval.arm,
        "task_id": task_id,
        "scenario_id": task_id.rsplit("_", 1)[0],
        "task_idx": task_idx,
        "repeat": 1,
        "status": "error" if error else "success",
        "error": error,
        "correct": correct,
        "score": 1.0 if correct else 0.0,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "task_completed": completed,
        "steps": len(actions),
        "invalid_actions": sum(1 for a in actions if a["invalid"]),
        "empty_code_actions": sum(1 for a in actions if not a["code"]),
        "actor_llm_calls": act_calls,
        "actor_input_tokens": act_in,
        "actor_output_tokens": act_out,
        "actor_reasoning_tokens": act_rt,
        "actor_total_tokens": act_in + act_out,
        "memory_injected": bool(retrieval.formatted_memory),
        "memory_chars": retrieval.debug.get("memory_chars", 0),
        "retrieval_debug": retrieval.debug,
        "latency_s": round(time.perf_counter() - started, 3),
        "model": transport.model_id,
        "query": task_info["instruction"],
        "action_events": actions,
    }
    return row, step_recs


def _check_run_config(out_dir: Path, config: dict[str, Any], existing: bool) -> None:
    """Do not mix model, split, budget, source, or gate changes on resume."""
    path = out_dir / "run_config.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(k for k in set(saved) | set(config) if saved.get(k) != config.get(k))
        if changed:
            raise RuntimeError(f"Resume configuration mismatch: {changed}. Use a new run tag.")
    elif existing:
        raise RuntimeError("Cannot verify a legacy run without run_config.json. Use a new run tag.")
    else:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(config, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 AppWorld online TAGE-Skill v2 runner")
    parser.add_argument("--worker", required=True, choices=(*V7_AW_WORKERS, *c8.C8_WORKERS))
    parser.add_argument("--split", default="dev", choices=(*c8.C8_SPLITS, "test_normal", "smoke4"))
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=c8.AW_MAX_TOKENS)
    parser.add_argument("--c8-diff-threshold", type=c8.threshold, default=None,
                        help="Maximum fraction of differing actions for anchor admission (default 0)")
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tage-mode", default="auto", choices=("auto", "logprob", "blackbox"))
    parser.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()
    if args.transport == "mock" and not args.model:
        args.model = "mock-appworld"

    if args.split == "train_dev" and args.worker not in c8.C8_WORKERS:
        parser.error("train_dev is reserved for the four C8 workers")
    if args.worker in c8.C8_WORKERS:
        if args.split not in c8.C8_SPLITS:
            parser.error("C8 sensitivity workers only accept dev or train_dev")
        if args.tage_mode == "blackbox":
            parser.error("C8 sensitivity workers require logprob attribution")
        expected = c8.C8_WORKERS[args.worker]
        if args.c8_diff_threshold not in (None, expected):
            parser.error("C8 worker and threshold disagree")
        args.c8_diff_threshold = expected
        cfg = dict(V7_AW_WORKERS["v7_aw_tage"], arm=args.worker, force_mode="logprob")
    else:
        cfg = V7_AW_WORKERS[args.worker]
        if args.c8_diff_threshold is None:
            args.c8_diff_threshold = 0.0
        if args.c8_diff_threshold and (not cfg["use_memory"] or cfg["openloop"]):
            parser.error("A nonzero threshold requires a TAGE worker")
    if args.repeats != 1:
        parser.error("AppWorld uses one pass per run tag")
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.run_tag):
        parser.error("Expected a single run directory name")
    out_dir = RUNS_ROOT / args.run_tag / args.worker
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / ".worker.lock").open("a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run_locked(args, cfg, out_dir)


def _run_locked(args: argparse.Namespace, cfg: dict, out_dir: Path) -> None:
    arm = str(cfg["arm"])
    eff_tage_mode = str(cfg["force_mode"] or args.tage_mode)
    ep_max_steps = min(args.max_steps, 3) if args.transport == "mock" else args.max_steps
    warm = args.split == "train_dev"
    if warm:
        phases = c8.train_dev_tasks(_select_aw_task_ids("train"), _select_aw_task_ids("dev"),
                                    args.transport == "mock")
        task_ids = phases["train"] + phases["dev"]
    else:
        task_ids = _select_aw_task_ids(args.split)
        phases = {args.split: task_ids}
        if args.worker in c8.C8_WORKERS and (len(task_ids) != 57 or len(set(task_ids)) != 57):
            raise RuntimeError("Expected the 57 unique AppWorld dev tasks")
    # All configuration fields are explicitly selected. No endpoint or API key is stored.
    config = dict(
        worker=args.worker, arm=arm, split=args.split, n_tasks=len(task_ids),
        order_sha256=c8.order_hash(task_ids),
        model=args.model, embed_model=args.embed_model, max_steps=ep_max_steps,
        max_tokens=args.max_tokens, overhead_max_tokens=args.overhead_max_tokens,
        temperature=args.temperature, disable_thinking=args.disable_thinking,
        world_seed=WORLD_SEED, top_k=args.top_k, dedup_threshold=0.90, max_stage2_steps=1,
        transport=args.transport, tage_mode=eff_tage_mode, c8_diff_threshold=args.c8_diff_threshold,
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__), Path(sys.modules[TageLedger.__module__].__file__),
        )},
    )
    if warm:
        config.update(phase_counts={k: len(v) for k, v in phases.items()},
                      phase_order_sha256={k: c8.order_hash(v) for k, v in phases.items()},
                      dev_policy="online_after_evaluation")
        for path in (Path(c8.__file__), Path(sys.modules[OnlineFlatStore.__module__].__file__)):
            config["source_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    _check_run_config(out_dir, config, any(p.name != ".worker.lock" for p in out_dir.iterdir()))
    transport = make_tage_transport(args, bench="appworld")
    scorer = TageScorer(
        transport=transport,
        model_id=args.model or "mock-appworld",
        disable_thinking=args.disable_thinking,
        mode=eff_tage_mode,
        greedy_max_tokens=args.max_tokens,
    )

    try:
        train_rows = []
        for phase, ids in phases.items():
            folder = out_dir / phase if warm else out_dir
            _run_phase(args, cfg, config, folder, phase, ids, train_rows, transport, scorer)
            if warm and phase == "train":
                train_rows = load_existing_rows(folder / f"{arm}__r1.jsonl")
                c8.check_phase(folder, config, ids, train_rows, 0)
                if 0 < args.stop_after <= len(ids):
                    break
    finally:
        if hasattr(transport, "close"):
            transport.close()
    print(f"[{args.worker}] DONE -> {out_dir}", flush=True)


def _run_phase(args: argparse.Namespace, cfg: dict, config: dict, out_dir: Path,
               phase: str, task_ids: list[str], train_rows: list[dict],
               transport: Any, scorer: TageScorer) -> None:
    arm = cfg["arm"]
    use_memory = cfg["use_memory"]
    openloop_mode = cfg["openloop"]
    ep_max_steps = config["max_steps"]
    world_root = out_dir / "aw_worlds"
    arm_path = out_dir / f"{arm}__r1.jsonl"
    ledger_path = out_dir / "tage_ledger.json"
    existing = load_existing_rows(arm_path)
    offset = len(train_rows)
    parent_hash = None
    if args.split == "train_dev":
        if phase == "train" and len(existing) < len(task_ids) and (out_dir.parent / "dev").exists():
            raise ValueError("Dev state exists without complete train history")
        if phase == "dev":
            parent_hash = c8.handoff(out_dir.parent, config, train_rows, create=True)
            initial_hash = existing[0]["initial_state_sha256"] if existing else c8.state_hash(out_dir)
            if initial_hash != parent_hash:
                raise ValueError("Dev initial state differs from train")
        c8.check_phase(out_dir, config, task_ids, existing, offset)
    elif [r["task_id"] for r in existing] != task_ids[:len(existing)]:
        raise RuntimeError(f"Resume task order mismatch in {arm_path}")

    expected_ep = offset + len(existing)
    flat_store = None
    ledger = None
    if use_memory:
        flat_store = AppWorldOnlineFlatStore(
            out_dir / "flat_store", embed_fn=transport.embed_texts, dedup_threshold=config["dedup_threshold"], top_k=args.top_k
        )
        ledger = (TageLedger.load(ledger_path) if ledger_path.is_file()
                  else TageLedger(c8_diff_threshold=args.c8_diff_threshold))
        if ledger.c8_diff_threshold != args.c8_diff_threshold:
            raise RuntimeError("Ledger C8 threshold differs from requested configuration")
        if flat_store.episode_count != expected_ep or ledger.episode_count != expected_ep:
            raise RuntimeError(
                f"{args.worker} resume desync: expected={expected_ep} store={flat_store.episode_count} ledger={ledger.episode_count}"
            )

    limit = len(task_ids) if args.stop_after <= 0 else min(len(task_ids), args.stop_after - offset)
    if len(existing) >= limit:
        return
    overhead = OverheadModelAdapter(transport, overhead_max_tokens=args.overhead_max_tokens)

    if not use_memory:
        resolved_mode = "none"
    elif openloop_mode:
        resolved_mode = "openloop"
    else:
        resolved_mode = scorer.probe_logprob_capability()

    print(
        f"[{args.worker}] arm={arm} split={phase}({len(task_ids)}) use_memory={use_memory} "
        f"openloop={openloop_mode} tage_mode={resolved_mode} resume_from={len(existing)} offset={offset} "
        f"max_steps={ep_max_steps} max_tokens={args.max_tokens} transport={args.transport} "
        f"c8_diff_threshold={args.c8_diff_threshold}",
        flush=True,
    )

    try:
        for i in range(len(existing), limit):
            pos = offset + i  # global index for retrieval, creation, credit, quarantine and C8
            tid = task_ids[i]
            overhead.reset_overhead()
            transport.reset_embed_counter()

            if not use_memory:
                retrieval = RetrievalResult(
                    arm=arm,
                    task_id=tid,
                    task_idx=pos,
                    formatted_memory="",
                    inject_mode="none",
                    debug={"reason": "no_memory", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None},
                )
                chosen_nodes: list[dict[str, Any]] = []
                qvec = None
            else:
                assert flat_store is not None and ledger is not None
                task_meta = Task.load(tid, load_ground_truth=False)
                qvec = transport.embed_texts([str(task_meta.instruction).strip()])[0]
                retrieval, chosen_nodes = _retrieve_active(flat_store, ledger, qvec, arm, tid, pos, top_k=args.top_k)

            row, step_recs = _run_aw_episode(
                tid, pos, retrieval, transport, ep_max_steps, args.run_tag, args.worker, world_root
            )
            if row["status"] == "error":
                raise RuntimeError(f"Episode error on {tid}: {row['error']}")

            if not use_memory:
                row.update(
                    overhead_llm_calls=0,
                    overhead_input_tokens=0,
                    overhead_output_tokens=0,
                    overhead_reasoning_tokens=0,
                    overhead_latency_s=0.0,
                    extract_llm_calls=0,
                    tage_mode="none",
                    tage_calls=0,
                    tage_diff_steps=0,
                    tage_probed_steps=0,
                    tage_r_ref=None,
                    tage_anchor_added=False,
                    tage_n_anchors=0,
                    quarantined_id=None,
                    quarantine_reason="",
                    n_active_ledger=0,
                    n_quarantined_ledger=0,
                    tage_updates={},
                    pair_cos_mean=None,
                    pair_cos_ge70=None,
                    embed_calls=0,
                    total_llm_calls=int(row["actor_llm_calls"]),
                    total_tokens=int(row["actor_total_tokens"]),
                )
            else:
                assert flat_store is not None and ledger is not None
                r_ref_pre = ledger.estimate_r_ref(qvec)
                if openloop_mode or not chosen_nodes:
                    tage_diag: dict[str, Any] = {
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
                    }
                else:
                    tage_diag = scorer.evaluate_episode_disagreements(
                        step_records=step_recs,
                        nodes=chosen_nodes,
                        format_prompt_fn=_fmt_aw_prompt,
                        parse_action_fn=_parse_aw_action_only,
                        bench="appworld",
                        reward=1.0 if row["correct"] else 0.0,
                        r_ref=r_ref_pre,
                        max_stage2_steps=config["max_stage2_steps"],
                        include_naive_and_bb=False,
                    )
                node_meta_map = {str(n["id"]): n for n in chosen_nodes}
                ledger_res = ledger.update_episode(
                    retrieved_ids=[str(n["id"]) for n in chosen_nodes],
                    excl_by_id=tage_diag["excl_by_id"],
                    reward=1.0 if row["correct"] else 0.0,
                    qvec=qvec,
                    ep_idx=pos,
                    n_steps=int(row["steps"]),
                    n_diff_steps=int(tage_diag["n_diff_steps"]),
                    n_probed_steps=int(tage_diag["n_probed_steps"]),
                    openloop_mode=openloop_mode,
                    node_meta_map=node_meta_map,
                )
                ingest_meta = flat_store.ingest(
                    query=row["query"],
                    action_events=row["action_events"],
                    is_correct=bool(row["correct"]),
                    score=float(row["score"]),
                    step_count=int(row["steps"]),
                    task_id=tid,
                    task_idx=pos,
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
                    c8_diff_rate=ledger_res["c8_diff_rate"],
                    tage_skip_reason=next((d["skip_reason"] for d in tage_diag.get("step_details", [])
                                           if "skip_reason" in d), None),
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

            # Drop bulky prompt/output text from jsonl after ingest (keep compact trace metadata)
            row_to_save = dict(row, max_tokens=args.max_tokens, max_steps=ep_max_steps,
                               c8_diff_threshold=args.c8_diff_threshold)
            row_to_save["action_events"] = [
                {
                    "step": a["step"],
                    "action_type": a["action_type"],
                    "code": a["code"][:800],
                    "invalid": a["invalid"],
                    "task_completed": a["task_completed"],
                    **({"raw_head": a["raw_head"]} if "raw_head" in a else {}),
                }
                for a in row["action_events"]
            ]
            if args.split == "train_dev":
                row_to_save.update(split=phase, split_idx=i, state_sha256=c8.state_hash(out_dir))
                if parent_hash is not None and i == 0:
                    row_to_save["initial_state_sha256"] = parent_hash
            append_jsonl(arm_path, row_to_save)
            if (i + 1) == limit or (i + 1) % 5 == 0 or i == 0:
                print(
                    f"[{args.worker}] {phase} {i+1}/{len(task_ids)} {tid} ok={row['correct']} "
                    f"steps={row['steps']} calls={row['total_llm_calls']} "
                    f"diff={row['tage_diff_steps']}/{row['steps']} q={row['quarantined_id']}",
                    flush=True,
                )
    finally:
        shutil.rmtree(world_root, ignore_errors=True)


if __name__ == "__main__":
    main()
