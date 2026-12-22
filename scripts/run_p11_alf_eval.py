#!/usr/bin/env python3
"""P1-1 Balanced Interleaved 2x2 Runner (A/B/C/D x 6 Heat tasks x 4 repeats = 96 episodes).

Guarantees:
  - Strictly read-only Exp3B Mode B S6 snapshot (vecs.flags.writeable=False + SHA-256 per episode).
  - Interleaved Latin-square execution order (R1: ABCD, R2: BCDA, R3: CDAB, R4: DABC), concurrency=1.
  - Probes explicit `seed` parameter support at startup; logs seed_supported & seed_used honestly.
  - Captures full action history, observations, item-state trace, formatted memory, and Step-1 prompt SHA-256.
  - Verifies exact A==C and B==D Step-1 prompt identity on negative control task within every repeat.
  - Smoke mode writes strictly under <run_dir>/smoke/ so formal eval_*.jsonl stay 100% clean.
"""

from __future__ import annotations

import argparse
import datetime as dt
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

from causal_retriever import CausalHyperSkillRetriever, DEFAULT_RUN_DIR, _format_memory
from p11_alf_core import (
    ALL_HEAT_TASK_IDS,
    BALANCED_SCHEDULE,
    MAIN_INTERVENTION_TASK_IDS,
    NEG_CONTROL_TASK_ID,
    REPEAT_SEEDS,
    SKILL_H_ID,
    SKILL_R_ID,
    apply_p11_override,
    parse_heat_episode_strict,
    sha256_json,
    sha256_text,
)
from run_probe import ZeroTokenBreakerError, append_jsonl
from run_v5_alf_online import ALF_M12_QUERY_CACHE, ALF_Q3_CACHE, OnlineFlatStore, _l2_normalize, load_existing_rows
from run_v6_p1_alf import _retrieve_active
from run_v6_p2_exp3b import state_hash
from skill_evolution.adapters.alfworld import ACTOR_INSTRUCTIONS, open_game, reset_game
from skill_evolution.adapters.scienceworld_exec import parse_command, wrap_memory_guidance
from skill_evolution.alfworld_tasks import ALFWorldTask
from tage_core import TageLedger, make_tage_transport

RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")
DEFAULT_SRC_EXP3B = str(RUNS_ROOT / "colab_v6_p2_exp3b_20261221_r1" / "exp3b_mode_b")
EXPECTED_STATE_SHA = "42493792b1b90b1d873a1c8a182b93078c76448b8d00d34944711dacc4da9539"


def _attach_seed_hook(transport: Any) -> dict[str, Any]:
    state: dict[str, Any] = {"supported": False, "seed": None}
    orig_build = transport._build_payload

    def _patched_build(messages: list[dict[str, str]]) -> dict[str, Any]:
        payload = orig_build(messages)
        if state["supported"] and state["seed"] is not None:
            payload["seed"] = int(state["seed"])
        return payload

    transport._build_payload = _patched_build
    return state


def _probe_seed_support(transport: Any, seed_state: dict[str, Any], is_mock: bool) -> bool:
    if is_mock:
        seed_state["supported"] = False
        seed_state["seed"] = None
        return False
    seed_state["supported"] = True
    seed_state["seed"] = 1001
    try:
        _ = transport.complete([{"role": "user", "content": "Reply with: ok"}], admissible=["ok"])
        transport.reset_counters()
        return True
    except Exception:
        seed_state["supported"] = False
        seed_state["seed"] = None
        transport.reset_counters()
        return False


def _run_alf_episode_rich(
    task_entry: dict[str, Any],
    formatted_memory: str,
    transport: Any,
    max_steps: int,
) -> dict[str, Any]:
    task = ALFWorldTask(
        task_id=task_entry["task_id"],
        family=task_entry["family"],
        game_path=Path(task_entry["game_path"]),
        game_sha256=task_entry["game_sha256"],
    )
    transport.reset_counters()
    started = time.perf_counter()
    actions: list[dict[str, Any]] = []
    error: str | None = None
    won = False
    score = 0.0
    done = False
    prev_command: str | None = None
    step1_prompt_sha = ""
    wrapped_mem = wrap_memory_guidance(formatted_memory) if formatted_memory else ""

    with open_game(task, max_steps) as env:
        initial = reset_game(env, task)
        admissible = set(initial.admissible_commands)
        base_prompt = (
            f"{ACTOR_INSTRUCTIONS}\n\n"
            f"Goal: {initial.instruction}\n\n"
            f"Initial observation:\n{initial.observation}"
        )
        history = ""
        for step in range(1, max_steps + 1):
            prompt = f"{base_prompt}\n\n{wrapped_mem}" if wrapped_mem else base_prompt
            turn = f"{prompt}\n{history}\nAction {step}/{max_steps}:"
            if step == 1:
                step1_prompt_sha = sha256_text(turn)
            try:
                reply = transport.complete(
                    [{"role": "user", "content": turn}],
                    admissible=list(admissible),
                )
            except ZeroTokenBreakerError:
                raise
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                break
            command = parse_command(reply)
            observations, scores, dones, infos = env.step([command])
            observation = str(observations[0])
            score = float(scores[0])
            won = bool(infos["won"][0])
            done = bool(dones[0])
            nothing = "nothing happens" in observation.casefold()
            invalid = (command not in admissible) or nothing
            repeated = prev_command is not None and command == prev_command
            actions.append(
                {
                    "step": step,
                    "command": command,
                    "observation": observation,
                    "score": score,
                    "won": won,
                    "invalid": invalid,
                    "nothing_happens": nothing,
                    "repeated": repeated,
                    "admissible_count": len(admissible),
                    "memory_active": bool(wrapped_mem),
                }
            )
            if done or (won and score > 0):
                break
            prev_command = command
            admissible = set(infos["admissible_commands"][0])
            history += f"\n{step}. {command}\n{observation}\n"

    correct = bool(won) and score > 0 and error is None
    return {
        "status": "error" if error else "success",
        "error": error,
        "correct": correct,
        "won": bool(won),
        "score": score,
        "terminated": bool(done),
        "steps": len(actions),
        "invalid_actions": sum(1 for a in actions if a["invalid"]),
        "nothing_happens": sum(1 for a in actions if a["nothing_happens"]),
        "consec_repeats": sum(1 for a in actions if a["repeated"]),
        "actor_llm_calls": int(transport.calls),
        "actor_input_tokens": int(transport.input_tokens),
        "actor_output_tokens": int(transport.output_tokens),
        "actor_reasoning_tokens": int(transport.reasoning_tokens),
        "actor_total_tokens": int(transport.input_tokens + transport.output_tokens),
        "latency_s": round(time.perf_counter() - started, 3),
        "instruction": str(initial.instruction),
        "initial_observation": str(initial.observation),
        "init_fingerprint_sha256": str(initial.fingerprint),
        "step1_actor_prompt_sha256": step1_prompt_sha,
        "action_events": actions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P1-1 balanced 2x2 ALFWorld evaluator")
    parser.add_argument("--worker", default="p11_eval")
    parser.add_argument("--src-exp3b-dir", default=DEFAULT_SRC_EXP3B)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--q3-cache", default=str(ALF_Q3_CACHE))
    parser.add_argument("--m12-query-cache", default=str(ALF_M12_QUERY_CACHE))
    args = parser.parse_args()

    run_dir = RUNS_ROOT / args.run_tag
    src_dir = Path(args.src_exp3b_dir)
    out_dir = (run_dir / "smoke") if args.smoke else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (out_dir / ".p11_eval.lock").open("a")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    pre_sha = state_hash(src_dir, "tage")
    if pre_sha != EXPECTED_STATE_SHA:
        raise RuntimeError(f"Exp3B snapshot SHA mismatch: {pre_sha}")

    override_maps = {
        g: json.loads((run_dir / f"override_map_{g}.json").read_text(encoding="utf-8"))
        for g in ("A", "B", "C", "D")
    }
    override_shas = {g: sha256_json(override_maps[g]) for g in ("A", "B", "C", "D")}
    g0_by = {
        str(r["task_id"]): r
        for r in load_existing_rows(src_dir / "eval_after_stage6__exp3b_mode_b.jsonl")
    }

    if args.smoke:
        task_ids = [MAIN_INTERVENTION_TASK_IDS[0], NEG_CONTROL_TASK_ID]
        n_repeats = 1
    else:
        task_ids = list(ALL_HEAT_TASK_IDS)
        n_repeats = args.repeats

    is_mock = args.transport == "mock"
    ep_max_steps = min(args.max_steps, 4) if is_mock else args.max_steps
    if is_mock and not args.model:
        args.model = "mock-alfworld"

    base_ret = CausalHyperSkillRetriever(run_dir=DEFAULT_RUN_DIR)
    raw_tasks = {str(t["task_id"]): t for t in base_ret.select_tasks("full134")}
    m12_q_texts = [str(x) for x in np.load(args.m12_query_cache, allow_pickle=False)["texts"].tolist()]
    q3_q_vecs = _l2_normalize(np.asarray(np.load(args.q3_cache, allow_pickle=False)["q_vecs"], dtype=np.float32))

    flat_store = OnlineFlatStore(
        src_dir / "flat_store",
        embed_fn=lambda _t: (_ for _ in ()).throw(AssertionError("Embedding calls forbidden!")),
        dedup_threshold=0.90,
        top_k=args.top_k,
    )
    if flat_store.vecs.size > 0:
        flat_store.vecs.flags.writeable = False
    ledger = TageLedger.load(src_dir / "tage_ledger.json")

    # Pre-check existing checkpoint rows by (group, repeat, task_id).
    group_paths = {g: out_dir / f"eval_{g}.jsonl" for g in ("A", "B", "C", "D")}
    events_path = out_dir / "action_state_events.jsonl"
    done_keys: dict[tuple[str, int, str], dict[str, Any]] = {}
    for g, p in group_paths.items():
        for r in load_existing_rows(p):
            key = (g, int(r["repeat"]), str(r["task_id"]))
            if r.get("override_sha256") != override_shas[g]:
                raise RuntimeError(f"Resume override_sha256 mismatch on {key}")
            done_keys[key] = r

    total_eps = len(task_ids) * 4 * n_repeats
    transport = make_tage_transport(args, bench="alfworld")
    seed_state = _attach_seed_hook(transport)
    seed_supported = _probe_seed_support(transport, seed_state, is_mock)

    if not args.smoke:
        cfg_path = run_dir / "config.json"
        if cfg_path.is_file():
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_data["seed_supported"] = seed_supported
            cfg_data["model_resolved"] = str(transport.model_id)
            cfg_data["eval_started_utc"] = cfg_data.get("eval_started_utc") or dt.datetime.now(dt.timezone.utc).isoformat()
            cfg_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[p11_eval] tasks={len(task_ids)} repeats={n_repeats} total={total_eps} "
        f"resume={len(done_keys)} seed_supported={seed_supported} max_steps={ep_max_steps} "
        f"max_tokens={args.max_tokens} temp={args.temperature} smoke={args.smoke} out={out_dir}",
        flush=True,
    )

    seq_idx = len(done_keys)
    try:
        for rep in range(1, n_repeats + 1):
            order = BALANCED_SCHEDULE[((rep - 1) % 4) + 1]
            rep_seed = REPEAT_SEEDS.get(rep, 1000 * rep + rep)
            neg_shas: dict[str, str] = {}
            for tid in task_ids:
                te = raw_tasks[tid]
                tidx = int(te["task_idx"])
                q = str(te.get("instruction") or "").strip()
                if m12_q_texts[tidx].strip() != q:
                    raise RuntimeError(f"Q3 query cache mismatch on {tid}")
                base_res, chosen_nodes, _ = _retrieve_active(
                    flat_store, ledger.is_active, q3_q_vecs[tidx], "p11_eval", tid, tidx, top_k=args.top_k
                )
                ref = g0_by[tid]
                orig_sk_ids = [x["id"] for x in base_res.debug["skills_meta"]]
                orig_mk_ids = [x["id"] for x in base_res.debug["mistakes_meta"]]
                ref_sk_ids = [x["id"] for x in ref["retrieval_debug"]["skills_meta"]]
                ref_mk_ids = [x["id"] for x in ref["retrieval_debug"]["mistakes_meta"]]
                if orig_sk_ids != ref_sk_ids or orig_mk_ids != ref_mk_ids:
                    raise RuntimeError(f"Retrieval mismatch vs G0 on {tid}")
                chosen_sk = [n for n in chosen_nodes if n.get("type") == "skill"]
                chosen_mk = [n for n in chosen_nodes if n.get("type") == "mistake"]
                all_ids = orig_sk_ids + orig_mk_ids
                has_h = SKILL_H_ID in all_ids
                has_r = SKILL_R_ID in all_ids
                is_neg = tid == NEG_CONTROL_TASK_ID

                for grp in order:
                    key = (grp, rep, tid)
                    if key in done_keys:
                        if is_neg:
                            neg_shas[grp] = str(done_keys[key]["step1_actor_prompt_sha256"])
                        continue

                    if state_hash(src_dir, "tage") != EXPECTED_STATE_SHA:
                        raise RuntimeError(f"Exp3B snapshot mutated before {key}!")

                    ov_sk, ov_mk, ov_ids, ov_pos = apply_p11_override(
                        chosen_sk, chosen_mk, override_maps[grp]
                    )
                    fmt_mem = _format_memory([], ov_sk, ov_mk)
                    seed_state["seed"] = rep_seed if seed_supported else None
                    ep = _run_alf_episode_rich(te, fmt_mem, transport, ep_max_steps)
                    if ep["status"] == "error":
                        raise RuntimeError(f"Episode error on {key}: {ep['error']}")
                    if state_hash(src_dir, "tage") != EXPECTED_STATE_SHA:
                        raise RuntimeError(f"Exp3B snapshot mutated after {key}!")

                    strict_heat = parse_heat_episode_strict(
                        ep["action_events"],
                        correct=bool(ep["correct"]),
                        initial_observation=ep["initial_observation"],
                    )
                    seq_idx += 1
                    row = {
                        **ep,
                        "benchmark": "p11_alf_error_recovery",
                        "group": grp,
                        "repeat": rep,
                        "exec_seq_idx": seq_idx,
                        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "task_id": tid,
                        "task_idx": tidx,
                        "eval_family": str(te["family"]),
                        "has_skill_H": has_h,
                        "has_skill_R": has_r,
                        "is_negative_control": is_neg,
                        "override_sha256": override_shas[grp],
                        "orig_skills_ids": orig_sk_ids,
                        "orig_mistakes_ids": orig_mk_ids,
                        "overridden_ids": ov_ids,
                        "overridden_positions": ov_pos,
                        "memory_chars_orig": int(ref["retrieval_debug"]["memory_chars"]),
                        "memory_chars_used": len(fmt_mem),
                        "formatted_memory": fmt_mem,
                        "max_steps": ep_max_steps,
                        "max_tokens": args.max_tokens,
                        "temperature": args.temperature,
                        "seed_supported": seed_supported,
                        "seed_used": (rep_seed if seed_supported else None),
                        "model": str(transport.model_id),
                        "state_sha256": EXPECTED_STATE_SHA,
                        "strict_heat": {k: v for k, v in strict_heat.items() if k != "state_events"},
                    }
                    append_jsonl(group_paths[grp], row)
                    done_keys[key] = row

                    for sev in strict_heat["state_events"]:
                        append_jsonl(
                            events_path,
                            {
                                "group": grp,
                                "repeat": rep,
                                "task_id": tid,
                                "is_negative_control": is_neg,
                                **sev,
                            },
                        )

                    if is_neg:
                        neg_shas[grp] = row["step1_actor_prompt_sha256"]

                    print(
                        f"[p11_eval] {seq_idx}/{total_eps} R{rep} {grp} {tid[-8:]} "
                        f"ok={row['correct']} 1st_h={strict_heat['first_attempt_success']} "
                        f"rec={strict_heat['same_item_recovered']} h_ok={strict_heat['explicit_heat_success']} "
                        f"steps={row['steps']} mem={len(fmt_mem)}c",
                        flush=True,
                    )

            if len(neg_shas) == 4:
                if neg_shas["A"] != neg_shas["C"] or neg_shas["B"] != neg_shas["D"]:
                    raise AssertionError(f"Runtime negative-control prompt mismatch in R{rep}: {neg_shas}")
    finally:
        if hasattr(transport, "close"):
            transport.close()
        lock_file.close()
    print(f"[p11_eval] DONE ({seq_idx}/{total_eps}) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
