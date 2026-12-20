#!/usr/bin/env python3
"""Module 3 (v8): Official tau2-bench runner (retail=114, airline=50) for TAGE-Skill v2.

Runs inside /root/ww/envs/tau2_env/bin/python (zero networkx / skill_evolution deps).
Supports online evolution (--split base) and official split train->frozen test
(--split train_test) across:
  - v8_t2_base     : No-Memory baseline
  - v8_t2_noprune  : Append-only Q3 flat store (no scoring, no quarantine)
  - v8_t2_openloop : Open-loop pruning (e_i=1, same ledger & quarantine)
  - v8_t2_tage     : TAGE-Skill v2 Mode A (vllm_prompt_logprobs, C8=0.0)
  - v8_t2_mode_b   : TAGE-Skill v2 Mode B (blackbox_flip, C8=0.0)
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any

os.environ.setdefault("TAU2_DATA_DIR", "/root/ww/tau2-bench/data")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ["LOGURU_AUTOINIT"] = "False"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tau2_tage_core as core

RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")
DATA_ROOT = Path(os.environ.get("TAU2_DATA_DIR", "/root/ww/tau2-bench/data"))
STATE_FILES = ("tage_ledger.json", "flat_store/flat_store.json", "flat_store/flat_vecs.npz")

AGENT_MODEL = "v8-agent"
USER_MODEL = "v8-user"
JUDGE_MODEL = "v8-judge"
ORCH_SEED = 42

V8_T2_WORKERS: dict[str, dict[str, Any]] = {
    "v8_t2_base": {"kind": "base", "use_memory": False, "openloop": False, "noprune": False, "force_mode": None},
    "v8_t2_noprune": {"kind": "noprune", "use_memory": True, "openloop": False, "noprune": True, "force_mode": None},
    "v8_t2_openloop": {"kind": "openloop", "use_memory": True, "openloop": True, "noprune": False, "force_mode": None},
    "v8_t2_tage": {"kind": "tage", "use_memory": True, "openloop": False, "noprune": False, "force_mode": "logprob"},
    "v8_t2_mode_b": {"kind": "mode_b", "use_memory": True, "openloop": False, "noprune": False, "force_mode": "blackbox"},
}


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _order_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _state_hash(folder: Path) -> str:
    h = hashlib.sha256()
    for rel in STATE_FILES:
        h.update(hashlib.sha256((folder / rel).read_bytes()).digest())
    return h.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _check_run_config(out_dir: Path, config: dict[str, Any], existing: bool) -> None:
    path = out_dir / "run_config.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(k for k in set(saved) | set(config) if saved.get(k) != config.get(k))
        if changed:
            raise RuntimeError(f"Resume configuration mismatch: {changed}. Use a new run tag.")
    elif existing:
        raise RuntimeError("Cannot verify legacy run without run_config.json. Use a new run tag.")
    else:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(config, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)


def _load_domain(domain: str) -> tuple[Any, dict[str, Any], dict[str, list[str]]]:
    if domain == "retail":
        from tau2.domains.retail.environment import get_environment, get_tasks
    elif domain == "airline":
        from tau2.domains.airline.environment import get_environment, get_tasks
    else:
        raise ValueError(f"Unsupported domain: {domain}")
    tasks = {str(t.id): t for t in get_tasks(None)}
    split_path = DATA_ROOT / "tau2" / "domains" / domain / "split_tasks.json"
    splits = json.loads(split_path.read_text(encoding="utf-8")) if split_path.is_file() else {}
    return get_environment, tasks, {k: [str(x) for x in v] for k, v in splits.items()}


def _select_phases(domain: str, split: str, tasks: dict[str, Any], splits: dict[str, list[str]], is_mock: bool) -> dict[str, list[str]]:
    base_ids = [str(x) for x in (splits.get("base") or list(tasks.keys()))]
    require(all(tid in tasks for tid in base_ids), f"{domain}: split IDs missing from tasks")
    if split == "smoke4":
        return {"smoke4": base_ids[:4]}
    if split == "base":
        return {"base": base_ids[:7] if is_mock else base_ids}
    if split == "train_test":
        tr_ids = list(splits.get("train") or [])
        te_ids = list(splits.get("test") or [])
        require(bool(tr_ids) and bool(te_ids), f"{domain}: missing official train/test split")
        require(not (set(tr_ids) & set(te_ids)), f"{domain}: train/test overlap")
        if is_mock:
            return {"train": tr_ids[:5], "test": te_ids[:2]}
        return {"train": tr_ids, "test": te_ids}
    raise ValueError(f"Unsupported split: {split}")


def _serialize_history(messages: list[Any]) -> list[dict[str, Any]]:
    from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage

    hist: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, UserMessage):
            hist.append({"role": "user", "content": str(m.content or "")[:2000]})
        elif isinstance(m, AssistantMessage):
            entry: dict[str, Any] = {"role": "assistant"}
            if m.content:
                entry["content"] = str(m.content)[:2000]
            if m.tool_calls:
                entry["tool_calls"] = [
                    {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                    for tc in m.tool_calls
                ]
            hist.append(entry)
        elif isinstance(m, ToolMessage):
            hist.append({
                "role": "tool",
                "tool_call_id": m.id,
                "error": bool(m.error),
                "content": str(m.content or "")[:3000],
            })
    return hist


def format_tau2_actor_prompt(
    domain: str,
    policy: str,
    tools_schema: list[dict[str, Any]],
    memory_text: str,
    history: list[dict[str, Any]],
    agent_turn: int,
) -> str:
    payload: dict[str, Any] = {
        "domain": domain,
        "agent_turn": int(agent_turn),
        "history": history[-18:],
    }
    if memory_text.strip():
        payload["memory_guidance"] = memory_text.strip()
    tools_compact = json.dumps(tools_schema, ensure_ascii=False)
    mem_block = f"\n<memory_guidance>\n{memory_text.strip()}\n</memory_guidance>\n" if memory_text.strip() else ""
    return (
        "TAU2_JSON_ACTOR\n"
        "You are a customer service agent helping the user strictly according to <policy>.\n"
        "In each turn choose EXACTLY ONE action and respond strictly with ONE JSON object:\n"
        '- Call a tool: {"action": "tool_call", "name": "<tool_name>", "arguments": {<args>}}\n'
        '- Send a message to the user: {"action": "message", "content": "<reply text>"}\n'
        "Do NOT output markdown prose outside the JSON object.\n"
        f"\n<policy>\n{policy}\n</policy>\n"
        f"\n<tools>\n{tools_compact}\n</tools>\n"
        f"{mem_block}"
        f"\n<conversation_state>\n{json.dumps(payload, ensure_ascii=False)}\n</conversation_state>\n"
    )


def _format_step_prompt(rec: dict[str, Any], nodes: list[dict[str, Any]]) -> str:
    if not nodes:
        mem = ""
    else:
        sk = [n for n in nodes if n.get("type") == "skill"]
        mk = [n for n in nodes if n.get("type") == "mistake"]
        mem = core.format_tau2_memory(sk, mk)
    return format_tau2_actor_prompt(
        domain=rec["domain"],
        policy=rec["policy"],
        tools_schema=rec["tools_schema"],
        memory_text=mem,
        history=rec["history"],
        agent_turn=int(rec["agent_turn"]),
    )


def _install_tau2_llm_hook(transport_box: list[core.BaseTau2Transport], stats_box: list[dict[str, Any]], overhead_max_tokens: int) -> None:
    from litellm import ModelResponse
    import tau2.utils.llm_utils as llm_utils
    from tau2.evaluator import evaluator_nl_assertions

    def completion(*, model: str, messages: list[dict[str, Any]], tools: Any = None, tool_choice: Any = None, **kwargs: Any) -> Any:
        del tools, tool_choice, kwargs
        role = {USER_MODEL: "user", JUDGE_MODEL: "judge"}.get(model, "user")
        transport = transport_box[0]
        stats = stats_box[0]
        norm_msgs = []
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                text = "".join(str(p.get("text") or "") for p in c if isinstance(p, dict))
            else:
                text = "" if c is None else str(c)
            norm_msgs.append({"role": str(m.get("role") or "user"), "content": text})
        rf = {"type": "json_object"} if role == "judge" else None
        content, inp, out, rt = transport.complete_messages(
            norm_msgs,
            max_tokens_override=overhead_max_tokens,
            temperature_override=0.0,
            response_format=rf,
        )
        if role == "judge":
            content = core._strip_json_fences(content)
            if not content:
                content = "{}"
            stats["judge_calls"] += 1
            stats["judge_in"] += inp
            stats["judge_out"] += out
            stats["judge_rt"] += rt
        else:
            if not content.strip():
                content = "###STOP###"
            stats["user_calls"] += 1
            stats["user_in"] += inp
            stats["user_out"] += out
            stats["user_rt"] += rt
        return ModelResponse(
            id=f"v8-{role}",
            model=model,
            choices=[{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }],
            usage={"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out},
        )

    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = JUDGE_MODEL
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {"temperature": 0}
    llm_utils.completion = completion
    llm_utils.set_llm_log_dir(None)
    llm_utils.get_response_cost = lambda _: 0.0


def _build_transcript(messages: list[Any]) -> str:
    from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolMessage, UserMessage

    lines: list[str] = []
    for m in messages:
        if isinstance(m, UserMessage):
            lines.append(f"USER: {str(m.content or '')[:1000]}")
        elif isinstance(m, AssistantMessage):
            if m.tool_calls:
                calls = ", ".join(f"{tc.name}({json.dumps(tc.arguments, ensure_ascii=False)[:240]})" for tc in m.tool_calls)
                lines.append(f"AGENT_TOOL: {calls}")
            if m.content:
                lines.append(f"AGENT: {str(m.content)[:1000]}")
        elif isinstance(m, MultiToolMessage):
            for tm in m.tool_messages:
                lines.append(f"TOOL[{'ERR' if tm.error else 'OK'}]: {str(tm.content or '')[:600]}")
        elif isinstance(m, ToolMessage):
            lines.append(f"TOOL[{'ERR' if m.error else 'OK'}]: {str(m.content or '')[:600]}")
    return "\n".join(lines)


def _run_tau2_episode(
    *,
    domain: str,
    task_id: str,
    task_idx: int,
    env_factory: Any,
    task_obj: Any,
    store: core.Tau2FlatStore | None,
    ledger: core.Tau2TageLedger | None,
    use_memory: bool,
    top_k: int,
    transport: core.BaseTau2Transport,
    actor_max_tokens: int,
    max_steps: int,
    stats_box: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], np.ndarray | None, dict[str, Any], str]:
    from tau2.agent.llm_agent import LLMAgent
    from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage, UserMessage
    from tau2.data_model.semantic_communication import CommunicateScoring, SemanticCommunicateSettings
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner.simulation import run_simulation
    from tau2.user.user_simulator import UserSimulator

    stats = {
        "actor_calls": 0, "actor_in": 0, "actor_out": 0, "actor_rt": 0,
        "user_calls": 0, "user_in": 0, "user_out": 0, "user_rt": 0,
        "judge_calls": 0, "judge_in": 0, "judge_out": 0, "judge_rt": 0,
        "empty_actions": 0, "parse_fallbacks": 0, "tool_errors": 0,
    }
    stats_box[0] = stats
    transport.reset_embed_counter()

    environment = env_factory()
    task = task_obj.model_copy(deep=True)
    tools_schema = [t.openai_schema for t in environment.get_tools()]
    policy = environment.get_policy()

    class JsonMemoryAgent(LLMAgent):
        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self.retrieved = False
            self.opening_text = ""
            self.memory_text = ""
            self.chosen_nodes: list[dict[str, Any]] = []
            self.qvec: np.ndarray | None = None
            self.retrieval_debug: dict[str, Any] = {
                "reason": "no_memory" if not use_memory else "uninitialized",
                "memory_chars": 0,
                "pair_cos_mean": None,
                "pair_cos_ge70": None,
                "skills_meta": [],
                "mistakes_meta": [],
            }
            self.agent_turn = 0
            self.step_recs: list[dict[str, Any]] = []

        def _generate_next_message(self, message: Any, state: Any) -> AssistantMessage:
            had_tool_err = False
            if isinstance(message, MultiToolMessage):
                state.messages.extend(message.tool_messages)
                had_tool_err = any(bool(tm.error) for tm in message.tool_messages)
            else:
                state.messages.append(message)
                if isinstance(message, ToolMessage) and bool(message.error):
                    had_tool_err = True
            if had_tool_err:
                stats["tool_errors"] += 1
                if self.step_recs:
                    self.step_recs[-1]["friction"] = True

            if not self.retrieved:
                self.retrieved = True
                for m in state.messages:
                    if isinstance(m, UserMessage) and m.content:
                        self.opening_text = str(m.content).strip()
                        break
                if use_memory and store is not None and ledger is not None and self.opening_text:
                    self.qvec = transport.embed_texts([self.opening_text])[0]
                    self.memory_text, self.chosen_nodes, self.retrieval_debug = store.retrieve_active(
                        ledger, self.qvec, top_k=top_k
                    )

            self.agent_turn += 1
            hist_snap = _serialize_history(state.messages)
            prompt = format_tau2_actor_prompt(
                domain=domain,
                policy=policy,
                tools_schema=tools_schema,
                memory_text=self.memory_text,
                history=hist_snap,
                agent_turn=self.agent_turn,
            )
            reply, inp, out, rt = transport.complete_messages(
                [{"role": "user", "content": prompt}],
                max_tokens_override=actor_max_tokens,
                temperature_override=0.0,
            )
            stats["actor_calls"] += 1
            stats["actor_in"] += inp
            stats["actor_out"] += out
            stats["actor_rt"] += rt

            act_dict, act_json, fallback = core.parse_tau2_action(reply)
            if fallback:
                stats["parse_fallbacks"] += 1
            if act_dict is None:
                stats["empty_actions"] += 1
                self.step_recs.append({
                    "step": self.agent_turn,
                    "domain": domain,
                    "policy": policy,
                    "tools_schema": tools_schema,
                    "history": hist_snap,
                    "agent_turn": self.agent_turn,
                    "action_json": "",
                    "friction": True,
                })
                return AssistantMessage(
                    role="assistant",
                    content="I need a moment to check your request. Could you please confirm the relevant ID or details?",
                )

            self.step_recs.append({
                "step": self.agent_turn,
                "domain": domain,
                "policy": policy,
                "tools_schema": tools_schema,
                "history": hist_snap,
                "agent_turn": self.agent_turn,
                "action_json": act_json,
                "friction": False,
            })
            if act_dict["action"] == "tool_call":
                tc = ToolCall(
                    id=f"call_{self.agent_turn}",
                    name=str(act_dict["name"]),
                    arguments=dict(act_dict["arguments"]),
                    requestor="assistant",
                )
                return AssistantMessage(role="assistant", content=None, tool_calls=[tc])
            return AssistantMessage(role="assistant", content=str(act_dict["content"]))

    agent = JsonMemoryAgent(
        tools=environment.get_tools(),
        domain_policy=policy,
        llm=AGENT_MODEL,
        llm_args={"temperature": 0},
    )
    user = UserSimulator(
        llm=USER_MODEL,
        instructions=str(task.user_scenario),
        tools=environment.get_user_tools() if environment.user_tools is not None else None,
        llm_args={"temperature": 0},
    )
    orch = Orchestrator(
        domain=domain,
        agent=agent,
        user=user,
        environment=environment,
        task=task,
        max_steps=max_steps,
        seed=ORCH_SEED,
    )
    t0 = time.perf_counter()
    simulation = run_simulation(
        orch,
        communicate_scoring=CommunicateScoring(
            judge=SemanticCommunicateSettings(model=JUDGE_MODEL, model_args={"temperature": 0}),
        ),
    )
    elapsed = time.perf_counter() - t0
    if simulation.reward_info is None:
        raise RuntimeError(f"Official tau2 evaluation returned no reward on {domain}/{task_id}")
    reward = float(simulation.reward_info.reward)
    correct = reward >= (1.0 - 1e-6)
    transcript = _build_transcript(simulation.messages)
    breakdown = {
        str(k): float(v) for k, v in (simulation.reward_info.reward_breakdown or {}).items()
    }
    row: dict[str, Any] = {
        "benchmark": f"tau2_{domain}",
        "domain": domain,
        "task_id": str(task_id),
        "task_idx": int(task_idx),
        "status": "success",
        "error": "",
        "correct": bool(correct),
        "reward": round(reward, 6),
        "score": round(reward, 6),
        "reward_breakdown": breakdown,
        "termination_reason": str(simulation.termination_reason),
        "actor_turns": int(agent.agent_turn),
        "steps": int(orch.step_count),
        "tool_errors": stats["tool_errors"],
        "empty_actions": stats["empty_actions"],
        "parse_fallbacks": stats["parse_fallbacks"],
        "actor_llm_calls": stats["actor_calls"],
        "actor_input_tokens": stats["actor_in"],
        "actor_output_tokens": stats["actor_out"],
        "actor_reasoning_tokens": stats["actor_rt"],
        "user_llm_calls": stats["user_calls"],
        "user_input_tokens": stats["user_in"],
        "user_output_tokens": stats["user_out"],
        "user_reasoning_tokens": stats["user_rt"],
        "judge_llm_calls": stats["judge_calls"],
        "judge_input_tokens": stats["judge_in"],
        "judge_output_tokens": stats["judge_out"],
        "judge_reasoning_tokens": stats["judge_rt"],
        "embed_calls": int(transport.embed_calls),
        "memory_injected": bool(agent.memory_text),
        "memory_chars": len(agent.memory_text),
        "retrieved_ids": [str(n["id"]) for n in agent.chosen_nodes],
        "retrieval_debug": agent.retrieval_debug,
        "pair_cos_mean": agent.retrieval_debug.get("pair_cos_mean"),
        "pair_cos_ge70": agent.retrieval_debug.get("pair_cos_ge70"),
        "opening_text": agent.opening_text[:1000],
        "latency_s": round(elapsed, 3),
        "model": transport.model_id,
    }
    return row, agent.step_recs, agent.chosen_nodes, agent.qvec, agent.retrieval_debug, transcript


def _run_phase(
    *,
    args: argparse.Namespace,
    spec: dict[str, Any],
    base_cfg: dict[str, Any],
    phase_name: str,
    task_ids: list[str],
    out_dir: Path,
    frozen_src_dir: Path | None,
    offset: int,
    env_factory: Any,
    tasks: dict[str, Any],
    transport: core.BaseTau2Transport,
    scorer: core.Tau2TageScorer | None,
    stats_box: list[dict[str, Any]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    wk = args.worker
    use_memory = bool(spec["use_memory"])
    is_frozen = frozen_src_dir is not None
    log_path = out_dir / f"{wk}__r1.jsonl"
    existing = _load_jsonl(log_path)
    require([r["task_id"] for r in existing] == task_ids[: len(existing)], f"{wk}/{phase_name}: resume task order mismatch")

    store: core.Tau2FlatStore | None = None
    ledger: core.Tau2TageLedger | None = None
    ledger_path = out_dir / "tage_ledger.json"
    frozen_sha: str | None = None

    if use_memory:
        if is_frozen:
            assert frozen_src_dir is not None
            frozen_sha = _state_hash(frozen_src_dir)
            ledger = core.Tau2TageLedger.load(frozen_src_dir / "tage_ledger.json")
            store = core.Tau2FlatStore(frozen_src_dir / "flat_store", embed_fn=transport.embed_texts, dedup_threshold=0.90, top_k=args.top_k)
            store.vecs.flags.writeable = False
            require(
                store.episode_count == ledger.episode_count == offset,
                f"{wk}: frozen source desync store={store.episode_count} ledger={ledger.episode_count} offset={offset}",
            )
        else:
            store = core.Tau2FlatStore(out_dir / "flat_store", embed_fn=transport.embed_texts, dedup_threshold=0.90, top_k=args.top_k)
            ledger = core.Tau2TageLedger.load(ledger_path) if ledger_path.is_file() else core.Tau2TageLedger(c8_diff_threshold=args.c8_diff_threshold)
            require(ledger.c8_diff_threshold == args.c8_diff_threshold, f"{wk}: ledger threshold mismatch")
            require(
                store.episode_count == ledger.episode_count == (offset + len(existing)),
                f"{wk}: resume desync expected={offset + len(existing)} store={store.episode_count} ledger={ledger.episode_count}",
            )
            if existing:
                require(existing[-1].get("state_sha256") == _state_hash(out_dir), f"{wk}: saved state disagrees with last row")

    if len(existing) >= len(task_ids):
        return

    resolved_mode = "frozen" if is_frozen else (
        "none" if not use_memory else (
            "noprune" if spec["noprune"] else (
                "openloop" if spec["openloop"] else scorer.probe_logprob_capability()  # type: ignore[union-attr]
            )
        )
    )
    print(
        f"[{wk}] domain={args.domain} phase={phase_name}({len(task_ids)}) resume={len(existing)} "
        f"mode={resolved_mode} max_steps={base_cfg['max_steps']} max_tokens={args.max_tokens} transport={args.transport}",
        flush=True,
    )

    for i in range(len(existing), len(task_ids)):
        tid = task_ids[i]
        pos = offset + i
        if is_frozen and frozen_src_dir is not None:
            require(_state_hash(frozen_src_dir) == frozen_sha, f"{wk}: frozen source state mutated!")
        row, step_recs, chosen_nodes, qvec, _, transcript = _run_tau2_episode(
            domain=args.domain,
            task_id=tid,
            task_idx=pos,
            env_factory=env_factory,
            task_obj=tasks[tid],
            store=store,
            ledger=ledger,
            use_memory=use_memory,
            top_k=args.top_k,
            transport=transport,
            actor_max_tokens=args.max_tokens,
            max_steps=base_cfg["max_steps"],
            stats_box=stats_box,
        )

        ext_calls = ext_in = ext_out = ext_rt = 0
        tage_calls = tage_in = tage_out = tage_rt = 0
        tage_diff_steps = tage_probed_steps = 0
        tage_r_ref: float | None = None
        tage_anchor_added = False
        tage_skip_reason: str | None = None
        tage_updates: dict[str, Any] = {}
        quar_id: str | None = None
        quar_reason = ""
        n_active = sum(1 for e in ledger.entries.values() if e["status"] == "active") if ledger else 0
        n_quar = sum(1 for e in ledger.entries.values() if e["status"] == "quarantined") if ledger else 0
        n_anchors = len(ledger.anchor_rewards) if ledger else 0
        extraction_ok = True
        ingest_extra: dict[str, Any] = {}

        if use_memory and not is_frozen:
            assert store is not None and ledger is not None
            if spec["noprune"]:
                ingest_meta = store.ingest(
                    domain=args.domain,
                    query=row["opening_text"],
                    transcript=transcript,
                    is_correct=bool(row["correct"]),
                    reward=float(row["reward"]),
                    task_id=tid,
                    task_idx=pos,
                    transport=transport,
                    overhead_max_tokens=args.overhead_max_tokens,
                )
                for nd in store.nodes:
                    ledger.ensure_node(nd["id"], created_ep=int(nd["created_ep"]), ntype=str(nd["type"]), name=str(nd["name"]))
                ledger.episode_count += 1
                ledger.save(ledger_path)
                extraction_ok = bool(ingest_meta.pop("extraction_ok"))
                ext_calls = int(ingest_meta.pop("extract_llm_calls"))
                ext_in = int(ingest_meta.pop("extract_input_tokens"))
                ext_out = int(ingest_meta.pop("extract_output_tokens"))
                ext_rt = int(ingest_meta.pop("extract_reasoning_tokens"))
                ingest_extra = ingest_meta
            else:
                if spec["openloop"] or not chosen_nodes:
                    tage_diag: dict[str, Any] = {
                        "mode": resolved_mode,
                        "n_diff_steps": 0,
                        "n_probed_steps": 0,
                        "excl_by_id": {},
                        "step_details": [],
                        "tage_calls": 0,
                        "tage_input_tokens": 0,
                        "tage_output_tokens": 0,
                        "tage_reasoning_tokens": 0,
                    }
                else:
                    assert scorer is not None
                    tage_diag = scorer.evaluate_episode_disagreements(
                        step_records=step_recs,
                        nodes=chosen_nodes,
                        format_prompt_fn=_format_step_prompt,
                        reward=float(row["reward"]),
                        r_ref=ledger.estimate_r_ref(qvec),
                        max_stage2_steps=1,
                    )
                node_meta_map = {str(n["id"]): n for n in chosen_nodes}
                lres = ledger.update_episode(
                    retrieved_ids=[str(n["id"]) for n in chosen_nodes],
                    excl_by_id=tage_diag["excl_by_id"],
                    reward=float(row["reward"]),
                    qvec=qvec,
                    ep_idx=pos,
                    n_steps=max(1, int(row["actor_turns"])),
                    n_diff_steps=int(tage_diag["n_diff_steps"]),
                    n_probed_steps=int(tage_diag["n_probed_steps"]),
                    openloop_mode=bool(spec["openloop"]),
                    node_meta_map=node_meta_map,
                )
                ingest_meta = store.ingest(
                    domain=args.domain,
                    query=row["opening_text"],
                    transcript=transcript,
                    is_correct=bool(row["correct"]),
                    reward=float(row["reward"]),
                    task_id=tid,
                    task_idx=pos,
                    transport=transport,
                    overhead_max_tokens=args.overhead_max_tokens,
                )
                for nd in store.nodes:
                    ledger.ensure_node(nd["id"], created_ep=int(nd["created_ep"]), ntype=str(nd["type"]), name=str(nd["name"]))
                ledger.save(ledger_path)
                extraction_ok = bool(ingest_meta.pop("extraction_ok"))
                ext_calls = int(ingest_meta.pop("extract_llm_calls"))
                ext_in = int(ingest_meta.pop("extract_input_tokens"))
                ext_out = int(ingest_meta.pop("extract_output_tokens"))
                ext_rt = int(ingest_meta.pop("extract_reasoning_tokens"))
                ingest_extra = ingest_meta
                tage_calls = int(tage_diag["tage_calls"])
                tage_in = int(tage_diag["tage_input_tokens"])
                tage_out = int(tage_diag["tage_output_tokens"])
                tage_rt = int(tage_diag["tage_reasoning_tokens"])
                tage_diff_steps = int(tage_diag["n_diff_steps"])
                tage_probed_steps = int(tage_diag["n_probed_steps"])
                tage_r_ref = lres["r_ref"]
                tage_anchor_added = bool(lres["anchor_added"])
                tage_skip_reason = next(
                    (d["skip_reason"] for d in tage_diag.get("step_details", []) if "skip_reason" in d),
                    None,
                )
                tage_updates = lres["updates"]
                quar_id = lres["quarantined_id"]
                quar_reason = lres["quarantine_reason"]
                n_anchors = int(lres["n_anchors"])
            n_active = sum(1 for e in ledger.entries.values() if e["status"] == "active")
            n_quar = sum(1 for e in ledger.entries.values() if e["status"] == "quarantined")

        total_calls = row["actor_llm_calls"] + row["user_llm_calls"] + row["judge_llm_calls"] + ext_calls + tage_calls
        total_tokens = (
            row["actor_input_tokens"] + row["actor_output_tokens"]
            + row["user_input_tokens"] + row["user_output_tokens"]
            + row["judge_input_tokens"] + row["judge_output_tokens"]
            + ext_in + ext_out + tage_in + tage_out
        )
        row.update(
            arm=wk,
            split=phase_name,
            split_idx=i,
            frozen_eval=is_frozen,
            max_steps=base_cfg["max_steps"],
            max_tokens=args.max_tokens,
            c8_diff_threshold=args.c8_diff_threshold,
            tage_mode=resolved_mode,
            extract_llm_calls=ext_calls,
            extraction_ok=extraction_ok,
            tage_calls=tage_calls,
            tage_diff_steps=tage_diff_steps,
            tage_probed_steps=tage_probed_steps,
            tage_r_ref=tage_r_ref,
            tage_anchor_added=tage_anchor_added,
            tage_skip_reason=tage_skip_reason,
            tage_n_anchors=n_anchors,
            tage_updates=tage_updates,
            quarantined_id=quar_id,
            quarantine_reason=quar_reason,
            n_active_ledger=n_active,
            n_quarantined_ledger=n_quar,
            total_llm_calls=total_calls,
            total_tokens=total_tokens,
            **ingest_extra,
        )
        if use_memory and not is_frozen:
            row["state_sha256"] = _state_hash(out_dir)
        elif is_frozen:
            row["train_state_sha256"] = frozen_sha
            require(_state_hash(frozen_src_dir) == frozen_sha, f"{wk}: frozen source mutated after episode {tid}")
        _append_jsonl(log_path, row)
        if i == 0 or (i + 1) % 5 == 0 or (i + 1) == len(task_ids):
            print(
                f"[{wk}] {phase_name} {i+1}/{len(task_ids)} id={tid} ok={row['correct']} rew={row['reward']:.2f} "
                f"turns={row['actor_turns']} calls={total_calls} diff={tage_diff_steps}/{row['actor_turns']} q={quar_id}",
                flush=True,
            )


def _exact_mcnemar(a: list[int], b: list[int]) -> tuple[int, int, float]:
    w = sum(1 for x, y in zip(a, b) if x and not y)
    l = sum(1 for x, y in zip(a, b) if y and not x)
    n = w + l
    if n == 0:
        return 0, 0, 1.0
    p = min(1.0, 2.0 * sum(comb(n, k) for k in range(min(w, l) + 1)) / (2**n))
    return w, l, p


def summarize(root: Path) -> tuple[dict[str, Any], str]:
    worker_dirs = [root / wk for wk in V8_T2_WORKERS if (root / wk / "run_config.json").is_file()]
    require(bool(worker_dirs), f"No completed tau2 worker directories found under {root}")
    cfgs = [json.loads((d / "run_config.json").read_text(encoding="utf-8")) for d in worker_dirs]
    split = cfgs[0]["split"]
    domain = cfgs[0]["domain"]
    is_mock = cfgs[0]["transport"] == "mock"
    eval_phase = "test" if split == "train_test" else split

    arms_out: list[dict[str, Any]] = []
    hits_by_arm: dict[str, list[int]] = {}
    ref_ids: list[str] | None = None

    for d, cfg in zip(worker_dirs, cfgs):
        wk = cfg["worker"]
        phase_dir = (d / eval_phase) if split == "train_test" else d
        rows = _load_jsonl(phase_dir / f"{wk}__r1.jsonl")
        expected_n = cfg["phase_counts"][eval_phase]
        require(len(rows) == expected_n, f"{wk}: incomplete {eval_phase} ({len(rows)}/{expected_n})")
        ids = [r["task_id"] for r in rows]
        if ref_ids is None:
            ref_ids = ids
        require(ids == ref_ids, f"{wk}: task_id order mismatch vs peers")

        n = len(rows)
        ok = sum(int(bool(r["correct"])) for r in rows)
        mean_rew = sum(float(r["reward"]) for r in rows) / n
        turns = sum(int(r["actor_turns"]) for r in rows) / n
        env_st = sum(int(r["steps"]) for r in rows) / n
        act_c = sum(int(r["actor_llm_calls"]) for r in rows) / n
        usr_c = sum(int(r["user_llm_calls"]) for r in rows) / n
        jdg_c = sum(int(r["judge_llm_calls"]) for r in rows) / n
        ext_c = sum(int(r["extract_llm_calls"]) for r in rows) / n
        tg_c = sum(int(r["tage_calls"]) for r in rows) / n
        tot_c = sum(int(r["total_llm_calls"]) for r in rows) / n
        tot_mtok = sum(int(r["total_tokens"]) for r in rows) / 1e6
        emp = sum(int(r.get("empty_actions", 0)) for r in rows)
        err = sum(1 for r in rows if r.get("error"))

        pcs = [float(r["pair_cos_mean"]) for r in rows if r.get("pair_cos_mean") is not None]
        p70 = [float(r["pair_cos_ge70"]) for r in rows if r.get("pair_cos_ge70") is not None]
        mem_rows = _load_jsonl((d / "train" / f"{wk}__r1.jsonl") if split == "train_test" else (phase_dir / f"{wk}__r1.jsonl"))
        skip_counts = Counter(r.get("tage_skip_reason") for r in mem_rows if r.get("tage_skip_reason"))
        q_fk = q_idle = q_sk = q_mk = anchors = 0
        r_ref_med: float | None = None
        led_dir = (d / "train") if split == "train_test" else d
        if cfg["use_memory"] and (led_dir / "tage_ledger.json").is_file():
            led = core.Tau2TageLedger.load(led_dir / "tage_ledger.json")
            anchors = len(led.anchor_rewards)
            q_fk = sum(1 for q in led.quarantine_log if q["reason"] == "fast_kill")
            q_idle = len(led.quarantine_log) - q_fk
            q_sk = sum(1 for q in led.quarantine_log if q["type"] == "skill")
            q_mk = sum(1 for q in led.quarantine_log if q["type"] == "mistake")
            refs = [float(r["tage_r_ref"]) for r in mem_rows[5:] if r.get("tage_r_ref") is not None]
            if refs:
                r_ref_med = round(sorted(refs)[len(refs) // 2], 3)

        arms_out.append({
            "arm": wk,
            "n": n,
            "sr_hits": ok,
            "sr_pct": round(100.0 * ok / n, 2),
            "mean_reward": round(mean_rew, 4),
            "actor_turns": round(turns, 2),
            "env_steps": round(env_st, 2),
            "calls_actor": round(act_c, 1),
            "calls_user": round(usr_c, 1),
            "calls_judge": round(jdg_c, 1),
            "calls_ext": round(ext_c, 1),
            "calls_tage": round(tg_c, 1),
            "calls_total": round(tot_c, 1),
            "tot_mtok": round(tot_mtok, 2),
            "pair_cos_mean": round(sum(pcs) / len(pcs), 3) if pcs else None,
            "pair_cos_ge70_pct": round(100.0 * sum(p70) / len(p70), 1) if p70 else None,
            "quar_total": q_fk + q_idle,
            "quar_fk": q_fk,
            "quar_idle": q_idle,
            "quar_sk": q_sk,
            "quar_mk": q_mk,
            "anchors": anchors,
            "r_ref_med": r_ref_med,
            "skip_low": int(skip_counts.get("low_margin", 0)),
            "skip_nolp": int(skip_counts.get("missing_logprob", 0)),
            "empty": emp,
            "err": err,
        })
        hits_by_arm[wk] = [int(bool(r["correct"])) for r in rows]

    contrasts: list[dict[str, Any]] = []
    for ref_wk in ("v8_t2_tage", "v8_t2_mode_b"):
        if ref_wk not in hits_by_arm:
            continue
        for other_wk in hits_by_arm:
            if other_wk == ref_wk or (ref_wk == "v8_t2_mode_b" and other_wk == "v8_t2_tage"):
                continue
            w, l, p = _exact_mcnemar(hits_by_arm[ref_wk], hits_by_arm[other_wk])
            dpp = 100.0 * (sum(hits_by_arm[ref_wk]) - sum(hits_by_arm[other_wk])) / len(hits_by_arm[ref_wk])
            contrasts.append({"a": ref_wk, "b": other_wk, "delta_pp": round(dpp, 2), "wins": w, "losses": l, "p": round(p, 6)})

    lines = [
        f"# tau2-bench Summary (`{root.name}`, domain=`{domain}`, split=`{split}`, phase=`{eval_phase}`)",
        "",
        "| Arm | N | SR (Pass@1) | `mean_rew` | `#Turns / EnvSt` | `#Calls (act+usr+jdg+ext+tage=tot)` | `tot_Mtok` | `pair_cos (>=0.7)` | `quar (fk/idle; sk/mk)` | `anc / r_ref` | `skip (low/nolp)` | `emp/err` |",
        "|---|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|",
    ]
    for a in arms_out:
        pc_s = f"{a['pair_cos_mean']:.3f} ({a['pair_cos_ge70_pct']:.1f}%)" if a["pair_cos_mean"] is not None else "-"
        q_s = f"{a['quar_total']} ({a['quar_fk']}/{a['quar_idle']}; {a['quar_sk']}/{a['quar_mk']})" if a["arm"] != "v8_t2_base" else "-"
        an_s = f"{a['anchors']} / {a['r_ref_med']:.3f}" if a["r_ref_med"] is not None else f"{a['anchors']} / -"
        c_s = f"{a['calls_actor']:.1f}+{a['calls_user']:.1f}+{a['calls_judge']:.1f}+{a['calls_ext']:.1f}+{a['calls_tage']:.1f}={a['calls_total']:.1f}"
        lines.append(
            f"| `{a['arm']}` | {a['n']} | **{a['sr_pct']:.1f}% ({a['sr_hits']}/{a['n']})** | {a['mean_reward']:.3f} "
            f"| {a['actor_turns']:.2f} / {a['env_steps']:.2f} | {c_s} | {a['tot_mtok']:.2f} | {pc_s} | {q_s} | {an_s} "
            f"| {a['skip_low']}/{a['skip_nolp']} | {a['empty']}/{a['err']} |"
        )
    if contrasts:
        lines.extend([
            "",
            "## Paired exact McNemar Contrasts",
            "",
            "| Contrast | Δpp | `+/−` | exact McNemar p |",
            "|---|---:|---|---:|",
        ])
        for c in contrasts:
            lines.append(f"| `{c['a']}` vs `{c['b']}` | {c['delta_pp']:+.2f} | +{c['wins']}/−{c['losses']} | {c['p']:.6f} |")

    report = {"run_tag": root.name, "domain": domain, "split": split, "eval_phase": eval_phase, "is_mock": is_mock, "arms": arms_out, "contrasts": contrasts}
    return report, "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--worker", choices=tuple(V8_T2_WORKERS))
    parser.add_argument("--domain", default="airline", choices=("airline", "retail"))
    parser.add_argument("--split", default="base", choices=("base", "train_test", "smoke4"))
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--c8-diff-threshold", type=float, default=0.0)
    parser.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()

    require(bool(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.run_tag)), "Invalid run tag")
    root = RUNS_ROOT / args.run_tag
    if args.summarize_only:
        report, md = summarize(root)
        if not report["is_mock"]:
            jp = root / "v8_tau2_summary.json"
            mp = root / "v8_tau2_summary.md"
            tmp_j = jp.with_suffix(".json.tmp")
            tmp_j.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            tmp_j.replace(jp)
            tmp_m = mp.with_suffix(".md.tmp")
            tmp_m.write_text(md, encoding="utf-8")
            tmp_m.replace(mp)
            print(md, flush=True)
        else:
            print("tau2 mock checks passed", flush=True)
        return

    if args.worker is None:
        parser.error("--worker is required unless --summarize-only is set")
    if args.transport == "mock" and not args.model:
        args.model = "mock-tau2"
    if not (0.0 <= args.c8_diff_threshold <= 1.0):
        parser.error("--c8-diff-threshold must be in [0, 1]")

    spec = V8_T2_WORKERS[args.worker]
    env_factory, tasks, splits = _load_domain(args.domain)
    phases = _select_phases(args.domain, args.split, tasks, splits, args.transport == "mock")
    eff_max_steps = min(args.max_steps, 10) if args.transport == "mock" else args.max_steps

    base_cfg = {
        "worker": args.worker,
        "kind": spec["kind"],
        "domain": args.domain,
        "split": args.split,
        "use_memory": spec["use_memory"],
        "openloop": spec["openloop"],
        "noprune": spec["noprune"],
        "model": args.model,
        "embed_model": args.embed_model,
        "max_steps": eff_max_steps,
        "max_tokens": args.max_tokens,
        "overhead_max_tokens": args.overhead_max_tokens,
        "temperature": args.temperature,
        "disable_thinking": args.disable_thinking,
        "top_k": args.top_k,
        "dedup_threshold": 0.90,
        "c8_diff_threshold": args.c8_diff_threshold,
        "orch_seed": ORCH_SEED,
        "transport": args.transport,
        "phase_counts": {k: len(v) for k, v in phases.items()},
        "phase_order_sha256": {k: _order_hash(v) for k, v in phases.items()},
        "source_sha256": {
            Path(__file__).name: _sha256_file(Path(__file__)),
            Path(core.__file__).name: _sha256_file(Path(core.__file__)),
        },
    }

    folder = root / args.worker
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".worker.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        _check_run_config(folder, base_cfg, any(p.name != ".worker.lock" for p in folder.iterdir()))
        transport = core.make_tau2_transport(args, domain=args.domain)
        transport_box = [transport]
        stats_box: list[dict[str, Any]] = [{}]
        _install_tau2_llm_hook(transport_box, stats_box, args.overhead_max_tokens)
        scorer = None
        if spec["use_memory"] and not spec["openloop"] and not spec["noprune"]:
            scorer = core.Tau2TageScorer(
                transport=transport,
                model_id=args.model or "mock-tau2",
                disable_thinking=args.disable_thinking,
                mode=str(spec["force_mode"] or "auto"),
                greedy_max_tokens=args.max_tokens,
            )
        if args.split == "train_test":
            _run_phase(
                args=args, spec=spec, base_cfg=base_cfg, phase_name="train",
                task_ids=phases["train"], out_dir=folder / "train", frozen_src_dir=None,
                offset=0, env_factory=env_factory, tasks=tasks, transport=transport,
                scorer=scorer, stats_box=stats_box,
            )
            _run_phase(
                args=args, spec=spec, base_cfg=base_cfg, phase_name="test",
                task_ids=phases["test"], out_dir=folder / "test",
                frozen_src_dir=(folder / "train") if spec["use_memory"] else None,
                offset=len(phases["train"]) if spec["use_memory"] else 0,
                env_factory=env_factory, tasks=tasks, transport=transport,
                scorer=scorer, stats_box=stats_box,
            )
        else:
            pname = args.split
            _run_phase(
                args=args, spec=spec, base_cfg=base_cfg, phase_name=pname,
                task_ids=phases[pname], out_dir=folder, frozen_src_dir=None,
                offset=0, env_factory=env_factory, tasks=tasks, transport=transport,
                scorer=scorer, stats_box=stats_box,
            )
    print(f"[{args.worker}] DONE -> {folder}", flush=True)


if __name__ == "__main__":
    main()
