#!/usr/bin/env python3
"""P0-2 Stages 1 & 2: Train-only audit of all 198 Mode B skills + Mechanism E/V maps.

Strict AppWorld Agent Development Restrictions:
  - Stage 1 (source_audit.jsonl) and Stage 2 (executable_memory_map.json,
    verification_memory_map.json) read ONLY v7_aw_fb_mode_b/train/ (90 tasks + 198 nodes).
  - saved dev actor_query_vector / retrieved_ids are read ONLY AFTER both maps are finalized
    solely to verify frozen Top-8 retrieval invariance, coverage, and char-length delta.
  - NEVER reads test_normal, test_challenge, AppWorld ground truth, or dev trajectories.
  - NEVER modifies any existing run directory or protected file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/root/ww/skill_evolution")
sys.path.insert(0, "/root/ww/hyperskill_probes")
sys.path.insert(0, "/root/ww/HyperSkill")

import appworld_c8 as c8
from causal_retriever import _format_memory
from p02_aw_core import (
    audit_train_episode,
    check_pii_or_literal_leak,
    format_overridden_memory,
    validate_executable_rewrite,
    validate_verification_rewrite,
)
from run_v7_frozen_baselines import read_memory
from tage_core import make_tage_transport

RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")
DEFAULT_SRC_MODE_B_DIR = str(
    RUNS_ROOT / "colab_v7_aw_frozen_baselines_20261220_r1" / "v7_aw_fb_mode_b"
)
EXPECTED_TRAIN_SHA256 = "4f377f3fefcca38bd7783c9d095e3ec617288ee7c1f88ac350e57a1fccd1fe10"

EXEC_PROMPT_TEMPLATE = """You are rewriting a reusable AppWorld agent skill into a concise EXECUTABLE MEMORY entry grounded ONLY in its own verified source training trajectory.

GOAL: Reduce repeated API documentation lookups by preserving concrete, generalizable API call patterns (names, keyword arguments, inferred input types, call order, auth/pagination pattern) while staying close to the original character length.

STRICT RULES:
1. Copy at least 1 and at most 3 concrete API calls VERBATIM with the FULL literal `apis.<app>.<method>(...)` prefix from Verified Valid APIs below. NEVER omit `apis.`, NEVER write `<app>`, and NEVER use wildcards like `search_*(`.
2. Replace ALL concrete user names, emails, passwords, tokens, answers, IDs, or constants with SHORT placeholders (`tok`, `user`, `pwd`, `q`, `id`, `i`, `n`).
3. Keep the original skill intent in 1-3 crisp sentences; do NOT add result-verification checklists (tested separately).
4. Do NOT fabricate return field names (per-call environment outputs were NOT logged in this snapshot).
5. Target length: {lo_target} to {hi_target} characters (original is {orig_len} chars). Be concise; replace verbose prose with compact call syntax.
6. If the verified API evidence does not match or enrich this skill reliably, return action="keep_original".

Skill:
- ID: {skill_id}
- Name: {skill_name}
- Original Content ({orig_len} chars): {orig_content}

Source training episode audit (output_logged={output_logged}, correct=True):
- Apps used: {apps_used}
- Auth flow observed: {auth_flow}
- Pagination steps: {pagination}
- Valid APIs whitelist (step, api, category, pos_args, kwargs, inferred_arg_types):
{api_list}
- Sanitized non-doc steps (for call-order reference only):
{step_snippets}
{feedback_block}
Respond STRICTLY with ONE JSON object (no markdown prose outside JSON):
{{
  "action": "rewrite" | "keep_original",
  "evidence_step_ids": [<int step IDs from valid_step_ids={valid_step_ids}>],
  "reason": "<one concise sentence>",
  "revised_content": "<compact executable skill text matching {lo_target}-{hi_target} chars, or empty if keep_original>"
}}
"""

VERIF_PROMPT_TEMPLATE = """You are rewriting a reusable AppWorld agent memory entry into a concise VERIFICATION MEMORY entry grounded ONLY in observable check, pagination, filtering, state-read, or error-recovery evidence from its own source training trajectory.

GOAL: Help the agent verify preconditions, completeness, state changes, and failure recovery before completing or submitting a task, WITHOUT adding API call templates.

STRICT RULES:
1. Do NOT write ANY `apis.<app>.<method>(` call syntax or Python API invocation templates (another mechanism tests executable templates separately).
2. Structure revised_content strictly with all four labels on compact lines or clauses:
   Trigger: ...
   Check: ...
   Success condition: ...
   Recovery: ...
3. Ground EVERY statement in the source episode audit below and original content. Do NOT invent unlogged return fields or unobserved API rules (output_logged={output_logged}).
4. Do NOT include any concrete usernames, emails, passwords, tokens, phone numbers, IDs, or final answers.
5. Target length: {lo_target} to {hi_target} characters (original is {orig_len} chars). Replace verbose prose rather than expanding length.
6. If there is insufficient observable evidence in the source audit to support a concrete verification rule, return action="keep_original".

Entry:
- ID: {skill_id}
- Type: {skill_type}
- Name: {skill_name}
- Source episode outcome: correct={source_correct}, submitted={source_submitted}, steps={source_steps}
- Original Content ({orig_len} chars): {orig_content}

Source training episode verification audit (output_logged={output_logged}):
- Apps used: {apps_used}
- Pagination steps: {pagination}
- Filter/aggregation step IDs: {filter_steps}
- Post-write state-read pairs: {post_write_reads}
- Invalid-to-valid recoveries: {recoveries}
- Pre-submit print/inspection step IDs: {pre_submit_checks}
- Failed API categories observed: {failed_apis}
{feedback_block}
Respond STRICTLY with ONE JSON object (no markdown prose outside JSON):
{{
  "action": "rewrite" | "keep_original",
  "evidence_step_ids": [<int step IDs in 1..{source_steps}>],
  "reason": "<one concise sentence>",
  "revised_content": "<Trigger: ... Check: ... Success condition: ... Recovery: ... matching {lo_target}-{hi_target} chars, or empty if keep_original>"
}}
"""


def _extract_json(text: str) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if m:
        raw = m.group(1).strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    s = raw.find("{")
    e = raw.rfind("}")
    if s != -1 and e > s:
        try:
            obj = json.loads(raw[s : e + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _format_api_whitelist(audit: dict[str, Any]) -> str:
    lines = []
    for c in audit["api_call_sequence"][:12]:
        lines.append(
            f"  - step {c['step']}: {c['api']} [{c['category']}] "
            f"pos={c['n_pos_args']} kwargs={c['kwarg_names']} types={c['inferred_arg_types']}"
        )
    return "\n".join(lines) if lines else "  (none)"


def _format_step_snippets(audit: dict[str, Any]) -> str:
    lines = []
    for s in audit["non_doc_step_summaries"][:8]:
        if s["invalid"] or not s["sanitized_code"]:
            continue
        lines.append(f"  - step {s['step']}: {s['sanitized_code']}")
    return "\n".join(lines) if lines else "  (none)"


def _build_mock_exec(node: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    orig = str(node["content"])
    apis = audit["valid_biz_apis"] or audit["valid_non_doc_apis"]
    if not apis:
        return {"action": "keep_original", "evidence_step_ids": [], "reason": "no_valid_api", "revised_content": ""}
    sample_api = apis[0]
    detail = next((c for c in audit["api_call_sequence"] if c["api"] == sample_api), None)
    kw_str = ", ".join(f"{k}=<{k}>" for k in (detail["kwarg_names"][:3] if detail else []))
    call_tpl = f"res = apis.{sample_api}({kw_str})"
    body = f"Use {call_tpl}. Follow valid source order across {', '.join(apis[:3])} with abstract placeholders only."
    if len(body) < int(len(orig) * 0.90):
        pad = " Reuse variables returned by earlier calls before proceeding to subsequent steps in the workflow."
        while len(body) < int(len(orig) * 0.92):
            body += pad
    body = body[: int(len(orig) * 1.00)].rstrip()
    return {
        "action": "rewrite",
        "evidence_step_ids": [audit["valid_step_ids"][0]] if audit["valid_step_ids"] else [1],
        "reason": "mock_exec_rewrite",
        "revised_content": body,
    }


def _build_mock_verif(node: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    orig = str(node["content"])
    target = int(len(orig) * 0.96)
    base = (
        "Trigger: Before finalizing or repeating a state-sensitive workflow step.\n"
        "Check: Confirm pagination completeness, filter scope, and that prior failures were resolved before proceeding.\n"
        "Success condition: Required records are collected consistently with no unresolved execution failure.\n"
        "Recovery: If a call fails or data looks incomplete, inspect error details and re-run cleanly before submitting."
    )
    if len(base) < target:
        base += " Keep track of processed items so updates are not duplicated across steps." * 3
    base = base[:target].rstrip()
    return {
        "action": "rewrite",
        "evidence_step_ids": [1],
        "reason": "mock_verif_rewrite",
        "revised_content": base,
    }


def _call_with_stats(transport: Any, prompt: str, max_tokens: int, stats: dict[str, int]) -> str:
    reply, inp, out, rt = transport.complete_with_usage(
        [{"role": "user", "content": prompt}],
        max_tokens_override=max_tokens,
    )
    stats["calls"] += 1
    stats["input_tokens"] += int(inp)
    stats["output_tokens"] += int(out)
    stats["reasoning_tokens"] += int(rt)
    return str(reply or "").strip()


def _generate_map(
    mechanism: str,
    nodes: list[dict[str, Any]],
    audits_by_id: dict[str, dict[str, Any]],
    train_by_ep: dict[int, dict[str, Any]],
    ledger: Any,
    transport: Any,
    is_mock: bool,
    max_tokens: int,
    max_retries: int = 2,
) -> tuple[dict[str, Any], dict[str, int]]:
    stats = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    records: list[dict[str, Any]] = []
    override_map: dict[str, str] = {}
    t0 = time.perf_counter()

    for idx, nd in enumerate(nodes, 1):
        nid = str(nd["id"])
        ntype = str(nd["type"])
        orig = str(nd["content"])
        orig_len = len(orig)
        audit = audits_by_id[nid]
        src_row = train_by_ep[int(nd["created_ep"])]
        active = bool(ledger.is_active(nid))

        # Strict eligibility rules (train-only; zero dev/test access).
        if mechanism == "E":
            eligible = bool(audit["source_correct"]) and bool(audit["valid_non_doc_apis"])
            skip_reason = (
                "source_episode_incorrect_no_verified_success_template"
                if not audit["source_correct"]
                else ("no_valid_non_doc_apis" if not audit["valid_non_doc_apis"] else "")
            )
        else:
            eligible = bool(audit["verification_evidence_present"])
            skip_reason = "" if eligible else "no_observable_verification_evidence"

        if not eligible:
            records.append(
                {
                    "skill_id": nid,
                    "type": ntype,
                    "name": nd["name"],
                    "active": active,
                    "source_task_id": audit["task_id"],
                    "source_correct": audit["source_correct"],
                    "eligible": False,
                    "action": "keep_original",
                    "reason": skip_reason,
                    "attempts": 0,
                    "validation_errors": [],
                    "evidence_step_ids": [],
                    "orig_chars": orig_len,
                    "final_chars": orig_len,
                    "original_content": orig,
                    "revised_content": orig,
                }
            )
            continue

        lo_target = max(120, int(orig_len * (0.85 if mechanism == "E" else 0.90)))
        hi_target = max(lo_target + 40, int(orig_len * (1.05 if mechanism == "E" else 1.04)))
        last_errs: list[str] = []
        accepted: dict[str, Any] | None = None
        attempts_used = 0

        for attempt in range(max_retries + 1):
            attempts_used = attempt + 1
            feedback_block = (
                f"\nPREVIOUS ATTEMPT FAILED VALIDATION: {'; '.join(last_errs)}. Fix EVERY issue strictly.\n"
                if last_errs
                else ""
            )
            if is_mock:
                obj = _build_mock_exec(nd, audit) if mechanism == "E" else _build_mock_verif(nd, audit)
            else:
                if mechanism == "E":
                    prompt = EXEC_PROMPT_TEMPLATE.format(
                        lo_target=lo_target,
                        hi_target=hi_target,
                        orig_len=orig_len,
                        skill_id=nid,
                        skill_name=nd["name"],
                        orig_content=orig,
                        output_logged=audit["output_logged"],
                        apps_used=audit["apps_used"],
                        auth_flow=audit["auth_flow"],
                        pagination=audit["pagination_patterns"][:6],
                        api_list=_format_api_whitelist(audit),
                        step_snippets=_format_step_snippets(audit),
                        valid_step_ids=audit["valid_step_ids"],
                        feedback_block=feedback_block,
                    )
                else:
                    prompt = VERIF_PROMPT_TEMPLATE.format(
                        lo_target=lo_target,
                        hi_target=hi_target,
                        orig_len=orig_len,
                        skill_id=nid,
                        skill_type=ntype,
                        skill_name=nd["name"],
                        source_correct=audit["source_correct"],
                        source_submitted=audit["source_task_completed"],
                        source_steps=audit["source_steps"],
                        orig_content=orig,
                        output_logged=audit["output_logged"],
                        apps_used=audit["apps_used"],
                        pagination=audit["pagination_patterns"][:6],
                        filter_steps=audit["filter_agg_step_ids"][:10],
                        post_write_reads=audit["post_write_reads"][:6],
                        recoveries=audit["invalid_to_valid_recoveries"][:6],
                        pre_submit_checks=audit["pre_submit_check_step_ids"][:10],
                        failed_apis=audit["failed_apis"][:10],
                        feedback_block=feedback_block,
                    )
                raw_reply = _call_with_stats(transport, prompt, max_tokens=max_tokens, stats=stats)
                obj = _extract_json(raw_reply)

            if mechanism == "E":
                ok, errs = validate_executable_rewrite(obj, orig, audit, src_row)
            else:
                ok, errs = validate_verification_rewrite(obj, orig, audit, src_row)

            if ok and obj is not None:
                accepted = obj
                last_errs = []
                break
            last_errs = errs

        if accepted is not None and accepted.get("action") == "rewrite":
            rev = str(accepted["revised_content"]).strip()
            override_map[nid] = rev
            records.append(
                {
                    "skill_id": nid,
                    "type": ntype,
                    "name": nd["name"],
                    "active": active,
                    "source_task_id": audit["task_id"],
                    "source_correct": audit["source_correct"],
                    "eligible": True,
                    "action": "rewrite",
                    "reason": str(accepted.get("reason") or ""),
                    "attempts": attempts_used,
                    "validation_errors": [],
                    "evidence_step_ids": list(accepted.get("evidence_step_ids") or []),
                    "orig_chars": orig_len,
                    "final_chars": len(rev),
                    "original_content": orig,
                    "revised_content": rev,
                }
            )
        else:
            fallback_reason = (
                str(accepted.get("reason") or "llm_kept_original")
                if accepted is not None
                else f"validation_failed_fallback:{';'.join(last_errs)}"
            )
            records.append(
                {
                    "skill_id": nid,
                    "type": ntype,
                    "name": nd["name"],
                    "active": active,
                    "source_task_id": audit["task_id"],
                    "source_correct": audit["source_correct"],
                    "eligible": True,
                    "action": "keep_original",
                    "reason": fallback_reason,
                    "attempts": attempts_used,
                    "validation_errors": last_errs,
                    "evidence_step_ids": [],
                    "orig_chars": orig_len,
                    "final_chars": orig_len,
                    "original_content": orig,
                    "revised_content": orig,
                }
            )

        if idx % 20 == 0 or idx == len(nodes):
            n_rew = sum(1 for r in records if r["action"] == "rewrite")
            print(f"[p02_audit:{mechanism}] {idx}/{len(nodes)} rewritten={n_rew} calls={stats['calls']}", flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    stats["latency_s"] = elapsed  # type: ignore[assignment]
    payload = {
        "mechanism": mechanism,
        "total_nodes": len(nodes),
        "eligible_nodes": sum(1 for r in records if r["eligible"]),
        "rewritten_nodes": sum(1 for r in records if r["action"] == "rewrite"),
        "rewritten_active_nodes": sum(1 for r in records if r["action"] == "rewrite" and r["active"]),
        "validation_fallback_nodes": sum(1 for r in records if str(r["reason"]).startswith("validation_failed_fallback")),
        "override_map_sha256": _sha256_json(override_map),
        "offline_cost": stats,
        "override_map": override_map,
        "records": records,
    }
    return payload, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-2 Stages 1 & 2: train-only audit & E/V map generation")
    parser.add_argument("--worker", default="p02_audit")
    parser.add_argument("--src-mode-b-dir", default=DEFAULT_SRC_MODE_B_DIR)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--overhead-max-tokens", type=int, default=768)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--only-mechanism", default="both", choices=("both", "E", "V"))
    parser.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()

    src_dir = Path(args.src_mode_b_dir)
    train_dir = src_dir / "train"
    dev_dir = src_dir / "frozen_dev"
    out_dir = RUNS_ROOT / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify read-only training snapshot integrity BEFORE starting.
    train_sha = c8.state_hash(train_dir)
    if train_sha != EXPECTED_TRAIN_SHA256:
        raise RuntimeError(f"Train snapshot SHA mismatch: expected={EXPECTED_TRAIN_SHA256} got={train_sha}")
    store, ledger = read_memory(train_dir, train_sha, 90)
    train_log_path = train_dir / "v7_aw_fb_mode_b__r1.jsonl"
    train_rows = [json.loads(l) for l in train_log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(train_rows) != 90:
        raise RuntimeError(f"Expected 90 train rows, got {len(train_rows)}")
    train_by_ep = {int(r["task_idx"]): r for r in train_rows}

    # --- Stage 1: Audit all 198 nodes strictly from train=90 ---
    ep_audits: dict[int, dict[str, Any]] = {}
    for ep, row in train_by_ep.items():
        ep_audits[ep] = audit_train_episode(row)

    audits_by_id: dict[str, dict[str, Any]] = {}
    source_audit_path = out_dir / "source_audit.jsonl"
    with source_audit_path.open("w", encoding="utf-8") as fh:
        for nd in store.nodes:
            nid = str(nd["id"])
            ep = int(nd["created_ep"])
            tr_row = train_by_ep[ep]
            if str(nd["created_task"]) != str(tr_row["task_id"]):
                raise RuntimeError(f"Node {nid} mapping mismatch: {nd['created_task']} vs {tr_row['task_id']}")
            aud = ep_audits[ep]
            audits_by_id[nid] = aud
            rec = {
                "skill_id": nid,
                "type": nd["type"],
                "name": nd["name"],
                "active": bool(ledger.is_active(nid)),
                "created_ep": ep,
                "created_task": str(nd["created_task"]),
                "orig_chars": len(str(nd["content"])),
                "source_correct": aud["source_correct"],
                "source_task_completed": aud["source_task_completed"],
                "source_steps": aud["source_steps"],
                "output_logged": aud["output_logged"],
                "observable_effect_status": aud["observable_effect_status"],
                "truncated_step_ids": aud["truncated_step_ids"],
                "syntax_err_step_ids": aud["syntax_err_step_ids"],
                "apps_used": aud["apps_used"],
                "valid_non_doc_apis": aud["valid_non_doc_apis"],
                "valid_biz_apis": aud["valid_biz_apis"],
                "failed_apis": aud["failed_apis"],
                "auth_flow": aud["auth_flow"],
                "n_pagination_steps": len(aud["pagination_patterns"]),
                "n_filter_agg_steps": len(aud["filter_agg_step_ids"]),
                "return_value_reuse_count": aud["return_value_reuse_count"],
                "n_post_write_reads": len(aud["post_write_reads"]),
                "n_recoveries": len(aud["invalid_to_valid_recoveries"]),
                "n_pre_submit_checks": len(aud["pre_submit_check_step_ids"]),
                "verification_evidence_present": aud["verification_evidence_present"],
                "original_content": nd["content"],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[p02_audit] Stage 1 wrote {len(store.nodes)} nodes to {source_audit_path} "
        f"(active={sum(1 for n in store.nodes if ledger.is_active(n['id']))}, "
        f"ep_with_trunc={sum(1 for a in ep_audits.values() if a['truncated_step_ids'])}/90, "
        f"output_logged={sum(1 for a in ep_audits.values() if a['output_logged'])}/90)",
        flush=True,
    )

    # --- Stage 2: Build separate E and V maps strictly from train audits ---
    exec_map_path = out_dir / "executable_memory_map.json"
    verif_map_path = out_dir / "verification_memory_map.json"
    is_mock = args.transport == "mock"
    transport = make_tage_transport(args, bench="appworld") if not is_mock else None
    try:
        if args.only_mechanism in ("both", "E"):
            exec_payload, exec_stats = _generate_map(
                "E", store.nodes, audits_by_id, train_by_ep, ledger, transport, is_mock, args.overhead_max_tokens
            )
            _write_json(exec_map_path, exec_payload)
        else:
            exec_payload = json.loads(exec_map_path.read_text(encoding="utf-8"))
            exec_stats = dict(exec_payload.get("offline_cost") or {})

        if args.only_mechanism in ("both", "V"):
            verif_payload, verif_stats = _generate_map(
                "V", store.nodes, audits_by_id, train_by_ep, ledger, transport, is_mock, args.overhead_max_tokens
            )
            _write_json(verif_map_path, verif_payload)
        else:
            verif_payload = json.loads(verif_map_path.read_text(encoding="utf-8"))
            verif_stats = dict(verif_payload.get("offline_cost") or {})
    finally:
        if transport is not None and hasattr(transport, "close"):
            transport.close()

    # Sanity-check zero PII leaks across finalized override maps.
    exec_leaks = {}
    verif_leaks = {}
    node_map = {str(n["id"]): n for n in store.nodes}
    for label, mp, leaks_out in (("E", exec_payload["override_map"], exec_leaks), ("V", verif_payload["override_map"], verif_leaks)):
        for nid, txt in mp.items():
            nd = node_map[nid]
            lk = check_pii_or_literal_leak(txt, train_by_ep[int(nd["created_ep"])])
            if lk:
                leaks_out[nid] = lk
    if exec_leaks or verif_leaks:
        raise RuntimeError(f"PII leak detected after generation: E={exec_leaks} V={verif_leaks}")

    # --- Post-Map Frozen Retrieval Invariance & Length Check (read-only query vectors only) ---
    import run_v7_appworld as aw

    dev_rows = [json.loads(l) for l in (dev_dir / "v7_aw_fb_mode_b__r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(dev_rows) != 57:
        raise RuntimeError(f"Expected 57 frozen dev reference rows, got {len(dev_rows)}")

    e_map = exec_payload["override_map"]
    v_map = verif_payload["override_map"]
    exact_matches = 0
    g0_lens: list[int] = []
    g1_lens: list[int] = []
    g2_lens: list[int] = []
    per_task = []
    ret_unique: set[str] = set()
    ret_e_mod: set[str] = set()
    ret_v_mod: set[str] = set()
    e_slot_hits = 0
    v_slot_hits = 0
    e_task_hits = 0
    v_task_hits = 0

    for i, r in enumerate(dev_rows):
        q = np.asarray(r["actor_query_vector"], dtype=np.float32)
        ret_g0, nodes = aw._retrieve_active(store, ledger, q, "v7_aw_fb_mode_b", r["task_id"], 90 + i, top_k=8)
        ids_g0 = [str(n["id"]) for n in nodes]
        mem_g1, ids_g1, mod_e = format_overridden_memory(nodes, e_map, format_fn=_format_memory)
        mem_g2, ids_g2, mod_v = format_overridden_memory(nodes, v_map, format_fn=_format_memory)
        ok = (ids_g0 == r["retrieved_ids"] == ids_g1 == ids_g2) and (len(ret_g0.formatted_memory) == int(r["memory_chars"]))
        if ok:
            exact_matches += 1
        g0_lens.append(len(ret_g0.formatted_memory))
        g1_lens.append(len(mem_g1))
        g2_lens.append(len(mem_g2))
        ret_unique.update(ids_g0)
        ret_e_mod.update(mod_e)
        ret_v_mod.update(mod_v)
        e_slot_hits += len(mod_e)
        v_slot_hits += len(mod_v)
        if mod_e:
            e_task_hits += 1
        if mod_v:
            v_task_hits += 1
        per_task.append(
            {
                "task_id": r["task_id"],
                "retrieved_ids": ids_g0,
                "exact_match": ok,
                "g0_chars": len(ret_g0.formatted_memory),
                "g1_chars": len(mem_g1),
                "g2_chars": len(mem_g2),
                "g1_delta_pct": round(100.0 * (len(mem_g1) - len(ret_g0.formatted_memory)) / max(1, len(ret_g0.formatted_memory)), 2),
                "g2_delta_pct": round(100.0 * (len(mem_g2) - len(ret_g0.formatted_memory)) / max(1, len(ret_g0.formatted_memory)), 2),
                "g1_modified_ids": mod_e,
                "g2_modified_ids": mod_v,
            }
        )

    if exact_matches != 57:
        raise RuntimeError(f"Frozen retrieval invariance check failed: {exact_matches}/57")

    g0_mean = float(np.mean(g0_lens))
    g1_mean = float(np.mean(g1_lens))
    g2_mean = float(np.mean(g2_lens))
    g1_pct = round(100.0 * (g1_mean - g0_mean) / g0_mean, 2)
    g2_pct = round(100.0 * (g2_mean - g0_mean) / g0_mean, 2)

    inv_report = {
        "n_tasks": 57,
        "exact_top8_id_order_and_g0_len_matches": exact_matches,
        "train_state_sha256_pre": train_sha,
        "train_state_sha256_post": c8.state_hash(train_dir),
        "unique_active_nodes_retrieved": len(ret_unique),
        "total_active_nodes": sum(1 for n in store.nodes if ledger.is_active(n["id"])),
        "total_retrieval_slots": 57 * 8,
        "g0_memory_chars_mean": round(g0_mean, 1),
        "g1_memory_chars_mean": round(g1_mean, 1),
        "g1_mean_delta_pct": g1_pct,
        "g2_memory_chars_mean": round(g2_mean, 1),
        "g2_mean_delta_pct": g2_pct,
        "e_coverage": {
            "rewritten_total": exec_payload["rewritten_nodes"],
            "rewritten_active": exec_payload["rewritten_active_nodes"],
            "rewritten_retrieved_unique": len(ret_e_mod),
            "slots_covered": e_slot_hits,
            "tasks_covered": e_task_hits,
        },
        "v_coverage": {
            "rewritten_total": verif_payload["rewritten_nodes"],
            "rewritten_active": verif_payload["rewritten_active_nodes"],
            "rewritten_retrieved_unique": len(ret_v_mod),
            "slots_covered": v_slot_hits,
            "tasks_covered": v_task_hits,
        },
        "pii_leaks": {"E": len(exec_leaks), "V": len(verif_leaks)},
        "per_task": per_task,
    }
    if inv_report["train_state_sha256_post"] != EXPECTED_TRAIN_SHA256:
        raise RuntimeError("Train snapshot mutated during read-only audit!")
    _write_json(out_dir / "retrieval_invariance_check.json", inv_report)

    config = {
        "run_tag": args.run_tag,
        "src_mode_b_dir": str(src_dir),
        "train_state_sha256": train_sha,
        "train_log_sha256": _sha256_file(train_log_path),
        "g0_dev_log_sha256": _sha256_file(dev_dir / "v7_aw_fb_mode_b__r1.jsonl"),
        "model": args.model or ("mock-appworld" if is_mock else ""),
        "embed_model": args.embed_model,
        "transport": args.transport,
        "temperature": args.temperature,
        "disable_thinking": args.disable_thinking,
        "overhead_max_tokens": args.overhead_max_tokens,
        "max_steps": 25,
        "max_tokens": 1024,
        "top_k": 8,
        "world_seed": 100,
        "exec_override_sha256": exec_payload["override_map_sha256"],
        "verif_override_sha256": verif_payload["override_map_sha256"],
        "offline_cost_E": exec_stats,
        "offline_cost_V": verif_stats,
        "script_sha256": {
            "p02_aw_core.py": _sha256_file(Path(__file__).parent / "p02_aw_core.py"),
            "run_p02_aw_audit_maps.py": _sha256_file(Path(__file__)),
        },
        "data_boundary_note": (
            "Stage 1 & Stage 2 read ONLY v7_aw_fb_mode_b/train/ (90 train episodes, 198 nodes). "
            "No dev trajectories, test_normal, test_challenge, or AppWorld ground truth were read."
        ),
    }
    _write_json(out_dir / "config.json", config)

    print(
        f"[p02_audit] DONE -> {out_dir}\n"
        f"  E: rewritten={exec_payload['rewritten_nodes']}/198 (active={exec_payload['rewritten_active_nodes']}, "
        f"dev_unique={len(ret_e_mod)}, tasks={e_task_hits}/57, slots={e_slot_hits}/456, "
        f"fallback={exec_payload['validation_fallback_nodes']}), g1_mean={g1_mean:.1f} ({g1_pct:+.2f}%)\n"
        f"  V: rewritten={verif_payload['rewritten_nodes']}/198 (active={verif_payload['rewritten_active_nodes']}, "
        f"dev_unique={len(ret_v_mod)}, tasks={v_task_hits}/57, slots={v_slot_hits}/456, "
        f"fallback={verif_payload['validation_fallback_nodes']}), g2_mean={g2_mean:.1f} ({g2_pct:+.2f}%)\n"
        f"  retrieval_invariance={exact_matches}/57, g0_mean={g0_mean:.1f}, pii_leaks=0",
        flush=True,
    )


if __name__ == "__main__":
    main()
