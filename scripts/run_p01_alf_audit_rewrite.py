#!/usr/bin/env python3
"""P0-1 Stages 1 & 2: Offline audit of all 172 Exp 3B Mode B nodes + G2/G1 rewrites.

Strictly reads ONLY:
  - flat_store/flat_store.json
  - tage_ledger.json
  - train_stage{1..6}__exp3b_mode_b.jsonl

NEVER reads any eval_after_stage* file, never hardcodes task families, object names,
or skill IDs, and never modifies any existing run directory.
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

sys.path.insert(0, "/root/ww/skill_evolution")
sys.path.insert(0, "/root/ww/hyperskill_probes")

from p01_alf_evidence_core import (
    extract_trajectory_evidence,
    format_trajectory_for_prompt,
    validate_audit_record,
)
from run_probe import append_jsonl
from tage_core import make_tage_transport

DEFAULT_SRC_DIR = "/root/ww/hyperskill_probes/runs/colab_v6_p2_exp3b_20261221_r1/exp3b_mode_b"
RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")

AUDIT_PROMPT_TEMPLATE = """You are reviewing a reusable skill or mistake entry against its own source execution trajectory.

The final success of a trajectory does not imply that every intermediate action was useful.

General evidence rules:
- An action that received explicit environment success feedback counts as positive evidence.
- An action that produced "Nothing happens", invalid feedback, or explicit failure CANNOT be recommended as a successful procedure.
- For the same object and action verb, if an earlier attempt failed and a later attempt succeeded after state changed, identify the exact condition that changed.
- Failed attempts may be kept as mistakes or recovery lessons.
- Do NOT automatically treat every action preceding success as a necessary precondition (check undone/round-trip sequences).
- Do NOT generalize a single observation into an unverified universal rule.
- Clearly distinguish whether the entry recommends performing an action ("recommend") or warns against it ("warn_against").
- If evidence is insufficient or no clear contradiction exists, retain the original content unchanged.

Rewrite principles (apply ONLY if evidence_status is "contradicted"):
1. Locate the exact source actions and their environmental feedback.
2. Distinguish successful actions from failed attempts.
3. Identify any subsequent recovery that changed the outcome.
4. Preserve the observed conditions under which an action actually worked.
5. Remove or correct recommendations directly contradicted by the trajectory.
6. Never present an unsuccessful attempt as a successful procedure.
7. Do not invent unobserved preconditions or claim that incidental steps are necessary.
8. Preserve useful negative lessons and uncertainty.
9. Generalize instance-specific object identifiers (e.g., avoid numeric IDs like "1", "2").
10. If evidence is insufficient, retain the original skill verbatim.

Entry to audit:
- ID: {skill_id}
- Type: {skill_type}
- Name: {skill_name}
- Source episode outcome: {source_outcome}
- Content: {original_content}

Source execution trajectory (numbered steps with observable pre-state and environment feedback):
{trajectory}

Respond STRICTLY with ONE JSON object (no markdown prose outside JSON):
{{
  "stance": "recommend" | "warn_against" | "mixed" | "unclear",
  "claimed_action": "<concise summary of operational action(s) claimed by the entry>",
  "claimed_precondition": "<precondition(s) claimed by the entry, or 'none'>",
  "supporting_step_ids": [<int step IDs from trajectory>],
  "contradicting_step_ids": [<int step IDs from trajectory that directly contradict a claim in the entry>],
  "recovery_step_ids": [<int step IDs showing recovery after a failed attempt, if any>],
  "recovery_misattributed": true | false,
  "observed_effect": "<concise factual summary of what actually succeeded/failed in the source trajectory>",
  "evidence_status": "supported" | "contradicted" | "insufficient_evidence" | "mixed",
  "contradiction_reason": "<if contradicted or mixed, explain exactly which claim conflicts with which step ID(s); else empty string>",
  "revised_content": "<if contradicted: concise, generalizable evidence-grounded rewrite in the same prose style as Content without step IDs or meta-commentary; otherwise copy original Content verbatim>"
}}
"""

PLACEBO_PROMPT_TEMPLATE = """Paraphrase the following reusable agent guidance entry into fresh wording and sentence structure.

STRICT CONSTRAINTS:
- Preserve EVERY operational step, action sequence, judgment, claim, and stated precondition with the EXACT SAME meaning.
- Do NOT fix, remove, invert, or improve any advice, even if something looks suboptimal or odd.
- Do NOT add any new preconditions, steps, caveats, or warnings that are not already stated.
- Keep it concise plain prose matching the approximate length of {target_chars} characters (within +/- 15%).
- Output ONLY the paraphrased guidance text (no title, no bullets, no quotes, no meta-commentary).

Entry Name: {skill_name}
Original Content: {original_content}
"""

FIDELITY_PROMPT_TEMPLATE = """Compare an original agent guidance entry with a paraphrased version (no environment context needed).

Determine:
1. preserves_original_semantics: true if the paraphrase keeps the exact same action order, recommendations, and preconditions (ignoring pure wording differences).
2. accidentally_fixed_error: true if the paraphrase changed, deleted, reversed, or added an operational condition/step (e.g., flipped a claimed sequence, dropped a step, or added a new requirement).

Original: {original_content}
Paraphrase: {paraphrase}

Respond STRICTLY with ONE JSON object:
{{"preserves_original_semantics": true | false, "accidentally_fixed_error": true | false, "reason": "<one sentence>"}}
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
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _approx_tokens(text: str) -> int:
    # Deterministic lightweight estimate (~4 chars/token)
    return max(1, (len(str(text or "")) + 3) // 4) if text else 0


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _call_llm(
    transport: Any,
    prompt: str,
    max_tokens: int,
    stats: dict[str, int],
) -> str:
    reply, inp, out, rt = transport.complete_with_usage(
        [{"role": "user", "content": prompt}],
        max_tokens_override=max_tokens,
    )
    stats["calls"] += 1
    stats["input_tokens"] += int(inp)
    stats["output_tokens"] += int(out)
    stats["reasoning_tokens"] += int(rt)
    return str(reply or "").strip()


def _mock_audit(node: dict[str, Any], tev: dict[str, Any]) -> dict[str, Any]:
    if tev["recovery_pairs"]:
        rp = tev["recovery_pairs"][0]
        return {
            "stance": "recommend",
            "claimed_action": f"perform {rp['verb']} action",
            "claimed_precondition": "prior state before recovery",
            "supporting_step_ids": [rp["succeeded_step_id"]],
            "contradicting_step_ids": [rp["failed_step_id"]],
            "recovery_step_ids": list(rp["intervening_step_ids"]) + [rp["succeeded_step_id"]],
            "recovery_misattributed": True,
            "observed_effect": f"failed at step {rp['failed_step_id']}, succeeded at step {rp['succeeded_step_id']}",
            "evidence_status": "contradicted",
            "contradiction_reason": f"Mock contradiction citing step {rp['failed_step_id']}",
            "revised_content": f"[Evidence-grounded] Perform {rp['verb']} only under the observed state from recovery step {rp['succeeded_step_id']}.",
        }
    if tev["failed_step_ids"]:
        fid = tev["failed_step_ids"][0]
        return {
            "stance": "recommend",
            "claimed_action": "follow procedure",
            "claimed_precondition": "none",
            "supporting_step_ids": tev["succeeded_step_ids"][:2],
            "contradicting_step_ids": [],
            "recovery_step_ids": [],
            "recovery_misattributed": False,
            "observed_effect": f"contained failed step {fid}",
            "evidence_status": "mixed",
            "contradiction_reason": "Mock mixed observation",
            "revised_content": str(node.get("content") or ""),
        }
    return {
        "stance": "recommend",
        "claimed_action": "follow procedure",
        "claimed_precondition": "none",
        "supporting_step_ids": tev["succeeded_step_ids"][:2],
        "contradicting_step_ids": [],
        "recovery_step_ids": [],
        "recovery_misattributed": False,
        "observed_effect": "all steps succeeded",
        "evidence_status": "supported",
        "contradiction_reason": "",
        "revised_content": str(node.get("content") or ""),
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-1 offline audit & G1/G2 rewrite generator")
    parser.add_argument("--worker", default="p01_audit")
    parser.add_argument("--src-exp3b-dir", default=DEFAULT_SRC_DIR)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-nodes", type=int, default=0, help="Optional cap for smoke/mock only (0 = all 172)")
    parser.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()

    src_dir = Path(args.src_exp3b_dir)
    out_dir = RUNS_ROOT / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # Strictly read ONLY store, ledger, and train logs (NEVER eval_after_stage*!)
    store_path = src_dir / "flat_store" / "flat_store.json"
    ledger_path = src_dir / "tage_ledger.json"
    store = json.loads(store_path.read_text(encoding="utf-8"))
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    nodes: list[dict[str, Any]] = list(store["nodes"])
    entries: dict[str, dict[str, Any]] = dict(ledger["entries"])

    train_by_tid: dict[str, dict[str, Any]] = {}
    for s in range(1, 7):
        for r in _load_jsonl(src_dir / f"train_stage{s}__exp3b_mode_b.jsonl"):
            train_by_tid[str(r["task_id"])] = r
    if len(train_by_tid) != 98:
        raise RuntimeError(f"Expected 98 train trajectories, got {len(train_by_tid)}")

    target_nodes = nodes if args.max_nodes <= 0 else nodes[: args.max_nodes]
    is_mock = args.transport == "mock"
    transport = make_tage_transport(args, bench="alfworld")
    stats = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    t0 = time.perf_counter()

    audit_jsonl = out_dir / "audit_records.jsonl"
    existing_audit = {str(r["skill_id"]): r for r in _load_jsonl(audit_jsonl)}
    print(
        f"[{args.worker}] Auditing {len(target_nodes)} nodes (resume={len(existing_audit)}) "
        f"transport={args.transport} src={src_dir.name}",
        flush=True,
    )

    try:
        # Phase A: Audit + G2 evidence-grounded rewrite
        audit_records: list[dict[str, Any]] = []
        parse_failures = 0
        for idx, nd in enumerate(target_nodes, 1):
            sid = str(nd["id"])
            if sid in existing_audit:
                audit_records.append(existing_audit[sid])
                continue
            src_tid = str(nd.get("source_task_id") or "")
            if src_tid not in train_by_tid:
                raise RuntimeError(f"Node {sid} missing source_task_id={src_tid} in train logs")
            tr = train_by_tid[src_tid]
            tev = extract_trajectory_evidence(tr.get("action_events") or [])
            is_active = (entries.get(sid) or {}).get("status") == "active"

            if is_mock:
                raw_json: dict[str, Any] | None = _mock_audit(nd, tev)
                stats["calls"] += 1
            else:
                prompt = AUDIT_PROMPT_TEMPLATE.format(
                    skill_id=sid,
                    skill_type=str(nd.get("type") or ""),
                    skill_name=str(nd.get("name") or ""),
                    source_outcome="CORRECT" if nd.get("source_correct") else "INCORRECT",
                    original_content=str(nd.get("content") or ""),
                    trajectory=format_trajectory_for_prompt(tev),
                )
                reply = _call_llm(transport, prompt, args.overhead_max_tokens, stats)
                raw_json = _extract_json(reply)
                if raw_json is None:
                    retry_prompt = prompt + "\n\nIMPORTANT: Your previous response was not valid JSON. Output ONLY one valid JSON object."
                    reply2 = _call_llm(transport, retry_prompt, args.overhead_max_tokens, stats)
                    raw_json = _extract_json(reply2)
                if raw_json is None:
                    parse_failures += 1
                    raw_json = {
                        "stance": "unclear",
                        "evidence_status": "insufficient_evidence",
                        "contradiction_reason": "audit_json_parse_failure",
                        "revised_content": str(nd.get("content") or ""),
                    }

            rec = validate_audit_record(
                raw_json=raw_json,
                node=nd,
                traj_evidence=tev,
                source_family=str(tr.get("stage_family") or ""),
                is_active=is_active,
            )
            rec["source_has_failed_step"] = bool(tev["failed_step_ids"])
            rec["source_has_recovery"] = bool(tev["recovery_pairs"])
            rec["source_n_steps"] = tev["n_steps"]
            append_jsonl(audit_jsonl, rec)
            audit_records.append(rec)
            if idx == 1 or idx % 20 == 0 or idx == len(target_nodes):
                n_cont = sum(1 for r in audit_records if r["is_revised"])
                print(f"[{args.worker}] AUDIT {idx}/{len(target_nodes)} revised={n_cont} calls={stats['calls']}", flush=True)

        # Phase B: G1 placebo rewrite ONLY for G2-revised nodes
        revised_records = [r for r in audit_records if r["is_revised"]]
        placebo_jsonl = out_dir / "placebo_records.jsonl"
        existing_placebo = {str(r["skill_id"]): r for r in _load_jsonl(placebo_jsonl)}
        print(f"[{args.worker}] Generating G1 placebo rewrites for {len(revised_records)} revised nodes (resume={len(existing_placebo)})", flush=True)

        placebo_records: list[dict[str, Any]] = []
        for idx, rec in enumerate(revised_records, 1):
            sid = rec["skill_id"]
            if sid in existing_placebo:
                placebo_records.append(existing_placebo[sid])
                continue
            orig = rec["original_content"]
            g2_txt = rec["revised_content"]
            target_len = len(g2_txt)
            if is_mock:
                g1_txt = f"In other words, {orig}"
                if len(g1_txt) > target_len + 20:
                    g1_txt = orig
                fid_res = {"preserves_original_semantics": True, "accidentally_fixed_error": False, "reason": "mock"}
                stats["calls"] += 2
            else:
                p_prompt = PLACEBO_PROMPT_TEMPLATE.format(
                    skill_name=rec["skill_name"],
                    original_content=orig,
                    target_chars=target_len,
                )
                g1_txt = _call_llm(transport, p_prompt, args.overhead_max_tokens, stats).strip().strip('"')
                if abs(len(g1_txt) - target_len) / max(1, target_len) > 0.15:
                    len_note = "shorter" if len(g1_txt) > target_len else "slightly fuller while preserving the exact same meaning"
                    p_retry = (
                        p_prompt
                        + f"\n\nYour previous draft was {len(g1_txt)} chars; rewrite it to be {len_note} (target ~{target_len} chars)."
                    )
                    cand = _call_llm(transport, p_retry, args.overhead_max_tokens, stats).strip().strip('"')
                    if cand and abs(len(cand) - target_len) < abs(len(g1_txt) - target_len):
                        g1_txt = cand
                # Fidelity check (no source trajectory passed!)
                f_prompt = FIDELITY_PROMPT_TEMPLATE.format(original_content=orig, paraphrase=g1_txt)
                f_raw = _extract_json(_call_llm(transport, f_prompt, 256, stats)) or {}
                fid_res = {
                    "preserves_original_semantics": bool(f_raw.get("preserves_original_semantics", True)),
                    "accidentally_fixed_error": bool(f_raw.get("accidentally_fixed_error", False)),
                    "reason": str(f_raw.get("reason") or ""),
                }
                if fid_res["accidentally_fixed_error"] or not fid_res["preserves_original_semantics"]:
                    p_fix = (
                        p_prompt
                        + "\n\nCRITICAL: Your previous draft altered an operational step or condition. "
                        "Keep EVERY step, order, and claim from Original Content strictly identical in meaning; only rephrase wording."
                    )
                    g1_retry = _call_llm(transport, p_fix, args.overhead_max_tokens, stats).strip().strip('"')
                    if g1_retry:
                        g1_txt = g1_retry
                        f_raw2 = _extract_json(_call_llm(transport, FIDELITY_PROMPT_TEMPLATE.format(original_content=orig, paraphrase=g1_txt), 256, stats)) or {}
                        fid_res = {
                            "preserves_original_semantics": bool(f_raw2.get("preserves_original_semantics", True)),
                            "accidentally_fixed_error": bool(f_raw2.get("accidentally_fixed_error", False)),
                            "reason": str(f_raw2.get("reason") or ""),
                        }
            prec = {
                "skill_id": sid,
                "skill_name": rec["skill_name"],
                "is_active": rec["is_active"],
                "orig_chars": len(orig),
                "g1_chars": len(g1_txt),
                "g2_chars": len(g2_txt),
                "orig_toks_est": _approx_tokens(orig),
                "g1_toks_est": _approx_tokens(g1_txt),
                "g2_toks_est": _approx_tokens(g2_txt),
                "len_diff_pct": round(100.0 * (len(g1_txt) - len(g2_txt)) / max(1, len(g2_txt)), 2),
                "placebo_content": g1_txt,
                "fidelity_check": fid_res,
            }
            append_jsonl(placebo_jsonl, prec)
            placebo_records.append(prec)

        override_g2 = {r["skill_id"]: r["revised_content"] for r in revised_records}
        override_g1 = {p["skill_id"]: p["placebo_content"] for p in placebo_records}

        # Build summary stats
        status_all = Counter(r["evidence_status"] for r in audit_records)
        status_act = Counter(r["evidence_status"] for r in audit_records if r["is_active"])
        fam_all = Counter(r["source_family"] for r in audit_records)
        fam_cont = Counter(r["source_family"] for r in audit_records if r["is_revised"])
        fam_act = Counter(r["source_family"] for r in audit_records if r["is_active"])
        fam_act_cont = Counter(r["source_family"] for r in audit_records if r["is_active"] and r["is_revised"])
        n_recov_misattr = sum(1 for r in audit_records if r["recovery_misattributed"])
        n_act_recov_misattr = sum(1 for r in audit_records if r["is_active"] and r["recovery_misattributed"])
        n_fid_fail = sum(1 for p in placebo_records if p["fidelity_check"]["accidentally_fixed_error"] or not p["fidelity_check"]["preserves_original_semantics"])

        g1_bytes = json.dumps(override_g1, sort_keys=True, ensure_ascii=False)
        g2_bytes = json.dumps(override_g2, sort_keys=True, ensure_ascii=False)

        manifest = {
            "run_tag": args.run_tag,
            "src_exp3b_dir": str(src_dir),
            "src_store_sha256": _sha256_file(store_path),
            "src_ledger_sha256": _sha256_file(ledger_path),
            "model": args.model or "mock-alfworld",
            "temperature": args.temperature,
            "disable_thinking": args.disable_thinking,
            "is_mock": is_mock,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "overhead_stats": stats,
            "parse_failures": parse_failures,
            "n_total_audited": len(audit_records),
            "n_active_audited": sum(1 for r in audit_records if r["is_active"]),
            "n_revised_total": len(revised_records),
            "n_revised_active": sum(1 for r in revised_records if r["is_active"]),
            "n_recovery_misattributed_total": n_recov_misattr,
            "n_recovery_misattributed_active": n_act_recov_misattr,
            "n_placebo_fidelity_flagged": n_fid_fail,
            "status_all": dict(status_all),
            "status_active": dict(status_act),
            "by_family": {
                fam: {
                    "total": int(fam_all[fam]),
                    "revised": int(fam_cont[fam]),
                    "active": int(fam_act[fam]),
                    "active_revised": int(fam_act_cont[fam]),
                }
                for fam in sorted(fam_all)
            },
            "override_g1_sha256": _sha256_text(g1_bytes),
            "override_g2_sha256": _sha256_text(g2_bytes),
            "length_summary": {
                "total_orig_chars": sum(p["orig_chars"] for p in placebo_records),
                "total_g1_chars": sum(p["g1_chars"] for p in placebo_records),
                "total_g2_chars": sum(p["g2_chars"] for p in placebo_records),
                "total_orig_toks_est": sum(p["orig_toks_est"] for p in placebo_records),
                "total_g1_toks_est": sum(p["g1_toks_est"] for p in placebo_records),
                "total_g2_toks_est": sum(p["g2_toks_est"] for p in placebo_records),
                "per_node": [
                    {k: v for k, v in p.items() if k != "placebo_content"}
                    for p in placebo_records
                ],
            },
        }
        _atomic_write_json(out_dir / "evidence_audit_all172.json", audit_records)
        _atomic_write_json(out_dir / "override_map_g1.json", override_g1)
        _atomic_write_json(out_dir / "override_map_g2.json", override_g2)
        _atomic_write_json(out_dir / "rewrite_manifest.json", manifest)

        print(
            f"[{args.worker}] DONE audit={len(audit_records)} active={manifest['n_active_audited']} "
            f"status_all={dict(status_all)} status_act={dict(status_act)} "
            f"revised={len(revised_records)} (active={manifest['n_revised_active']}) "
            f"recov_misattr={n_recov_misattr} (act={n_act_recov_misattr}) "
            f"fid_flagged={n_fid_fail} calls={stats['calls']} in_tok={stats['input_tokens']} out_tok={stats['output_tokens']}",
            flush=True,
        )
    finally:
        if hasattr(transport, "close"):
            transport.close()


if __name__ == "__main__":
    main()
