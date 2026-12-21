#!/usr/bin/env python3
"""P0: Official external baselines (ACE & ReasoningBank) on AppWorld.

Matches the exact train=90 -> frozen test protocol (test_normal=168 or
test_challenge=417) of TAGE-Skill / Flat-NoPrune / OpenLoop-Prune / Base:
  - v7_aw_ext_ace : Official ACE (Reflector + Curator + incremental delta ADD playbook),
                    starting from an empty 8-section playbook; verifier outcome ONLY (NO GT code!).
  - v7_aw_ext_rb  : Official ReasoningBank (SUCCESSFUL_SI / FAILED_SI distillation,
                    up to 3 items/episode, append-only Qwen3-Embedding-4B cosine top-K).

Supports --phase train_test (default) and --phase test_only --src-run-tag <tag>
so a trained 90-task checkpoint can be mounted read-only on test_challenge=417
without retraining. Never modifies any protected v7 file or checkpoint.
"""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
from math import comb
from pathlib import Path
import re
import shutil
import sys
import types
from typing import Any

import numpy as np

import appworld_c8 as c8
import run_v7_appworld as aw

ACE_REPO_ROOT = Path("/root/ww/ace_baseline/ace-appworld")
ACE_CODE_DIR = ACE_REPO_ROOT / "experiments" / "code" / "ace"
ACE_PROMPTS_DIR = ACE_REPO_ROOT / "experiments" / "prompts"
DEFAULT_REF_TEST_TAG = "colab_v7_aw_frozen_test168_20261220_r1"

ACE_MAX_PLAYBOOK_CHARS = 24000
ACE_ALLOWED_SECTIONS = (
    "strategies_and_hard_rules",
    "apis_to_use_for_specific_information",
    "useful_code_snippets_and_templates",
    "common_mistakes_and_correct_strategies",
    "problem_solving_heuristics_and_workflows",
    "verification_checklist",
    "troubleshooting_and_pitfalls",
    "others",
)
ACE_SECTION_SLUGS = {
    "strategies_and_hard_rules": "shr",
    "apis_to_use_for_specific_information": "api",
    "useful_code_snippets_and_templates": "code",
    "common_mistakes_and_correct_strategies": "mist",
    "problem_solving_heuristics_and_workflows": "psw",
    "verification_checklist": "chk",
    "troubleshooting_and_pitfalls": "pit",
    "others": "misc",
}
EMPTY_ACE_PLAYBOOK = (
    "## STRATEGIES AND HARD RULES\n\n"
    "## APIs TO USE FOR SPECIFIC INFORMATION\n\n"
    "## USEFUL CODE SNIPPETS AND TEMPLATES\n\n"
    "## COMMON MISTAKES AND CORRECT STRATEGIES\n\n"
    "## PROBLEM-SOLVING HEURISTICS AND WORKFLOWS\n\n"
    "## VERIFICATION CHECKLIST\n\n"
    "## TROUBLESHOOTING AND PITFALLS:\n\n"
    "## OTHERS\n"
)

EXTERNAL_WORKERS: dict[str, dict[str, Any]] = {
    "v7_aw_ext_ace": {"label": "ACE (no-GT, empty-start)", "kind": "ace"},
    "v7_aw_ext_rb": {"label": "ReasoningBank (append-only, Q3)", "kind": "rb"},
}

RB_SUCCESS_PROMPT = """You are an expert in multi-app API coding. You will be given a user query and the corresponding trajectory that represents **how an agent successfully accomplished the task**.

## Guidelines
You need to extract and summarize useful insights in the format of memory items based on the agent's successful trajectory.
The goal of summarized memory items is to be helpful and generalizable for future similar tasks.

## Important notes
  - You must first think why the trajectory is successful, and then summarize the insights.
  - You can extract *at most 3* memory items from the trajectory.
  - You must not repeat similar or overlapping items.
  - Prefer concrete, actionable procedures over abstract principles. Do not embed specific account credentials, emails, IDs, or literal task-specific string contents.

## Output Format
Your output must strictly follow the Markdown format shown below:

```
# Memory Item 1
## Title <the title of the memory item>
## Description <one sentence summary describing when or when NOT to use the memory item>
## Content <1-3 sentences describing the insights learned to successfully accomplish similar tasks in the future>
```

## Task Query
{query}

## Trajectory
{trajectory}

## Outcome
{outcome}
"""

RB_FAILED_PROMPT = """You are an expert in multi-app API coding. You will be given a user query and the corresponding trajectory that represents **how an agent attempted to resolve the task but failed**.

## Guidelines
You need to extract and summarize useful insights in the format of memory items based on the agent's failed trajectory.
The goal of summarized memory items is to be helpful and generalizable for future similar tasks.

## Important notes
  - You must first reflect and think why the trajectory failed, and then summarize what lessons you have learned or strategies to prevent the failure in the future.
  - You can extract *at most 3* memory items from the trajectory.
  - You must not repeat similar or overlapping items.
  - Prefer concrete, actionable recovery procedures over abstract principles. Do not embed specific account credentials, emails, IDs, or literal task-specific string contents.

## Output Format
Your output must strictly follow the Markdown format shown below:

```
# Memory Item 1
## Title <the title of the memory item>
## Description <one sentence summary describing when or when NOT to use the memory item>
## Content <1-3 sentences describing the insights learned to avoid such failures and successfully accomplish similar tasks in the future>
```

## Task Query
{query}

## Trajectory
{trajectory}

## Outcome
{outcome}
"""

_FALLBACK_REFLECTOR_PROMPT = """You are an expert AppWorld coding agent and educator. Diagnose the current trajectory grounded strictly in execution feedback, API usage, and the binary verifier outcome (no ground-truth code is provided).
Output ONLY a JSON object with keys: reasoning, error_identification, root_cause_analysis, correct_approach, key_insight.

Current Playbook:
{{playbook}}

Generated Code:
{{generated_code}}

Execution Outcome:
{{test_report}}
"""

_FALLBACK_CURATOR_PROMPT = """You are a master curator of knowledge. Identify ONLY NEW, non-redundant insights missing from the current playbook based on the reflection.
Allowed sections: strategies_and_hard_rules, apis_to_use_for_specific_information, useful_code_snippets_and_templates, common_mistakes_and_correct_strategies, problem_solving_heuristics_and_workflows, verification_checklist, troubleshooting_and_pitfalls, others.
Task Context: {question_context}
Current Playbook: {current_playbook}
Generated Attempt: {final_generated_code}
Current Reflections: {guidebook}
Output ONLY a JSON object: {{"reasoning": "...", "operations": [{{"type": "ADD", "section": "...", "content": "..."}}]}}
"""


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compact_events(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "step": a["step"],
            "action_type": a["action_type"],
            "code": a["code"][:800],
            "invalid": a["invalid"],
            "task_completed": a["task_completed"],
            **({"raw_head": a["raw_head"]} if "raw_head" in a else {}),
        }
        for a in actions
    ]


def _format_trajectory(query: str, actions: list[dict[str, Any]], outcome_line: str) -> str:
    parts = [f"Task: {query}", ""]
    for i, ev in enumerate(actions, 1):
        code_snip = str(ev.get("code") or "")[:600]
        out_snip = str(ev.get("output") or "")[:400]
        parts.append(f"Step {i} (appworld.execute): {code_snip} -> {out_snip}")
    parts.append(f"\nFinal Result: {outcome_line}")
    return "\n".join(parts)


def _norm_section(raw: str) -> str:
    return raw.strip().lower().replace(" ", "_").replace("&", "and").rstrip(":")


def _fallback_parse_line(line: str) -> dict[str, Any] | None:
    text = line.strip()
    m = re.match(r"\[([^\]]+)\]\s*helpful=(\d+)\s*harmful=(\d+)\s*::\s*(.*)", text)
    if m:
        return {"id": m.group(1), "helpful": int(m.group(2)), "harmful": int(m.group(3)), "content": m.group(4), "raw_line": line}
    m2 = re.match(r"\[([^\]]+)\]\s*(.*)", text)
    if m2:
        return {"id": m2.group(1), "helpful": 0, "harmful": 0, "content": m2.group(2).strip(), "raw_line": line}
    return None


def _fallback_extract_json(text: str, required_key: str | None = None) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    candidates = fenced + [raw]
    decoder = json.JSONDecoder()
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and (not required_key or required_key in obj):
                return obj
        except Exception:
            pass
        for m in re.finditer(r"\{", cand):
            try:
                obj, _ = decoder.raw_decode(cand[m.start() :])
                if isinstance(obj, dict) and (not required_key or required_key in obj):
                    return obj
            except Exception:
                continue
    return None


def _fallback_apply_ops(playbook_text: str, operations: list[dict[str, Any]], next_id: int) -> tuple[str, int]:
    lines = playbook_text.strip().split("\n")
    sections: set[str] = set()
    for line in lines:
        if line.strip().startswith("##"):
            sections.add(_norm_section(line.strip()[2:]))
    bullets_to_add: list[tuple[str, str]] = []
    for op in operations:
        if str(op.get("type") or "").upper() != "ADD":
            continue
        sec = _norm_section(str(op.get("section") or "others"))
        if sec not in sections:
            sec = "others"
        content = " ".join(str(op.get("content") or "").splitlines()).strip()
        if not content:
            continue
        slug = ACE_SECTION_SLUGS.get(sec, "misc")
        new_id = f"{slug}-{next_id:05d}"
        next_id += 1
        bullets_to_add.append((sec, f"[{new_id}] {content}"))

    final_lines: list[str] = []
    cur_sec: str | None = None
    for line in lines:
        if line.strip().startswith("##"):
            if cur_sec is not None:
                final_lines.extend(b for s, b in bullets_to_add if s == cur_sec)
                bullets_to_add = [(s, b) for s, b in bullets_to_add if s != cur_sec]
            cur_sec = _norm_section(line.strip()[2:])
        final_lines.append(line)
    if cur_sec is not None:
        final_lines.extend(b for s, b in bullets_to_add if s == cur_sec)
        bullets_to_add = [(s, b) for s, b in bullets_to_add if s != cur_sec]
    if bullets_to_add:
        final_lines.extend(b for _, b in bullets_to_add)
    return "\n".join(final_lines), next_id


def load_ace_helpers() -> dict[str, Any]:
    """Load official ace-appworld playbook helpers when available, else fallback."""
    pb_path = ACE_CODE_DIR / "playbook.py"
    ut_path = ACE_CODE_DIR / "utils.py"
    if pb_path.is_file() and ut_path.is_file():
        try:
            pkg_name = "_ace_official_pkg"
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(ACE_CODE_DIR)]
            sys.modules[pkg_name] = pkg
            u_spec = importlib.util.spec_from_file_location(f"{pkg_name}.utils", ut_path)
            assert u_spec and u_spec.loader
            u_mod = importlib.util.module_from_spec(u_spec)
            sys.modules[f"{pkg_name}.utils"] = u_mod
            u_spec.loader.exec_module(u_mod)
            p_spec = importlib.util.spec_from_file_location(f"{pkg_name}.playbook", pb_path)
            assert p_spec and p_spec.loader
            p_mod = importlib.util.module_from_spec(p_spec)
            sys.modules[f"{pkg_name}.playbook"] = p_mod
            p_spec.loader.exec_module(p_mod)
            return {
                "source": "official_ace_repo",
                "parse_playbook_line": p_mod.parse_playbook_line,
                "extract_json_from_text": p_mod.extract_json_from_text,
                "apply_curator_operations": p_mod.apply_curator_operations,
            }
        except Exception:
            pass
    return {
        "source": "fallback",
        "parse_playbook_line": _fallback_parse_line,
        "extract_json_from_text": _fallback_extract_json,
        "apply_curator_operations": _fallback_apply_ops,
    }


def load_ace_prompts() -> tuple[str, str]:
    ref_p = ACE_PROMPTS_DIR / "appworld_react_reflector_no_gt_prompt.txt"
    cur_p = ACE_PROMPTS_DIR / "appworld_react_curator_prompt.txt"
    ref_txt = ref_p.read_text(encoding="utf-8") if ref_p.is_file() else _FALLBACK_REFLECTOR_PROMPT
    cur_txt = cur_p.read_text(encoding="utf-8") if cur_p.is_file() else _FALLBACK_CURATOR_PROMPT
    return ref_txt, cur_txt


def count_playbook_bullets(text: str, parse_fn: Any) -> int:
    return sum(1 for line in (text or "").splitlines() if parse_fn(line) is not None)


def filter_curator_ops(raw_obj: dict[str, Any] | None) -> list[dict[str, str]]:
    if not isinstance(raw_obj, dict):
        return []
    ops = raw_obj.get("operations")
    if not isinstance(ops, list):
        return []
    allowed = set(ACE_ALLOWED_SECTIONS)
    out: list[dict[str, str]] = []
    for op in ops[:8]:
        if not isinstance(op, dict):
            continue
        if str(op.get("type") or "").upper() != "ADD":
            continue
        sec = _norm_section(str(op.get("section") or "others"))
        if sec not in allowed:
            sec = "others"
        content = " ".join(str(op.get("content") or "").splitlines()).strip()
        if not content:
            continue
        out.append({"type": "ADD", "section": sec, "content": content[:800]})
    return out


def format_ace_memory(playbook_text: str, max_chars: int = ACE_MAX_PLAYBOOK_CHARS) -> str:
    txt = (playbook_text or "").strip()
    if not txt:
        return ""
    body = f"## ACE Playbook\n{txt}"
    if len(body) <= max_chars:
        return body
    header = "## ACE Playbook (truncated to fit context)\n"
    return header + txt[-(max_chars - len(header)) :]


def parse_rb_items(text: str, max_items: int = 3) -> list[dict[str, str]]:
    """Parse ReasoningBank Markdown `# Memory Item i / ## Title / ## Description / ## Content`."""
    raw = str(text or "").strip()
    if not raw:
        return []
    blocks = re.split(r"(?im)^\s*#\s*Memory\s+Item\s+\d+[^\n]*$", raw)
    if len(blocks) <= 1:
        blocks = [raw]
    else:
        blocks = blocks[1:]
    items: list[dict[str, str]] = []
    seen_titles: set[str] = set()
    for blk in blocks:
        m_title = re.search(r"(?im)^\s*##\s*Title\s*[:\-]?\s*(.+?)\s*$", blk)
        m_desc = re.search(r"(?is)^\s*##\s*Description\s*[:\-]?\s*(.+?)(?=^\s*##\s|\Z)", blk, flags=re.MULTILINE)
        m_cont = re.search(r"(?is)^\s*##\s*Content\s*[:\-]?\s*(.+?)(?=^\s*##\s|^\s*```|\Z)", blk, flags=re.MULTILINE)
        if not (m_title and m_cont):
            continue
        title = m_title.group(1).strip().strip("`*")
        desc = " ".join(m_desc.group(1).strip().splitlines()) if m_desc else ""
        content = " ".join(m_cont.group(1).strip().splitlines())
        if not title or not content or title.lower() in seen_titles:
            continue
        seen_titles.add(title.lower())
        items.append({"title": title[:200], "description": desc[:400], "content": content[:800]})
        if len(items) >= max_items:
            break
    return items


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_npz(path: Path, vecs: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, vecs=np.asarray(vecs, dtype=np.float32))
    tmp.replace(path)


def _ace_state_hash(train_dir: Path) -> str:
    h = hashlib.sha256()
    for rel in ("ace_playbook.txt", "ace_meta.json"):
        h.update(hashlib.sha256((train_dir / rel).read_bytes()).digest())
    return h.hexdigest()


def _rb_state_hash(train_dir: Path) -> str:
    h = hashlib.sha256()
    for rel in ("rb_store.json", "rb_vecs.npz"):
        h.update(hashlib.sha256((train_dir / rel).read_bytes()).digest())
    return h.hexdigest()


def _mock_vec(text: str, dim: int = 16) -> np.ndarray:
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _save_ace_state(train_dir: Path, playbook_text: str, meta: dict[str, Any]) -> str:
    _atomic_write_text(train_dir / "ace_playbook.txt", playbook_text)
    _atomic_write_text(train_dir / "ace_meta.json", json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return _ace_state_hash(train_dir)


def _load_ace_state(train_dir: Path) -> tuple[str, dict[str, Any]]:
    pb = (train_dir / "ace_playbook.txt").read_text(encoding="utf-8")
    meta = json.loads((train_dir / "ace_meta.json").read_text(encoding="utf-8"))
    return pb, meta


def _save_rb_state(train_dir: Path, items: list[dict[str, Any]], vecs: np.ndarray, episode_count: int) -> str:
    _atomic_write_text(
        train_dir / "rb_store.json",
        json.dumps({"episode_count": episode_count, "items": items}, indent=2, ensure_ascii=False) + "\n",
    )
    _atomic_write_npz(train_dir / "rb_vecs.npz", vecs)
    return _rb_state_hash(train_dir)


def _load_rb_state(train_dir: Path) -> tuple[list[dict[str, Any]], np.ndarray, int]:
    meta = json.loads((train_dir / "rb_store.json").read_text(encoding="utf-8"))
    with np.load(train_dir / "rb_vecs.npz", allow_pickle=False) as f:
        vecs = f["vecs"]
    vecs.flags.writeable = False
    return meta["items"], vecs, int(meta["episode_count"])


def _retrieve_rb(items: list[dict[str, Any]], vecs: np.ndarray, qvec: np.ndarray, wk: str, tid: str, pos: int, top_k: int) -> tuple[aw.RetrievalResult, list[dict[str, Any]]]:
    if not items or vecs.shape[0] == 0:
        return aw.RetrievalResult(
            arm=wk, task_id=tid, task_idx=pos, formatted_memory="", inject_mode="step0",
            debug={"reason": "empty_store", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None},
        ), []
    qn = aw._l2_normalize(qvec)
    sims = vecs @ qn
    k = min(top_k, len(items))
    idxs = [int(x) for x in np.argsort(-sims)[:k]]
    chosen = [items[i] for i in idxs]
    chosen_vecs = [vecs[i] for i in idxs]
    lines = ["## Retrieved ReasoningBank Strategies"]
    for idx, it in enumerate(chosen, 1):
        lines.append(f"{idx}. **{it['title']}**: {it['description']} {it['content']}".strip())
    formatted = "\n".join(lines)
    p_mean, p_ge70 = aw._pair_cos_stats(chosen_vecs)
    return aw.RetrievalResult(
        arm=wk, task_id=tid, task_idx=pos, formatted_memory=formatted, inject_mode="step0",
        debug={"top_k": top_k, "n_pool": len(items), "pair_cos_mean": p_mean, "pair_cos_ge70": p_ge70, "memory_chars": len(formatted)},
    ), chosen


def _select_train_ids(is_mock: bool) -> list[str]:
    tr_ids = aw._select_aw_task_ids("train")
    require(len(tr_ids) == 90 and len(set(tr_ids)) == 90, f"Expected 90 unique train tasks, got {len(tr_ids)}")
    return tr_ids[:3] if is_mock else tr_ids


def _select_test_ids(split: str, is_mock: bool) -> list[str]:
    tr_ids = aw._select_aw_task_ids("train")
    dv_ids = aw._select_aw_task_ids("dev")
    tn_ids = aw._select_aw_task_ids("test_normal")
    if split == "test_normal":
        groups = Counter(t.rsplit("_", 1)[0] for t in tn_ids)
        require(len(tn_ids) == 168 and len(set(tn_ids)) == 168 and set(groups.values()) == {3}, "Invalid test_normal split")
        require(not (set(groups) & {t.rsplit("_", 1)[0] for t in tr_ids}), "test_normal overlaps train")
        require(not (set(groups) & {t.rsplit("_", 1)[0] for t in dv_ids}), "test_normal overlaps dev")
        return tn_ids[:3] if is_mock else tn_ids
    if split == "test_challenge":
        tc_path = Path("/root/ww/appworld_data/data/datasets/test_challenge.txt")
        tc_ids = [l.strip() for l in tc_path.read_text(encoding="utf-8").splitlines() if l.strip()] if tc_path.is_file() else aw.load_task_ids("test_challenge")
        groups = Counter(t.rsplit("_", 1)[0] for t in tc_ids)
        require(len(tc_ids) == 417 and len(set(tc_ids)) == 417 and len(groups) == 139 and set(groups.values()) == {3}, "Invalid test_challenge split")
        require(not (set(groups) & {t.rsplit("_", 1)[0] for t in tr_ids}), "test_challenge overlaps train")
        require(not (set(groups) & {t.rsplit("_", 1)[0] for t in dv_ids}), "test_challenge overlaps dev")
        require(not (set(groups) & {t.rsplit("_", 1)[0] for t in tn_ids}), "test_challenge overlaps test_normal")
        return tc_ids[:3] if is_mock else tc_ids
    raise ValueError(f"Unsupported split: {split}")


def _make_overhead_model(transport: Any, max_tokens: int) -> Any:
    def call(messages: list[dict[str, str]]) -> tuple[str, int, int, int]:
        return transport.complete_with_usage(messages, max_tokens=max_tokens)
    return call


def _call_overhead_safe(transport: Any, prompt: str, max_tokens: int) -> tuple[str, int, int, int, bool]:
    try:
        reply, inp, out, rt = transport.complete_with_usage(
            [{"role": "user", "content": prompt}], max_tokens_override=max_tokens
        )
        return str(reply or ""), int(inp), int(out), int(rt), True
    except TypeError:
        reply, inp, out, rt = transport.complete_with_usage([{"role": "user", "content": prompt}])
        return str(reply or ""), int(inp), int(out), int(rt), True
    except Exception:
        return "", 0, 0, 0, False


def _run_ace_update(
    transport: Any,
    helpers: dict[str, Any],
    ref_prompt_tpl: str,
    cur_prompt_tpl: str,
    playbook_text: str,
    next_id: int,
    query: str,
    actions: list[dict[str, Any]],
    is_correct: bool,
    pass_count: int,
    fail_count: int,
    overhead_max_tokens: int,
    is_mock: bool,
) -> tuple[str, int, dict[str, Any]]:
    outcome_line = f"Outcome: {'PASSED' if is_correct else 'FAILED'} (pass_count={pass_count}, fail_count={fail_count})"
    traj = _format_trajectory(query, actions, outcome_line)

    # ZERO ground-truth code is injected into Reflector or Curator.
    ref_prompt = (
        ref_prompt_tpl
        .replace("{{ground_truth_code}}", "[Ground Truth not available]")
        .replace("{{test_report}}", outcome_line)
        .replace("{{generated_code}}", "See full conversation history below")
        .replace("{{generated_rationale}}", "See full conversation history below")
        .replace("{{spec_or_api_docs}}", "[Not available]")
        .replace("{{execution_error}}", "See full conversation history below")
        .replace("{{playbook}}", playbook_text or "N/A")
        .replace("{{previous_reflection}}", "N/A")
        + "\n\n=== FULL CONVERSATION HISTORY ===\n"
        + traj
    )

    if is_mock:
        ref_txt = json.dumps({"reasoning": "mock", "key_insight": f"Verify API output schema ({'pass' if is_correct else 'fail'})."})
        r_in = r_out = r_rt = 0
        ref_ok = True
    else:
        ref_txt, r_in, r_out, r_rt, ref_ok = _call_overhead_safe(transport, ref_prompt, overhead_max_tokens)

    try:
        cur_prompt = cur_prompt_tpl.format(
            initial_generated_code="See full conversation history below",
            final_generated_code="See full conversation history below",
            guidebook=ref_txt,
            current_playbook=playbook_text,
            question_context=query,
            gt="[Not available]",
        ) + "\n\n=== FULL CONVERSATION HISTORY ===\n" + traj
    except Exception:
        cur_prompt = _FALLBACK_CURATOR_PROMPT.format(
            question_context=query,
            current_playbook=playbook_text,
            final_generated_code="See trajectory below",
            guidebook=ref_txt,
        ) + "\n\n" + traj

    if is_mock:
        cur_raw = json.dumps({
            "reasoning": "mock add",
            "operations": [{"type": "ADD", "section": "verification_checklist", "content": f"Mock rule for {query[:40]}"}],
        })
        c_in = c_out = c_rt = 0
        cur_ok = True
    else:
        cur_raw, c_in, c_out, c_rt, cur_ok = _call_overhead_safe(transport, cur_prompt, overhead_max_tokens)

    parsed_cur = helpers["extract_json_from_text"](cur_raw, "operations")
    if parsed_cur is None:
        parsed_cur = _fallback_extract_json(cur_raw, "operations")
    ops = filter_curator_ops(parsed_cur)
    updated_pb = playbook_text
    new_next_id = next_id
    if ops:
        updated_pb, new_next_id = helpers["apply_curator_operations"](playbook_text, ops, next_id)

    n_bullets = count_playbook_bullets(updated_pb, helpers["parse_playbook_line"])
    stats = {
        "reflector_llm_calls": 0 if is_mock else 1,
        "curator_llm_calls": 0 if is_mock else 1,
        "overhead_llm_calls": 0 if is_mock else 2,
        "overhead_input_tokens": r_in + c_in,
        "overhead_output_tokens": r_out + c_out,
        "overhead_reasoning_tokens": r_rt + c_rt,
        "reflector_out_tokens": r_out,
        "curator_out_tokens": c_out,
        "reflector_ok": ref_ok,
        "curator_ok": cur_ok and (parsed_cur is not None),
        "ops_applied": len(ops),
        "n_bullets": n_bullets,
        "playbook_chars": len(updated_pb),
    }
    if not stats["curator_ok"]:
        stats["curator_fail_preview"] = cur_raw[:240]
        stats["curator_fail_tail"] = cur_raw[-160:]
    return updated_pb, new_next_id, stats


def _run_rb_update(
    transport: Any,
    items: list[dict[str, Any]],
    vecs: np.ndarray,
    query: str,
    actions: list[dict[str, Any]],
    is_correct: bool,
    pass_count: int,
    fail_count: int,
    task_id: str,
    ep_idx: int,
    overhead_max_tokens: int,
    is_mock: bool,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    outcome_line = f"Outcome: {'PASSED' if is_correct else 'FAILED'} (pass_count={pass_count}, fail_count={fail_count})"
    traj = _format_trajectory(query, actions, outcome_line)
    tpl = RB_SUCCESS_PROMPT if is_correct else RB_FAILED_PROMPT
    prompt = tpl.format(query=query, trajectory=traj, outcome=outcome_line)

    if is_mock:
        raw = (
            f"# Memory Item 1\n"
            f"## Title Mock RB Strategy {ep_idx}\n"
            f"## Description Use when solving AppWorld task {task_id}.\n"
            f"## Content Check API response schema before calling complete_task.\n"
        )
        o_in = o_out = o_rt = 0
        ok = True
    else:
        raw, o_in, o_out, o_rt, ok = _call_overhead_safe(transport, prompt, overhead_max_tokens)

    new_items = parse_rb_items(raw, max_items=3)
    embed_calls = 0
    added = 0
    out_items = list(items)
    out_vecs = vecs
    if new_items:
        texts = [f"{it['title']}\n{it['description']}\n{it['content']}" for it in new_items]
        if is_mock:
            dim = int(vecs.shape[1]) if vecs.ndim == 2 and vecs.shape[1] > 0 else 16
            new_arr = np.vstack([_mock_vec(t, dim) for t in texts]).astype(np.float32)
        else:
            new_arr = np.asarray(transport.embed_texts(texts), dtype=np.float32)
            norms = np.linalg.norm(new_arr, axis=1, keepdims=True)
            new_arr = new_arr / np.where(norms > 1e-12, norms, 1.0)
            embed_calls = 1
        records = []
        for idx, it in enumerate(new_items):
            iid = f"rb_{ep_idx:03d}_{idx}_{hashlib.md5(it['title'].encode('utf-8')).hexdigest()[:8]}"
            records.append({**it, "id": iid, "created_ep": ep_idx, "created_task": task_id, "from_success": bool(is_correct)})
        out_items.extend(records)
        out_vecs = np.vstack([out_vecs, new_arr]) if out_vecs.size > 0 else new_arr
        added = len(records)

    stats = {
        "distill_llm_calls": 0 if is_mock else 1,
        "overhead_llm_calls": 0 if is_mock else 1,
        "overhead_input_tokens": o_in,
        "overhead_output_tokens": o_out,
        "overhead_reasoning_tokens": o_rt,
        "distill_ok": ok,
        "added_items": added,
        "n_store_items": len(out_items),
        "embed_calls_update": embed_calls,
    }
    return out_items, out_vecs, stats


def _exact_mcnemar(a_hits: list[int], b_hits: list[int]) -> tuple[int, int, float]:
    w = sum(1 for x, y in zip(a_hits, b_hits) if x and not y)
    l = sum(1 for x, y in zip(a_hits, b_hits) if y and not x)
    n = w + l
    if n == 0:
        return 0, 0, 1.0
    p = min(1.0, 2.0 * sum(comb(n, k) for k in range(min(w, l) + 1)) / (2**n))
    return w, l, p


def _loso_delta_range(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> tuple[float, float]:
    sc_ids = sorted({r["task_id"].rsplit("_", 1)[0] for r in a_rows})
    if len(sc_ids) <= 1:
        ha = [int(r["correct"]) for r in a_rows]
        hb = [int(r["correct"]) for r in b_rows]
        d = round(100.0 * (sum(ha) - sum(hb)) / len(ha), 2)
        return d, d
    deltas = []
    for drop_sc in sc_ids:
        sa = [int(r["correct"]) for r in a_rows if r["task_id"].rsplit("_", 1)[0] != drop_sc]
        sb = [int(r["correct"]) for r in b_rows if r["task_id"].rsplit("_", 1)[0] != drop_sc]
        deltas.append(100.0 * (sum(sa) / len(sa) - sum(sb) / len(sb)))
    return round(min(deltas), 2), round(max(deltas), 2)


def _scenario_wtl(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> str:
    by_a: dict[str, int] = {}
    by_b: dict[str, int] = {}
    for ra, rb in zip(a_rows, b_rows):
        sc = ra["task_id"].rsplit("_", 1)[0]
        by_a[sc] = by_a.get(sc, 0) + int(ra["correct"])
        by_b[sc] = by_b.get(sc, 0) + int(rb["correct"])
    w = sum(1 for sc in by_a if by_a[sc] > by_b[sc])
    t = sum(1 for sc in by_a if by_a[sc] == by_b[sc])
    l = sum(1 for sc in by_a if by_a[sc] < by_b[sc])
    return f"{w}/{t}/{l}"


def _run_train_phase(args: argparse.Namespace, wk: str, spec: dict[str, Any], folder: Path, train_ids: list[str], is_mock: bool, transport: Any) -> tuple[Path, str, list[dict[str, Any]]]:
    tr_dir = folder / "train"
    tr_dir.mkdir(parents=True, exist_ok=True)
    log_path = tr_dir / f"{wk}__r1.jsonl"
    rows = aw.load_existing_rows(log_path)
    kind = spec["kind"]
    helpers = load_ace_helpers()
    ref_tpl, cur_tpl = load_ace_prompts()

    if kind == "ace":
        if not (tr_dir / "ace_playbook.txt").is_file():
            require(not rows, f"{wk}: train log exists without ace_playbook.txt")
            _save_ace_state(tr_dir, EMPTY_ACE_PLAYBOOK, {"episode_count": 0, "next_id": 1, "n_bullets": 0})
        playbook_text, meta = _load_ace_state(tr_dir)
        require(int(meta["episode_count"]) == len(rows), f"{wk}: ACE resume mismatch")
        if rows:
            require(rows[-1]["state_sha256"] == _ace_state_hash(tr_dir), f"{wk}: ACE state_sha256 mismatch")
    else:
        if not (tr_dir / "rb_store.json").is_file():
            require(not rows, f"{wk}: train log exists without rb_store.json")
            _save_rb_state(tr_dir, [], np.zeros((0, 16 if is_mock else 2560), dtype=np.float32), 0)
        rb_items, rb_vecs, rb_ep = _load_rb_state(tr_dir)
        require(rb_ep == len(rows), f"{wk}: RB resume mismatch")
        if rows:
            require(rows[-1]["state_sha256"] == _rb_state_hash(tr_dir), f"{wk}: RB state_sha256 mismatch")

    if len(rows) >= len(train_ids):
        sha = _ace_state_hash(tr_dir) if kind == "ace" else _rb_state_hash(tr_dir)
        return tr_dir, sha, rows

    print(f"[{wk}] train resume={len(rows)}/{len(train_ids)} kind={kind} helpers={helpers['source'] if kind=='ace' else 'rb_md'}", flush=True)
    world_root = tr_dir / "aw_worlds"
    try:
        for i in range(len(rows), len(train_ids)):
            tid = train_ids[i]
            transport.reset_embed_counter()
            if kind == "ace":
                fmt = format_ace_memory(playbook_text)
                retrieval = aw.RetrievalResult(
                    arm=wk, task_id=tid, task_idx=i, formatted_memory=fmt, inject_mode="step0",
                    debug={"n_bullets": count_playbook_bullets(playbook_text, helpers["parse_playbook_line"]), "memory_chars": len(fmt)},
                )
                embed_calls_ret = 0
                ret_ids: list[str] = []
                p_mean = p_ge70 = None
            else:
                instruction = str(aw.Task.load(tid, load_ground_truth=False).instruction).strip()
                if is_mock:
                    dim = int(rb_vecs.shape[1]) if rb_vecs.ndim == 2 and rb_vecs.shape[1] > 0 else 16
                    q = _mock_vec(instruction, dim)
                    embed_calls_ret = 0
                else:
                    q = transport.embed_texts([instruction])[0]
                    embed_calls_ret = transport.embed_calls
                retrieval, chosen = _retrieve_rb(rb_items, rb_vecs, q, wk, tid, i, args.top_k)
                ret_ids = [c["id"] for c in chosen]
                p_mean = retrieval.debug.get("pair_cos_mean")
                p_ge70 = retrieval.debug.get("pair_cos_ge70")

            row, _ = aw._run_aw_episode(tid, i, retrieval, transport, min(args.max_steps, 3) if is_mock else args.max_steps, args.run_tag, wk, world_root)
            if row["error"] or row["status"] != "success":
                raise RuntimeError(f"Train error {tid}: {row['error']}")

            if kind == "ace":
                playbook_text, next_id, up_stats = _run_ace_update(
                    transport, helpers, ref_tpl, cur_tpl, playbook_text, int(meta["next_id"]),
                    row["query"], row["action_events"], bool(row["correct"]), int(row["pass_count"]), int(row["fail_count"]),
                    args.overhead_max_tokens, is_mock,
                )
                meta = {"episode_count": i + 1, "next_id": next_id, "n_bullets": up_stats["n_bullets"]}
                cur_sha = _save_ace_state(tr_dir, playbook_text, meta)
                row["embed_calls"] = embed_calls_ret
            else:
                rb_items, rb_vecs, up_stats = _run_rb_update(
                    transport, rb_items, rb_vecs, row["query"], row["action_events"],
                    bool(row["correct"]), int(row["pass_count"]), int(row["fail_count"]),
                    tid, i, args.overhead_max_tokens, is_mock,
                )
                cur_sha = _save_rb_state(tr_dir, rb_items, rb_vecs, i + 1)
                row["embed_calls"] = embed_calls_ret + up_stats["embed_calls_update"]

            row.update(
                split="train",
                split_idx=i,
                kind=kind,
                state_sha256=cur_sha,
                retrieved_ids=ret_ids,
                pair_cos_mean=p_mean,
                pair_cos_ge70=p_ge70,
                overhead_llm_calls=up_stats["overhead_llm_calls"],
                overhead_input_tokens=up_stats["overhead_input_tokens"],
                overhead_output_tokens=up_stats["overhead_output_tokens"],
                overhead_reasoning_tokens=up_stats["overhead_reasoning_tokens"],
                total_llm_calls=row["actor_llm_calls"] + up_stats["overhead_llm_calls"],
                total_tokens=row["actor_total_tokens"] + up_stats["overhead_input_tokens"] + up_stats["overhead_output_tokens"],
                update_stats=up_stats,
            )
            row["action_events"] = _compact_events(row["action_events"])
            aw.append_jsonl(log_path, row)
            rows.append(row)
            if i == 0 or (i + 1) % 10 == 0 or (i + 1) == len(train_ids):
                print(f"[{wk}] train {i+1}/{len(train_ids)} {tid} ok={row['correct']} steps={row['steps']} calls={row['total_llm_calls']}", flush=True)
    finally:
        shutil.rmtree(world_root, ignore_errors=True)

    final_sha = _ace_state_hash(tr_dir) if kind == "ace" else _rb_state_hash(tr_dir)
    return tr_dir, final_sha, rows


def _run_test_phase(args: argparse.Namespace, wk: str, spec: dict[str, Any], folder: Path, src_tr_dir: Path, expected_sha: str, train_n: int, test_ids: list[str], is_mock: bool, transport: Any) -> list[dict[str, Any]]:
    te_dir = folder / f"frozen_{args.split}"
    te_dir.mkdir(parents=True, exist_ok=True)
    log_path = te_dir / f"{wk}__r1.jsonl"
    rows = aw.load_existing_rows(log_path)
    kind = spec["kind"]
    helpers = load_ace_helpers()
    require([r["task_id"] for r in rows] == test_ids[: len(rows)], f"{wk}: test order mismatch")
    for r in rows:
        require(r["train_state_sha256"] == expected_sha and r["overhead_llm_calls"] == 0, f"{wk}: invalid frozen test row")
    if len(rows) >= len(test_ids):
        return rows

    print(f"[{wk}] frozen {args.split} resume={len(rows)}/{len(test_ids)} src={src_tr_dir}", flush=True)
    world_root = te_dir / "aw_worlds"
    try:
        for i in range(len(rows), len(test_ids)):
            tid = test_ids[i]
            pos = train_n + i
            transport.reset_embed_counter()
            if kind == "ace":
                require(_ace_state_hash(src_tr_dir) == expected_sha, "ACE train checkpoint mutated")
                pb_text, _ = _load_ace_state(src_tr_dir)
                fmt = format_ace_memory(pb_text)
                retrieval = aw.RetrievalResult(
                    arm=wk, task_id=tid, task_idx=pos, formatted_memory=fmt, inject_mode="step0",
                    debug={"n_bullets": count_playbook_bullets(pb_text, helpers["parse_playbook_line"]), "memory_chars": len(fmt)},
                )
                embed_calls = 0
                ret_ids: list[str] = []
                p_mean = p_ge70 = None
                q_list: list[float] | None = None
            else:
                require(_rb_state_hash(src_tr_dir) == expected_sha, "RB train checkpoint mutated")
                rb_items, rb_vecs, _ = _load_rb_state(src_tr_dir)
                instruction = str(aw.Task.load(tid, load_ground_truth=False).instruction).strip()
                if is_mock:
                    dim = int(rb_vecs.shape[1]) if rb_vecs.ndim == 2 and rb_vecs.shape[1] > 0 else 16
                    q = _mock_vec(instruction, dim)
                    embed_calls = 0
                else:
                    q = transport.embed_texts([instruction])[0]
                    embed_calls = transport.embed_calls
                retrieval, chosen = _retrieve_rb(rb_items, rb_vecs, q, wk, tid, pos, args.top_k)
                ret_ids = [c["id"] for c in chosen]
                p_mean = retrieval.debug.get("pair_cos_mean")
                p_ge70 = retrieval.debug.get("pair_cos_ge70")
                q_list = q.tolist()

            row, _ = aw._run_aw_episode(tid, pos, retrieval, transport, min(args.max_steps, 3) if is_mock else args.max_steps, args.run_tag, wk, world_root)
            if row["error"] or row["status"] != "success":
                raise RuntimeError(f"Frozen test error {tid}: {row['error']}")

            cur_sha = _ace_state_hash(src_tr_dir) if kind == "ace" else _rb_state_hash(src_tr_dir)
            require(cur_sha == expected_sha, "Unexpected mutation of frozen checkpoint")
            row.update(
                split=args.split,
                split_idx=i,
                kind=kind,
                dev_policy="frozen",
                train_state_sha256=expected_sha,
                embed_calls=embed_calls,
                actor_query_vector=q_list,
                retrieved_ids=ret_ids,
                pair_cos_mean=p_mean,
                pair_cos_ge70=p_ge70,
                overhead_llm_calls=0,
                total_llm_calls=row["actor_llm_calls"],
                total_tokens=row["actor_total_tokens"],
            )
            row["action_events"] = _compact_events(row["action_events"])
            aw.append_jsonl(log_path, row)
            rows.append(row)
            if i == 0 or (i + 1) % 20 == 0 or (i + 1) == len(test_ids):
                print(f"[{wk}] {args.split} {i+1}/{len(test_ids)} {tid} ok={row['correct']} steps={row['steps']}", flush=True)
    finally:
        shutil.rmtree(world_root, ignore_errors=True)
    return rows


def collect(root: Path, ref_test_tag: str = DEFAULT_REF_TEST_TAG) -> tuple[dict[str, Any], str]:
    present = [wk for wk in EXTERNAL_WORKERS if (root / wk / "run_config.json").is_file()]
    require(bool(present), f"No external baseline runs found in {root}")
    arms: list[dict[str, Any]] = []
    rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    split_name = ""
    is_mock = False

    for wk in present:
        spec = EXTERNAL_WORKERS[wk]
        folder = root / wk
        cfg = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
        split_name = cfg["split"]
        is_mock = cfg["transport"] == "mock"
        test_ids = _select_test_ids(split_name, is_mock)
        te_rows = aw.load_existing_rows(folder / f"frozen_{split_name}" / f"{wk}__r1.jsonl")
        require(len(te_rows) == len(test_ids) and [r["task_id"] for r in te_rows] == test_ids, f"{wk}: incomplete {split_name}")

        src_tr = (aw.RUNS_ROOT / cfg["src_run_tag"] / wk / "train") if cfg.get("phase") == "test_only" else (folder / "train")
        tr_rows = aw.load_existing_rows(src_tr / f"{wk}__r1.jsonl")
        tr_ok = sum(int(bool(r["correct"])) for r in tr_rows)
        tr_calls = sum(int(r["total_llm_calls"]) for r in tr_rows) / max(1, len(tr_rows))
        pool_n = 0
        if spec["kind"] == "ace":
            pb_txt, meta = _load_ace_state(src_tr)
            pool_n = int(meta.get("n_bullets", 0))
            require(_ace_state_hash(src_tr) == te_rows[-1]["train_state_sha256"], f"{wk}: ACE sha mismatch")
        else:
            items, _, _ = _load_rb_state(src_tr)
            pool_n = len(items)
            require(_rb_state_hash(src_tr) == te_rows[-1]["train_state_sha256"], f"{wk}: RB sha mismatch")

        n = len(te_rows)
        tgc_hits = sum(int(bool(r["correct"])) for r in te_rows)
        goals: dict[str, list[bool]] = {}
        for r in te_rows:
            goals.setdefault(r["task_id"].rsplit("_", 1)[0], []).append(bool(r["correct"]))
        sgc_hits = sum(1 for g in goals.values() if all(g))
        pcs = [float(r["pair_cos_mean"]) for r in te_rows if r.get("pair_cos_mean") is not None]
        p70 = [float(r["pair_cos_ge70"]) for r in te_rows if r.get("pair_cos_ge70") is not None]
        arms.append({
            "arm": wk,
            "label": spec["label"],
            "kind": spec["kind"],
            "train_n": len(tr_rows),
            "train_tgc_hits": tr_ok,
            "pool_size": pool_n,
            "n_test": n,
            "tgc_hits": tgc_hits,
            "tgc_pct": round(100.0 * tgc_hits / n, 2),
            "n_scenarios": len(goals),
            "sgc_hits": sgc_hits,
            "sgc_pct": round(100.0 * sgc_hits / len(goals), 2),
            "steps": round(sum(int(r["steps"]) for r in te_rows) / n, 2),
            "calls_train_ep": round(tr_calls, 1),
            "calls_test_ep": round(sum(int(r["total_llm_calls"]) for r in te_rows) / n, 1),
            "test_mtok": round(sum(int(r["total_tokens"]) for r in te_rows) / 1e6, 2),
            "pair_cos_mean": round(sum(pcs) / len(pcs), 3) if pcs else None,
            "pair_cos_ge70_pct": round(100.0 * sum(p70) / len(p70), 1) if p70 else None,
            "emp": sum(int(r.get("empty_code_actions", 0)) for r in te_rows),
            "err": sum(1 for r in te_rows if r.get("error")),
        })
        rows_by_arm[wk] = te_rows

    contrasts: list[dict[str, Any]] = []
    if not is_mock and split_name == "test_normal":
        eval_ids = _select_test_ids(split_name, False)
        for ref_arm in ("v7_aw_ft_mode_b", "v7_aw_ft_mode_a", "v7_aw_ft_base"):
            p = aw.RUNS_ROOT / ref_test_tag / ref_arm / f"{ref_arm}__r1.jsonl"
            if not p.is_file():
                continue
            ref_rows = aw.load_existing_rows(p)
            if len(ref_rows) != len(eval_ids) or [r["task_id"] for r in ref_rows] != eval_ids:
                continue
            ha = [int(bool(r["correct"])) for r in ref_rows]
            for wk in present:
                hb = [int(bool(r["correct"])) for r in rows_by_arm[wk]]
                w, l, pval = _exact_mcnemar(ha, hb)
                lo, hi = _loso_delta_range(ref_rows, rows_by_arm[wk])
                contrasts.append({
                    "a": ref_arm,
                    "b": wk,
                    "delta_pp": round(100.0 * (sum(ha) - sum(hb)) / len(ha), 2),
                    "wins": w,
                    "losses": l,
                    "mcnemar_p": round(pval, 6),
                    "scenario_wtl": _scenario_wtl(ref_rows, rows_by_arm[wk]),
                    "loso_delta_range_pp": [lo, hi],
                })

    lines = [
        f"# AppWorld External Baselines Summary (`{root.name}`, split=`{split_name}`)",
        "",
        "| Arm | Train TGC | Pool Size | TGC (SR) | SGC | `#Steps` | `#Calls (tr/te)` | `test_Mtok` | `pair_cos (>=0.7)` | `emp/err` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for a in arms:
        pc_s = f"{a['pair_cos_mean']:.3f} ({a['pair_cos_ge70_pct']:.1f}%)" if a["pair_cos_mean"] is not None else "-"
        lines.append(
            f"| `{a['arm']}` ({a['label']}) | {a['train_tgc_hits']}/{a['train_n']} | {a['pool_size']} "
            f"| **{a['tgc_hits']}/{a['n_test']} ({a['tgc_pct']:.2f}%)** | {a['sgc_hits']}/{a['n_scenarios']} ({a['sgc_pct']:.2f}%) "
            f"| {a['steps']:.2f} | {a['calls_train_ep']:.1f}/{a['calls_test_ep']:.1f} | {a['test_mtok']:.2f} | {pc_s} | {a['emp']}/{a['err']} |"
        )
    if contrasts:
        lines.extend([
            "",
            "## Paired Contrasts vs TAGE-Skill Reference",
            "",
            "| Contrast | Δpp | `+/−` | exact McNemar p | Scenario W/T/L | LOSO Δpp range |",
            "|---|---:|---|---:|---|---|",
        ])
        for c in contrasts:
            lo, hi = c["loso_delta_range_pp"]
            lines.append(
                f"| `{c['a']}` vs `{c['b']}` | {c['delta_pp']:+.2f} | +{c['wins']}/−{c['losses']} "
                f"| {c['mcnemar_p']:.6f} | {c['scenario_wtl']} | [{lo:+.2f}, {hi:+.2f}] |"
            )

    return {"run_tag": root.name, "split": split_name, "transport": "mock" if is_mock else "real", "arms": arms, "contrasts": contrasts}, "\n".join(lines) + "\n"


def run_worker(args: argparse.Namespace) -> None:
    wk = args.worker
    spec = EXTERNAL_WORKERS[wk]
    is_mock = args.transport == "mock"
    train_ids = _select_train_ids(is_mock)
    test_ids = _select_test_ids(args.split, is_mock)
    if args.phase == "test_only" and not args.src_run_tag:
        raise ValueError("--src-run-tag is required when --phase test_only")

    folder = aw.RUNS_ROOT / args.run_tag / wk
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {
        "worker": wk,
        "kind": spec["kind"],
        "split": args.split,
        "phase": args.phase,
        "src_run_tag": args.src_run_tag,
        "train_order_sha256": c8.order_hash(train_ids),
        "test_order_sha256": c8.order_hash(test_ids),
        "model": args.model,
        "embed_model": args.embed_model,
        "max_steps": min(args.max_steps, 3) if is_mock else args.max_steps,
        "max_tokens": args.max_tokens,
        "overhead_max_tokens": args.overhead_max_tokens,
        "temperature": args.temperature,
        "disable_thinking": args.disable_thinking,
        "top_k": args.top_k,
        "transport": args.transport,
        "source_sha256": {Path(__file__).name: digest(Path(__file__)), Path(aw.__file__).name: digest(Path(aw.__file__))},
    }
    with (folder / ".worker.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        aw._check_run_config(folder, cfg, any(p.name != ".worker.lock" for p in folder.iterdir()))
        transport = aw.make_tage_transport(args, bench="appworld")
        try:
            if args.phase == "train_test":
                src_tr, sha, tr_rows = _run_train_phase(args, wk, spec, folder, train_ids, is_mock, transport)
                train_n = len(tr_rows)
            else:
                src_tr = aw.RUNS_ROOT / args.src_run_tag / wk / "train"
                tr_rows = aw.load_existing_rows(src_tr / f"{wk}__r1.jsonl")
                require(bool(tr_rows), f"{wk}: empty src train log in {src_tr}")
                sha = _ace_state_hash(src_tr) if spec["kind"] == "ace" else _rb_state_hash(src_tr)
                require(tr_rows[-1]["state_sha256"] == sha, f"{wk}: src train sha mismatch")
                train_n = len(tr_rows)
            _run_test_phase(args, wk, spec, folder, src_tr, sha, train_n, test_ids, is_mock, transport)
        finally:
            if hasattr(transport, "close"):
                transport.close()
    print(f"[{wk}] DONE -> {folder}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--ref-test-tag", default=DEFAULT_REF_TEST_TAG)
    parser.add_argument("--worker", choices=tuple(EXTERNAL_WORKERS))
    parser.add_argument("--split", choices=("test_normal", "test_challenge"), default="test_normal")
    parser.add_argument("--phase", choices=("train_test", "test_only"), default="train_test")
    parser.add_argument("--src-run-tag", default="")
    parser.add_argument("--transport", choices=("stdio", "mock", "direct"), default="stdio")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=c8.AW_MAX_TOKENS)
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--repeats", type=int, choices=(1,), default=1)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    require(bool(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.run_tag)), "Invalid tag")
    root = aw.RUNS_ROOT / args.run_tag
    if args.summarize_only:
        report, md = collect(root, ref_test_tag=args.ref_test_tag)
        if report["transport"] != "mock":
            jp = root / "v7_aw_external_summary.json"
            mp = root / "v7_aw_external_summary.md"
            tmp_j = jp.with_suffix(".json.tmp")
            tmp_j.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            tmp_j.replace(jp)
            tmp_m = mp.with_suffix(".md.tmp")
            tmp_m.write_text(md, encoding="utf-8")
            tmp_m.replace(mp)
            print(md, flush=True)
        else:
            print("External baseline checks passed with mock transport", flush=True)
        return

    if args.worker is None:
        parser.error("--worker is required unless --summarize-only is set")
    if args.transport == "mock" and not args.model:
        args.model = "mock-appworld"
    run_worker(args)


if __name__ == "__main__":
    main()
