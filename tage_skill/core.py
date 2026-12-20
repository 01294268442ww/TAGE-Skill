#!/usr/bin/env python3
"""Shared Stage-6 (v6) TAGE-Skill v2 core: DiD log-odds margin attribution & safe ledger."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

sys.path.insert(0, "/root/ww/hyperskill_probes")
sys.path.insert(0, "/root/ww/skill_evolution")

from run_probe import _extract_content, _extract_tokens
from run_v5_alf_online import (
    FlexDirectHTTPTransport,
    FlexMockTransport,
    FlexStdioBridgeTransport,
    FlexTransport,
    _l2_normalize,
)


def format_action_json(action: str, bench: str) -> str:
    if bench == "alfworld":
        return json.dumps({"command": str(action)}, ensure_ascii=False)
    if bench == "webshop":
        return json.dumps({"action": str(action)}, ensure_ascii=False)
    if bench == "appworld":
        return json.dumps({"action_type": "execute", "code": str(action)}, ensure_ascii=False)
    raise ValueError(f"Unknown bench: {bench}")


def _ws_query_tokens(action: str) -> set[str]:
    s = (action or "").strip().lower()
    if s.startswith("search[") and s.endswith("]"):
        body = s[7:-1]
    else:
        body = s
    return {tok for tok in re.findall(r"[a-z0-9]+", body) if tok}


def _strip_code_fences(code: str) -> str:
    s = (code or "").strip()
    if s.startswith("```") and s.endswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2:
            s = "\n".join(lines[1:-1]).strip()
    return s


def _norm_ast_arg(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return ["str", node.value.strip().lower()]
        return [type(node.value).__name__, node.value]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [type(node).__name__, [_norm_ast_arg(e) for e in node.elts]]
    if isinstance(node, ast.Dict):
        pairs = []
        for k, v in zip(node.keys, node.values):
            ks = _norm_ast_arg(k) if k is not None else ["none", None]
            pairs.append([json.dumps(ks, sort_keys=True), _norm_ast_arg(v)])
        return ["dict", sorted(pairs)]
    return ["<VAR>"]


def _attr_chain(node: ast.AST) -> list[str] | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return list(reversed(parts))
    return None


class _NameAnonymizer(ast.NodeTransformer):
    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in {"apis", "print", "len", "sum", "min", "max", "sorted", "list", "dict", "set", "str", "int", "float", "range", "True", "False", "None"}:
            return node
        return ast.copy_location(ast.Name(id="_v", ctx=node.ctx), node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = "_fn"
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = "_a"
        return node


def _appworld_api_signature(code: str) -> str:
    clean = _strip_code_fences(code)
    if not clean:
        return ""
    try:
        tree = ast.parse(clean)
        api_calls: list[list[Any]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                chain = _attr_chain(node.func)
                if chain and len(chain) >= 3 and chain[0] == "apis":
                    api_name = ".".join(chain[1:]).lower()
                    pos_args = [_norm_ast_arg(a) for a in node.args]
                    kw_args = sorted(
                        [[str(kw.arg or "*").lower(), _norm_ast_arg(kw.value)] for kw in node.keywords],
                        key=lambda kv: kv[0],
                    )
                    api_calls.append([api_name, pos_args, kw_args])
        if api_calls:
            return json.dumps(api_calls, ensure_ascii=False, sort_keys=True)
        anon = _NameAnonymizer().visit(tree)
        return "ast:" + ast.dump(anon, include_attributes=False)
    except SyntaxError:
        found = re.findall(r"apis\.([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\s*\(", clean)
        if found:
            return json.dumps([[f"{a.lower()}.{b.lower()}"] for a, b in found])
        return "raw:" + re.sub(r"\s+", " ", clean.lower())


def actions_equal(a1: str, a2: str, bench: str) -> bool:
    if bench == "appworld":
        return _appworld_api_signature(a1) == _appworld_api_signature(a2)
    s1 = (a1 or "").strip().lower()
    s2 = (a2 or "").strip().lower()
    if not s1 or not s2:
        return s1 == s2
    if bench == "webshop" and s1.startswith("search[") and s2.startswith("search["):
        t1 = _ws_query_tokens(s1)
        t2 = _ws_query_tokens(s2)
        if not t1 and not t2:
            return True
        if not t1 or not t2:
            return False
        jac = len(t1 & t2) / float(len(t1 | t2))
        return jac >= 0.80
    return s1 == s2


def _extract_actual_token_info(entry: dict[str, Any] | None) -> tuple[str, float] | None:
    if not entry or not isinstance(entry, dict):
        return None
    vals = [v for v in entry.values() if isinstance(v, dict) and "logprob" in v]
    if not vals:
        return None
    if len(vals) == 1:
        chosen = vals[0]
    else:
        non_top1 = [v for v in vals if int(v.get("rank") or 0) > 1]
        if non_top1:
            chosen = max(non_top1, key=lambda v: int(v.get("rank") or 0))
        else:
            chosen = vals[0]
    tok = str(chosen.get("decoded_token") if chosen.get("decoded_token") is not None else chosen.get("token", ""))
    return tok, float(chosen["logprob"])


_EOS_TOKENS = ("<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>")


def extract_suffix_logprob(prompt_logprobs: list[Any] | None, target_text: str) -> tuple[float | None, int]:
    """Sum log-probs of the trailing prompt tokens matching target_text exactly."""
    if not prompt_logprobs or not target_text:
        return None, 0
    items: list[tuple[str, float]] = []
    for entry in prompt_logprobs:
        info = _extract_actual_token_info(entry)
        if info is not None:
            items.append(info)
    if not items:
        return None, 0

    # Trim trailing EOS/special tokens if target_text does not include them
    end = len(items)
    while end > 0:
        tok = items[end - 1][0]
        if tok in _EOS_TOKENS and not target_text.endswith(tok):
            end -= 1
            continue
        if tok.strip() == "" and not target_text.endswith(tok):
            end -= 1
            continue
        break

    acc = ""
    lp_sum = 0.0
    n_tok = 0
    for idx in range(end - 1, -1, -1):
        tok, lp = items[idx]
        acc = tok + acc
        lp_sum += lp
        n_tok += 1
        if acc == target_text:
            return round(lp_sum, 6), n_tok
        if acc.strip() == target_text.strip() and len(acc) >= len(target_text):
            return round(lp_sum, 6), n_tok
        if len(acc) > len(target_text) + 16:
            break
    return None, 0


class TageDirectHTTPTransport(FlexDirectHTTPTransport):
    def raw_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._post_json("/chat/completions", payload)


class TageStdioBridgeTransport(FlexStdioBridgeTransport):
    def raw_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        print("@CALL " + json.dumps(payload, ensure_ascii=True), flush=True)
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError("Stdio bridge closed unexpectedly on raw @CALL")
        code, data = json.loads(line)
        if code != 200:
            raise RuntimeError(f"Bridge HTTP {code}: {str(data)[:240]}")
        return data

    def raw_chat_completions_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not payloads:
            return []
        print("@BATCH " + json.dumps(payloads, ensure_ascii=True), flush=True)
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError("Stdio bridge closed unexpectedly on raw @BATCH")
        results = json.loads(line)
        if not isinstance(results, list) or len(results) != len(payloads):
            raise RuntimeError(f"Bridge @BATCH length mismatch: expected {len(payloads)}, got {type(results).__name__}")
        out: list[dict[str, Any]] = []
        for item in results:
            code, data = item
            if code != 200:
                raise RuntimeError(f"Bridge HTTP {code}: {str(data)[:240]}")
            out.append(data)
        return out


class TageMockTransport(FlexMockTransport):
    """Deterministic 0-network transport supporting prompt_logprobs, greedy actions, and embeddings."""

    def __init__(self, bench: str = "alfworld", model_id: str = "mock-tage", embed_model: str = "mock-emb"):
        super().__init__(model_id=model_id, embed_model=embed_model)
        self.bench = bench

    def _mock_action(self, prompt: str, admissible: list[str] | None = None) -> str:
        # Differentiate empty vs with-memory prompts deterministically so T_diff is exercised
        has_mem = ("## Relevant Skills" in prompt) or ("## Mistakes to Avoid" in prompt)
        seed = int(hashlib.md5(prompt.encode("utf-8")).hexdigest()[:8], 16)
        if self.bench == "appworld":
            m_step = re.search(r'"step":\s*(\d+)', prompt)
            step_num = int(m_step.group(1)) if m_step else 1
            if step_num >= 2:
                return "apis.supervisor.complete_task()"
            if has_mem:
                return 'print(apis.api_docs.show_api_descriptions(app_name="spotify"))'
            return "print(apis.api_docs.show_app_descriptions())"
        if self.bench == "webshop":
            if has_mem and "search bar available" in prompt.lower():
                return "search[blue cotton shirt pack of two]"
            if "search bar available" in prompt.lower():
                return "search[cotton shirt]"
            if admissible:
                ordered = sorted(admissible)
                idx = (1 if has_mem else 0) % len(ordered)
                return f"click[{ordered[idx]}]"
            return "click[buy now]" if not has_mem else "click[back to search]"
        if admissible:
            ordered = sorted(admissible)
            idx = (seed % len(ordered))
            if has_mem and len(ordered) > 1:
                idx = (idx + 1) % len(ordered)
            return ordered[idx]
        return "look" if not has_mem else "inventory"

    def complete_with_usage(
        self,
        messages: list[dict[str, str]],
        admissible: list[str] | None = None,
        max_tokens_override: int | None = None,
    ) -> tuple[str, int, int, int]:
        del max_tokens_override
        prompt = messages[-1]["content"] if messages else ""
        if (
            "Decompose this task" in prompt
            or "Extract as JSON" in prompt
            or "Consolidate them into ONE" in prompt
        ):
            return super().complete_with_usage(messages, admissible=admissible)
        action = self._mock_action(prompt, admissible=admissible)
        content = format_action_json(action, self.bench)
        inp = max(12, len(prompt) // 4)
        out = max(6, len(content) // 4)
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        return content, inp, out, 0

    def raw_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        msgs = payload.get("messages") or []
        user_text = str(msgs[0].get("content") or "") if msgs else ""
        if payload.get("prompt_logprobs") is not None:
            target = str(msgs[-1].get("content") or "") if len(msgs) >= 2 else ""
            # Deterministic synthetic logprob influenced by how many rules are in user_text
            n_rules = user_text.count(". **")
            h = int(hashlib.md5((user_text + "||" + target).encode("utf-8")).hexdigest()[:8], 16)
            base_lp = -0.35 - 0.12 * (n_rules % 3) - 0.01 * (h % 20)
            # Chunk target into 2 pseudo-tokens so extract_suffix_logprob exercises multi-token sums
            mid = max(1, len(target) // 2)
            t1, t2 = target[:mid], target[mid:]
            plp = [
                None,
                {"10": {"logprob": -0.5, "rank": 1, "decoded_token": "prompt"}},
                {"11": {"logprob": round(base_lp * 0.4, 4), "rank": 1, "decoded_token": t1}},
                {
                    "99": {"logprob": -0.1, "rank": 1, "decoded_token": "X"},
                    "12": {"logprob": round(base_lp * 0.6, 4), "rank": 2, "decoded_token": t2},
                },
            ]
            return {
                "choices": [{"message": {"content": " "}}],
                "prompt_logprobs": plp,
                "usage": {"prompt_tokens": 30, "completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 0}},
            }
        # Standard greedy completion fallback
        has_mem = ("## Relevant Skills" in user_text) or ("## Mistakes to Avoid" in user_text)
        m_click = re.search(r"Clickable:\s*(\[.*?\])", user_text)
        admissible: list[str] | None = None
        if m_click:
            try:
                admissible = json.loads(m_click.group(1).replace("'", '"'))
            except Exception:
                admissible = None
        if self.bench == "appworld":
            m_step = re.search(r'"step":\s*(\d+)', user_text)
            step_num = int(m_step.group(1)) if m_step else 1
            if step_num >= 2:
                action = "apis.supervisor.complete_task()"
            elif has_mem:
                action = 'print(apis.api_docs.show_api_descriptions(app_name="spotify"))'
            else:
                action = "print(apis.api_docs.show_app_descriptions())"
        elif self.bench == "webshop" and "search bar available" in user_text.lower():
            action = "search[mock refined query]" if has_mem else "search[mock base query]"
        elif self.bench == "webshop":
            action = "click[back to search]" if has_mem else "click[buy now]"
        else:
            action = "inventory" if has_mem else "look"
        content = format_action_json(action, self.bench)
        return {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": max(10, len(user_text) // 4), "completion_tokens": 8, "completion_tokens_details": {"reasoning_tokens": 0}},
        }


def make_tage_transport(args: Any, bench: str) -> FlexTransport:
    if args.transport == "mock":
        return TageMockTransport(
            bench=bench,
            model_id=args.model or f"mock-{bench}",
            embed_model=getattr(args, "embed_model", "mock-emb"),
        )
    if args.transport == "stdio":
        if not args.model:
            raise ValueError("--model is required for stdio transport")
        return TageStdioBridgeTransport(
            model_id=args.model,
            embed_model=getattr(args, "embed_model", "Qwen/Qwen3-Embedding-4B"),
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            disable_thinking=args.disable_thinking,
        )
    if args.transport == "direct":
        if not args.base_url or not args.model:
            raise ValueError("--base-url and --model are required for direct transport")
        return TageDirectHTTPTransport(
            base_url=args.base_url,
            api_key=os.environ.get("COLAB_API_KEY", ""),
            model_id=args.model,
            embed_model=getattr(args, "embed_model", "Qwen/Qwen3-Embedding-4B"),
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            disable_thinking=args.disable_thinking,
        )
    raise ValueError(f"Unknown transport: {args.transport}")


class TageScorer:
    """Zero-env-replay Stage-1 (full trajectory) + Stage-2 (leave-one-out DiD margin) scorer."""

    def __init__(
        self,
        transport: Any,
        model_id: str,
        disable_thinking: bool = True,
        mode: str = "auto",
        greedy_max_tokens: int = 96,
    ):
        self.transport = transport
        self.model_id = model_id
        self.disable_thinking = disable_thinking
        self.requested_mode = mode
        self.greedy_max_tokens = greedy_max_tokens
        self.resolved_mode: str | None = None
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.latency_s = 0.0

    def reset_stats(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.latency_s = 0.0

    def _call_raw(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        data = self.transport.raw_chat_completion(payload)
        self.latency_s += time.perf_counter() - t0
        inp, out, rt = _extract_tokens(data)
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.reasoning_tokens += rt
        return data

    def probe_logprob_capability(self) -> str:
        if self.requested_mode == "blackbox":
            self.resolved_mode = "blackbox_flip"
            return self.resolved_mode
        if self.resolved_mode is not None:
            return self.resolved_mode
        target = '{"command": "look"}'
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "user", "content": 'Respond strictly with JSON {"command": "look"}.'},
                {"role": "assistant", "content": target},
            ],
            "temperature": 0.0,
            "max_tokens": 1,
            "prompt_logprobs": 0,
            "add_generation_prompt": False,
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
        try:
            data = self._call_raw(payload)
            lp, ntok = extract_suffix_logprob(data.get("prompt_logprobs"), target)
            if lp is not None and ntok > 0 and math.isfinite(lp):
                self.resolved_mode = "vllm_prompt_logprobs"
                return self.resolved_mode
        except Exception:
            if self.requested_mode == "logprob":
                raise
        if self.requested_mode == "logprob":
            raise RuntimeError("vLLM prompt_logprobs probe failed or returned unparseable suffix")
        self.resolved_mode = "blackbox_flip"
        return self.resolved_mode

    def _call_raw_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not payloads:
            return []
        if hasattr(self.transport, "raw_chat_completions_batch") and len(payloads) > 1:
            t0 = time.perf_counter()
            datas = self.transport.raw_chat_completions_batch(payloads)
            self.latency_s += time.perf_counter() - t0
            self.calls += len(datas)
            for data in datas:
                inp, out, rt = _extract_tokens(data)
                self.input_tokens += inp
                self.output_tokens += out
                self.reasoning_tokens += rt
            return datas
        return [self._call_raw(p) for p in payloads]

    def _build_greedy_payload(self, user_prompt: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": 0.0,
            "max_tokens": self.greedy_max_tokens,
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
        return payload

    def _build_logprob_payload(self, user_prompt: str, target_json: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": target_json},
            ],
            "temperature": 0.0,
            "max_tokens": 1,
            "prompt_logprobs": 0,
            "add_generation_prompt": False,
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
        return payload

    def _parse_logprob_response(self, data: dict[str, Any], target_json: str) -> float | None:
        lp, ntok = extract_suffix_logprob(data.get("prompt_logprobs"), target_json)
        if lp is None or ntok == 0 or not math.isfinite(lp):
            return None
        return lp

    def greedy_action(self, user_prompt: str, parse_action_fn: Callable[[str], str]) -> str:
        data = self._call_raw(self._build_greedy_payload(user_prompt))
        return parse_action_fn(_extract_content(data))

    def score_sequence_logprob(self, user_prompt: str, target_json: str) -> float | None:
        data = self._call_raw(self._build_logprob_payload(user_prompt, target_json))
        return self._parse_logprob_response(data, target_json)

    def evaluate_episode_disagreements(
        self,
        step_records: list[dict[str, Any]],
        nodes: list[dict[str, Any]],
        format_prompt_fn: Callable[[dict[str, Any], list[dict[str, Any]]], str],
        parse_action_fn: Callable[[str, dict[str, Any]], str],
        bench: str,
        reward: float,
        r_ref: float,
        max_stage2_steps: int = 2,
        include_naive_and_bb: bool = False,
    ) -> dict[str, Any]:
        """Full-trajectory Stage-1 (C2) + budgeted top-m Stage-2 DiD margin attribution (C1)."""
        self.reset_stats()
        active_mode = self.probe_logprob_capability()
        if not nodes or not step_records:
            return {
                "mode": active_mode,
                "n_steps": len(step_records),
                "n_diff_steps": 0,
                "n_probed_steps": 0,
                "diff_step_indices": [],
                "probed_step_indices": [],
                "excl_by_id": {},
                "excl_naive_by_id": {},
                "excl_bb_by_id": {},
                "step_details": [],
                "tage_calls": self.calls,
                "tage_input_tokens": self.input_tokens,
                "tage_output_tokens": self.output_tokens,
                "tage_reasoning_tokens": self.reasoning_tokens,
                "tage_latency_s": round(self.latency_s, 3),
            }

        use_lp = active_mode == "vllm_prompt_logprobs"
        s1_items: list[tuple[int, dict[str, Any], str]] = []
        s1_payloads: list[dict[str, Any]] = []
        for idx, rec in enumerate(step_records):
            a_t = str(rec.get("action") or "").strip()
            if not a_t:
                continue
            s1_items.append((idx, rec, a_t))
            s1_payloads.append(self._build_greedy_payload(format_prompt_fn(rec, [])))
        s1_datas = self._call_raw_batch(s1_payloads)

        diff_steps: list[dict[str, Any]] = []
        for (idx, rec, a_t), data in zip(s1_items, s1_datas):
            a_alt = parse_action_fn(_extract_content(data), rec)
            if not a_alt or actions_equal(a_t, a_alt, bench):
                continue
            has_friction = bool(rec.get("friction", False))
            if idx + 1 < len(step_records) and step_records[idx + 1].get("friction", False):
                has_friction = True
            diff_steps.append({
                "idx": idx,
                "step": int(rec.get("step", idx + 1)),
                "action": a_t,
                "alt_action": a_alt,
                "friction": has_friction,
                "dM_tot": None,
                "d_at_tot": None,
            })

        if not diff_steps:
            return {
                "mode": active_mode,
                "n_steps": len(step_records),
                "n_diff_steps": 0,
                "n_probed_steps": 0,
                "diff_step_indices": [],
                "probed_step_indices": [],
                "excl_by_id": {},
                "excl_naive_by_id": {},
                "excl_bb_by_id": {},
                "step_details": [],
                "tage_calls": self.calls,
                "tage_input_tokens": self.input_tokens,
                "tage_output_tokens": self.output_tokens,
                "tage_reasoning_tokens": self.reasoning_tokens,
                "tage_latency_s": round(self.latency_s, 3),
            }

        # Select top-m Stage-2 steps (deferring slow dM_tot prompt_logprobs to chosen steps only)
        if reward < r_ref:
            frics = [d for d in diff_steps if d["friction"]]
            if frics:
                chosen: list[dict[str, Any]] = [min(frics, key=lambda d: d["idx"])]
                rem = [d for d in diff_steps if d["idx"] != chosen[0]["idx"]]
                rem.sort(key=lambda d: d["idx"], reverse=True)
                chosen.extend(rem[: max(0, max_stage2_steps - 1)])
            else:
                chosen = sorted(diff_steps, key=lambda d: d["idx"], reverse=True)[:max_stage2_steps]
        else:
            if len(diff_steps) <= max_stage2_steps:
                chosen = list(diff_steps)
            else:
                chosen = [diff_steps[0], diff_steps[-1]][:max_stage2_steps]

        excl_by_id: dict[str, float] = {str(n["id"]): 0.0 for n in nodes}
        excl_naive_by_id: dict[str, float] = {str(n["id"]): 0.0 for n in nodes}
        excl_bb_by_id: dict[str, float] = {str(n["id"]): 0.0 for n in nodes}
        step_details: list[dict[str, Any]] = []
        probed_steps: list[int] = []

        for d in chosen:
            rec = step_records[d["idx"]]
            a_t = d["action"]
            a_alt = d["alt_action"]
            j_at = format_action_json(a_t, bench)
            j_alt = format_action_json(a_alt, bench)
            if use_lp:
                full_prompt = format_prompt_fn(rec, nodes)
                empty_prompt = format_prompt_fn(rec, [])
                base_datas = self._call_raw_batch([
                    self._build_logprob_payload(full_prompt, j_at),
                    self._build_logprob_payload(full_prompt, j_alt),
                    self._build_logprob_payload(empty_prompt, j_at),
                    self._build_logprob_payload(empty_prompt, j_alt),
                ])
                lp_at_s = self._parse_logprob_response(base_datas[0], j_at)
                lp_alt_s = self._parse_logprob_response(base_datas[1], j_alt)
                lp_at_0 = self._parse_logprob_response(base_datas[2], j_at)
                lp_alt_0 = self._parse_logprob_response(base_datas[3], j_alt)
                if None not in (lp_at_s, lp_alt_s, lp_at_0, lp_alt_0):
                    assert lp_at_s is not None and lp_alt_s is not None and lp_at_0 is not None and lp_alt_0 is not None
                    d["lp_at_s"] = lp_at_s
                    d["lp_alt_s"] = lp_alt_s
                    d["d_at_tot"] = round(lp_at_s - lp_at_0, 6)
                    d["dM_tot"] = round((lp_at_s - lp_at_0) - (lp_alt_s - lp_alt_0), 6)
                if d["dM_tot"] is None or float(d["dM_tot"]) <= 0.25:
                    step_details.append({
                        "step": d["step"],
                        "action": a_t,
                        "alt_action": a_alt,
                        "friction": d["friction"],
                        "dM_tot": d["dM_tot"],
                        "d_at_tot": d["d_at_tot"],
                        "skipped_low_margin": d["dM_tot"] is not None,
                        "skip_reason": "missing_logprob" if d["dM_tot"] is None else "low_margin",
                        "nodes": [],
                    })
                    continue
            probed_steps.append(d["step"])
            loo_prompts = [
                format_prompt_fn(rec, [x for j, x in enumerate(nodes) if j != pos])
                for pos in range(len(nodes))
            ]
            loo_lp_datas: list[dict[str, Any]] = []
            loo_bb_datas: list[dict[str, Any]] = []
            if use_lp and d["dM_tot"] is not None:
                lp_payloads: list[dict[str, Any]] = []
                for lp_p in loo_prompts:
                    lp_payloads.append(self._build_logprob_payload(lp_p, j_at))
                    lp_payloads.append(self._build_logprob_payload(lp_p, j_alt))
                loo_lp_datas = self._call_raw_batch(lp_payloads)
                if include_naive_and_bb:
                    loo_bb_datas = self._call_raw_batch([self._build_greedy_payload(lp_p) for lp_p in loo_prompts])
            else:
                loo_bb_datas = self._call_raw_batch([self._build_greedy_payload(lp_p) for lp_p in loo_prompts])

            per_node: list[dict[str, Any]] = []
            for pos, nd in enumerate(nodes):
                nid = str(nd["id"])
                e_main = 0.0
                e_naive = 0.0
                e_bb = 0.0
                dM_i = None
                d_at_i = None

                if use_lp and d["dM_tot"] is not None:
                    lp_at_m = self._parse_logprob_response(loo_lp_datas[2 * pos], j_at)
                    lp_alt_m = self._parse_logprob_response(loo_lp_datas[2 * pos + 1], j_alt)
                    if lp_at_m is not None and lp_alt_m is not None:
                        d_at_i = round(d["lp_at_s"] - lp_at_m, 6)
                        dM_i = round((d["lp_at_s"] - lp_at_m) - (d["lp_alt_s"] - lp_alt_m), 6)
                        e_main = max(0.0, min(1.0, max(0.0, dM_i) / max(float(d["dM_tot"]), 1.0)))
                        d_at_tot = float(d["d_at_tot"] or 0.0)
                        e_naive = max(0.0, min(1.0, max(0.0, d_at_i) / max(d_at_tot, 1.0))) if d_at_tot > 0 else 0.0
                    if include_naive_and_bb:
                        a_loo = parse_action_fn(_extract_content(loo_bb_datas[pos]), rec)
                        e_bb = 0.0 if (a_loo and actions_equal(a_loo, a_t, bench)) else 1.0
                else:
                    a_loo = parse_action_fn(_extract_content(loo_bb_datas[pos]), rec)
                    e_bb = 0.0 if (a_loo and actions_equal(a_loo, a_t, bench)) else 1.0
                    e_main = e_bb

                excl_by_id[nid] = max(excl_by_id[nid], round(e_main, 4))
                excl_naive_by_id[nid] = max(excl_naive_by_id[nid], round(e_naive, 4))
                excl_bb_by_id[nid] = max(excl_bb_by_id[nid], round(e_bb, 4))
                per_node.append({
                    "id": nid,
                    "type": nd.get("type", ""),
                    "slot": pos + 1,
                    "dM_i": dM_i,
                    "d_at_i": d_at_i,
                    "excl": round(e_main, 4),
                    "excl_naive": round(e_naive, 4),
                    "excl_bb": round(e_bb, 4),
                })

            step_details.append({
                "step": d["step"],
                "action": a_t,
                "alt_action": a_alt,
                "friction": d["friction"],
                "dM_tot": d["dM_tot"],
                "d_at_tot": d["d_at_tot"],
                "nodes": per_node,
            })

        return {
            "mode": active_mode,
            "n_steps": len(step_records),
            "n_diff_steps": len(diff_steps),
            "n_probed_steps": len(probed_steps),
            "diff_step_indices": [d["step"] for d in diff_steps],
            "probed_step_indices": probed_steps,
            "excl_by_id": excl_by_id,
            "excl_naive_by_id": excl_naive_by_id,
            "excl_bb_by_id": excl_bb_by_id,
            "step_details": step_details,
            "tage_calls": self.calls,
            "tage_input_tokens": self.input_tokens,
            "tage_output_tokens": self.output_tokens,
            "tage_reasoning_tokens": self.reasoning_tokens,
            "tage_latency_s": round(self.latency_s, 3),
        }


class TageLedger:
    """Single-scalar utility ledger with C3 (k-NN neg drift), C6 (exposure decay/1-demote), C7, C8."""

    def __init__(
        self,
        u_init: float = 0.5,
        eta_pos: float = 0.5,
        eta_neg: float = 1.0,
        delta_idle: float = 0.10,
        tau_excl: float = 0.15,
        fast_kill_u: float = -0.5,
        min_disagree_for_demote: int = 2,
        min_idle_retrievals_for_demote: int = 5,
        knn_j: int = 10,
        knn_w0: float = 3.0,
        cold_start_eps: int = 5,
        c8_diff_threshold: float = 0.0,
    ):
        self.u_init = float(u_init)
        self.eta_pos = float(eta_pos)
        self.eta_neg = float(eta_neg)
        self.delta_idle = float(delta_idle)
        self.tau_excl = float(tau_excl)
        self.fast_kill_u = float(fast_kill_u)
        self.min_disagree_for_demote = int(min_disagree_for_demote)
        self.min_idle_retrievals_for_demote = int(min_idle_retrievals_for_demote)
        self.knn_j = int(knn_j)
        self.knn_w0 = float(knn_w0)
        self.cold_start_eps = int(cold_start_eps)
        self.c8_diff_threshold = float(c8_diff_threshold)
        if not 0.0 <= self.c8_diff_threshold <= 1.0:
            raise ValueError("c8_diff_threshold must be in [0, 1]")

        self.entries: dict[str, dict[str, Any]] = {}
        self.anchor_qvecs: list[list[float]] = []
        self.anchor_rewards: list[float] = []
        self.episode_count = 0
        self.quarantine_log: list[dict[str, Any]] = []

    def ensure_node(self, nid: str, created_ep: int = 0, ntype: str = "", name: str = "") -> dict[str, Any]:
        key = str(nid)
        if key not in self.entries:
            self.entries[key] = {
                "id": key,
                "name": str(name),
                "type": str(ntype),
                "u": self.u_init,
                "status": "active",
                "created_ep": int(created_ep),
                "retrieved_count": 0,
                "disagree_count": 0,
                "idle_count": 0,
                "quarantined_ep": None,
                "quarantine_reason": "",
            }
        return self.entries[key]

    def is_active(self, nid: str) -> bool:
        ent = self.entries.get(str(nid))
        if ent is None:
            return True
        return ent.get("status", "active") == "active"

    def estimate_r_ref(self, qvec: np.ndarray | None) -> float:
        if not self.anchor_rewards:
            return 0.5
        r_bar = float(np.mean(self.anchor_rewards))
        if qvec is None or not self.anchor_qvecs:
            return max(0.05, min(0.95, r_bar))
        qn = _l2_normalize(np.asarray(qvec, dtype=np.float32))
        mat = np.asarray(self.anchor_qvecs, dtype=np.float32)
        if mat.shape[1] != qn.shape[0]:
            return max(0.05, min(0.95, r_bar))
        sims = np.maximum(mat @ qn, 0.0)
        order = sorted(range(len(sims)), key=lambda i: (round(float(sims[i]), 6), i), reverse=True)[: self.knn_j]
        num = self.knn_w0 * r_bar
        den = self.knn_w0
        for idx in order:
            s = float(sims[int(idx)])
            if s <= 0.0:
                continue
            num += s * float(self.anchor_rewards[int(idx)])
            den += s
        val = num / den if den > 0 else r_bar
        return round(max(0.05, min(0.95, val)), 4)

    def update_episode(
        self,
        retrieved_ids: list[str],
        excl_by_id: dict[str, float],
        reward: float,
        qvec: np.ndarray | None,
        ep_idx: int,
        n_diff_steps: int,
        n_probed_steps: int,
        openloop_mode: bool = False,
        disable_c8_anchor: bool = False,
        node_meta_map: dict[str, dict[str, Any]] | None = None,
        n_steps: int | None = None,
    ) -> dict[str, Any]:
        # Older callers omit the denominator and retain strict agreement.
        if n_steps is not None and (n_steps <= 0 or not 0 <= n_diff_steps <= n_steps):
            raise ValueError("C8 requires 0 <= n_diff_steps <= n_steps and n_steps > 0")
        if self.c8_diff_threshold > 0 and n_steps is None and not disable_c8_anchor:
            raise ValueError("Nonzero C8 threshold requires n_steps")
        diff_rate = n_diff_steps / n_steps if n_steps is not None else None
        r_ref = self.estimate_r_ref(qvec)
        rew = float(reward)
        updates: dict[str, dict[str, Any]] = {}
        # C7: coverage-scaled idle decay (0 when unprobed / low-margin skipped; sqrt coverage when m < n_diff)
        if openloop_mode:
            idle_scale = 0.0
        elif n_diff_steps == 0:
            idle_scale = 1.0
        elif n_probed_steps <= 0:
            idle_scale = 0.0
        else:
            idle_scale = math.sqrt(min(1.0, float(n_probed_steps) / float(n_diff_steps)))
        allow_idle_decay = (idle_scale > 0.0) and (self.delta_idle > 0.0)

        unique_ids = list(dict.fromkeys(str(x) for x in retrieved_ids))
        for nid in unique_ids:
            meta = (node_meta_map or {}).get(nid) or {}
            ent = self.ensure_node(
                nid,
                created_ep=int(meta.get("created_ep", ep_idx)),
                ntype=str(meta.get("type", "")),
                name=str(meta.get("name", "")),
            )
            ent["retrieved_count"] = int(ent["retrieved_count"]) + 1
            e_i = 1.0 if openloop_mode else float(excl_by_id.get(nid, 0.0))
            u_before = float(ent["u"])
            du = 0.0
            mode = "unprobed_skip"
            if openloop_mode or e_i >= self.tau_excl:
                ent["disagree_count"] = int(ent["disagree_count"]) + 1
                if rew >= r_ref:
                    du = self.eta_pos * e_i * (rew - r_ref)
                    mode = "credit_pos"
                else:
                    du = -self.eta_neg * e_i * (r_ref - rew)
                    mode = "credit_neg"
            elif allow_idle_decay:
                du = -round(self.delta_idle * idle_scale, 6)
                ent["idle_count"] = int(ent["idle_count"]) + 1
                mode = "idle_decay" if idle_scale >= 0.9999 else "idle_decay_partial"
            ent["u"] = round(u_before + du, 6)
            updates[nid] = {
                "u_before": round(u_before, 4),
                "u_after": round(float(ent["u"]), 4),
                "du": round(du, 4),
                "excl": round(e_i, 4),
                "mode": mode,
            }

        # C6: single-demotion quarantine inside retrieved set (prevents twin extinction)
        demote_cands: list[tuple[tuple[float, int, str], str, str]] = []
        for nid in unique_ids:
            ent = self.entries[nid]
            if ent["status"] != "active":
                continue
            u_val = float(ent["u"])
            reason = ""
            if u_val <= self.fast_kill_u:
                reason = "fast_kill"
            elif u_val <= 0.0 and (
                int(ent["disagree_count"]) >= self.min_disagree_for_demote
                or int(ent["retrieved_count"]) >= self.min_idle_retrievals_for_demote
            ):
                reason = "disagree_or_idle_demote"
            if reason:
                key = (u_val, -int(ent["created_ep"]), nid)
                demote_cands.append((key, nid, reason))

        quarantined_id: str | None = None
        quarantine_reason = ""
        if demote_cands:
            demote_cands.sort(key=lambda x: x[0])
            _, quarantined_id, quarantine_reason = demote_cands[0]
            q_ent = self.entries[quarantined_id]
            q_ent["status"] = "quarantined"
            q_ent["quarantined_ep"] = int(ep_idx)
            q_ent["quarantine_reason"] = quarantine_reason
            self.quarantine_log.append({
                "ep_idx": int(ep_idx),
                "id": quarantined_id,
                "name": q_ent["name"],
                "type": q_ent["type"],
                "u": float(q_ent["u"]),
                "reason": quarantine_reason,
                "retrieved_count": int(q_ent["retrieved_count"]),
                "disagree_count": int(q_ent["disagree_count"]),
            })

        # C8 is applied after credit assignment. The current reward is never its own reference.
        anchor_added = False
        allowed = n_diff_steps == 0 if diff_rate is None else diff_rate <= self.c8_diff_threshold
        should_anchor = disable_c8_anchor or (ep_idx < self.cold_start_eps) or allowed
        if should_anchor and qvec is not None:
            qn = _l2_normalize(np.asarray(qvec, dtype=np.float32))
            self.anchor_qvecs.append(qn.tolist())
            self.anchor_rewards.append(rew)
            anchor_added = True

        self.episode_count += 1
        return {
            "r_ref": r_ref,
            "anchor_added": anchor_added,
            "c8_diff_rate": diff_rate,
            "n_anchors": len(self.anchor_rewards),
            "allow_idle_decay": allow_idle_decay,
            "quarantined_id": quarantined_id,
            "quarantine_reason": quarantine_reason,
            "n_active_total": sum(1 for e in self.entries.values() if e["status"] == "active"),
            "n_quarantined_total": sum(1 for e in self.entries.values() if e["status"] == "quarantined"),
            "updates": updates,
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        payload = {
            "params": {
                "u_init": self.u_init,
                "eta_pos": self.eta_pos,
                "eta_neg": self.eta_neg,
                "delta_idle": self.delta_idle,
                "tau_excl": self.tau_excl,
                "fast_kill_u": self.fast_kill_u,
                "min_disagree_for_demote": self.min_disagree_for_demote,
                "min_idle_retrievals_for_demote": self.min_idle_retrievals_for_demote,
                "knn_j": self.knn_j,
                "knn_w0": self.knn_w0,
                "cold_start_eps": self.cold_start_eps,
                "c8_diff_threshold": self.c8_diff_threshold,
            },
            "episode_count": self.episode_count,
            "entries": self.entries,
            "anchor_qvecs": self.anchor_qvecs,
            "anchor_rewards": self.anchor_rewards,
            "quarantine_log": self.quarantine_log,
        }
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "TageLedger":
        path = Path(path)
        if not path.is_file():
            return cls()
        payload = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(**(payload.get("params") or {}))
        obj.episode_count = int(payload.get("episode_count") or 0)
        obj.entries = dict(payload.get("entries") or {})
        obj.anchor_qvecs = list(payload.get("anchor_qvecs") or [])
        obj.anchor_rewards = list(payload.get("anchor_rewards") or [])
        obj.quarantine_log = list(payload.get("quarantine_log") or [])
        return obj
