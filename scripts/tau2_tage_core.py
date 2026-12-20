#!/usr/bin/env python3
"""Standalone TAGE-Skill v2 core for tau2-bench (stdlib + numpy only, zero networkx deps).

Math for suffix log-prob extraction, Stage-1/Stage-2 DiD margin scoring,
C3/C8 k-NN difficulty baseline, C6 single-demotion quarantine, and C7
coverage-scaled idle decay matches tage_skill/core.py verbatim.
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import http.client
import json
import math
import os
import re
import ssl
import sys
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import numpy as np

# ---------------------------------------------------------------------------
# Basic numeric / text / JSON helpers
# ---------------------------------------------------------------------------

def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        n = float(np.linalg.norm(a))
        return a / n if n > 1e-12 else a
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return a / norms


def _pair_cos_stats(vecs: list[np.ndarray]) -> tuple[float | None, float | None]:
    if len(vecs) < 2:
        return None, None
    mat = _l2_normalize(np.stack(vecs, axis=0))
    sim = mat @ mat.T
    tri = sim[np.triu_indices(len(vecs), k=1)]
    return round(float(np.mean(tri)), 4), round(float(np.mean(tri >= 0.7)), 4)


def _strip_json_fences(text: str) -> str:
    raw = (text or "").strip()
    if raw.startswith("```"):
        m = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
        lines = raw.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return raw


def _extract_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content if isinstance(p, dict)).strip()
    return str(content or "").strip()


def _extract_tokens(data: dict[str, Any]) -> tuple[int, int, int]:
    usage = data.get("usage") or {}
    inp = int(usage.get("prompt_tokens") or 0)
    out = int(usage.get("completion_tokens") or 0)
    det = usage.get("completion_tokens_details") or {}
    rt = int(det.get("reasoning_tokens") or 0)
    return inp, out, rt


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    raw = _strip_json_fences(text)
    if not raw:
        return None
    candidates = [raw]
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text or "", re.DOTALL | re.IGNORECASE)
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
        if isinstance(obj, dict):
            return obj
    return None


# ---------------------------------------------------------------------------
# tau2-bench canonical action parsing & semantic equality
# ---------------------------------------------------------------------------

_POLICY_TAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "refuse",
        re.compile(
            r"\b(cannot|can't|unable|not eligible|not allowed|not possible|do not qualify|doesn't qualify|ineligible|sorry.*cannot|unfortunately.*cannot|policy does not|refuse|deny)\b",
            re.I,
        ),
    ),
    (
        "confirm",
        re.compile(
            r"\b(please confirm|would you like me to proceed|are you sure|confirm.*proceed|shall i go ahead|before i (?:cancel|modify|exchange|return|update|book|process))\b",
            re.I,
        ),
    ),
    (
        "ask_info",
        re.compile(
            r"(\?|\bcould you (?:please )?provide\b|\bplease share\b|\bwhat is your\b|\bmay i have\b|\bfull name\b|\bzip ?code\b|\bemail address\b|\border id\b|\breservation id\b)",
            re.I,
        ),
    ),
    (
        "transfer",
        re.compile(r"\b(transfer(?:ring)? you|human agent|specialist|escalat(?:e|ing))\b", re.I),
    ),
)

_ID_PRICE_RE = re.compile(r"(#[A-Za-z0-9]+|\$\d+(?:\.\d+)?|\b\d{5}\b|\b(?=[A-Z0-9]{6}\b)(?=.*\d)[A-Z0-9]{6}\b)")

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "your", "you", "have", "has",
    "are", "was", "were", "will", "would", "can", "could", "should", "may",
    "from", "into", "about", "please", "thank", "thanks", "help", "just",
    "also", "been", "being", "their", "there", "they", "them", "then", "than",
    "not", "but", "our", "out", "all", "any", "one", "two", "more", "some",
    "let", "know", "need", "want", "like", "what", "which", "when", "where",
    "how", "here", "does", "did", "done", "once", "before", "after", "only",
    "very", "much", "make", "sure", "give", "take", "get", "got",
})


def _norm_arg_value(val: Any, *, is_calc_expr: bool = False) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(float(val)) else str(val)
    if isinstance(val, str):
        s = val.strip()
        if is_calc_expr:
            s = re.sub(r"\s+", "", s)
        return s
    if isinstance(val, list):
        return [_norm_arg_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k).strip(): _norm_arg_value(v, is_calc_expr=(str(k).strip() == "expression")) for k, v in sorted(val.items())}
    return str(val)


def parse_tau2_action(text: str) -> tuple[dict[str, Any] | None, str, bool]:
    """Parse actor reply into (action_dict, canonical_json, parse_fallback).

    Canonical schema:
      - {"action": "tool_call", "name": "...", "arguments": {...}}
      - {"action": "message", "content": "..."}
    """
    raw = (text or "").strip()
    if not raw:
        return None, "", True
    obj = _extract_json_obj(raw)
    if obj is not None:
        act = str(obj.get("action") or "").strip().lower()
        # Handle tool_call explicitly or implicitly via name + arguments
        if act in ("tool_call", "tool", "call", "function") or ("name" in obj and act != "message" and "content" not in obj):
            name = str(obj.get("name") or obj.get("tool") or "").strip()
            args = obj.get("arguments")
            if args is None:
                args = obj.get("args") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {"raw": args}
            if name and isinstance(args, dict):
                norm = {"action": "tool_call", "arguments": args, "name": name}
                return norm, json.dumps(norm, ensure_ascii=False, sort_keys=True), False
        if act in ("message", "reply", "respond", "user_message") or (isinstance(obj.get("content"), str) and not obj.get("name")):
            content = str(obj.get("content") or obj.get("message") or "").strip()
            if content:
                norm = {"action": "message", "content": content}
                return norm, json.dumps(norm, ensure_ascii=False, sort_keys=True), False
        # Broken/unrecognized JSON object -> treat as empty parse failure
        return None, "", True
    # Plain-text fallback only when reply is clearly not a truncated JSON object
    if raw.startswith("{") or raw.startswith("```json"):
        return None, "", True
    norm = {"action": "message", "content": raw}
    return norm, json.dumps(norm, ensure_ascii=False, sort_keys=True), True


def _extract_policy_tags(text: str) -> set[str]:
    return {tag for tag, pat in _POLICY_TAG_PATTERNS if pat.search(text or "")}


def _extract_ids_prices(text: str) -> set[str]:
    return {m.upper() for m in _ID_PRICE_RE.findall(text or "")}


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]{3,}", (text or "").lower()) if tok not in _STOPWORDS}


def tau2_actions_equal(a1_json: str, a2_json: str) -> bool:
    """Semantic equality for tau2 tool calls and policy-sensitive user replies."""
    if not a1_json or not a2_json:
        return a1_json == a2_json
    try:
        o1 = json.loads(a1_json)
        o2 = json.loads(a2_json)
    except Exception:
        return a1_json.strip() == a2_json.strip()
    if not isinstance(o1, dict) or not isinstance(o2, dict):
        return o1 == o2
    t1 = o1.get("action")
    t2 = o2.get("action")
    if t1 != t2:
        return False
    if t1 == "tool_call":
        n1 = str(o1.get("name") or "").strip()
        n2 = str(o2.get("name") or "").strip()
        if n1 != n2:
            return False
        if n1 == "transfer_to_human_agents":
            return True
        a1 = _norm_arg_value(o1.get("arguments") or {})
        a2 = _norm_arg_value(o2.get("arguments") or {})
        return a1 == a2
    if t1 == "message":
        c1 = str(o1.get("content") or "").strip()
        c2 = str(o2.get("content") or "").strip()
        if c1 == c2:
            return True
        if _extract_policy_tags(c1) != _extract_policy_tags(c2):
            return False
        if _extract_ids_prices(c1) != _extract_ids_prices(c2):
            return False
        w1 = _content_tokens(c1)
        w2 = _content_tokens(c2)
        if not w1 and not w2:
            return True
        if len(w1) < 8 and len(w2) < 8:
            # Short polite replies with identical policy tags and concrete IDs/prices match
            return True
        jac = len(w1 & w2) / float(len(w1 | w2)) if (w1 | w2) else 1.0
        return jac >= 0.25
    return o1 == o2


# ---------------------------------------------------------------------------
# Suffix prompt_logprobs extraction (matches tage_skill/core.py)
# ---------------------------------------------------------------------------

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
        chosen = max(non_top1, key=lambda v: int(v.get("rank") or 0)) if non_top1 else vals[0]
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


# ---------------------------------------------------------------------------
# Transports matching launch_colab_probes.py (@CALL / @BATCH / @EMBED)
# ---------------------------------------------------------------------------

class BaseTau2Transport:
    def __init__(self, model_id: str, embed_model: str, max_tokens: int, temperature: float, disable_thinking: bool):
        self.model_id = model_id
        self.embed_model = embed_model
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.disable_thinking = bool(disable_thinking)
        self.embed_calls = 0

    def reset_embed_counter(self) -> None:
        self.embed_calls = 0

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens_override: int | None = None,
        temperature_override: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": list(messages),
            "temperature": self.temperature if temperature_override is None else float(temperature_override),
            "max_tokens": self.max_tokens if max_tokens_override is None else int(max_tokens_override),
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
        return payload

    def raw_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def raw_chat_completions_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.raw_chat_completion(p) for p in payloads]

    def complete_messages(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens_override: int | None = None,
        temperature_override: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> tuple[str, int, int, int]:
        payload = self._build_payload(
            messages,
            max_tokens_override=max_tokens_override,
            temperature_override=temperature_override,
            response_format=response_format,
        )
        data = self.raw_chat_completion(payload)
        content = _extract_content(data)
        inp, out, rt = _extract_tokens(data)
        return content, inp, out, rt

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class Tau2StdioBridgeTransport(BaseTau2Transport):
    """Forwards @CALL, @BATCH, and @EMBED over stdin/stdout to launch_colab_probes.py."""

    def raw_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        print("@CALL " + json.dumps(payload, ensure_ascii=True), flush=True)
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError("Stdio bridge closed unexpectedly on @CALL")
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
            raise RuntimeError("Stdio bridge closed unexpectedly on @BATCH")
        results = json.loads(line)
        if not isinstance(results, list) or len(results) != len(payloads):
            raise RuntimeError(f"Bridge @BATCH length mismatch: expected {len(payloads)}")
        out: list[dict[str, Any]] = []
        for code, data in results:
            if code != 200:
                raise RuntimeError(f"Bridge HTTP {code}: {str(data)[:240]}")
            out.append(data)
        return out

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        payload = {"model": self.embed_model, "input": list(texts)}
        print("@EMBED " + json.dumps(payload, ensure_ascii=True), flush=True)
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError("Stdio bridge closed unexpectedly on @EMBED")
        code, data = json.loads(line)
        if code != 200:
            raise RuntimeError(f"Bridge EMBED HTTP {code}: {str(data)[:240]}")
        items = sorted(data.get("data") or [], key=lambda x: int(x.get("index", 0)))
        if len(items) != len(texts):
            raise RuntimeError(f"Bridge embedding count mismatch: expected {len(texts)}, got {len(items)}")
        self.embed_calls += 1
        return _l2_normalize(np.asarray([it["embedding"] for it in items], dtype=np.float32))


class Tau2DirectHTTPTransport(BaseTau2Transport):
    """Direct HTTP(S) transport with gzip and exponential backoff retry."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_id: str,
        embed_model: str,
        max_tokens: int,
        temperature: float,
        disable_thinking: bool,
    ):
        super().__init__(model_id, embed_model, max_tokens, temperature, disable_thinking)
        self.base_url = base_url.strip().rstrip("/")
        self.api_key = api_key

    def _post_json(self, path: str, body: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
        parsed = urlparse(self.base_url)
        host = parsed.hostname
        if not host:
            raise ValueError(f"Invalid base_url: {self.base_url}")
        full_path = parsed.path.rstrip("/") + path
        headers = {"Content-Type": "application/json", "Accept-Encoding": "gzip"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        raw_bytes = json.dumps(body).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(4):
            conn: http.client.HTTPConnection | None = None
            try:
                if parsed.scheme == "https":
                    conn = http.client.HTTPSConnection(host, parsed.port or 443, timeout=timeout, context=ssl.create_default_context())
                else:
                    conn = http.client.HTTPConnection(host, parsed.port or 80, timeout=timeout)
                conn.request("POST", full_path, body=raw_bytes, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                if resp.getheader("Content-Encoding", "").lower() == "gzip":
                    data = gzip.decompress(data)
                if resp.status == 200:
                    return json.loads(data.decode("utf-8"))
                if resp.status in (400, 401, 403, 404) or attempt == 3:
                    raise RuntimeError(f"HTTP {resp.status}: {data.decode('utf-8', errors='replace')[:240]}")
                time.sleep(1.5 * (2 ** attempt))
            except RuntimeError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt == 3:
                    raise RuntimeError(f"Direct HTTP failed: {exc}") from exc
                time.sleep(1.5 * (2 ** attempt))
            finally:
                if conn is not None:
                    conn.close()
        raise RuntimeError(f"Direct HTTP exhausted retries: {last_err}")

    def raw_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._post_json("/chat/completions", payload)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        data = self._post_json("/embeddings", {"model": self.embed_model, "input": list(texts)})
        items = sorted(data.get("data") or [], key=lambda x: int(x.get("index", 0)))
        if len(items) != len(texts):
            raise RuntimeError(f"Embedding count mismatch: expected {len(texts)}, got {len(items)}")
        self.embed_calls += 1
        return _l2_normalize(np.asarray([it["embedding"] for it in items], dtype=np.float32))


class Tau2MockTransport(BaseTau2Transport):
    """Deterministic zero-API-call transport for offline unit and integration tests."""

    def __init__(self, domain: str = "airline", model_id: str = "mock-tau2", embed_model: str = "mock-emb", dim: int = 32):
        super().__init__(model_id=model_id, embed_model=embed_model, max_tokens=1024, temperature=0.0, disable_thinking=True)
        self.domain = domain
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = []
        for t in texts:
            seed = int(hashlib.sha256(t.encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.RandomState(seed)
            vecs.append(rng.randn(self.dim).astype(np.float32))
        self.embed_calls += 1
        return _l2_normalize(np.stack(vecs, axis=0))

    def _extract_expected_outcomes(self, prompt: str) -> list[str]:
        m = re.search(r"expectedOutcomes:\s*(\[.*\])", prompt, re.DOTALL)
        if not m:
            return []
        try:
            vals = ast.literal_eval(m.group(1).strip())
            if isinstance(vals, list):
                return [str(v) for v in vals]
        except Exception:
            pass
        return []

    def raw_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        msgs = payload.get("messages") or []
        sys_text = str(msgs[0].get("content") or "") if msgs and msgs[0].get("role") == "system" else ""
        user_text = str(msgs[-1].get("content") or "") if msgs else ""
        if payload.get("prompt_logprobs") is not None:
            target = str(msgs[-1].get("content") or "") if len(msgs) >= 2 else ""
            prompt_ctx = str(msgs[0].get("content") or "") if msgs else ""
            n_rules = prompt_ctx.count(". **")
            h = int(hashlib.md5((prompt_ctx + "||" + target).encode("utf-8")).hexdigest()[:8], 16)
            base_lp = -0.35 - 0.18 * (n_rules % 3) - 0.02 * (h % 20)
            mid = max(1, len(target) // 2)
            t1, t2 = target[:mid], target[mid:]
            plp = [
                None,
                {"10": {"logprob": -0.4, "rank": 1, "decoded_token": "prompt"}},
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

        # 1. Skill/mistake extraction call
        if "EXTRACT_TAU2_MEMORY" in user_text:
            h = _md5(user_text)
            if "OUTCOME: CORRECT" in user_text:
                content = json.dumps({"skills": [{"name": f"Tau2 Skill {h}", "content": "Verify user details before calling write tools."}], "mistakes": []})
            else:
                content = json.dumps({"skills": [], "mistakes": [{"name": f"Tau2 Mistake {h}", "content": "Avoid calling transfer prematurely without checking policy."}]})
        # 2. NLAssertions judge
        elif "metExpectation" in sys_text and "expectedOutcomes:" in user_text:
            outcomes = self._extract_expected_outcomes(user_text)
            content = json.dumps({
                "results": [
                    {"expectedOutcome": o, "reasoning": "mock assertion check", "metExpectation": True}
                    for o in outcomes
                ]
            })
        # 3. Communicate semantic judge
        elif "met" in sys_text.lower() and "reasoning" in sys_text.lower() and "transcript" in user_text.lower():
            content = json.dumps({"met": True, "reasoning": "mock communicate check"})
        # 4. UserSimulator (role=system contains user simulator instructions)
        elif "expectedOutcomes:" not in user_text and "TAU2_JSON_ACTOR" not in user_text and (
            "###STOP###" in sys_text or "you are a user" in sys_text.lower() or "customer" in sys_text.lower()
        ):
            n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
            content = "Hello, I need help with my account." if n_asst == 0 else "Thank you, that answers my question. ###STOP###"
        # 5. Actor JSON response (differentiates empty vs memory so T_diff triggers)
        else:
            has_mem = ("## Relevant Skills" in user_text) or ("## Mistakes to Avoid" in user_text)
            m_turn = re.search(r'"agent_turn":\s*(\d+)', user_text)
            turn_num = int(m_turn.group(1)) if m_turn else 1
            if turn_num == 1:
                if self.domain == "airline":
                    tool_name = "list_all_airports" if has_mem else "transfer_to_human_agents"
                    tool_args = {} if has_mem else {"summary": "mock escalate"}
                else:
                    tool_name = "list_all_product_types" if has_mem else "transfer_to_human_agents"
                    tool_args = {} if has_mem else {"summary": "mock escalate"}
                content = json.dumps({"action": "tool_call", "name": tool_name, "arguments": tool_args})
            else:
                content = json.dumps({"action": "message", "content": "I checked the policy and cannot complete this request without verification."})
        return {
            "choices": [{"message": {"content": content}}],
            "usage": {
                "prompt_tokens": max(12, len(user_text) // 4),
                "completion_tokens": max(6, len(content) // 4),
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        }


def make_tau2_transport(args: Any, domain: str) -> BaseTau2Transport:
    if args.transport == "mock":
        return Tau2MockTransport(domain=domain, model_id=args.model or "mock-tau2", embed_model=args.embed_model)
    if args.transport == "stdio":
        if not args.model:
            raise ValueError("--model is required for stdio transport")
        return Tau2StdioBridgeTransport(
            model_id=args.model,
            embed_model=args.embed_model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            disable_thinking=args.disable_thinking,
        )
    if args.transport == "direct":
        if not args.base_url or not args.model:
            raise ValueError("--base-url and --model are required for direct transport")
        return Tau2DirectHTTPTransport(
            base_url=args.base_url,
            api_key=os.environ.get("COLAB_API_KEY", ""),
            model_id=args.model,
            embed_model=args.embed_model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            disable_thinking=args.disable_thinking,
        )
    raise ValueError(f"Unknown transport: {args.transport}")


# ---------------------------------------------------------------------------
# TAGE Scorer (matches tage_skill/core.py math verbatim)
# ---------------------------------------------------------------------------

class Tau2TageScorer:
    def __init__(
        self,
        transport: BaseTau2Transport,
        model_id: str,
        disable_thinking: bool = True,
        mode: str = "auto",
        greedy_max_tokens: int = 1024,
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

    def _call_raw_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not payloads:
            return []
        if len(payloads) > 1:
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
        return [self._call_raw(payloads[0])]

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

    def probe_logprob_capability(self) -> str:
        if self.requested_mode == "blackbox":
            self.resolved_mode = "blackbox_flip"
            return self.resolved_mode
        if self.resolved_mode is not None:
            return self.resolved_mode
        target = '{"action": "message", "content": "Hello."}'
        payload = self._build_logprob_payload(
            'Respond strictly with JSON {"action": "message", "content": "Hello."}.',
            target,
        )
        try:
            data = self._call_raw(payload)
            lp = self._parse_logprob_response(data, target)
            if lp is not None:
                self.resolved_mode = "vllm_prompt_logprobs"
                return self.resolved_mode
        except Exception:
            if self.requested_mode == "logprob":
                raise
        if self.requested_mode == "logprob":
            raise RuntimeError("vLLM prompt_logprobs probe failed or returned unparseable suffix")
        self.resolved_mode = "blackbox_flip"
        return self.resolved_mode

    def evaluate_episode_disagreements(
        self,
        step_records: list[dict[str, Any]],
        nodes: list[dict[str, Any]],
        format_prompt_fn: Callable[[dict[str, Any], list[dict[str, Any]]], str],
        reward: float,
        r_ref: float,
        max_stage2_steps: int = 1,
    ) -> dict[str, Any]:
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
            a_t = str(rec.get("action_json") or "").strip()
            if not a_t:
                continue
            s1_items.append((idx, rec, a_t))
            s1_payloads.append(self._build_greedy_payload(format_prompt_fn(rec, [])))
        s1_datas = self._call_raw_batch(s1_payloads)

        diff_steps: list[dict[str, Any]] = []
        for (idx, rec, a_t), data in zip(s1_items, s1_datas):
            _, a_alt, _ = parse_tau2_action(_extract_content(data))
            if not a_alt or tau2_actions_equal(a_t, a_alt):
                continue
            has_friction = bool(rec.get("friction", False))
            if idx + 1 < len(step_records) and step_records[idx + 1].get("friction", False):
                has_friction = True
            diff_steps.append({
                "idx": idx,
                "step": int(rec.get("step", idx + 1)),
                "action_json": a_t,
                "alt_json": a_alt,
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
                "step_details": [],
                "tage_calls": self.calls,
                "tage_input_tokens": self.input_tokens,
                "tage_output_tokens": self.output_tokens,
                "tage_reasoning_tokens": self.reasoning_tokens,
                "tage_latency_s": round(self.latency_s, 3),
            }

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
        step_details: list[dict[str, Any]] = []
        probed_steps: list[int] = []

        for d in chosen:
            rec = step_records[d["idx"]]
            a_t = d["action_json"]
            a_alt = d["alt_json"]
            if use_lp:
                full_prompt = format_prompt_fn(rec, nodes)
                empty_prompt = format_prompt_fn(rec, [])
                base_datas = self._call_raw_batch([
                    self._build_logprob_payload(full_prompt, a_t),
                    self._build_logprob_payload(full_prompt, a_alt),
                    self._build_logprob_payload(empty_prompt, a_t),
                    self._build_logprob_payload(empty_prompt, a_alt),
                ])
                lp_at_s = self._parse_logprob_response(base_datas[0], a_t)
                lp_alt_s = self._parse_logprob_response(base_datas[1], a_alt)
                lp_at_0 = self._parse_logprob_response(base_datas[2], a_t)
                lp_alt_0 = self._parse_logprob_response(base_datas[3], a_alt)
                if None not in (lp_at_s, lp_alt_s, lp_at_0, lp_alt_0):
                    assert lp_at_s is not None and lp_alt_s is not None and lp_at_0 is not None and lp_alt_0 is not None
                    d["lp_at_s"] = lp_at_s
                    d["lp_alt_s"] = lp_alt_s
                    d["d_at_tot"] = round(lp_at_s - lp_at_0, 6)
                    d["dM_tot"] = round((lp_at_s - lp_at_0) - (lp_alt_s - lp_alt_0), 6)
                if d["dM_tot"] is None or float(d["dM_tot"]) <= 0.25:
                    reason = "missing_logprob" if d["dM_tot"] is None else "low_margin"
                    step_details.append({
                        "step": d["step"],
                        "friction": d["friction"],
                        "dM_tot": d["dM_tot"],
                        "skip_reason": reason,
                        "skipped_low_margin": reason == "low_margin",
                        "nodes": [],
                    })
                    continue

            probed_steps.append(d["step"])
            loo_prompts = [
                format_prompt_fn(rec, [x for j, x in enumerate(nodes) if j != pos])
                for pos in range(len(nodes))
            ]
            if use_lp and d["dM_tot"] is not None:
                lp_payloads: list[dict[str, Any]] = []
                for lp_p in loo_prompts:
                    lp_payloads.append(self._build_logprob_payload(lp_p, a_t))
                    lp_payloads.append(self._build_logprob_payload(lp_p, a_alt))
                loo_lp_datas = self._call_raw_batch(lp_payloads)
                loo_bb_datas: list[dict[str, Any]] = []
            else:
                loo_lp_datas = []
                loo_bb_datas = self._call_raw_batch([self._build_greedy_payload(lp_p) for lp_p in loo_prompts])

            per_node: list[dict[str, Any]] = []
            for pos, nd in enumerate(nodes):
                nid = str(nd["id"])
                e_main = 0.0
                dM_i = None
                if use_lp and d["dM_tot"] is not None:
                    lp_at_m = self._parse_logprob_response(loo_lp_datas[2 * pos], a_t)
                    lp_alt_m = self._parse_logprob_response(loo_lp_datas[2 * pos + 1], a_alt)
                    if lp_at_m is not None and lp_alt_m is not None:
                        dM_i = round((d["lp_at_s"] - lp_at_m) - (d["lp_alt_s"] - lp_alt_m), 6)
                        e_main = max(0.0, min(1.0, max(0.0, dM_i) / max(float(d["dM_tot"]), 1.0)))
                else:
                    _, a_loo, _ = parse_tau2_action(_extract_content(loo_bb_datas[pos]))
                    e_main = 0.0 if (a_loo and tau2_actions_equal(a_loo, a_t)) else 1.0
                excl_by_id[nid] = max(excl_by_id[nid], round(e_main, 4))
                per_node.append({
                    "id": nid,
                    "type": nd.get("type", ""),
                    "slot": pos + 1,
                    "dM_i": dM_i,
                    "excl": round(e_main, 4),
                })
            step_details.append({
                "step": d["step"],
                "friction": d["friction"],
                "dM_tot": d["dM_tot"],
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
            "step_details": step_details,
            "tage_calls": self.calls,
            "tage_input_tokens": self.input_tokens,
            "tage_output_tokens": self.output_tokens,
            "tage_reasoning_tokens": self.reasoning_tokens,
            "tage_latency_s": round(self.latency_s, 3),
        }


# ---------------------------------------------------------------------------
# TAGE Ledger (bit-for-bit identical to tage_skill/core.py)
# ---------------------------------------------------------------------------

class Tau2TageLedger:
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
        if not math.isfinite(float(c8_diff_threshold)) or not 0.0 <= float(c8_diff_threshold) <= 1.0:
            raise ValueError("c8_diff_threshold must be in [0, 1]")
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
        return True if ent is None else (ent.get("status", "active") == "active")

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
        n_steps: int | None = None,
        openloop_mode: bool = False,
        disable_c8_anchor: bool = False,
        node_meta_map: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        diff_rate: float | None = None
        if disable_c8_anchor:
            allowed = True
        elif self.c8_diff_threshold == 0.0:
            allowed = n_diff_steps == 0
            diff_rate = (n_diff_steps / n_steps) if (n_steps is not None and n_steps > 0) else None
        else:
            if n_steps is None or n_steps <= 0 or n_diff_steps < 0 or n_diff_steps > n_steps:
                raise ValueError(f"Invalid C8 step counts: n_diff={n_diff_steps}, n_steps={n_steps}")
            diff_rate = n_diff_steps / n_steps
            allowed = diff_rate <= self.c8_diff_threshold

        r_ref = self.estimate_r_ref(qvec)
        rew = float(reward)
        updates: dict[str, dict[str, Any]] = {}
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
                demote_cands.append(((u_val, -int(ent["created_ep"]), nid), nid, reason))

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

        anchor_added = False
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
    def load(cls, path: Path) -> "Tau2TageLedger":
        path = Path(path)
        if not path.is_file():
            return cls()
        payload = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(**(payload.get("params") or {}))
        obj.episode_count = int(payload.get("episode_count") or 0)
        obj.entries = dict(payload.get("entries") or {})
        obj.anchor_qvecs = list(payload.get("anchor_qvecs") or [])
        obj.anchor_rewards = [float(x) for x in (payload.get("anchor_rewards") or [])]
        obj.quarantine_log = list(payload.get("quarantine_log") or [])
        return obj


# ---------------------------------------------------------------------------
# Flat Q3-embedded skill/mistake store for tau2-bench
# ---------------------------------------------------------------------------

def format_tau2_memory(skills: list[dict[str, Any]], mistakes: list[dict[str, Any]]) -> str:
    sections: list[str] = []
    if skills:
        lines = ["## Relevant Skills"]
        for i, sk in enumerate(skills, 1):
            lines.append(f"{i}. **{sk['name']}**: {sk['content']}")
        sections.append("\n".join(lines))
    if mistakes:
        lines = ["## Mistakes to Avoid"]
        for i, mk in enumerate(mistakes, 1):
            lines.append(f"{i}. **{mk['name']}**: {mk['content']}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _extract_prompt(domain: str, query: str, transcript: str, is_correct: bool, reward: float) -> str:
    outcome = "CORRECT" if is_correct else "INCORRECT"
    if is_correct:
        instr = (
            "Extract up to 3 concise, reusable domain-policy skills (procedures, checks, tool sequences) "
            "from this successful customer-service trajectory. Avoid user-specific IDs or names."
        )
    else:
        instr = (
            "Extract up to 3 concise, reusable mistakes to avoid (policy violations, skipped verifications, "
            "wrong tool choices/arguments) from this failed customer-service trajectory. Avoid user-specific IDs or names."
        )
    return (
        f"EXTRACT_TAU2_MEMORY\nDOMAIN: {domain}\nOUTCOME: {outcome} (reward={reward:.3f})\n"
        f"{instr}\n"
        'Return strictly one JSON object: {"skills": [{"name": "...", "content": "..."}], '
        '"mistakes": [{"name": "...", "content": "..."}]}.\n\n'
        f"Customer Request:\n{query[:1200]}\n\n"
        f"Transcript:\n{transcript[:8000]}\n"
    )


class Tau2FlatStore:
    """Flat Q3-embedded skill/mistake store matching OnlineFlatStore disk layout."""

    def __init__(self, store_dir: Path, embed_fn: Callable[[list[str]], np.ndarray], dedup_threshold: float = 0.90, top_k: int = 8):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.embed_fn = embed_fn
        self.dedup_threshold = float(dedup_threshold)
        self.top_k = int(top_k)
        self.meta_path = self.store_dir / "flat_store.json"
        self.vecs_path = self.store_dir / "flat_vecs.npz"
        self.nodes: list[dict[str, Any]] = []
        self.node_ids: set[str] = set()
        self.vecs = np.zeros((0, 0), dtype=np.float32)
        self.episode_count = 0
        self.dedup_hits_total = 0
        self._load()

    def _load(self) -> None:
        if self.meta_path.is_file():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.nodes = list(meta.get("nodes") or [])
            self.node_ids = {str(n["id"]) for n in self.nodes}
            self.episode_count = int(meta.get("episode_count") or 0)
            self.dedup_hits_total = int(meta.get("dedup_hits_total") or 0)
        if self.vecs_path.is_file():
            with np.load(self.vecs_path, allow_pickle=False) as f:
                self.vecs = np.asarray(f["vecs"], dtype=np.float32)

    def save(self) -> None:
        tmp_meta = self.meta_path.with_suffix(".json.tmp")
        tmp_meta.write_text(
            json.dumps(
                {
                    "episode_count": self.episode_count,
                    "dedup_hits_total": self.dedup_hits_total,
                    "nodes": self.nodes,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp_meta.replace(self.meta_path)
        tmp_npz = self.store_dir / "flat_vecs.tmp.npz"
        np.savez(tmp_npz, vecs=self.vecs.astype(np.float32))
        tmp_npz.replace(self.vecs_path)

    def retrieve_active(
        self,
        ledger: Tau2TageLedger,
        qvec: np.ndarray,
        top_k: int | None = None,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        k_lim = self.top_k if top_k is None else int(top_k)
        if not self.nodes or self.vecs.shape[0] == 0:
            return "", [], {"reason": "empty_store", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None, "skills_meta": [], "mistakes_meta": []}
        active_indices = [i for i, nd in enumerate(self.nodes) if ledger.is_active(nd["id"])]
        if not active_indices:
            return "", [], {"reason": "all_quarantined", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None, "skills_meta": [], "mistakes_meta": []}
        qn = _l2_normalize(qvec)
        sims = self.vecs[active_indices] @ qn
        k = min(k_lim, len(active_indices))
        top_local = np.argsort(-sims)[:k]
        sk_nodes: list[dict[str, Any]] = []
        mk_nodes: list[dict[str, Any]] = []
        sk_meta: list[dict[str, Any]] = []
        mk_meta: list[dict[str, Any]] = []
        vecs: list[np.ndarray] = []
        for loc in top_local:
            gidx = active_indices[int(loc)]
            nd = self.nodes[gidx]
            vecs.append(self.vecs[gidx])
            ent = ledger.entries.get(str(nd["id"])) or {}
            m = {
                "id": nd["id"],
                "name": nd["name"],
                "sim": round(float(max(sims[int(loc)], 0.0)), 4),
                "created_ep": nd["created_ep"],
                "u": round(float(ent.get("u", ledger.u_init)), 4),
            }
            if nd["type"] == "skill":
                sk_nodes.append(nd)
                sk_meta.append(m)
            else:
                mk_nodes.append(nd)
                mk_meta.append(m)
        ordered = sk_nodes + mk_nodes
        formatted = format_tau2_memory(sk_nodes, mk_nodes)
        p_mean, p_ge70 = _pair_cos_stats(vecs)
        debug = {
            "top_k": k_lim,
            "n_active_pool": len(active_indices),
            "skills_meta": sk_meta,
            "mistakes_meta": mk_meta,
            "pair_cos_mean": p_mean,
            "pair_cos_ge70": p_ge70,
            "memory_chars": len(formatted),
        }
        return formatted, ordered, debug

    def ingest(
        self,
        *,
        domain: str,
        query: str,
        transcript: str,
        is_correct: bool,
        reward: float,
        task_id: str,
        task_idx: int,
        transport: BaseTau2Transport,
        overhead_max_tokens: int = 1024,
    ) -> dict[str, Any]:
        prompt = _extract_prompt(domain, query, transcript, is_correct, reward)
        t0 = time.perf_counter()
        ext_calls = ext_in = ext_out = ext_rt = 0
        parsed: dict[str, Any] | None = None
        try:
            reply, ext_in, ext_out, ext_rt = transport.complete_messages(
                [{"role": "user", "content": prompt}],
                max_tokens_override=overhead_max_tokens,
                temperature_override=0.0,
            )
            ext_calls = 1
            parsed = _extract_json_obj(reply)
        except Exception:
            parsed = None
        ext_lat = time.perf_counter() - t0
        extraction_ok = parsed is not None

        added_sk = added_mk = dedup_hits = 0
        if parsed:
            cands: list[tuple[str, str, str, str]] = []
            seen_batch: set[str] = set()
            for ntype, key, prefix in (("skill", "skills", "sk"), ("mistake", "mistakes", "mk")):
                for item in (parsed.get(key) or [])[:3]:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("name") or "").strip()
                    content = str(item.get("content") or "").strip()
                    if not name or not content:
                        continue
                    nid = f"{prefix}_{_md5(name)}"
                    if nid in self.node_ids or nid in seen_batch:
                        dedup_hits += 1
                        continue
                    seen_batch.add(nid)
                    cands.append((nid, ntype, name, content))
            if cands:
                emb_mat = _l2_normalize(self.embed_fn([f"{nm}\n{ct}" for _, _, nm, ct in cands]))
                kept_nodes: list[dict[str, Any]] = []
                kept_vecs: list[np.ndarray] = []
                existing_mat = self.vecs if self.vecs.shape[0] > 0 else None
                for row_idx, (nid, ntype, name, content) in enumerate(cands):
                    v = emb_mat[row_idx]
                    dup = False
                    if existing_mat is not None and existing_mat.shape[0] > 0:
                        if float(np.max(existing_mat @ v)) >= self.dedup_threshold:
                            dup = True
                    if not dup and kept_vecs:
                        if max(float(kv @ v) for kv in kept_vecs) >= self.dedup_threshold:
                            dup = True
                    if dup:
                        dedup_hits += 1
                        continue
                    kept_nodes.append({
                        "id": nid,
                        "type": ntype,
                        "name": name,
                        "content": content,
                        "created_ep": int(task_idx),
                        "created_task": str(task_id),
                    })
                    kept_vecs.append(v)
                    self.node_ids.add(nid)
                    if ntype == "skill":
                        added_sk += 1
                    else:
                        added_mk += 1
                if kept_vecs:
                    new_block = np.stack(kept_vecs, axis=0).astype(np.float32)
                    self.vecs = new_block if self.vecs.shape[0] == 0 else np.concatenate([self.vecs, new_block], axis=0)
                    self.nodes.extend(kept_nodes)
        self.dedup_hits_total += dedup_hits
        self.episode_count += 1
        self.save()
        return {
            "extraction_ok": extraction_ok,
            "extract_llm_calls": ext_calls,
            "extract_input_tokens": ext_in,
            "extract_output_tokens": ext_out,
            "extract_reasoning_tokens": ext_rt,
            "extract_latency_s": round(ext_lat, 3),
            "added_skills": added_sk,
            "added_mistakes": added_mk,
            "dedup_hits": dedup_hits,
            "store_nodes": len(self.nodes),
        }
