#!/usr/bin/env python3
"""Stage-5 (v5) ALFWorld-134 online evolution runner: HS-full vs Pruned (MiniLM / Qwen3-Emb-4B)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, "/root/ww/skill_evolution")
sys.path.insert(0, "/root/ww/hyperskill_probes")
sys.path.insert(0, "/root/ww/HyperSkill")

from skill_evolution.alfworld_tasks import DATA_ROOT

# Must configure offline CPU MiniLM and ALFWorld data BEFORE importing hyperskill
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
import hashlib
import json
import re
import time
import types
from typing import Any

import httpx
import numpy as np

from causal_retriever import DEFAULT_RUN_DIR, CausalHyperSkillRetriever, RetrievalResult, _format_memory
from hyperskill.config import get_memory_config
from hyperskill.hypergraph_core import _md5, load_embedding_model
from hyperskill.memory_types import MemoryRequest, MemoryStatus, MemoryType, TrajectoryData
from hyperskill.prompts import get_failure_extraction_prompt, get_success_extraction_prompt
from hyperskill.provider import HyperSkillProvider
from run_probe import (
    BaseTransport,
    ZeroTokenBreakerError,
    _extract_content,
    _extract_tokens,
    append_jsonl,
    run_probe_episode,
)

V5_ALF_WORKERS: dict[str, tuple[str, ...]] = {
    "v5_alf_hs": ("v5_alf_online_hs_full",),
    "v5_alf_pm12": ("v5_alf_online_pruned_m12",),
    "v5_alf_pq3": ("v5_alf_online_pruned_q3",),
}
V5_ALF_ALL_ARMS: tuple[str, ...] = tuple(a for arms in V5_ALF_WORKERS.values() for a in arms)

ALF_Q3_CACHE = Path("/root/ww/hyperskill_probes/cache/alfworld_q3_emb4b.npz")
ALF_M12_QUERY_CACHE = Path("/root/ww/hyperskill_probes/cache/alfworld_m12_pure_queries.npz")
HYPERSKILL_ROOT = Path("/root/ww/HyperSkill")


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return arr / (n if n > 1e-12 else 1.0)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms > 1e-12, norms, 1.0)


def _pair_cos_stats(vecs: list[np.ndarray]) -> tuple[float | None, float | None]:
    if len(vecs) < 2:
        return None, None
    mat = np.stack([_l2_normalize(v) for v in vecs], axis=0)
    gram = mat @ mat.T
    vals = gram[np.triu_indices(len(vecs), k=1)]
    return round(float(np.mean(vals)), 4), round(float(np.mean(vals >= 0.70)), 4)


def _flatten_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for m in messages:
        role = str(m.get("role") or "user")
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    parts.append(str(blk.get("text") or ""))
                elif isinstance(blk, str):
                    parts.append(blk)
            text = "\n".join(parts)
        else:
            text = str(content or "")
        out.append({"role": role, "content": text})
    return out


class FlexTransport(BaseTransport):
    """Transport supporting per-call max_tokens overrides, non-actor tracking, and @EMBED."""

    def __init__(
        self,
        model_id: str,
        embed_model: str,
        max_tokens: int,
        temperature: float,
        disable_thinking: bool,
    ):
        super().__init__(model_id, max_tokens, temperature, disable_thinking)
        self.embed_model = embed_model
        self.embed_calls = 0

    def reset_embed_counter(self) -> None:
        self.embed_calls = 0

    def _build_payload_flex(
        self, messages: list[dict[str, str]], max_tokens_override: int | None = None
    ) -> dict[str, Any]:
        payload = self._build_payload(messages)
        if max_tokens_override is not None:
            payload["max_tokens"] = int(max_tokens_override)
        return payload

    def _check_zero_empty(self, content: str, inp: int, out: int) -> None:
        if inp == 0 and out == 0 and not content.strip():
            self._zero_empty_streak += 1
            if self._zero_empty_streak >= 3:
                raise ZeroTokenBreakerError("3 consecutive 0-token empty replies from model endpoint")
        else:
            self._zero_empty_streak = 0

    def complete_with_usage(
        self,
        messages: list[dict[str, str]],
        admissible: list[str] | None = None,
        max_tokens_override: int | None = None,
    ) -> tuple[str, int, int, int]:
        raise NotImplementedError

    def complete(
        self,
        messages: list[dict[str, str]],
        admissible: list[str] | None = None,
        max_tokens_override: int | None = None,
    ) -> str:
        content, inp, out, reasoning = self.complete_with_usage(
            messages, admissible=admissible, max_tokens_override=max_tokens_override
        )
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.reasoning_tokens += reasoning
        return content

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class FlexDirectHTTPTransport(FlexTransport):
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_id: str,
        embed_model: str,
        max_tokens: int,
        temperature: float,
        disable_thinking: bool,
        timeout_s: float = 180.0,
    ):
        super().__init__(model_id, embed_model, max_tokens, temperature, disable_thinking)
        self.base_url = base_url.rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.Client(timeout=timeout_s)

    def close(self) -> None:
        self.client.close()

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = self.client.post(self.base_url + path, json=payload, headers=self.headers)
                if resp.status_code in (400, 401, 403, 404):
                    raise ValueError(f"Non-retryable HTTP {resp.status_code}: {resp.text[:240]}")
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
                return resp.json()
            except ValueError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    time.sleep(1.5 * (2 ** attempt))
        raise RuntimeError(f"Direct HTTP {path} failed after 4 attempts: {last_err}")

    def complete_with_usage(
        self,
        messages: list[dict[str, str]],
        admissible: list[str] | None = None,
        max_tokens_override: int | None = None,
    ) -> tuple[str, int, int, int]:
        del admissible
        payload = self._build_payload_flex(messages, max_tokens_override=max_tokens_override)
        data = self._post_json("/chat/completions", payload)
        inp, out, reasoning = _extract_tokens(data)
        content = _extract_content(data)
        self._check_zero_empty(content, inp, out)
        return content, inp, out, reasoning

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        data = self._post_json("/embeddings", {"model": self.embed_model, "input": list(texts)})
        items = sorted(data.get("data") or [], key=lambda x: int(x.get("index", 0)))
        if len(items) != len(texts):
            raise RuntimeError(f"Embedding count mismatch: expected {len(texts)}, got {len(items)}")
        self.embed_calls += 1
        return _l2_normalize(np.asarray([it["embedding"] for it in items], dtype=np.float32))


class FlexStdioBridgeTransport(FlexTransport):
    """Forwards @CALL (/chat/completions) and @EMBED (/embeddings) over stdin/stdout."""

    def complete_with_usage(
        self,
        messages: list[dict[str, str]],
        admissible: list[str] | None = None,
        max_tokens_override: int | None = None,
    ) -> tuple[str, int, int, int]:
        del admissible
        payload = self._build_payload_flex(messages, max_tokens_override=max_tokens_override)
        print("@CALL " + json.dumps(payload, ensure_ascii=True), flush=True)
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError("Stdio bridge closed unexpectedly on @CALL")
        code, data = json.loads(line)
        if code != 200:
            raise RuntimeError(f"Bridge HTTP {code}: {str(data)[:240]}")
        inp, out, reasoning = _extract_tokens(data)
        content = _extract_content(data)
        self._check_zero_empty(content, inp, out)
        return content, inp, out, reasoning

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


class FlexMockTransport(FlexTransport):
    """Deterministic 0-network mock handling ALFWorld actions, HyperSkill prompts, and embeddings."""

    def __init__(self, model_id: str = "mock-alfworld", embed_model: str = "mock-emb", dim: int = 32):
        super().__init__(model_id, embed_model, max_tokens=128, temperature=0.0, disable_thinking=False)
        self._step_counter = 0
        self._seq = 0
        self._dim = dim

    def reset_counters(self) -> None:
        super().reset_counters()
        self._step_counter = 0

    def complete_with_usage(
        self,
        messages: list[dict[str, str]],
        admissible: list[str] | None = None,
        max_tokens_override: int | None = None,
    ) -> tuple[str, int, int, int]:
        del max_tokens_override
        prompt = messages[-1]["content"] if messages else ""
        if "Decompose this task" in prompt:
            self._seq += 1
            content = json.dumps([
                {"name": f"locate_obj_{self._seq}", "description": "Check receptacles to locate the target object."},
                {"name": f"place_obj_{self._seq}", "description": "Pick up and move the target object to the destination."},
            ])
        elif "Extract as JSON" in prompt and "SUCCESSFUL" in prompt:
            self._seq += 1
            content = json.dumps({
                "skills": [{
                    "name": f"Mock Search Skill {self._seq}",
                    "content": "Search likely receptacles systematically before carrying items. Apply early when target location is unknown. Reduces wasted steps.",
                }],
                "knowledge_fragment": f"Systematic receptacle scanning succeeded in mock case {self._seq}.",
            })
        elif "Extract as JSON" in prompt and "FAILED" in prompt:
            self._seq += 1
            content = json.dumps({
                "mistakes": [{
                    "name": f"Mock Loop Mistake {self._seq}",
                    "content": "Repeating an invalid or fruitless command wastes episode steps. Happens when ignoring observations. Choose another admissible command instead.",
                }],
                "knowledge_fragment": f"Avoid repeating commands without state change (mock {self._seq}).",
            })
        elif "Consolidate them into ONE" in prompt:
            self._seq += 1
            content = json.dumps({
                "name": f"Consolidated Mock Pattern {self._seq}",
                "content": "Combined systematic search and observation checking pattern. Works across household tasks.",
            })
        else:
            self._step_counter += 1
            if admissible:
                ordered = sorted(admissible)
                cmd = ordered[self._step_counter % len(ordered)]
            else:
                cmd = "look"
            content = json.dumps({"command": cmd})
        inp = max(12, len(prompt) // 4)
        out = max(6, len(content) // 4)
        return content, inp, out, 0

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        rows = []
        for t in texts:
            seed = int(hashlib.md5(t.encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            rows.append(rng.standard_normal(self._dim).astype(np.float32))
        self.embed_calls += 1
        return _l2_normalize(np.asarray(rows, dtype=np.float32))


class OverheadModelAdapter:
    """Adapter exposing HyperSkillProvider's callable model(messages)->obj.content contract."""

    def __init__(self, transport: FlexTransport, overhead_max_tokens: int):
        self.transport = transport
        self.overhead_max_tokens = overhead_max_tokens
        self.reset_overhead()

    def reset_overhead(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.latency_s = 0.0

    def __call__(self, messages: list[dict[str, Any]]) -> Any:
        flat = _flatten_messages(messages)
        t0 = time.perf_counter()
        reply, inp, out, reasoning = self.transport.complete_with_usage(
            flat, max_tokens_override=self.overhead_max_tokens
        )
        self.latency_s += time.perf_counter() - t0
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.reasoning_tokens += reasoning
        return types.SimpleNamespace(content=reply)


class OnlineFlatStore:
    """Pruned-HyperSkill flat skill+mistake store (no subtasks, no HE gating, no kappa, no merge)."""

    def __init__(
        self,
        storage_dir: Path,
        embed_fn: Any,
        dedup_threshold: float = 0.90,
        top_k: int = 8,
    ):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.storage_dir / "flat_store.json"
        self.vecs_path = self.storage_dir / "flat_vecs.npz"
        self.embed_fn = embed_fn
        self.dedup_threshold = dedup_threshold
        self.top_k = top_k
        self.nodes: list[dict[str, Any]] = []
        self.node_ids: set[str] = set()
        self.vecs: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.episode_count = 0
        self.dedup_hits_total = 0
        self._load()

    def _load(self) -> None:
        if self.meta_path.is_file():
            payload = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.nodes = list(payload.get("nodes") or [])
            self.node_ids = {str(n["id"]) for n in self.nodes}
            self.episode_count = int(payload.get("episode_count") or 0)
            self.dedup_hits_total = int(payload.get("dedup_hits_total") or 0)
            if self.vecs_path.is_file():
                d = np.load(self.vecs_path, allow_pickle=False)
                self.vecs = np.asarray(d["vecs"], dtype=np.float32)
            elif self.nodes:
                raise RuntimeError(f"flat_store.json has {len(self.nodes)} nodes but flat_vecs.npz is missing")
            if self.nodes and self.vecs.shape[0] != len(self.nodes):
                raise RuntimeError(
                    f"Store desync: nodes={len(self.nodes)} vecs={self.vecs.shape[0]}"
                )

    def save(self) -> None:
        meta_tmp = self.meta_path.with_suffix(".json.tmp")
        meta_tmp.write_text(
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
        # Note: np.savez_compressed appends .npz if filename doesn't end with .npz
        vecs_tmp = self.storage_dir / "flat_vecs.tmp.npz"
        with vecs_tmp.open("wb") as f:
            np.savez_compressed(f, vecs=self.vecs.astype(np.float32))
            f.flush()
            os.fsync(f.fileno())
        vecs_tmp.replace(self.vecs_path)
        meta_tmp.replace(self.meta_path)

    def stats(self) -> dict[str, int]:
        n_sk = sum(1 for n in self.nodes if n["type"] == "skill")
        n_mk = sum(1 for n in self.nodes if n["type"] == "mistake")
        return {
            "store_skills": n_sk,
            "store_mistakes": n_mk,
            "store_subtasks": 0,
            "store_hyperedges": 0,
            "store_total": n_sk + n_mk,
        }

    def retrieve(self, qvec: np.ndarray, arm: str, task_id: str, task_idx: int) -> RetrievalResult:
        if not self.nodes or self.vecs.shape[0] == 0:
            return RetrievalResult(
                arm=arm,
                task_id=task_id,
                task_idx=task_idx,
                formatted_memory="",
                inject_mode="step0",
                debug={"reason": "empty_store", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None},
            )
        qn = _l2_normalize(qvec)
        sims = self.vecs @ qn
        k = min(self.top_k, len(self.nodes))
        order = np.argsort(-sims)[:k]
        chosen_sk: list[dict[str, Any]] = []
        chosen_mk: list[dict[str, Any]] = []
        chosen_vecs: list[np.ndarray] = []
        sk_meta: list[dict[str, Any]] = []
        mk_meta: list[dict[str, Any]] = []
        for idx in order:
            nd = self.nodes[int(idx)]
            sim_val = round(float(max(sims[int(idx)], 0.0)), 4)
            chosen_vecs.append(self.vecs[int(idx)])
            meta_row = {"id": nd["id"], "name": nd["name"], "sim": sim_val, "created_ep": nd["created_ep"]}
            if nd["type"] == "skill":
                chosen_sk.append(nd)
                sk_meta.append(meta_row)
            else:
                chosen_mk.append(nd)
                mk_meta.append(meta_row)
        formatted = _format_memory([], chosen_sk, chosen_mk)
        p_mean, p_ge70 = _pair_cos_stats(chosen_vecs)
        return RetrievalResult(
            arm=arm,
            task_id=task_id,
            task_idx=task_idx,
            formatted_memory=formatted,
            inject_mode="step0",
            debug={
                "top_k": self.top_k,
                "skills_meta": sk_meta,
                "mistakes_meta": mk_meta,
                "pair_cos_mean": p_mean,
                "pair_cos_ge70": p_ge70,
                "memory_chars": len(formatted),
            },
        )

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
        parts = [f"Task: {query}", ""]
        for i, ev in enumerate(action_events, 1):
            parts.append(f"Step {i} (alfworld.step): {ev['command']} -> {ev['observation']}")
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
                    full_text = ". ".join(eparts)
                    cands.append((ntype, nid, name, content, {"full_text": full_text, "meta": meta}))

            if cands:
                cand_vecs = _l2_normalize(self.embed_fn([c[4]["full_text"] for c in cands]))
                new_vecs_list: list[np.ndarray] = []
                # Track vectors by type including existing store + accepted in this episode
                existing_by_type: dict[str, list[np.ndarray]] = {"skill": [], "mistake": []}
                for i, nd in enumerate(self.nodes):
                    existing_by_type[nd["type"]].append(self.vecs[i])
                for (ntype, nid, name, content, extra), vec in zip(cands, cand_vecs):
                    same_type_vecs = existing_by_type[ntype]
                    if same_type_vecs and self.dedup_threshold > 0:
                        mat = np.stack(same_type_vecs, axis=0)
                        max_cos = float(np.max(mat @ vec))
                        if max_cos >= self.dedup_threshold:
                            dedup_hits += 1
                            continue
                    self.nodes.append({
                        "id": nid,
                        "name": name,
                        "content": content,
                        "type": ntype,
                        "created_ep": task_idx,
                        "source_task_id": task_id,
                        "source_correct": bool(is_correct),
                        "source_steps": int(step_count),
                        "metadata": extra["meta"],
                    })
                    self.node_ids.add(nid)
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
            **self.stats(),
        }


def make_flex_transport(args: argparse.Namespace) -> FlexTransport:
    if args.transport == "mock":
        return FlexMockTransport(model_id=args.model or "mock-alfworld", embed_model=args.embed_model)
    if args.transport == "stdio":
        if not args.model:
            raise ValueError("--model is required for stdio transport")
        return FlexStdioBridgeTransport(
            model_id=args.model,
            embed_model=args.embed_model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            disable_thinking=args.disable_thinking,
        )
    if args.transport == "direct":
        if not args.base_url or not args.model:
            raise ValueError("--base-url and --model are required for direct transport")
        return FlexDirectHTTPTransport(
            base_url=args.base_url,
            api_key=os.environ.get("COLAB_API_KEY", ""),
            model_id=args.model,
            embed_model=args.embed_model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            disable_thinking=args.disable_thinking,
        )
    raise ValueError(f"Unknown transport: {args.transport}")


def load_existing_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage-5 (v5) ALFWorld-134 online evolution arm")
    parser.add_argument("--worker", required=True, choices=tuple(V5_ALF_WORKERS.keys()))
    parser.add_argument("--task-set", default="full", choices=("full", "full134", "smoke4"))
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--transport", default="stdio", choices=("stdio", "direct", "mock"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--stop-after", type=int, default=0, help="Debug/test: stop after N episodes total")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--q3-cache", default=str(ALF_Q3_CACHE))
    parser.add_argument("--m12-query-cache", default=str(ALF_M12_QUERY_CACHE))
    args = parser.parse_args()

    arm = V5_ALF_WORKERS[args.worker][0]
    if args.repeats != 1:
        print(f"[{args.worker}] Note: online evolution forces repeats=1 (got {args.repeats})", flush=True)

    out_dir = Path("/root/ww/hyperskill_probes/runs") / args.run_tag / args.worker
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (out_dir / ".worker.lock").open("a")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    base_ret = CausalHyperSkillRetriever(run_dir=DEFAULT_RUN_DIR)
    canonical_tasks = base_ret.select_tasks("full134")
    if args.task_set == "smoke4":
        tasks = base_ret.select_tasks("smoke4")
    else:
        tasks = canonical_tasks

    arm_path = out_dir / f"{arm}__r1.jsonl"
    existing = load_existing_rows(arm_path)
    if [r["task_id"] for r in existing] != [t["task_id"] for t in tasks[: len(existing)]]:
        raise RuntimeError(f"Resume task order mismatch in {arm_path}")

    ep_max_steps = min(args.max_steps, 4) if args.transport == "mock" else args.max_steps
    transport = make_flex_transport(args)
    overhead = OverheadModelAdapter(transport, overhead_max_tokens=args.overhead_max_tokens)

    # Load query caches (aligned with canonical full134 task_idx)
    m12_q_texts: list[str] = []
    if Path(args.m12_query_cache).is_file():
        mq = np.load(args.m12_query_cache, allow_pickle=False)
        m12_q_texts = [str(x) for x in mq["texts"].tolist()]
    q3_q_vecs: np.ndarray | None = None
    if arm == "v5_alf_online_pruned_q3" and args.transport != "mock" and Path(args.q3_cache).is_file():
        qd = np.load(args.q3_cache, allow_pickle=False)
        q3_q_vecs = _l2_normalize(np.asarray(qd["q_vecs"], dtype=np.float32))

    # Initialize arm store
    hyper: HyperSkillProvider | None = None
    flat_store: OnlineFlatStore | None = None
    m12_model: Any = None
    if arm == "v5_alf_online_hs_full":
        storage_dir = out_dir / "hs_storage"
        ep_cnt_file = storage_dir / "episode_count.txt"
        stored_cnt = int(ep_cnt_file.read_text().strip()) if ep_cnt_file.is_file() else 0
        if stored_cnt != len(existing):
            raise RuntimeError(
                f"hs_full resume desync: episode_count.txt={stored_cnt} vs jsonl={len(existing)}"
            )
        cfg = get_memory_config(MemoryType.HYPERSKILL)
        cfg.update(
            storage_dir=str(storage_dir),
            embedding_model_cache=str(storage_dir / "embedding_cache"),
            model=overhead,
            k=5,
            maintenance_ratio=0.1,
            total_tasks=len(tasks),
            skill_semantic_dedup_threshold=0.90,
            domain="general",
        )
        hyper = HyperSkillProvider(config=cfg)
        if not hyper.initialize():
            raise RuntimeError("HyperSkillProvider failed to initialize")
        print(
            f"[{args.worker}] arm={arm} hs_init=OK tasks={len(tasks)} resume_from={len(existing)} "
            f"transport={args.transport} max_steps={ep_max_steps} actor_mt={args.max_tokens} ovh_mt={args.overhead_max_tokens}",
            flush=True,
        )
    elif arm == "v5_alf_online_pruned_m12":
        m12_model = load_embedding_model(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            cache_dir=str(out_dir / "embedding_cache"),
        )

        def _embed_m12(texts: list[str]) -> np.ndarray:
            arr = np.asarray(m12_model.encode(list(texts), show_progress_bar=False), dtype=np.float32)
            return _l2_normalize(arr)

        flat_store = OnlineFlatStore(
            out_dir / "flat_store", embed_fn=_embed_m12, dedup_threshold=0.90, top_k=args.top_k
        )
        if flat_store.episode_count != len(existing):
            raise RuntimeError(
                f"pm12 resume desync: store.episode_count={flat_store.episode_count} vs jsonl={len(existing)}"
            )
        print(
            f"[{args.worker}] arm={arm} m12_init=OK tasks={len(tasks)} resume_from={len(existing)} "
            f"top_k={args.top_k} transport={args.transport} max_steps={ep_max_steps} actor_mt={args.max_tokens} ovh_mt={args.overhead_max_tokens}",
            flush=True,
        )
    elif arm == "v5_alf_online_pruned_q3":
        flat_store = OnlineFlatStore(
            out_dir / "flat_store", embed_fn=transport.embed_texts, dedup_threshold=0.90, top_k=args.top_k
        )
        if flat_store.episode_count != len(existing):
            raise RuntimeError(
                f"pq3 resume desync: store.episode_count={flat_store.episode_count} vs jsonl={len(existing)}"
            )
        print(
            f"[{args.worker}] arm={arm} q3_cache_loaded={q3_q_vecs is not None} tasks={len(tasks)} "
            f"resume_from={len(existing)} top_k={args.top_k} transport={args.transport} "
            f"max_steps={ep_max_steps} actor_mt={args.max_tokens} ovh_mt={args.overhead_max_tokens}",
            flush=True,
        )

    limit = len(tasks) if args.stop_after <= 0 else min(len(tasks), args.stop_after)
    try:
        for pos in range(len(existing), limit):
            task_entry = tasks[pos]
            tid = task_entry["task_id"]
            tidx = int(task_entry["task_idx"])
            query = str(task_entry.get("instruction") or "").strip()
            overhead.reset_overhead()
            transport.reset_embed_counter()
            pair_cos_mean = pair_cos_ge70 = None
            q_cache_hit = False

            if arm == "v5_alf_online_hs_full":
                assert hyper is not None
                mem_resp = hyper.provide_memory(
                    MemoryRequest(query=query, context="", status=MemoryStatus.BEGIN)
                )
                mem_text = str(mem_resp.memories[0].content or "") if mem_resp.memories else ""
                pmeta = hyper.get_last_pipeline_meta() or {}
                ret_ids = list(getattr(hyper, "_retrieved_node_ids", []) or [])
                ret_vecs = []
                for nid in ret_ids:
                    v = hyper._graph.node_emb.get_vec(nid)
                    if v is not None:
                        ret_vecs.append(v)
                pair_cos_mean, pair_cos_ge70 = _pair_cos_stats(ret_vecs)
                retrieval = RetrievalResult(
                    arm=arm,
                    task_id=tid,
                    task_idx=tidx,
                    formatted_memory=mem_text,
                    inject_mode="step0",
                    debug={
                        "skills_meta": pmeta.get("retrieved_skills", []),
                        "mistakes_meta": pmeta.get("retrieved_mistakes", []),
                        "hyperedges_count": len(pmeta.get("retrieved_hyperedges", [])),
                        "initial_plan_len": len(pmeta.get("initial_plan", [])),
                        "pair_cos_mean": pair_cos_mean,
                        "pair_cos_ge70": pair_cos_ge70,
                        "memory_chars": len(mem_text),
                    },
                )
            else:
                assert flat_store is not None
                if not flat_store.nodes:
                    retrieval = RetrievalResult(
                        arm=arm,
                        task_id=tid,
                        task_idx=tidx,
                        formatted_memory="",
                        inject_mode="step0",
                        debug={"reason": "empty_store", "memory_chars": 0},
                    )
                elif arm == "v5_alf_online_pruned_m12":
                    assert m12_model is not None
                    qvec = _l2_normalize(np.asarray(m12_model.encode([query], show_progress_bar=False)[0], dtype=np.float32))
                    retrieval = flat_store.retrieve(qvec, arm, tid, tidx)
                    pair_cos_mean = retrieval.debug.get("pair_cos_mean")
                    pair_cos_ge70 = retrieval.debug.get("pair_cos_ge70")
                else:
                    if (
                        q3_q_vecs is not None
                        and tidx < len(m12_q_texts)
                        and m12_q_texts[tidx].strip() == query
                    ):
                        qvec = q3_q_vecs[tidx]
                        q_cache_hit = True
                    else:
                        qvec = transport.embed_texts([query])[0]
                    retrieval = flat_store.retrieve(qvec, arm, tid, tidx)
                    pair_cos_mean = retrieval.debug.get("pair_cos_mean")
                    pair_cos_ge70 = retrieval.debug.get("pair_cos_ge70")

            # Execute ALFWorld episode (pure actor counters inside run_probe_episode)
            row = run_probe_episode(task_entry, retrieval, transport, ep_max_steps, repeat_idx=1)
            row["benchmark"] = "alfworld"
            row["q_cache_hit"] = q_cache_hit

            # Online memory ingestion (after episode completion)
            if row["status"] == "error":
                raise RuntimeError(f"Episode error on {tid} (refusing to corrupt online store): {row['error']}")

            if arm == "v5_alf_online_hs_full":
                assert hyper is not None
                observations = [
                    {"type": "alfworld.step", "content": f"{ev['command']} -> {ev['observation']}"}
                    for ev in row["action_events"]
                ]
                ok, detail = hyper.take_in_memory(
                    TrajectoryData(
                        query=query,
                        trajectory=observations,
                        result={"correct": row["correct"], "score": row["score"]},
                        metadata={
                            "task_id": tid,
                            "is_correct": row["correct"],
                            "domain": "alfworld",
                            "step_count": row["steps"],
                        },
                    )
                )
                detail_s = str(detail or "")
                m = re.search(r"Added \d+ subtasks, (\d+) skills, (\d+) mistakes", detail_s)
                ext_sk = int(m.group(1)) if m else 0
                ext_mk = int(m.group(2)) if m else 0
                st = hyper._graph.stats()
                maint_s = detail_s.split("Maintenance:", 1)[1].strip() if "Maintenance:" in detail_s else ""
                ingest_meta = {
                    "extraction_ok": bool(ok and "LLM extraction failed" not in detail_s),
                    "extracted_skills": ext_sk,
                    "extracted_mistakes": ext_mk,
                    "dedup_hits": 0,
                    "maintenance_detail": maint_s,
                    "store_skills": int(st["skill_nodes"]),
                    "store_mistakes": int(st["mistake_nodes"]),
                    "store_subtasks": int(st["subtask_nodes"]),
                    "store_hyperedges": int(st["hyperedges"]),
                    "store_total": int(st["total_nodes"]),
                }
            else:
                assert flat_store is not None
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

            row.update(
                overhead_llm_calls=overhead.calls,
                overhead_input_tokens=overhead.input_tokens,
                overhead_output_tokens=overhead.output_tokens,
                overhead_reasoning_tokens=overhead.reasoning_tokens,
                overhead_latency_s=round(overhead.latency_s, 3),
                total_llm_calls=int(row["actor_llm_calls"]) + overhead.calls,
                total_tokens=int(row["actor_total_tokens"]) + overhead.input_tokens + overhead.output_tokens,
                pair_cos_mean=pair_cos_mean,
                pair_cos_ge70=pair_cos_ge70,
                embed_calls=transport.embed_calls,
                **ingest_meta,
            )
            append_jsonl(arm_path, row)
            if (pos + 1) == limit or (pos + 1) % 10 == 0 or pos == 0:
                print(
                    f"[{args.worker}] {pos+1}/{len(tasks)} {tid} ok={row['correct']} "
                    f"steps={row['steps']} ext_ok={row['extraction_ok']} "
                    f"store=sk{row['store_skills']}/mk{row['store_mistakes']}/st{row['store_subtasks']}/he{row['store_hyperedges']} "
                    f"ovh={row['overhead_llm_calls']}c/{row['overhead_output_tokens']}out",
                    flush=True,
                )
    finally:
        if isinstance(transport, FlexDirectHTTPTransport):
            transport.close()
        lock_file.close()
    print(f"[{args.worker}] DONE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
