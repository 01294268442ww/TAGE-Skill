#!/usr/bin/env python3
"""Parallel 4-probe HyperSkill diagnostic launcher for Colab-hosted OpenAI-compatible endpoints.

Supports:
  - --dry-run: executes all 4 probes in parallel over SSH using --transport mock (0 API calls)
  - --transport auto: probes GET /v1/models from 10.22.81.253 (5s timeout); if reachable, runs
    4 parallel direct processes on the server; otherwise automatically falls back to Mac HTTPS
    SSH stdio bridge forwarding all 4 probes concurrently (zero open ports on server).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import getpass
import gzip
import http.client
import json
import os
import shlex
import ssl
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

from appworld_c8 import AW_MAX_TOKENS, C8_MOCK_TASKS, C8_SPLITS, C8_WORKERS, threshold

SERVER = "10.22.81.253"
REMOTE_PYTHON = "/root/ww/skillos/env/bin/python"
REMOTE_PYTHON_APPWORLD = "/root/ww/envs/appworld_env/bin/python"
REMOTE_PYTHON_TAU2 = "/root/ww/envs/tau2_env/bin/python"
REMOTE_APPWORLD_ROOT = "/root/ww/appworld_data"
REMOTE_TAU2_DATA_DIR = "/root/ww/tau2-bench/data"
REMOTE_SCRIPT = "/root/ww/hyperskill_probes/run_probe.py"
REMOTE_SCRIPT_V3 = "/root/ww/hyperskill_probes/run_v3.py"
REMOTE_SCRIPT_V4 = "/root/ww/hyperskill_probes/run_v4_ws.py"
REMOTE_SCRIPT_V5_WS = "/root/ww/hyperskill_probes/run_v5_ws.py"
REMOTE_SCRIPT_V5_ALF = "/root/ww/hyperskill_probes/run_v5_alf_online.py"
REMOTE_SCRIPT_V6_PROBE = "/root/ww/hyperskill_probes/probe_v6_tage_offline.py"
REMOTE_SCRIPT_V6_ALF = "/root/ww/hyperskill_probes/run_v6_tage_alf.py"
REMOTE_SCRIPT_V6_P1_ALF = "/root/ww/hyperskill_probes/run_v6_p1_alf.py"
REMOTE_SCRIPT_V6_P2_WS = "/root/ww/hyperskill_probes/run_v6_p2_ws.py"
REMOTE_SCRIPT_V6_P2_EXP3B = "/root/ww/hyperskill_probes/run_v6_p2_exp3b.py"
REMOTE_SCRIPT_P01_AUDIT = "/root/ww/hyperskill_probes/run_p01_alf_audit_rewrite.py"
REMOTE_SCRIPT_P01_EVAL = "/root/ww/hyperskill_probes/run_p01_alf_eval.py"
REMOTE_SCRIPT_P02_AUDIT = "/root/ww/hyperskill_probes/run_p02_aw_audit_maps.py"
REMOTE_SCRIPT_P02_EVAL = "/root/ww/hyperskill_probes/run_p02_aw_eval.py"
REMOTE_SCRIPT_P11_PREP = "/root/ww/hyperskill_probes/build_p11_alf_interventions.py"
REMOTE_SCRIPT_P11_EVAL = "/root/ww/hyperskill_probes/run_p11_alf_eval.py"
REMOTE_SCRIPT_P13_AUDIT = "/root/ww/hyperskill_probes/run_p13_alf_audit.py"
REMOTE_SCRIPT_RB2X2 = "/root/ww/hyperskill_probes/run_rb2x2_alf_exp3b.py"
REMOTE_SCRIPT_V6_WS = "/root/ww/hyperskill_probes/run_v6_tage_ws.py"
REMOTE_SCRIPT_V7_AW = "/root/ww/hyperskill_probes/run_v7_appworld.py"
REMOTE_RETRIEVER_V3 = "/root/ww/hyperskill_probes/v3_retriever.py"
REMOTE_Q3_CACHE = "/root/ww/hyperskill_probes/cache/alfworld_q3_emb4b.npz"
REMOTE_WS_Q3_CACHE = "/root/ww/hyperskill_probes/cache/webshop_q3_emb4b.npz"
REMOTE_SUMMARY = "/root/ww/hyperskill_probes/summarize_probes.py"
REMOTE_SUMMARY_V2 = "/root/ww/hyperskill_probes/summarize_v2.py"
REMOTE_SUMMARY_V3 = "/root/ww/hyperskill_probes/summarize_v3.py"
REMOTE_SUMMARY_V4 = "/root/ww/hyperskill_probes/summarize_v4.py"
REMOTE_SUMMARY_V5 = "/root/ww/hyperskill_probes/summarize_v5.py"
REMOTE_SUMMARY_V6 = "/root/ww/hyperskill_probes/summarize_v6.py"
REMOTE_SUMMARY_V6_ABLATION = "/root/ww/hyperskill_probes/summarize_v6_ablation.py"
REMOTE_SUMMARY_V6_P1_ALF = "/root/ww/hyperskill_probes/summarize_v6_p1_alf.py"
REMOTE_SUMMARY_V6_P2_WS = "/root/ww/hyperskill_probes/summarize_v6_p2_ws.py"
REMOTE_SUMMARY_V6_P2_EXP3B = "/root/ww/hyperskill_probes/summarize_v6_p2_exp3b.py"
REMOTE_SUMMARY_P01 = "/root/ww/hyperskill_probes/analyze_p01_alf.py"
REMOTE_SUMMARY_P02 = "/root/ww/hyperskill_probes/analyze_p02_aw.py"
REMOTE_SUMMARY_P11 = "/root/ww/hyperskill_probes/analyze_p11_alf.py"
REMOTE_SUMMARY_P13 = "/root/ww/hyperskill_probes/analyze_p13_alf.py"
REMOTE_SUMMARY_RB2X2 = "/root/ww/hyperskill_probes/analyze_rb2x2_alf_exp3b.py"
REMOTE_SUMMARY_V7_AW = "/root/ww/hyperskill_probes/summarize_v7_appworld.py"
REMOTE_SUMMARY_C8 = "/root/ww/hyperskill_probes/summarize_v7_c8.py"
FROZEN_AW = "/root/ww/hyperskill_probes/run_v7_frozen_dev.py"
FROZEN_BASELINES_AW = "/root/ww/hyperskill_probes/run_v7_frozen_baselines.py"
FROZEN_TEST_AW = "/root/ww/hyperskill_probes/run_v7_frozen_test.py"
FROZEN_CHALLENGE_AW = "/root/ww/hyperskill_probes/run_v7_frozen_challenge.py"
EXP3A_AW = "/root/ww/hyperskill_probes/run_v7_exp3a_pruning.py"
EXT_AW = "/root/ww/hyperskill_probes/run_v7_external_baselines.py"
REMOTE_SCRIPT_V8_TAU2 = "/root/ww/hyperskill_probes/run_v8_tau2.py"
AW_SUITES = (
    "v7_appworld",
    "v7_aw_c8",
    "v7_aw_c8_frozen",
    "v7_aw_frozen_baselines",
    "v7_aw_frozen_test",
    "v7_aw_frozen_challenge",
    "v7_aw_exp3a_mb",
    "v7_aw_exp3a_np",
    "v7_aw_exp3a",
    "v7_aw_external",
)
TAU2_SUITES = ("v8_tau2", "v8_tau2_5w", "v8_tau2_tage2w")
V6_P1_ALF_SUITES = ("v6_p1_alf_ab", "v6_p1_alf_ext", "v6_p1_alf_seed2", "v6_p1_alf_seed3")
V6_P2_WS_SUITES = ("v6_p2_ws",)
V6_P2_EXP3B_SUITES = ("v6_p2_exp3b",)
P01_SUITES = ("p01_alf_audit", "p01_alf_smoke", "p01_alf_eval")
P02_SUITES = ("p02_aw_audit", "p02_aw_smoke", "p02_aw_eval")
P11_SUITES = ("p11_alf_prep", "p11_alf_smoke", "p11_alf_eval")
P13_SUITES = ("p13_alf_offline", "p13_alf_smoke", "p13_alf_probe")
RB2X2_SUITES = ("rb2x2_alf_exp3b",)
BRIDGE_HTTP_SEM = threading.Semaphore(12)
SUITE_PROBES = {
    "v1": ("probe1", "probe2", "probe3", "probe4"),
    "v2": ("v2_g1", "v2_g2", "v2_g3", "v2_g4"),
    "v3": ("v3_w1", "v3_w2", "v3_w3", "v3_w4", "v3_w5"),
    "v4": ("v4_w1", "v4_w2", "v4_w3"),
    "v5": (
        "v5_ws_w1",
        "v5_ws_w2",
        "v5_ws_w3",
        "v5_ws_w4",
        "v5_ws_w5",
        "v5_alf_hs",
        "v5_alf_pm12",
        "v5_alf_pq3",
    ),
    "v6_probe": (
        "v6_s1_alf0", "v6_s1_alf1", "v6_s1_alf2", "v6_s1_alf3", "v6_s1_alf4", "v6_s1_alf5",
        "v6_s1_ws0", "v6_s1_ws1", "v6_s1_ws2", "v6_s1_ws3",
    ),
    "v6": ("v6_alf_tage", "v6_alf_openloop", "v6_ws_q3_r1", "v6_ws_q3_r2", "v6_ws_m12_r1", "v6_ws_m12_r2"),
    "v6_ablation": ("v6_alf_ab_no_c8", "v6_alf_ab_no_idle", "v6_alf_ab_mode_b"),
    "v6_p1_alf_ab": ("v6_alf_ab_no_margin", "v6_alf_ab_no_asym", "v6_alf_ab_global_decay", "v6_alf_ab_no_cap"),
    "v6_p1_alf_ext": ("v6_alf_ext_react", "v6_alf_ext_rb", "v6_alf_ext_admem"),
    "v6_p1_alf_seed2": ("v6_alf_s2_react", "v6_alf_s2_pq3", "v6_alf_s2_openloop", "v6_alf_s2_tage", "v6_alf_s2_mode_b", "v6_alf_s2_rb", "v6_alf_s2_admem"),
    "v6_p1_alf_seed3": ("v6_alf_s3_react", "v6_alf_s3_pq3", "v6_alf_s3_openloop", "v6_alf_s3_tage", "v6_alf_s3_mode_b"),
    "v6_p2_ws": ("v6_ws_p2_react", "v6_ws_p2_pq3", "v6_ws_p2_openloop", "v6_ws_p2_mode_b", "v6_ws_p2_rb", "v6_ws_p2_admem"),
    "v6_p2_exp3b": ("exp3b_react", "exp3b_pq3", "exp3b_openloop", "exp3b_admem", "exp3b_tage", "exp3b_mode_b"),
    "p01_alf_audit": ("p01_audit",),
    "p01_alf_smoke": ("p01_g0_verify", "p01_g1_placebo", "p01_g2_evidence"),
    "p01_alf_eval": ("p01_g1_placebo", "p01_g2_evidence"),
    "p02_aw_audit": ("p02_audit",),
    "p02_aw_smoke": ("p02_g0_verify", "p02_g1_executable", "p02_g2_verification"),
    "p02_aw_eval": ("p02_g1_executable", "p02_g2_verification"),
    "p11_alf_prep": ("p11_prep",),
    "p11_alf_smoke": ("p11_eval",),
    "p11_alf_eval": ("p11_eval",),
    "p13_alf_offline": ("p13_audit",),
    "p13_alf_smoke": ("p13_audit",),
    "p13_alf_probe": ("p13_audit",),
    "rb2x2_alf_exp3b": ("rb2x2_g0_orig", "rb2x2_g1_write", "rb2x2_g2_gov", "rb2x2_g3_full"),
    "v7_aw_c8": tuple(C8_WORKERS),
    "v7_aw_c8_frozen": tuple(C8_WORKERS),
    "v7_aw_frozen_baselines": ("v7_aw_fb_base", "v7_aw_fb_noprune", "v7_aw_fb_openloop", "v7_aw_fb_mode_b"),
    "v7_aw_frozen_test": ("v7_aw_ft_base", "v7_aw_ft_noprune", "v7_aw_ft_openloop", "v7_aw_ft_mode_a", "v7_aw_ft_mode_b"),
    "v7_aw_frozen_challenge": ("v7_aw_fc_base", "v7_aw_fc_noprune", "v7_aw_fc_openloop", "v7_aw_fc_mode_a", "v7_aw_fc_mode_b"),
    "v7_aw_exp3a_mb": ("exp3a_mb_keepall", "exp3a_mb_rand_s42", "exp3a_mb_rand_s43", "exp3a_mb_rand_s44", "exp3a_mb_inverted"),
    "v7_aw_exp3a_np": ("exp3a_np_rand_s42", "exp3a_np_rand_s43", "exp3a_np_rand_s44"),
    "v7_aw_exp3a": (
        "exp3a_mb_keepall", "exp3a_mb_rand_s42", "exp3a_mb_rand_s43", "exp3a_mb_rand_s44", "exp3a_mb_inverted",
        "exp3a_np_rand_s42", "exp3a_np_rand_s43", "exp3a_np_rand_s44",
    ),
    "v7_aw_external": ("v7_aw_ext_ace", "v7_aw_ext_rb"),
    "v7_appworld": ("v7_aw_base", "v7_aw_openloop", "v7_aw_tage", "v7_aw_mode_b"),
    "v8_tau2": ("v8_t2_base", "v8_t2_openloop", "v8_t2_tage", "v8_t2_mode_b"),
    "v8_tau2_5w": ("v8_t2_base", "v8_t2_noprune", "v8_t2_openloop", "v8_t2_tage", "v8_t2_mode_b"),
    "v8_tau2_tage2w": ("v8_t2_tage", "v8_t2_mode_b"),
}


def normalize_base_url(raw: str) -> str:
    url = raw.strip().rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    return url


def _http_request(
    base_url: str,
    api_key: str,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any]]:
    parsed = urlparse(base_url)
    host = parsed.hostname
    if not host:
        raise ValueError(f"Invalid base_url: {base_url}")
    port = parsed.port
    prefix = parsed.path.rstrip("/")
    full_path = prefix + path
    headers = {"Content-Type": "application/json", "Accept-Encoding": "gzip"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload_bytes = json.dumps(body).encode("utf-8") if body is not None else None
    if parsed.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, port or 443, timeout=timeout, context=ssl.create_default_context()
        )
    elif parsed.scheme == "http":
        conn = http.client.HTTPConnection(host, port or 80, timeout=timeout)
    else:
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")
    try:
        conn.request(method, full_path, body=payload_bytes, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        if raw and (resp.getheader("Content-Encoding") or "").lower() == "gzip":
            raw = gzip.decompress(raw)
        try:
            data = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
        except json.JSONDecodeError:
            data = {"raw_text": raw.decode("utf-8", errors="replace")[:300]}
        return resp.status, data
    finally:
        conn.close()


def detect_model_local(base_url: str, api_key: str) -> str:
    status, data = _http_request(base_url, api_key, "GET", "/models", timeout=20.0)
    if status != 200:
        raise RuntimeError(f"Failed GET /models from Mac: HTTP {status} {data}")
    models = [m.get("id") for m in (data.get("data") or []) if m.get("id")]
    if not models:
        raise RuntimeError(f"No models returned by {base_url}/models: {data}")
    return str(models[0])


def server_can_reach(base_url: str, api_key: str) -> bool:
    code = (
        "import httpx, os, sys\n"
        "url = sys.argv[1]\n"
        "key = os.environ.get('COLAB_API_KEY', '')\n"
        "h = {'Authorization': f'Bearer {key}'} if key else {}\n"
        "r = httpx.get(url.rstrip('/') + '/models', headers=h, timeout=5.0)\n"
        "print(r.status_code)\n"
        "assert r.status_code == 200\n"
    )
    env_prefix = f"COLAB_API_KEY={shlex.quote(api_key)} " if api_key else ""
    cmd = f"{env_prefix}{shlex.quote(REMOTE_PYTHON)} -c {shlex.quote(code)} {shlex.quote(base_url)}"
    res = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", SERVER, cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=15,
    )
    return res.returncode == 0


def _embed_batches(base_url: str, api_key: str, embed_model: str, texts: list[str], batch_size: int = 64) -> list[list[float]]:
    all_vecs: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        status, data = -1, {}
        for attempt in range(4):
            try:
                status, data = _http_request(
                    base_url,
                    api_key,
                    "POST",
                    "/embeddings",
                    body={"model": embed_model, "input": chunk},
                    timeout=180.0,
                )
                if status == 200 or status in (400, 401, 403, 404) or attempt == 3:
                    break
                time.sleep(1.5 * (2 ** attempt))
            except Exception as exc:
                data = {"error": f"{type(exc).__name__}: {exc}"}
                if attempt == 3:
                    status = 502
                else:
                    time.sleep(1.5 * (2 ** attempt))
        if status != 200:
            raise RuntimeError(f"POST /embeddings failed: HTTP {status} {str(data)[:300]}")
        items = sorted(data.get("data") or [], key=lambda x: int(x.get("index", 0)))
        if len(items) != len(chunk):
            raise RuntimeError(f"Embedding batch size mismatch: expected {len(chunk)}, got {len(items)}")
        all_vecs.extend(it["embedding"] for it in items)
    return all_vecs


def prepare_q3_embeddings(base_url: str, api_key: str, embed_model: str) -> None:
    chk = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", SERVER, f"test -f {shlex.quote(REMOTE_Q3_CACHE)} && echo EXISTS || echo MISSING"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=15,
    )
    if chk.returncode == 0 and "EXISTS" in chk.stdout:
        print(f"Q3 embedding cache already exists on server: {REMOTE_Q3_CACHE}", flush=True)
        return

    print(f"Building Qwen3-Embedding cache ({embed_model}) via {base_url}/embeddings ...", flush=True)
    dump_cmd = f"{shlex.quote(REMOTE_PYTHON)} {shlex.quote(REMOTE_RETRIEVER_V3)} --dump-q3-texts"
    dumped = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", SERVER, dump_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )
    if dumped.returncode != 0:
        raise RuntimeError(f"Failed --dump-q3-texts: {dumped.stderr[:400]}")
    manifest = json.loads(dumped.stdout)
    he_ids = manifest["he_ids"]
    nd_ids = manifest["nd_ids"]
    he_texts = manifest["he_texts"]
    nd_texts = manifest["nd_texts"]
    q_texts = manifest["q_texts"]
    t0 = time.perf_counter()
    he_vecs = _embed_batches(base_url, api_key, embed_model, he_texts)
    nd_vecs = _embed_batches(base_url, api_key, embed_model, nd_texts)
    q_vecs = _embed_batches(base_url, api_key, embed_model, q_texts)
    dim = len(he_vecs[0]) if he_vecs else 0
    print(
        f"Embedded he={len(he_vecs)} nd={len(nd_vecs)} q={len(q_vecs)} dim={dim} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    save_code = (
        "import json, sys, numpy as np\n"
        "from pathlib import Path\n"
        "payload = json.loads(sys.stdin.read())\n"
        "out = Path(sys.argv[1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "def norm(x):\n"
        "    a = np.asarray(x, dtype=np.float32)\n"
        "    n = np.linalg.norm(a, axis=1, keepdims=True)\n"
        "    return a / np.where(n > 1e-12, n, 1.0)\n"
        "np.savez_compressed(\n"
        "    out,\n"
        "    he_ids=np.asarray(payload['he_ids'], dtype=str),\n"
        "    he_vecs=norm(payload['he_vecs']),\n"
        "    nd_ids=np.asarray(payload['nd_ids'], dtype=str),\n"
        "    nd_vecs=norm(payload['nd_vecs']),\n"
        "    q_vecs=norm(payload['q_vecs']),\n"
        ")\n"
        "print('SAVED', out)\n"
    )
    save_cmd = f"{shlex.quote(REMOTE_PYTHON)} -c {shlex.quote(save_code)} {shlex.quote(REMOTE_Q3_CACHE)}"
    payload_str = json.dumps(
        {"he_ids": he_ids, "he_vecs": he_vecs, "nd_ids": nd_ids, "nd_vecs": nd_vecs, "q_vecs": q_vecs}
    )
    res = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", SERVER, save_cmd],
        input=payload_str,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed saving q3 cache: {res.stderr[:400]}")
    print(res.stdout.strip(), flush=True)


def prepare_ws_q3_embeddings(base_url: str, api_key: str, embed_model: str) -> None:
    chk = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", SERVER, f"test -f {shlex.quote(REMOTE_WS_Q3_CACHE)} && echo EXISTS || echo MISSING"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=15,
    )
    if chk.returncode == 0 and "EXISTS" in chk.stdout:
        print(f"WebShop Q3 embedding cache already exists on server: {REMOTE_WS_Q3_CACHE}", flush=True)
        return

    print(f"Building WebShop Qwen3-Embedding cache ({embed_model}) via {base_url}/embeddings ...", flush=True)
    dump_cmd = f"{shlex.quote(REMOTE_PYTHON)} {shlex.quote(REMOTE_SCRIPT_V4)} --dump-ws-q3-texts"
    dumped = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", SERVER, dump_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )
    if dumped.returncode != 0:
        raise RuntimeError(f"Failed --dump-ws-q3-texts: {dumped.stderr[:400]}")
    manifest = json.loads(dumped.stdout)
    nd_ids = manifest["nd_ids"]
    nd_texts = manifest["nd_texts"]
    q_texts = manifest["q_texts"]
    t0 = time.perf_counter()
    nd_vecs = _embed_batches(base_url, api_key, embed_model, nd_texts)
    q_vecs = _embed_batches(base_url, api_key, embed_model, q_texts)
    dim = len(nd_vecs[0]) if nd_vecs else 0
    print(
        f"Embedded WebShop nd={len(nd_vecs)} q={len(q_vecs)} dim={dim} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    save_code = (
        "import json, sys, numpy as np\n"
        "from pathlib import Path\n"
        "payload = json.loads(sys.stdin.read())\n"
        "out = Path(sys.argv[1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "def norm(x):\n"
        "    a = np.asarray(x, dtype=np.float32)\n"
        "    n = np.linalg.norm(a, axis=1, keepdims=True)\n"
        "    return a / np.where(n > 1e-12, n, 1.0)\n"
        "np.savez_compressed(\n"
        "    out,\n"
        "    nd_ids=np.asarray(payload['nd_ids'], dtype=str),\n"
        "    nd_vecs=norm(payload['nd_vecs']),\n"
        "    q_vecs=norm(payload['q_vecs']),\n"
        ")\n"
        "print('SAVED', out)\n"
    )
    save_cmd = f"{shlex.quote(REMOTE_PYTHON)} -c {shlex.quote(save_code)} {shlex.quote(REMOTE_WS_Q3_CACHE)}"
    res = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", SERVER, save_cmd],
        input=json.dumps({"nd_ids": nd_ids, "nd_vecs": nd_vecs, "q_vecs": q_vecs}),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed saving WebShop q3 cache: {res.stderr[:400]}")
    print(res.stdout.strip(), flush=True)


def _worker_cmd_parts(
    probe: str,
    args: argparse.Namespace,
    model_id: str,
    transport: str,
) -> list[str]:
    if args.suite == "v6_probe":
        if probe.startswith("v6_s1_alf"):
            shard_args = ["--bench", "alfworld", "--shard-idx", probe.replace("v6_s1_alf", ""), "--num-shards", "6"]
        elif probe.startswith("v6_s1_ws"):
            shard_args = ["--bench", "webshop", "--shard-idx", probe.replace("v6_s1_ws", ""), "--num-shards", "4"]
        else:
            shard_args = ["--bench", "both", "--shard-idx", "0", "--num-shards", "1"]
        return [
            REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_V6_PROBE,
            "--worker", probe,
            "--task-set", args.task_set,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-tokens", str(args.max_tokens),
            "--temperature", str(args.temperature),
            "--tage-mode", args.tage_mode,
            *shard_args,
        ]
    if args.suite in TAU2_SUITES:
        c8_extra = ["--c8-diff-threshold", str(args.c8_diff_threshold)] if args.c8_diff_threshold is not None else []
        return [
            REMOTE_PYTHON_TAU2, "-Bu", REMOTE_SCRIPT_V8_TAU2,
            "--worker", probe,
            "--domain", args.tau2_domain,
            "--split", args.tau2_split,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-steps", str(args.tau2_max_steps),
            "--max-tokens", str(args.tau2_max_tokens),
            "--overhead-max-tokens", str(args.overhead_max_tokens),
            "--temperature", str(args.temperature),
            *c8_extra,
        ]
    if args.suite in AW_SUITES:
        if args.suite == "v7_aw_frozen_challenge":
            return [
                REMOTE_PYTHON_APPWORLD, "-Bu", FROZEN_CHALLENGE_AW,
                "--worker", probe,
                "--split", "test_challenge",
                "--run-tag", args.run_tag,
                "--transport", transport,
                "--model", model_id,
                "--embed-model", args.embed_model,
                "--max-steps", str(args.aw_max_steps),
                "--max-tokens", str(args.aw_max_tokens),
                "--overhead-max-tokens", str(args.overhead_max_tokens),
                "--temperature", str(args.temperature),
                "--repeats", "1",
            ]
        if args.suite in ("v7_aw_exp3a_mb", "v7_aw_exp3a_np", "v7_aw_exp3a"):
            return [
                REMOTE_PYTHON_APPWORLD, "-Bu", EXP3A_AW,
                "--worker", probe,
                "--split", args.split,
                "--run-tag", args.run_tag,
                "--transport", transport,
                "--model", model_id,
                "--embed-model", args.embed_model,
                "--max-steps", str(args.aw_max_steps),
                "--max-tokens", str(args.aw_max_tokens),
                "--overhead-max-tokens", str(args.overhead_max_tokens),
                "--temperature", str(args.temperature),
                "--repeats", "1",
            ]
        if args.suite == "v7_aw_external":
            ext_extra = ["--src-run-tag", args.src_run_tag] if args.src_run_tag else []
            return [
                REMOTE_PYTHON_APPWORLD, "-Bu", EXT_AW,
                "--worker", probe,
                "--split", args.split,
                "--phase", args.phase,
                "--run-tag", args.run_tag,
                "--transport", transport,
                "--model", model_id,
                "--embed-model", args.embed_model,
                "--max-steps", str(args.aw_max_steps),
                "--max-tokens", str(args.aw_max_tokens),
                "--overhead-max-tokens", str(args.overhead_max_tokens),
                "--temperature", str(args.temperature),
                "--repeats", "1",
                *ext_extra,
            ]
        if args.suite == "v7_aw_frozen_test":
            return [
                REMOTE_PYTHON_APPWORLD, "-Bu", FROZEN_TEST_AW,
                "--worker", probe,
                "--split", "test_normal",
                "--run-tag", args.run_tag,
                "--transport", transport,
                "--model", model_id,
                "--embed-model", args.embed_model,
                "--max-steps", str(args.aw_max_steps),
                "--max-tokens", str(args.aw_max_tokens),
                "--overhead-max-tokens", str(args.overhead_max_tokens),
                "--temperature", str(args.temperature),
                "--repeats", "1",
            ]
        if args.suite == "v7_aw_frozen_baselines":
            return [
                REMOTE_PYTHON_APPWORLD, "-Bu", FROZEN_BASELINES_AW,
                "--worker", probe,
                "--split", args.split,
                "--run-tag", args.run_tag,
                "--transport", transport,
                "--model", model_id,
                "--embed-model", args.embed_model,
                "--max-steps", str(args.aw_max_steps),
                "--max-tokens", str(args.aw_max_tokens),
                "--overhead-max-tokens", str(args.overhead_max_tokens),
                "--temperature", str(args.temperature),
                "--repeats", "1",
            ]
        extra = []
        if args.suite in ("v7_aw_c8", "v7_aw_c8_frozen"):
            extra = ["--c8-diff-threshold", str(C8_WORKERS[probe])]
            if transport == "mock" and args.split == "dev" and args.suite == "v7_aw_c8":
                extra += ["--stop-after", str(C8_MOCK_TASKS)]
        elif probe in ("v7_aw_tage", "v7_aw_mode_b") and args.c8_diff_threshold is not None:
            extra = ["--c8-diff-threshold", str(args.c8_diff_threshold)]
        return [
            REMOTE_PYTHON_APPWORLD, "-Bu", FROZEN_AW if args.suite == "v7_aw_c8_frozen" else REMOTE_SCRIPT_V7_AW,
            "--worker", probe,
            "--split", args.split,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-steps", str(args.aw_max_steps),
            "--max-tokens", str(args.aw_max_tokens),
            "--overhead-max-tokens", str(args.overhead_max_tokens),
            "--temperature", str(args.temperature),
            "--repeats", "1",
            "--tage-mode", args.tage_mode,
            *extra,
        ]
    if args.suite == "p01_alf_audit":
        return [
            REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_P01_AUDIT,
            "--worker", probe,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--overhead-max-tokens", str(args.overhead_max_tokens),
            "--temperature", str(args.temperature),
        ]
    if args.suite in ("p01_alf_smoke", "p01_alf_eval"):
        smoke_extra = ["--limit-tasks", "4", "--smoke-heat-first"] if args.suite == "p01_alf_smoke" else []
        return [
            REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_P01_EVAL,
            "--worker", probe,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-steps", "30",
            "--max-tokens", str(args.max_tokens),
            "--temperature", str(args.temperature),
            *smoke_extra,
        ]
    if args.suite == "p02_aw_audit":
        mech_extra = ["--only-mechanism", args.p02_only_mechanism] if args.p02_only_mechanism != "both" else []
        return [
            REMOTE_PYTHON_APPWORLD, "-Bu", REMOTE_SCRIPT_P02_AUDIT,
            "--worker", probe,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--overhead-max-tokens", str(args.overhead_max_tokens),
            "--temperature", str(args.temperature),
            *mech_extra,
        ]
    if args.suite in ("p02_aw_smoke", "p02_aw_eval"):
        smoke_extra = ["--smoke-tasks", "4"] if args.suite == "p02_aw_smoke" else []
        return [
            REMOTE_PYTHON_APPWORLD, "-Bu", REMOTE_SCRIPT_P02_EVAL,
            "--worker", probe,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-steps", str(args.aw_max_steps),
            "--max-tokens", str(args.aw_max_tokens),
            "--temperature", str(args.temperature),
            *smoke_extra,
        ]
    if args.suite == "p11_alf_prep":
        return [
            REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_P11_PREP,
            "--worker", probe,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-steps", "30",
            "--max-tokens", str(args.max_tokens),
            "--temperature", str(args.temperature),
            "--repeats", "4",
        ]
    if args.suite in ("p11_alf_smoke", "p11_alf_eval"):
        smoke_extra = ["--smoke"] if args.suite == "p11_alf_smoke" else ["--repeats", "4"]
        return [
            REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_P11_EVAL,
            "--worker", probe,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-steps", "30",
            "--max-tokens", str(args.max_tokens),
            "--temperature", str(args.temperature),
            *smoke_extra,
        ]
    if args.suite in RB2X2_SUITES:
        return [
            REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_RB2X2,
            "--worker", probe,
            "--task-set", args.task_set,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-steps", "30",
            "--max-tokens", str(args.max_tokens),
            "--overhead-max-tokens", str(args.overhead_max_tokens),
            "--temperature", str(args.temperature),
            "--eval-stages", args.eval_stages,
        ]
    if args.suite in P13_SUITES:
        mode_str = "offline" if args.suite == "p13_alf_offline" else ("smoke" if args.suite == "p13_alf_smoke" else "probe")
        return [
            REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_P13_AUDIT,
            "--worker", probe,
            "--mode", mode_str,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-tokens", "96",
            "--temperature", str(args.temperature),
        ]
    if args.suite in V6_P2_WS_SUITES:
        return [
            REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_V6_P2_WS,
            "--worker", probe,
            "--task-set", args.task_set,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-steps", "15",
            "--max-tokens", str(args.ws_max_tokens),
            "--overhead-max-tokens", str(args.overhead_max_tokens),
            "--temperature", str(args.temperature),
            "--repeats", str(args.repeats),
            "--tage-mode", args.tage_mode,
        ]
    if args.suite in V6_P2_EXP3B_SUITES:
        return [
            REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_V6_P2_EXP3B,
            "--worker", probe,
            "--task-set", args.task_set,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-steps", "30",
            "--max-tokens", str(args.max_tokens),
            "--overhead-max-tokens", str(args.overhead_max_tokens),
            "--temperature", str(args.temperature),
            "--tage-mode", args.tage_mode,
        ]
    if args.suite in V6_P1_ALF_SUITES:
        return [
            REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_V6_P1_ALF,
            "--worker", probe,
            "--task-set", args.task_set,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-steps", "30",
            "--max-tokens", str(args.max_tokens),
            "--overhead-max-tokens", str(args.overhead_max_tokens),
            "--temperature", str(args.temperature),
            "--repeats", "1",
            "--tage-mode", args.tage_mode,
        ]
    if args.suite in ("v6", "v6_ablation"):
        if probe.startswith("v6_alf_"):
            return [
                REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_V6_ALF,
                "--worker", probe,
                "--task-set", args.task_set,
                "--run-tag", args.run_tag,
                "--transport", transport,
                "--model", model_id,
                "--embed-model", args.embed_model,
                "--max-steps", "30",
                "--max-tokens", str(args.max_tokens),
                "--overhead-max-tokens", str(args.overhead_max_tokens),
                "--temperature", str(args.temperature),
                "--repeats", "1",
                "--tage-mode", args.tage_mode,
            ]
        if probe.endswith(("_r1", "_r2")):
            base_wk, rep_only = probe.rsplit("_r", 1)
        else:
            base_wk, rep_only = probe, "0"
        return [
            REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_V6_WS,
            "--worker", base_wk,
            "--task-set", args.task_set,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-steps", "15",
            "--max-tokens", str(args.ws_max_tokens),
            "--temperature", str(args.temperature),
            "--repeats", str(args.repeats),
            "--repeat-only", rep_only,
            "--tage-mode", args.tage_mode,
        ]
    if args.suite == "v5":
        if probe.startswith("v5_ws_"):
            return [
                REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_V5_WS,
                "--worker", probe,
                "--task-set", args.task_set,
                "--run-tag", args.run_tag,
                "--transport", transport,
                "--model", model_id,
                "--max-steps", "15",
                "--max-tokens", str(args.ws_max_tokens),
                "--temperature", str(args.temperature),
                "--repeats", str(args.repeats),
            ]
        return [
            REMOTE_PYTHON, "-Bu", REMOTE_SCRIPT_V5_ALF,
            "--worker", probe,
            "--task-set", args.task_set,
            "--run-tag", args.run_tag,
            "--transport", transport,
            "--model", model_id,
            "--embed-model", args.embed_model,
            "--max-steps", "30",
            "--max-tokens", str(args.max_tokens),
            "--overhead-max-tokens", str(args.overhead_max_tokens),
            "--temperature", str(args.temperature),
            "--repeats", "1",
        ]
    if args.suite == "v4":
        script, flag = REMOTE_SCRIPT_V4, "--worker"
    elif args.suite == "v3":
        script, flag = REMOTE_SCRIPT_V3, "--worker"
    else:
        script, flag = REMOTE_SCRIPT, "--probe"
    return [
        REMOTE_PYTHON, "-Bu", script,
        flag, probe,
        "--task-set", args.task_set,
        "--run-tag", args.run_tag,
        "--transport", transport,
        "--model", model_id,
        "--max-steps", str(args.max_steps),
        "--max-tokens", str(args.max_tokens),
        "--temperature", str(args.temperature),
        "--repeats", str(args.repeats),
    ]


def run_probe_direct_or_mock(
    probe: str,
    args: argparse.Namespace,
    model_id: str,
    transport: str,
    api_key: str,
) -> tuple[str, int]:
    remote_args = _worker_cmd_parts(probe, args, model_id, transport)
    if args.disable_thinking:
        remote_args.append("--disable-thinking")
    if transport == "direct":
        remote_args.extend(["--base-url", args.base_url])
    # Pass COLAB_API_KEY via remote env instead of process argv to avoid exposing key in ps output
    env_parts: list[str] = []
    if args.suite in AW_SUITES or args.suite in P02_SUITES:
        env_parts.append(f"APPWORLD_ROOT={shlex.quote(REMOTE_APPWORLD_ROOT)}")
    elif args.suite in TAU2_SUITES:
        env_parts.append(f"TAU2_DATA_DIR={shlex.quote(REMOTE_TAU2_DATA_DIR)}")
        env_parts.append("LITELLM_LOCAL_MODEL_COST_MAP=True")
    if transport == "direct" and api_key:
        env_parts.append(f"COLAB_API_KEY={shlex.quote(api_key)}")
    env_prefix = (" ".join(env_parts) + " ") if env_parts else ""
    remote_cmd = env_prefix + " ".join(shlex.quote(x) for x in remote_args)
    proc = subprocess.Popen(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", SERVER, remote_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"[{probe}] {line.rstrip()}", flush=True)
    return probe, proc.wait()


def _bridge_post_with_retry(
    base_url: str,
    api_key: str,
    endpoint: str,
    payload: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    code = 500
    data: dict[str, Any] = {}
    with BRIDGE_HTTP_SEM:
        for attempt in range(4):
            try:
                code, data = _http_request(
                    base_url, api_key, "POST", endpoint, body=payload, timeout=180.0
                )
                if code == 200 or code in (400, 401, 403, 404) or attempt == 3:
                    break
                time.sleep(1.5 * (2 ** attempt))
            except Exception as exc:
                data = {"error": f"{type(exc).__name__}: {exc}"}
                if attempt == 3:
                    code = 502
                else:
                    time.sleep(1.5 * (2 ** attempt))
    return code, data


def run_probe_ssh_bridge(
    probe: str,
    args: argparse.Namespace,
    base_url: str,
    api_key: str,
    model_id: str,
) -> tuple[str, int]:
    remote_args = _worker_cmd_parts(probe, args, model_id, "stdio")
    if args.disable_thinking:
        remote_args.append("--disable-thinking")
    if args.suite in AW_SUITES or args.suite in P02_SUITES:
        env_prefix = f"APPWORLD_ROOT={shlex.quote(REMOTE_APPWORLD_ROOT)} "
    elif args.suite in TAU2_SUITES:
        env_prefix = f"TAU2_DATA_DIR={shlex.quote(REMOTE_TAU2_DATA_DIR)} LITELLM_LOCAL_MODEL_COST_MAP=True "
    else:
        env_prefix = ""
    remote_cmd = env_prefix + " ".join(shlex.quote(x) for x in remote_args)

    proc = subprocess.Popen(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", SERVER, remote_cmd],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    replies = 0
    embeds = 0
    try:
        for line in proc.stdout:
            if line.startswith("@BATCH "):
                payloads = json.loads(line[7:])
                if not payloads:
                    results: list[tuple[int, dict[str, Any]]] = []
                else:
                    with ThreadPoolExecutor(max_workers=min(12, len(payloads))) as ex:
                        results = list(
                            ex.map(
                                lambda p: _bridge_post_with_retry(base_url, api_key, "/chat/completions", p),
                                payloads,
                            )
                        )
                proc.stdin.write(json.dumps(results, ensure_ascii=True) + "\n")
                proc.stdin.flush()
                prev_replies = replies
                replies += len(payloads)
                if (replies // 50) > (prev_replies // 50):
                    print(f"[{probe}] bridge forwarded {replies} LLM calls", flush=True)
                continue
            if line.startswith("@CALL "):
                endpoint = "/chat/completions"
                payload = json.loads(line[6:])
            elif line.startswith("@EMBED "):
                endpoint = "/embeddings"
                payload = json.loads(line[7:])
            else:
                print(f"[{probe}] {line.rstrip()}", flush=True)
                continue
            code, data = _bridge_post_with_retry(base_url, api_key, endpoint, payload)
            proc.stdin.write(json.dumps([code, data], ensure_ascii=True) + "\n")
            proc.stdin.flush()
            if endpoint == "/embeddings":
                embeds += 1
                if embeds % 20 == 0 or embeds == 1:
                    print(f"[{probe}] bridge forwarded {embeds} EMBED calls", flush=True)
            else:
                replies += 1
                if replies % 50 == 0:
                    print(f"[{probe}] bridge forwarded {replies} LLM calls", flush=True)
    finally:
        if not proc.stdin.closed:
            proc.stdin.close()
    return probe, proc.wait()


def run_summary(run_tag: str, suite: str) -> int:
    if suite == "v6_probe":
        cmd = (
            f"{shlex.quote(REMOTE_PYTHON)} {shlex.quote(REMOTE_SCRIPT_V6_PROBE)} "
            f"--run-tag {shlex.quote(run_tag)} --summarize-only"
        )
        proc = subprocess.run(
            ["ssh", "-T", "-o", "BatchMode=yes", SERVER, cmd],
            text=True,
        )
        return proc.returncode
    if suite in TAU2_SUITES:
        cmd = (
            f"TAU2_DATA_DIR={shlex.quote(REMOTE_TAU2_DATA_DIR)} LITELLM_LOCAL_MODEL_COST_MAP=True "
            f"{shlex.quote(REMOTE_PYTHON_TAU2)} -B {shlex.quote(REMOTE_SCRIPT_V8_TAU2)} "
            f"--run-tag {shlex.quote(run_tag)} --summarize-only"
        )
        proc = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", SERVER, cmd], text=True)
        return proc.returncode
    if suite in AW_SUITES:
        if suite == "v7_aw_c8":
            summary_script = REMOTE_SUMMARY_C8
        elif suite == "v7_aw_c8_frozen":
            summary_script = FROZEN_AW
        elif suite == "v7_aw_frozen_baselines":
            summary_script = FROZEN_BASELINES_AW
        elif suite == "v7_aw_frozen_test":
            summary_script = FROZEN_TEST_AW
        elif suite == "v7_aw_frozen_challenge":
            summary_script = FROZEN_CHALLENGE_AW
        elif suite in ("v7_aw_exp3a_mb", "v7_aw_exp3a_np", "v7_aw_exp3a"):
            summary_script = EXP3A_AW
        elif suite == "v7_aw_external":
            summary_script = EXT_AW
        else:
            summary_script = REMOTE_SUMMARY_V7_AW
        cmd = (
            f"APPWORLD_ROOT={shlex.quote(REMOTE_APPWORLD_ROOT)} "
            f"{shlex.quote(REMOTE_PYTHON_APPWORLD)} -B {shlex.quote(summary_script)} --run-tag {shlex.quote(run_tag)}"
        )
        if suite in ("v7_aw_c8_frozen", "v7_aw_frozen_baselines", "v7_aw_frozen_test", "v7_aw_frozen_challenge", "v7_aw_exp3a_mb", "v7_aw_exp3a_np", "v7_aw_exp3a", "v7_aw_external"):
            cmd += " --summarize-only"
        proc = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", SERVER, cmd], text=True)
        return proc.returncode
    if suite == "p01_alf_audit":
        return 0
    if suite == "p02_aw_audit":
        return 0
    if suite in ("p02_aw_smoke", "p02_aw_eval"):
        smoke_flag = " --smoke" if suite == "p02_aw_smoke" else ""
        cmd = (
            f"APPWORLD_ROOT={shlex.quote(REMOTE_APPWORLD_ROOT)} "
            f"{shlex.quote(REMOTE_PYTHON_APPWORLD)} {shlex.quote(REMOTE_SUMMARY_P02)} "
            f"--run-tag {shlex.quote(run_tag)}{smoke_flag}"
        )
        proc = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", SERVER, cmd], text=True)
        return proc.returncode
    if suite == "p11_alf_prep":
        return 0
    if suite in ("p11_alf_smoke", "p11_alf_eval"):
        smoke_flag = " --smoke" if suite == "p11_alf_smoke" else ""
        cmd = f"{shlex.quote(REMOTE_PYTHON)} {shlex.quote(REMOTE_SUMMARY_P11)} --run-tag {shlex.quote(run_tag)}{smoke_flag}"
        proc = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", SERVER, cmd], text=True)
        return proc.returncode
    if suite in RB2X2_SUITES:
        cmd = f"{shlex.quote(REMOTE_PYTHON)} {shlex.quote(REMOTE_SUMMARY_RB2X2)} --run-tag {shlex.quote(run_tag)}"
        proc = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", SERVER, cmd], text=True)
        return proc.returncode
    if suite in P13_SUITES:
        smoke_flag = " --smoke" if suite == "p13_alf_smoke" else ""
        cmd = f"{shlex.quote(REMOTE_PYTHON)} {shlex.quote(REMOTE_SUMMARY_P13)} --run-tag {shlex.quote(run_tag)}{smoke_flag}"
        proc = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", SERVER, cmd], text=True)
        return proc.returncode
    if suite in ("p01_alf_smoke", "p01_alf_eval"):
        smoke_flag = " --smoke" if suite == "p01_alf_smoke" else ""
        cmd = f"{shlex.quote(REMOTE_PYTHON)} {shlex.quote(REMOTE_SUMMARY_P01)} --run-tag {shlex.quote(run_tag)}{smoke_flag}"
        proc = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", SERVER, cmd], text=True)
        return proc.returncode
    if suite in V6_P2_WS_SUITES:
        summary_script = REMOTE_SUMMARY_V6_P2_WS
    elif suite in V6_P2_EXP3B_SUITES:
        summary_script = REMOTE_SUMMARY_V6_P2_EXP3B
    elif suite in V6_P1_ALF_SUITES:
        summary_script = REMOTE_SUMMARY_V6_P1_ALF
    elif suite == "v6_ablation":
        summary_script = REMOTE_SUMMARY_V6_ABLATION
    elif suite == "v6":
        summary_script = REMOTE_SUMMARY_V6
    elif suite == "v5":
        summary_script = REMOTE_SUMMARY_V5
    elif suite == "v4":
        summary_script = REMOTE_SUMMARY_V4
    elif suite == "v3":
        summary_script = REMOTE_SUMMARY_V3
    elif suite == "v2":
        summary_script = REMOTE_SUMMARY_V2
    else:
        summary_script = REMOTE_SUMMARY
    cmd = f"{shlex.quote(REMOTE_PYTHON)} {shlex.quote(summary_script)} --run-tag {shlex.quote(run_tag)}"
    proc = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", SERVER, cmd],
        text=True,
    )
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch HyperSkill diagnostic probes in parallel against Colab")
    parser.add_argument("--suite", default="v1", choices=tuple(SUITE_PROBES))
    parser.add_argument("--base-url", default="", help="Colab OpenAI-compatible URL (e.g. https://xxxx.trycloudflare.com/v1)")
    parser.add_argument("--api-key", default="", help="Optional; defaults to $COLAB_API_KEY or interactive getpass")
    parser.add_argument("--model", default="", help="Optional; auto-detected from GET /v1/models if omitted")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--transport", default="auto", choices=("auto", "ssh-bridge", "direct"))
    parser.add_argument("--task-set", default="flipped52", choices=("flipped52", "full134", "full", "smoke4"))
    parser.add_argument("--split", default="dev", choices=(*C8_SPLITS, "test_normal", "test_challenge", "smoke4"))
    parser.add_argument("--phase", default="train_test", choices=("train_test", "test_only"))
    parser.add_argument("--src-run-tag", default="")
    parser.add_argument("--aw-max-steps", type=int, default=25)
    parser.add_argument("--aw-max-tokens", type=int, default=AW_MAX_TOKENS)
    parser.add_argument("--tau2-domain", default="airline", choices=("airline", "retail"))
    parser.add_argument("--tau2-split", default="base", choices=("base", "train_test", "smoke4"))
    parser.add_argument("--tau2-max-steps", type=int, default=40)
    parser.add_argument("--tau2-max-tokens", type=int, default=1024)
    parser.add_argument("--c8-diff-threshold", type=threshold,
                        help="Set the TAGE threshold in v7_appworld. v7_aw_c8 uses its fixed grid.")
    parser.add_argument("--repeats", type=int, default=0, help="Repeat passes per arm (defaults: v1/v6_probe->1, v2/v3/v4/v5/v6->2)")
    parser.add_argument("--max-workers", type=int, default=0, help="Defaults to number of workers in suite")
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--ws-max-tokens", type=int, default=256)
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    parser.add_argument("--tage-mode", default="auto", choices=("auto", "logprob", "blackbox"))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--p02-only-mechanism", default="both", choices=("both", "E", "V"))
    parser.add_argument("--eval-stages", default="4,5,6", help="Comma-separated eval stages for rb2x2_alf_exp3b (default: 4,5,6)")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Run all workers in parallel with mock transport (0 API calls)")
    args = parser.parse_args()

    if args.split == "train_dev" and args.suite == "v7_aw_c8":
        args.suite = "v7_aw_c8_frozen"
    if args.suite in ("v7_aw_c8_frozen", "v7_aw_frozen_baselines") and args.split == "dev" and not args.run_tag:
        parser.error("A completed training --run-tag is required for frozen dev")
    if args.split == "train_dev" and args.suite not in ("v7_aw_c8_frozen", "v7_aw_frozen_baselines"):
        parser.error("train_dev is only supported by the v7_aw_c8_frozen and v7_aw_frozen_baselines suites")
    if args.suite == "v7_aw_frozen_test" and (args.split != "test_normal" or args.repeats not in (0, 1)):
        parser.error("v7_aw_frozen_test requires --split test_normal and a single pass")
    if args.suite == "v7_aw_frozen_challenge" and (args.split != "test_challenge" or args.repeats not in (0, 1)):
        parser.error("v7_aw_frozen_challenge requires --split test_challenge and a single pass")
    if args.suite in ("v7_aw_exp3a_mb", "v7_aw_exp3a_np", "v7_aw_exp3a") and (args.split not in ("test_normal", "dev") or args.repeats not in (0, 1)):
        parser.error("v7_aw_exp3a suites require --split test_normal or dev and a single pass")
    if args.suite == "v7_aw_external" and (args.split not in ("test_normal", "test_challenge") or args.repeats not in (0, 1)):
        parser.error("v7_aw_external requires --split test_normal or test_challenge and a single pass")
    if args.suite == "v7_aw_external" and args.phase == "test_only" and not args.src_run_tag:
        parser.error("v7_aw_external with --phase test_only requires --src-run-tag")
    if args.suite == "v7_aw_frozen_baselines" and (args.split not in C8_SPLITS or args.repeats not in (0, 1)):
        parser.error("v7_aw_frozen_baselines requires dev or train_dev and a single pass")
    if args.c8_diff_threshold is not None and args.suite != "v7_appworld" and args.suite not in TAU2_SUITES:
        parser.error("--c8-diff-threshold is only for v7_appworld and v8_tau2 suites")
    if args.suite in ("v7_aw_c8", "v7_aw_c8_frozen"):
        if args.split not in C8_SPLITS or args.tage_mode == "blackbox" or args.repeats not in (0, 1):
            parser.error("v7_aw_c8 requires dev or train_dev, logprob attribution and a single pass")
        args.tage_mode = "logprob"
    if args.repeats <= 0:
        args.repeats = 2 if args.suite in ("v2", "v3", "v4", "v5", "v6", "v6_p2_ws") else 1
    probes = SUITE_PROBES[args.suite]
    if args.suite == "v6" and args.repeats == 1:
        probes = tuple(p for p in probes if not p.endswith("_r2"))
    if args.max_workers <= 0:
        args.max_workers = len(probes)

    dataset = (
        f"{args.tau2_domain}_{args.tau2_split}"
        if args.suite in TAU2_SUITES
        else (args.split if args.suite in AW_SUITES else args.task_set)
    )
    if not args.run_tag:
        prefix = "dryrun" if args.dry_run else "colab"
        args.run_tag = f"{prefix}_{args.suite}_{dataset}_{time.strftime('%Y%m%d_%H%M%S')}"

    if args.dry_run:
        mode = "mock"
        model_id = args.model or (
            "mock-tau2" if args.suite in TAU2_SUITES else ("mock-appworld" if (args.suite in AW_SUITES or args.suite in P02_SUITES) else "mock-alfworld")
        )
        api_key = ""
        print(
            f"DRY-RUN: suite={args.suite} launching {len(probes)} workers in parallel "
            f"(dataset={dataset}, repeats={args.repeats}, run_tag={args.run_tag})",
            flush=True,
        )
    else:
        if not args.base_url:
            raise SystemExit("--base-url is required unless --dry-run is passed")
        args.base_url = normalize_base_url(args.base_url)
        api_key = args.api_key or os.environ.get("COLAB_API_KEY", "")
        if not api_key and sys.stdin.isatty():
            api_key = getpass.getpass("Colab API key (leave empty if none): ")
        model_id = args.model or detect_model_local(args.base_url, api_key)
        print(f"Selected model: {model_id}", flush=True)
        if args.suite == "v3":
            prepare_q3_embeddings(args.base_url, api_key, args.embed_model)
        elif args.suite in ("v4", "v6_p2_ws"):
            prepare_ws_q3_embeddings(args.base_url, api_key, args.embed_model)
        elif args.suite in ("v6_ablation", "v6_p2_exp3b", "rb2x2_alf_exp3b"):
            prepare_q3_embeddings(args.base_url, api_key, args.embed_model)
        elif args.suite in ("v5", "v6", "v6_probe"):
            prepare_q3_embeddings(args.base_url, api_key, args.embed_model)
            prepare_ws_q3_embeddings(args.base_url, api_key, args.embed_model)
        if args.transport == "auto":
            mode = "direct" if server_can_reach(args.base_url, api_key) else "ssh-bridge"
        else:
            mode = args.transport
        print(
            f"Selected transport: {mode} | suite={args.suite} | repeats={args.repeats} | "
            f"run_tag={args.run_tag} | dataset={dataset}",
            flush=True,
        )

    started = time.perf_counter()
    exit_codes: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(args.max_workers, len(probes)))) as pool:
        futs = {}
        for idx, p in enumerate(probes):
            if idx > 0 and len(probes) >= 6:
                time.sleep(0.4)
            if mode == "ssh-bridge":
                futs[pool.submit(run_probe_ssh_bridge, p, args, args.base_url, api_key, model_id)] = p
            else:
                futs[pool.submit(run_probe_direct_or_mock, p, args, model_id, mode, api_key)] = p
        for fut in as_completed(futs):
            probe_name, rc = fut.result()
            exit_codes[probe_name] = rc
            print(f"[{probe_name}] exited with code {rc}", flush=True)

    elapsed = time.perf_counter() - started
    print(f"All {len(probes)} workers finished in {elapsed:.1f}s: {exit_codes}", flush=True)
    if any(rc != 0 for rc in exit_codes.values()):
        raise SystemExit(max(exit_codes.values()))

    raise SystemExit(run_summary(args.run_tag, args.suite))


if __name__ == "__main__":
    main()
