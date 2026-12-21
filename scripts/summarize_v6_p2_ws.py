#!/usr/bin/env python3
"""Summarize P2 WebShop-100 raw unfiltered results against verified TAGE Mode A anchor."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def exact_sign_test_p(pos: int, neg: int) -> float:
    return exact_mcnemar_p(pos, neg)


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _load_arm_repeats(dir_path: Path, arm: str) -> tuple[dict[tuple[int, str], dict[str, Any]], int]:
    rows: dict[tuple[int, str], dict[str, Any]] = {}
    errs = 0
    for rep in (1, 2):
        jp = dir_path / f"{arm}__r{rep}.jsonl"
        if not jp.is_file():
            continue
        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("status") == "success":
                rows[(rep, str(obj["task_id"]))] = obj
            else:
                errs += 1
    return rows, errs


def _extract_pair_cos(r: dict[str, Any]) -> float | None:
    if r.get("pair_cos_mean") is not None:
        return float(r["pair_cos_mean"])
    pc = (r.get("retrieval_debug") or {}).get("pair_cos_q3") or {}
    return float(pc["mean"]) if pc.get("mean") is not None else None


def _stats(rmap: dict[tuple[int, str], dict[str, Any]], errs: int) -> dict[str, Any] | None:
    if not rmap:
        return None
    rows = list(rmap.values())
    r1 = [r for (rep, _), r in rmap.items() if rep == 1]
    r2 = [r for (rep, _), r in rmap.items() if rep == 2]
    sr = 100.0 * _mean([1.0 if r["correct"] else 0.0 for r in rows])
    rew = _mean([float(r.get("reward") or 0.0) for r in rows])
    steps = _mean([float(r.get("steps") or 0.0) for r in rows])
    act_c = _mean([float(r.get("actor_llm_calls") or 0.0) for r in rows])
    ovh_c = _mean([float(r.get("overhead_llm_calls") or 0.0) for r in rows])
    tot_c = _mean(
        [
            float(
                r.get("total_llm_calls")
                if r.get("total_llm_calls") is not None
                else float(r.get("actor_llm_calls") or 0.0) + float(r.get("overhead_llm_calls") or 0.0)
            )
            for r in rows
        ]
    )
    mtok = sum(
        int(
            r.get("total_tokens")
            if r.get("total_tokens") is not None
            else int(r.get("actor_total_tokens") or 0)
            + int(r.get("overhead_input_tokens") or 0)
            + int(r.get("overhead_output_tokens") or 0)
        )
        for r in rows
    ) / 1e6
    pcs = [v for v in (_extract_pair_cos(r) for r in rows) if v is not None]
    quar_r1 = max((int(r.get("n_quarantined_ledger") or 0) for r in r1), default=0)
    quar_r2 = max((int(r.get("n_quarantined_ledger") or 0) for r in r2), default=0)
    return {
        "n": len(rows),
        "n_r1": len(r1),
        "n_r2": len(r2),
        "sr": round(sr, 2),
        "sr_r1": round(100.0 * _mean([1.0 if r["correct"] else 0.0 for r in r1]), 2) if r1 else None,
        "sr_r2": round(100.0 * _mean([1.0 if r["correct"] else 0.0 for r in r2]), 2) if r2 else None,
        "rew": round(rew, 4),
        "rew_r1": round(_mean([float(r.get("reward") or 0.0) for r in r1]), 4) if r1 else None,
        "rew_r2": round(_mean([float(r.get("reward") or 0.0) for r in r2]), 4) if r2 else None,
        "steps": round(steps, 2),
        "act_calls": round(act_c, 1),
        "ovh_calls": round(ovh_c, 1),
        "tot_calls": round(tot_c, 1),
        "pair_cos": round(_mean(pcs), 3) if pcs else None,
        "quar_r1": quar_r1,
        "quar_r2": quar_r2,
        "tot_mtok": round(mtok, 2),
        "errs": errs,
    }


def summarize_dir(run_tag: str, runs_root: Path) -> tuple[dict[str, Any], str]:
    cur_dir = runs_root / run_tag
    v6_dir = runs_root / "colab_v6_main_pro6000"
    v5_dir = runs_root / "colab_v5_dual_pro6000"

    arm_sources = [
        ("v6_ws_p2_react", cur_dir / "v6_ws_p2_react", "v6_ws_p2_react"),
        ("v6_ws_p2_rb", cur_dir / "v6_ws_p2_rb", "v6_ws_p2_rb"),
        ("v6_ws_p2_admem", cur_dir / "v6_ws_p2_admem", "v6_ws_p2_admem"),
        ("v6_ws_p2_pq3", cur_dir / "v6_ws_p2_pq3", "v6_ws_p2_pq3"),
        ("v6_ws_p2_openloop", cur_dir / "v6_ws_p2_openloop", "v6_ws_p2_openloop"),
        ("v6_ws_p2_mode_b", cur_dir / "v6_ws_p2_mode_b", "v6_ws_p2_mode_b"),
        ("v6_ws_q3_raw_tage", v6_dir / "v6_ws_q3", "v6_ws_q3_raw_tage"),
        ("v5_ws_q3_k4_realsucc", v5_dir / "v5_ws_w4", "v5_ws_q3_k4_realsucc"),
    ]

    loaded: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
    payload: dict[str, Any] = {"run_tag": run_tag, "arms": {}, "contrasts": {}}
    md = [
        f"# WebShop-100 Raw P2 Summary (`{run_tag}`)\n",
        "| Arm | N | SR (r1 / r2) | Mean Rew (r1 / r2) | `#Steps` | `#Calls (act+ovh)` | `pair_cos` | `quar/evict (r1/r2)` | `Mtok` | `errs` |",
        "|---|---:|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for label, dpath, arm_name in arm_sources:
        rmap, errs = _load_arm_repeats(dpath, arm_name)
        st = _stats(rmap, errs)
        if not st:
            continue
        loaded[label] = rmap
        payload["arms"][label] = st
        sr_rep = (
            f"{st['sr_r1']:.1f}% / {st['sr_r2']:.1f}%"
            if st["sr_r1"] is not None and st["sr_r2"] is not None
            else (f"{st['sr_r1']:.1f}% / -" if st["sr_r1"] is not None else "-")
        )
        rw_rep = (
            f"{st['rew_r1']:.3f} / {st['rew_r2']:.3f}"
            if st["rew_r1"] is not None and st["rew_r2"] is not None
            else (f"{st['rew_r1']:.3f} / -" if st["rew_r1"] is not None else "-")
        )
        pc_s = f"{st['pair_cos']:.3f}" if st["pair_cos"] is not None else "-"
        md.append(
            f"| `{label}` | {st['n']} | **{st['sr']:.1f}%** ({sr_rep}) | **{st['rew']:.3f}** ({rw_rep}) | "
            f"{st['steps']:.2f} | {st['tot_calls']:.1f} ({st['act_calls']:.1f}+{st['ovh_calls']:.1f}) | "
            f"{pc_s} | {st['quar_r1']}/{st['quar_r2']} | {st['tot_mtok']:.2f} | {st['errs']} |"
        )

    contrast_rows: list[str] = []
    for ref_label in ("v6_ws_q3_raw_tage", "v6_ws_p2_mode_b"):
        ref_map = loaded.get(ref_label)
        if not ref_map:
            continue
        for other_label, oth_map in loaded.items():
            if other_label == ref_label:
                continue
            if ref_label == "v6_ws_p2_mode_b" and other_label == "v6_ws_q3_raw_tage":
                continue
            ks = sorted(set(ref_map) & set(oth_map))
            if not ks:
                continue
            b = sum(1 for k in ks if ref_map[k]["correct"] and not oth_map[k]["correct"])
            c = sum(1 for k in ks if oth_map[k]["correct"] and not ref_map[k]["correct"])
            p_sr = exact_mcnemar_p(b, c)
            d_sr = 100.0 * (b - c) / len(ks)
            diffs = [float(ref_map[k]["reward"]) - float(oth_map[k]["reward"]) for k in ks]
            r_pos = sum(1 for d in diffs if d > 1e-6)
            r_neg = sum(1 for d in diffs if d < -1e-6)
            p_rw = exact_sign_test_p(r_pos, r_neg)
            d_rw = _mean(diffs)
            key = f"{ref_label}_vs_{other_label}"
            payload["contrasts"][key] = {
                "n": len(ks),
                "d_sr_pp": round(d_sr, 2),
                "sr_wins": b,
                "sr_losses": c,
                "mcnemar_p": p_sr,
                "d_rew": round(d_rw, 4),
                "rew_pos": r_pos,
                "rew_neg": r_neg,
                "sign_test_p": p_rw,
            }
            contrast_rows.append(
                f"| `{ref_label}` vs `{other_label}` | {len(ks)} | {d_sr:+.1f} | +{b}/-{c} | {p_sr:.4g} | {d_rw:+.3f} | +{r_pos}/-{r_neg} | {p_rw:.4g} |"
            )
    if contrast_rows:
        md.extend(
            [
                "\n## Paired Exact Tests (Pooled `(rep, task_id)`)\n",
                "| Contrast | N | ΔSR (pp) | SR +/- | McNemar p | ΔRew | Rew +/- | Sign-test p |",
                "|---|---:|---:|---|---:|---:|---|---:|",
                *contrast_rows,
            ]
        )

    return payload, "\n".join(md) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize P2 WebShop-100 raw results")
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--runs-root", default="/root/ww/hyperskill_probes/runs")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    payload, text = summarize_dir(args.run_tag, runs_root)
    out_dir = runs_root / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v6_p2_ws_summary.md").write_text(text, encoding="utf-8")
    (out_dir / "v6_p2_ws_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
