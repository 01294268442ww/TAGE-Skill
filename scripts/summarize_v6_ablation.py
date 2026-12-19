#!/usr/bin/env python3
"""Summarize ALFWorld-134 TAGE-Skill v2 component ablation (Table C + McNemar + per-family)."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _median(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s) // 2
    return s[m] if len(s) % 2 == 1 else 0.5 * (s[m - 1] + s[m])


def _load_arm(dir_path: Path, arm: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any], int, int]:
    jpath = dir_path / f"{arm}__r1.jsonl"
    lpath = dir_path / "tage_ledger.json"
    rows: dict[str, dict[str, Any]] = {}
    errs = rt = 0
    if jpath.is_file():
        for line in jpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            rt += int(obj.get("actor_reasoning_tokens") or 0) + int(obj.get("overhead_reasoning_tokens") or 0)
            if obj.get("status") == "success":
                rows[str(obj["task_id"])] = obj
            else:
                errs += 1
    ledger = json.loads(lpath.read_text(encoding="utf-8")) if lpath.is_file() else {}
    return rows, ledger, errs, rt


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize ALFWorld-134 TAGE-Skill v2 ablation")
    parser.add_argument("--run-tag", required=True)
    args = parser.parse_args()

    runs_root = Path("/root/ww/hyperskill_probes/runs")
    ab_dir = runs_root / args.run_tag
    v6_dir = runs_root / "colab_v6_main_pro6000"
    v5_dir = runs_root / "colab_v5_dual_pro6000"

    specs = [
        ("v6_alf_q3_tage", v6_dir / "v6_alf_tage"),
        ("v6_alf_q3_tage_no_c8", ab_dir / "v6_alf_ab_no_c8"),
        ("v6_alf_q3_tage_no_idle", ab_dir / "v6_alf_ab_no_idle"),
        ("v6_alf_q3_tage_mode_b", ab_dir / "v6_alf_ab_mode_b"),
        ("v6_alf_q3_openloop_prune", v6_dir / "v6_alf_openloop"),
        ("v5_alf_online_pruned_q3", v5_dir / "v5_alf_pq3"),
        ("v5_alf_online_hs_full", v5_dir / "v5_alf_hs"),
    ]

    loaded: dict[str, tuple[dict[str, dict[str, Any]], dict[str, Any], int, int]] = {}
    for arm, dpath in specs:
        loaded[arm] = _load_arm(dpath, arm)

    full_map = loaded["v6_alf_q3_tage"][0]
    open_map = loaded["v6_alf_q3_openloop_prune"][0]
    full_sr = 100.0 * _mean([1.0 if r["correct"] else 0.0 for r in full_map.values()]) if full_map else 0.0

    md: list[str] = [
        f"# ALFWorld-134 TAGE-Skill v2 Ablation (`{args.run_tag}`)\n",
        "| Arm | N | SR | Δ vs Full | `#Steps` | `#Calls (act+ovh)` | `pick_heat` (23) | `look_obj` (18) | `pair_cos (>=0.7)` | `quar (fk/idle)` | `anchors (r_ref med)` | `tot_Mtok` | `err/rt` |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---:|---:|",
    ]
    payload: dict[str, Any] = {"run_tag": args.run_tag, "arms": {}, "contrasts": {}, "families": {}}

    for arm, _ in specs:
        rmap, led, errs, rt = loaded[arm]
        rows = sorted(rmap.values(), key=lambda r: int(r["task_idx"]))
        if not rows:
            continue
        sr = 100.0 * _mean([1.0 if r["correct"] else 0.0 for r in rows])
        d_full = sr - full_sr if arm != "v6_alf_q3_tage" and full_map else 0.0
        ph = [1.0 if r["correct"] else 0.0 for r in rows if r["family"] == "pick_heat_then_place_in_recep"]
        lo = [1.0 if r["correct"] else 0.0 for r in rows if r["family"] == "look_at_obj_in_light"]
        ph_s = f"{100*_mean(ph):.1f}% ({sum(int(x) for x in ph)}/{len(ph)})" if ph else "-"
        lo_s = f"{100*_mean(lo):.1f}% ({sum(int(x) for x in lo)}/{len(lo)})" if lo else "-"
        pcs = [float(r["pair_cos_mean"]) for r in rows if r.get("pair_cos_mean") is not None]
        pc70 = [float(r["pair_cos_ge70"]) for r in rows if r.get("pair_cos_ge70") is not None]
        pc_s = f"{_mean(pcs):.3f} ({100*_mean(pc70):.1f}%)" if pcs else "-"
        qlog = led.get("quarantine_log") or []
        if qlog:
            fk = sum(1 for q in qlog if q.get("reason") == "fast_kill")
            di = len(qlog) - fk
            q_s = f"{len(qlog)} ({fk}/{di})"
        else:
            q_s = "-"
        rrefs = [float(r["tage_r_ref"]) for r in rows if r.get("tage_r_ref") is not None]
        if any(r.get("tage_anchor_added") is not None for r in rows):
            anch = sum(1 for r in rows if r.get("tage_anchor_added"))
            anch_s = f"{anch} ({_median(rrefs):.3f})" if rrefs else str(anch)
        else:
            anch_s = "-"
        m_steps = _mean([float(r.get("steps") or 0) for r in rows])
        act_c = _mean([float(r.get("actor_llm_calls") or 0) for r in rows])
        ovh_c = _mean([float(r.get("overhead_llm_calls") or 0) for r in rows])
        tot_c = _mean([float(r.get("total_llm_calls") if r.get("total_llm_calls") is not None else (float(r.get("actor_llm_calls") or 0) + float(r.get("overhead_llm_calls") or 0))) for r in rows])
        tage_c = _mean([float(r.get("tage_calls") or 0) for r in rows])
        mtok = sum(int(r.get("total_tokens") or 0) for r in rows) / 1e6
        heat_q = sum(1 for q in qlog if any(w in (q.get("name") or "").lower() for w in ("heat", "microwave", "warm")))
        look_q = sum(1 for q in qlog if any(w in (q.get("name") or "").lower() for w in ("look", "lamp", "light", "desklamp")))
        upd_modes = Counter()
        for r in rows:
            for u in (r.get("tage_updates") or {}).values():
                upd_modes[u.get("mode")] += 1

        payload["arms"][arm] = {
            "n": len(rows), "sr": round(sr, 2), "d_vs_full": round(d_full, 2),
            "pick_heat_pct": round(100 * _mean(ph), 2) if ph else None,
            "look_obj_pct": round(100 * _mean(lo), 2) if lo else None,
            "pair_cos": round(_mean(pcs), 4) if pcs else None,
            "quar_total": len(qlog), "heat_q": heat_q, "look_q": look_q,
            "mean_steps": round(m_steps, 2), "mean_actor_calls": round(act_c, 2), "mean_total_calls": round(tot_c, 2),
            "ovh_c": round(ovh_c, 2), "tage_c": round(tage_c, 2), "tot_mtok": round(mtok, 3),
            "errs": errs, "rt": rt, "update_modes": dict(upd_modes),
        }
        d_str = "0.0" if arm == "v6_alf_q3_tage" else f"{d_full:+.1f}"
        md.append(
            f"| `{arm}` | {len(rows)} | **{sr:.1f}%** | {d_str} | {m_steps:.2f} | {tot_c:.1f} ({act_c:.1f}+{ovh_c:.1f}) | {ph_s} | {lo_s} | {pc_s} | "
            f"{q_s} | {anch_s} | {mtok:.2f} | {errs}/{rt} |"
        )

    md.append("\n## Paired exact McNemar Contrasts\n")
    md.append("| Contrast | N | Δpp | +/− | exact McNemar p |")
    md.append("|---|---:|---:|---|---:|")
    for ab_arm in ("v6_alf_q3_tage_no_c8", "v6_alf_q3_tage_no_idle", "v6_alf_q3_tage_mode_b"):
        ab_map = loaded[ab_arm][0]
        if not ab_map:
            continue
        for ref_name, ref_map in (("v6_alf_q3_tage", full_map), ("v6_alf_q3_openloop_prune", open_map)):
            ks = sorted(set(ab_map) & set(ref_map))
            if not ks:
                continue
            plus = sum(1 for k in ks if ab_map[k]["correct"] and not ref_map[k]["correct"])
            minus = sum(1 for k in ks if ref_map[k]["correct"] and not ab_map[k]["correct"])
            p = exact_mcnemar_p(plus, minus)
            dpp = 100.0 * (plus - minus) / len(ks)
            payload["contrasts"][f"{ab_arm}_vs_{ref_name}"] = {"n": len(ks), "plus": plus, "minus": minus, "d_pp": round(dpp, 2), "p": p}
            md.append(f"| `{ab_arm}` vs `{ref_name}` | {len(ks)} | {dpp:+.1f} | +{plus}/-{minus} | {p:.4g} |")

    md.append("\n## Per-Family SR & Quarantine Safety (`heat_q` / `look_q`)\n")
    fams = sorted({r["family"] for r in full_map.values()}) if full_map else []
    show_arms = [a for a, _ in specs[:5] if loaded[a][0]]
    if fams and show_arms:
        hdr = "| Family | N | " + " | ".join(f"`{a.replace('v6_alf_q3_', '')}`" for a in show_arms) + " |"
        sep = "|---|---:|" + "|".join("---:" for _ in show_arms) + "|"
        md.extend([hdr, sep])
        for f in fams:
            nf = sum(1 for r in full_map.values() if r["family"] == f)
            cells = []
            for a in show_arms:
                sub = [r["correct"] for r in loaded[a][0].values() if r["family"] == f]
                cells.append(f"{100*sum(sub)/len(sub):.0f}% ({sum(sub)}/{len(sub)})" if sub else "-")
            md.append(f"| `{f}` | {nf} | " + " | ".join(cells) + " |")
        md.append("")
        for a in show_arms:
            info = payload["arms"][a]
            md.append(f"- `{a}`: `quar={info['quar_total']}`, `heat_q={info['heat_q']}`, `look_q={info['look_q']}`, `modes={info['update_modes']}`")

    text = "\n".join(md) + "\n"
    ab_dir.mkdir(parents=True, exist_ok=True)
    (ab_dir / "v6_ablation_summary.md").write_text(text, encoding="utf-8")
    (ab_dir / "v6_ablation_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
