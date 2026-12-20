#!/usr/bin/env python3
"""Summarize Phase 1 AppWorld (v7) results: TGC (SR), SGC, #Steps, #Calls, McNemar."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from run_v7_appworld import V7_AW_WORKERS


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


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
    parser = argparse.ArgumentParser(description="Summarize Phase 1 AppWorld (v7) run")
    parser.add_argument("--run-tag", required=True)
    args = parser.parse_args()

    run_dir = Path("/root/ww/hyperskill_probes/runs") / args.run_tag
    md: list[str] = [
        f"# Phase 1 AppWorld Summary (`{args.run_tag}`)\n",
        "| Arm | N | TGC (SR) | SGC (scenarios) | `#Steps` | `#Calls (act+ovh)` | `pair_cos (>=0.7)` | `quar (fk/idle)` | `tot_Mtok` | `err/rt` |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    payload: dict[str, Any] = {"run_tag": args.run_tag, "arms": {}, "contrasts": {}}
    loaded: dict[str, dict[str, dict[str, Any]]] = {}

    for wk, cfg in V7_AW_WORKERS.items():
        arm = str(cfg["arm"])
        rmap, led, errs, rt = _load_arm(run_dir / wk, arm)
        loaded[arm] = rmap
        rows = sorted(rmap.values(), key=lambda r: int(r["task_idx"]))
        if not rows:
            continue
        tgc = 100.0 * _mean([1.0 if r["correct"] else 0.0 for r in rows])
        by_scen: dict[str, list[bool]] = defaultdict(list)
        for r in rows:
            sid = str(r.get("scenario_id") or r["task_id"].rsplit("_", 1)[0])
            by_scen[sid].append(bool(r["correct"]))
        sgc_ok = sum(1 for flags in by_scen.values() if all(flags))
        sgc = 100.0 * sgc_ok / max(len(by_scen), 1)
        m_steps = _mean([float(r.get("steps") or 0) for r in rows])
        act_c = _mean([float(r.get("actor_llm_calls") or 0) for r in rows])
        ovh_c = _mean([float(r.get("overhead_llm_calls") or 0) for r in rows])
        tot_c = _mean([float(r.get("total_llm_calls") or (float(r.get("actor_llm_calls") or 0) + float(r.get("overhead_llm_calls") or 0))) for r in rows])
        pcs = [float(r["pair_cos_mean"]) for r in rows if r.get("pair_cos_mean") is not None]
        pc70 = [float(r["pair_cos_ge70"]) for r in rows if r.get("pair_cos_ge70") is not None]
        pc_s = f"{_mean(pcs):.3f} ({100*_mean(pc70):.1f}%)" if pcs else "-"
        qlog = led.get("quarantine_log") or []
        if qlog:
            fk = sum(1 for q in qlog if q.get("reason") == "fast_kill")
            q_s = f"{len(qlog)} ({fk}/{len(qlog)-fk})"
        else:
            q_s = "0" if cfg["use_memory"] else "-"
        mtok = sum(int(r.get("total_tokens") or 0) for r in rows) / 1e6
        diff_eps = sum(1 for r in rows if int(r.get("tage_diff_steps") or 0) > 0)
        skipped = [r for r in rows if r.get("tage_diff_steps") and not r.get("tage_probed_steps")]
        skip_low = sum(r.get("tage_skip_reason") == "low_margin" for r in skipped)
        skip_missing = sum(r.get("tage_skip_reason") == "missing_logprob" for r in skipped)
        skip_unknown = len(skipped) - skip_low - skip_missing
        upd_modes = Counter()
        for r in rows:
            for u in (r.get("tage_updates") or {}).values():
                upd_modes[u.get("mode")] += 1

        payload["arms"][arm] = {
            "n": len(rows), "tgc": round(tgc, 2), "sgc": round(sgc, 2),
            "n_scenarios": len(by_scen), "sgc_ok": sgc_ok,
            "mean_steps": round(m_steps, 2), "mean_actor_calls": round(act_c, 2),
            "mean_ovh_calls": round(ovh_c, 2), "mean_total_calls": round(tot_c, 2),
            "pair_cos": round(_mean(pcs), 4) if pcs else None,
            "quar_total": len(qlog), "diff_eps": diff_eps, "skip_low": skip_low,
            "skip_missing_logprob": skip_missing, "skip_unknown": skip_unknown,
            "c8_diff_threshold": rows[0].get("c8_diff_threshold", 0.0),
            "update_modes": dict(upd_modes), "tot_mtok": round(mtok, 3), "errs": errs, "rt": rt,
        }
        md.append(
            f"| `{arm}` | {len(rows)} | **{tgc:.1f}%** | {sgc:.1f}% ({sgc_ok}/{len(by_scen)}) | "
            f"{m_steps:.2f} | {tot_c:.1f} ({act_c:.1f}+{ovh_c:.1f}) | {pc_s} | {q_s} | {mtok:.2f} | {errs}/{rt} |"
        )

    md.append("\n## Paired exact McNemar Contrasts (TGC)\n")
    md.append("| Contrast | N | Δpp | +/− | exact McNemar p |")
    md.append("|---|---:|---:|---|---:|")
    tage_map = loaded.get("v7_aw_q3_tage") or {}
    for ref_arm in ("v7_aw_base", "v7_aw_q3_openloop_prune", "v7_aw_q3_tage_mode_b"):
        ref_map = loaded.get(ref_arm) or {}
        ks = sorted(set(tage_map) & set(ref_map))
        if not ks:
            continue
        plus = sum(1 for k in ks if tage_map[k]["correct"] and not ref_map[k]["correct"])
        minus = sum(1 for k in ks if ref_map[k]["correct"] and not tage_map[k]["correct"])
        p = exact_mcnemar_p(plus, minus)
        dpp = 100.0 * (plus - minus) / len(ks)
        payload["contrasts"][f"v7_aw_q3_tage_vs_{ref_arm}"] = {"n": len(ks), "plus": plus, "minus": minus, "d_pp": round(dpp, 2), "p": p}
        md.append(f"| `v7_aw_q3_tage` vs `{ref_arm}` | {len(ks)} | {dpp:+.1f} | +{plus}/-{minus} | {p:.4g} |")

    md.append("\n## Update Modes & Margin Skip Audit\n")
    for arm, info in payload["arms"].items():
        if arm == "v7_aw_base":
            continue
        md.append(f"- `{arm}`: `diff_eps={info['diff_eps']}`, `skip_low={info['skip_low']}`, "
                  f"`skip_missing_logprob={info['skip_missing_logprob']}`, `skip_unknown={info['skip_unknown']}`, "
                  f"`c8_diff_threshold={info['c8_diff_threshold']}`, `modes={info['update_modes']}`")

    text = "\n".join(md) + "\n"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "v7_appworld_summary.md").write_text(text, encoding="utf-8")
    (run_dir / "v7_appworld_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
