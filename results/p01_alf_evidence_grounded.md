# P0-1 ALFWorld Evidence-Grounded Skill Extraction Report (`p01_alf_evidence_grounded_20261222_r1`)

- Source frozen snapshot: `/root/ww/hyperskill_probes/runs/colab_v6_p2_exp3b_20261221_r1/exp3b_mode_b` (`state_sha256` & `split_sha256` locked)
- Retrieval invariance check: **36/36 exact Top-8 ID & order matches** across G0, G1, G2
- Override SHA-256: G1=`58f2027a2a45` | G2=`c69956950b84`

## 6.1 Offline Skill Content Audit & Coverage Diagnostics

- Total nodes audited: **172** | Active: **92**
- Status (all): `{'supported': 152, 'insufficient_evidence': 7, 'mixed': 4, 'contradicted': 9}` | Status (active): `{'supported': 81, 'mixed': 3, 'contradicted': 4, 'insufficient_evidence': 4}`
- Actually revised (`contradicted` + valid source step IDs): **7** (4.1%) | Active revised: **4** (4.3%)
- Recovery misattributed: **6** total / **4** active
- Placebo fidelity flagged: **0**
- Eval task coverage by revised active entries: **24/36 tasks**, **37/288 retrieval slots**
- Length match (revised entries only): orig=`2836` chars (~`711` tok) | G1=`4395` chars (~`1101` tok) | G2=`4406` chars (~`1103` tok)
- Audit+rewrite overhead: `190` LLM calls, `280204` in-tok, `60444` out-tok, parse failures=`0`

| Source Family | Total | Revised | Active | Active Revised |
|---|---:|---:|---:|---:|
| `look_at_obj_in_light` | 22 | 1 | 11 | 1 |
| `pick_and_place_simple` | 29 | 0 | 9 | 0 |
| `pick_clean_then_place_in_recep` | 36 | 0 | 20 | 0 |
| `pick_cool_then_place_in_recep` | 30 | 1 | 21 | 1 |
| `pick_heat_then_place_in_recep` | 38 | 5 | 16 | 2 |
| `pick_two_obj_and_place` | 17 | 0 | 15 | 0 |

### Revised Active Entries Retrieved in Eval

| Skill ID | Name | Source Family | Slots Retrieved | Orig -> G1 -> G2 (chars) |
|---|---|---|---:|---|
| `sk_a39ad75b7ce0` | Clear Obstruction Before Placement | `pick_cool_then_place_in_recep` | 15 | 445 -> 774 -> 764 (+1.3%) |
| `sk_e220b7b0ff09` | Clear Appliance Before Use | `pick_heat_then_place_in_recep` | 14 | 375 -> 410 -> 470 (-12.8%) |
| `sk_e2fa129c5d35` | Activate Environment Before Inspecting | `look_at_obj_in_light` | 4 | 376 -> 747 -> 696 (+7.3%) |
| `sk_b05a6282010c` | Multi-Step State Tracking | `pick_heat_then_place_in_recep` | 4 | 396 -> 508 -> 529 (-4.0%) |

## 6.2 Final Task Performance (G0 / G1 / G2)

| Group | Overall SR | pick | look | clean | heat | cool | two | `#Steps` | Inv | NH | Rep | Calls (tot/avg) | Tokens | Mem Chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `G0_original` | **27/36 (75.0%)** | 6/6 | 6/6 | 6/6 | 0/6 | 6/6 | 3/6 | 14.75 | 64 | 64 | 12 | 531 (14.8) | 791,266 | 3886 |
| `G1_placebo` | **26/36 (72.2%)** | 6/6 | 6/6 | 6/6 | 0/6 | 5/6 | 3/6 | 15.25 | 78 | 78 | 22 | 549 (15.2) | 840,004 | 4091 |
| `G2_evidence` | **32/36 (88.9%)** | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | 3/6 | 12.56 | 44 | 44 | 13 | 452 (12.6) | 663,346 | 4106 |

## 6.3 Local State-Change Mechanism Metrics (Heat & All State-Change Families)

| Group | Scope | N | Attempted | Valid State | Explicit OK | 1st Valid Step | Recovered | OK->Fail Downstream | `no_comply / env_fail / ok_fail / ok_ok` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `G0_original` | Heat | 6 | 6 | 0 | 0 | - | 0 | 0 | 0 / 6 / 0 / 0 |
| `G0_original` | All-SC | 24 | 24 | 18 | 18 | 7.83 | 1 | 0 | 0 / 6 / 0 / 18 |
| `G1_placebo` | Heat | 6 | 6 | 0 | 0 | - | 0 | 0 | 0 / 6 / 0 / 0 |
| `G1_placebo` | All-SC | 24 | 24 | 18 | 17 | 7.50 | 0 | 0 | 0 / 7 / 0 / 17 |
| `G2_evidence` | Heat | 6 | 6 | 6 | 6 | 11.33 | 5 | 1 | 0 / 0 / 1 / 5 |
| `G2_evidence` | All-SC | 24 | 24 | 24 | 24 | 8.54 | 5 | 1 | 0 / 0 / 1 / 23 |

## 6.4 Paired Comparisons (Exact McNemar)

| Subset | Contrast | N | W/L/T | Net | Δpp | exact p |
|---|---|---:|---|---:|---:|---:|
| all | `G2_vs_G0` | 36 | 5/0/31 | +5 | +13.9 | 0.062500 |
| all | `G2_vs_G1` | 36 | 6/0/30 | +6 | +16.7 | 0.031250 |
| all | `G1_vs_G0` | 36 | 0/1/35 | -1 | -2.8 | 1.000000 |
| covered | `G2_vs_G0` | 24 | 5/0/19 | +5 | +20.8 | 0.062500 |
| covered | `G2_vs_G1` | 24 | 6/0/18 | +6 | +25.0 | 0.031250 |
| covered | `G1_vs_G0` | 24 | 0/1/23 | -1 | -4.2 | 1.000000 |
| uncovered | `G2_vs_G0` | 12 | 0/0/12 | +0 | +0.0 | 1.000000 |
| uncovered | `G2_vs_G1` | 12 | 0/0/12 | +0 | +0.0 | 1.000000 |
| uncovered | `G1_vs_G0` | 12 | 0/0/12 | +0 | +0.0 | 1.000000 |

## Per-Task Trace Diagnostics (Heat + Any Changed Tasks)

| Task ID | Family | Covered | G0 | G1 | G2 | G0/G1/G2 Steps | G0/G1/G2 Heat/SC Cat |
|---|---|---|---|---|---|---|---|
| `alfworld_6a1c88491de97405` | `heat` | Y | FAIL | FAIL | OK | 30/30/14 | `complied_env_failed` / `complied_env_failed` / `local_ok_task_ok` |
| `alfworld_d3f283e809af359b` | `heat` | Y | FAIL | FAIL | OK | 30/30/8 | `complied_env_failed` / `complied_env_failed` / `local_ok_task_ok` |
| `alfworld_e9f45e4e1d4402f5` | `heat` | Y | FAIL | FAIL | OK | 30/30/25 | `complied_env_failed` / `complied_env_failed` / `local_ok_task_ok` |
| `alfworld_02f08b87268e48d3` | `heat` | Y | FAIL | FAIL | FAIL | 30/30/30 | `complied_env_failed` / `complied_env_failed` / `local_ok_task_failed` |
| `alfworld_897c06eeb0ea8d66` | `heat` | Y | FAIL | FAIL | OK | 30/30/16 | `complied_env_failed` / `complied_env_failed` / `local_ok_task_ok` |
| `alfworld_57f3bdca5589b66d` | `heat` | Y | FAIL | FAIL | OK | 30/30/12 | `complied_env_failed` / `complied_env_failed` / `local_ok_task_ok` |
| `alfworld_dfcd805351d8fd53` | `cool` | Y | OK | FAIL | OK | 29/30/28 | `local_ok_task_ok` / `complied_env_failed` / `local_ok_task_ok` |
