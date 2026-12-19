# ALFWorld-134 TAGE-Skill v2 Ablation (`colab_v6_ablation_pro6000`)

| Arm | N | SR | Δ vs Full | `#Steps` | `#Calls (act+ovh)` | `pick_heat` (23) | `look_obj` (18) | `pair_cos (>=0.7)` | `quar (fk/idle)` | `anchors (r_ref med)` | `tot_Mtok` | `err/rt` |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---:|---:|
| `v6_alf_q3_tage` | 134 | **89.6%** | 0.0 | 13.00 | 42.9 (13.0+29.9) | 73.9% (17/23) | 100.0% (18/18) | 0.662 (35.0%) | 63 (14/49) | 20 (0.885) | 6.21 | 0/0 |
| `v6_alf_q3_tage_no_c8` | 134 | **83.6%** | -6.0 | 13.85 | 43.8 (13.9+30.0) | 43.5% (10/23) | 94.4% (17/18) | 0.646 (28.1%) | 77 (19/58) | 134 (0.950) | 6.50 | 0/0 |
| `v6_alf_q3_tage_no_idle` | 134 | **80.6%** | -9.0 | 15.15 | 45.5 (15.1+30.3) | 30.4% (7/23) | 88.9% (16/18) | 0.695 (45.7%) | 31 (9/22) | 23 (0.890) | 6.76 | 0/0 |
| `v6_alf_q3_tage_mode_b` | 134 | **84.3%** | -5.2 | 14.18 | 36.3 (14.2+22.1) | 56.5% (13/23) | 94.4% (17/18) | 0.679 (41.8%) | 84 (28/56) | 19 (0.818) | 5.43 | 0/0 |
| `v6_alf_q3_openloop_prune` | 134 | **82.8%** | -6.7 | 13.60 | 14.6 (13.6+1.0) | 43.5% (10/23) | 94.4% (17/18) | 0.668 (35.2%) | 59 (21/38) | 134 (0.835) | 2.83 | 0/0 |
| `v5_alf_online_pruned_q3` | 134 | **85.1%** | -4.5 | 14.29 | 15.3 (14.3+1.0) | 39.1% (9/23) | 94.4% (17/18) | 0.721 (61.4%) | - | - | 3.01 | 0/0 |
| `v5_alf_online_hs_full` | 134 | **85.1%** | -4.5 | 13.75 | 16.3 (13.7+2.6) | 52.2% (12/23) | 100.0% (18/18) | 0.395 (5.9%) | - | - | 2.98 | 0/0 |

## Paired exact McNemar Contrasts

| Contrast | N | Δpp | +/− | exact McNemar p |
|---|---:|---:|---|---:|
| `v6_alf_q3_tage_no_c8` vs `v6_alf_q3_tage` | 134 | -6.0 | +5/-13 | 0.09625 |
| `v6_alf_q3_tage_no_c8` vs `v6_alf_q3_openloop_prune` | 134 | +0.7 | +9/-8 | 1 |
| `v6_alf_q3_tage_no_idle` vs `v6_alf_q3_tage` | 134 | -9.0 | +3/-15 | 0.007538 |
| `v6_alf_q3_tage_no_idle` vs `v6_alf_q3_openloop_prune` | 134 | -2.2 | +6/-9 | 0.6072 |
| `v6_alf_q3_tage_mode_b` vs `v6_alf_q3_tage` | 134 | -5.2 | +6/-13 | 0.1671 |
| `v6_alf_q3_tage_mode_b` vs `v6_alf_q3_openloop_prune` | 134 | +1.5 | +11/-9 | 0.8238 |

## Per-Family SR & Quarantine Safety (`heat_q` / `look_q`)

| Family | N | `tage` | `tage_no_c8` | `tage_no_idle` | `tage_mode_b` | `openloop_prune` |
|---|---:|---:|---:|---:|---:|---:|
| `look_at_obj_in_light` | 18 | 100% (18/18) | 94% (17/18) | 89% (16/18) | 94% (17/18) | 94% (17/18) |
| `pick_and_place_simple` | 24 | 96% (23/24) | 96% (23/24) | 100% (24/24) | 100% (24/24) | 92% (22/24) |
| `pick_clean_then_place_in_recep` | 31 | 94% (29/31) | 97% (30/31) | 94% (29/31) | 100% (31/31) | 97% (30/31) |
| `pick_cool_then_place_in_recep` | 21 | 90% (19/21) | 95% (20/21) | 86% (18/21) | 67% (14/21) | 90% (19/21) |
| `pick_heat_then_place_in_recep` | 23 | 74% (17/23) | 43% (10/23) | 30% (7/23) | 57% (13/23) | 43% (10/23) |
| `pick_two_obj_and_place` | 17 | 82% (14/17) | 71% (12/17) | 82% (14/17) | 82% (14/17) | 76% (13/17) |

- `v6_alf_q3_tage`: `quar=63`, `heat_q=2`, `look_q=0`, `modes={'credit_pos': 308, 'idle_decay_partial': 331, 'credit_neg': 40, 'idle_decay': 269, 'unprobed_skip': 104}`
- `v6_alf_q3_tage_no_c8`: `quar=77`, `heat_q=2`, `look_q=0`, `modes={'idle_decay': 297, 'unprobed_skip': 90, 'idle_decay_partial': 337, 'credit_pos': 264, 'credit_neg': 64}`
- `v6_alf_q3_tage_no_idle`: `quar=31`, `heat_q=2`, `look_q=0`, `modes={'unprobed_skip': 718, 'credit_pos': 262, 'credit_neg': 70}`
- `v6_alf_q3_tage_mode_b`: `quar=84`, `heat_q=2`, `look_q=1`, `modes={'idle_decay': 339, 'credit_pos': 240, 'idle_decay_partial': 409, 'credit_neg': 64}`
- `v6_alf_q3_openloop_prune`: `quar=59`, `heat_q=2`, `look_q=1`, `modes={'credit_pos': 874, 'credit_neg': 176}`
