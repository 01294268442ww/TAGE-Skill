# Phase 1 AppWorld Summary (`colab_v7_aw_dev_pro6000`)

| Arm | N | TGC (SR) | SGC (scenarios) | `#Steps` | `#Calls (act+ovh)` | `pair_cos (>=0.7)` | `quar (fk/idle)` | `tot_Mtok` | `err/rt` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `v7_aw_base` | 57 | **22.8%** | 10.5% (2/19) | 23.09 | 23.1 (23.1+0.0) | - | - | 5.92 | 0/0 |
| `v7_aw_q3_openloop_prune` | 57 | **40.4%** | 15.8% (3/19) | 20.32 | 21.3 (20.3+1.0) | 0.529 (9.9%) | 53 (46/7) | 6.54 | 0/0 |
| `v7_aw_q3_tage` | 57 | **43.9%** | 26.3% (5/19) | 20.47 | 58.1 (20.5+37.6) | 0.559 (15.7%) | 42 (28/14) | 17.29 | 0/0 |
| `v7_aw_q3_tage_mode_b` | 57 | **35.1%** | 15.8% (3/19) | 21.11 | 50.4 (21.1+29.2) | 0.546 (16.4%) | 49 (45/4) | 14.25 | 0/0 |

## Paired exact McNemar Contrasts (TGC)

| Contrast | N | Δpp | +/− | exact McNemar p |
|---|---:|---:|---|---:|
| `v7_aw_q3_tage` vs `v7_aw_base` | 57 | +21.1 | +13/-1 | 0.001831 |
| `v7_aw_q3_tage` vs `v7_aw_q3_openloop_prune` | 57 | +3.5 | +6/-4 | 0.7539 |
| `v7_aw_q3_tage` vs `v7_aw_q3_tage_mode_b` | 57 | +8.8 | +11/-6 | 0.3323 |

## Update Modes & Margin Skip Audit

- `v7_aw_q3_openloop_prune`: `diff_eps=0`, `skip_low=0`, `modes={'credit_pos': 168, 'credit_neg': 272}`
- `v7_aw_q3_tage`: `diff_eps=56`, `skip_low=10`, `modes={'credit_pos': 51, 'idle_decay_partial': 211, 'unprobed_skip': 80, 'credit_neg': 99}`
- `v7_aw_q3_tage_mode_b`: `diff_eps=56`, `skip_low=0`, `modes={'credit_pos': 82, 'idle_decay_partial': 190, 'credit_neg': 169}`
