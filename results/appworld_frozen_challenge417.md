# AppWorld Frozen `test_challenge` Summary (`colab_v7_aw_frozen_challenge417_20261221_r1`)

| Arm | TGC (SR) | SGC (scenarios) | `#Steps` | `#Calls (tr/te)` | `test_Mtok` | `pair_cos (>=0.7)` | `active` | `quar (fk/idle; sk/mk)` | `test_skill%` | `from_fail%` | `emp/err` |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| `v7_aw_fc_base` (Base (No-Memory)) | **53/417 (12.71%)** | 6/139 (4.32%) | 23.37 | 0.0/23.4 | 44.82 | - | - | - | - | - | 17/0 |
| `v7_aw_fc_noprune` (Flat-NoPrune) | **58/417 (13.91%)** | 8/139 (5.76%) | 23.47 | 22.6/23.5 | 54.17 | 0.664 (36.8%) | 185 | 0 (0/0; 0/0) | 14.5% | 85.5% | 23/0 |
| `v7_aw_fc_openloop` (OpenLoop-Prune) | **65/417 (15.59%)** | 5/139 (3.60%) | 23.11 | 21.9/23.1 | 53.69 | 0.601 (23.1%) | 140 | 63 (42/21; 23/40) | 36.8% | 63.2% | 13/0 |
| `v7_aw_fc_mode_a` (TAGE Mode A (0.0)) | **69/417 (16.55%)** | 7/139 (5.04%) | 22.76 | 59.4/22.8 | 52.48 | 0.568 (14.0%) | 129 | 65 (23/42; 15/50) | 47.3% | 52.7% | 21/0 |
| `v7_aw_fc_mode_b` (TAGE Mode B (0.0)) | **66/417 (15.83%)** | 10/139 (7.19%) | 23.28 | 51.4/23.3 | 53.91 | 0.546 (7.8%) | 125 | 73 (54/19; 17/56) | 55.4% | 44.6% | 21/0 |

## Paired Contrasts (Exact McNemar & Leave-One-Scenario-Out Δpp Range)

| Contrast | Δpp | `+/−` | exact McNemar p | Scenario W/T/L | LOSO Δpp range |
|---|---:|---|---:|---|---|
| `v7_aw_fc_mode_a` vs `v7_aw_fc_base` | +3.84 | +32/−16 | 0.029305 | 21/107/11 | [+3.38, +4.11] |
| `v7_aw_fc_mode_a` vs `v7_aw_fc_noprune` | +2.64 | +34/−23 | 0.184850 | 20/104/15 | [+2.17, +2.90] |
| `v7_aw_fc_mode_a` vs `v7_aw_fc_openloop` | +0.96 | +29/−25 | 0.683489 | 18/105/16 | [+0.48, +1.45] |
| `v7_aw_fc_mode_b` vs `v7_aw_fc_base` | +3.12 | +35/−22 | 0.111161 | 20/108/11 | [+2.42, +3.62] |
| `v7_aw_fc_mode_b` vs `v7_aw_fc_noprune` | +1.92 | +26/−18 | 0.291215 | 16/113/10 | [+1.21, +2.42] |
| `v7_aw_fc_mode_b` vs `v7_aw_fc_openloop` | +0.24 | +29/−28 | 1.000000 | 14/108/17 | [-0.48, +0.72] |
| `v7_aw_fc_mode_b` vs `v7_aw_fc_mode_a` | -0.72 | +27/−30 | 0.791366 | 17/103/19 | [-1.45, -0.24] |
