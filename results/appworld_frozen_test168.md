# AppWorld Frozen `test_normal` Summary (`colab_v7_aw_frozen_test168_20261220_r1`)

| Arm | TGC (SR) | SGC (scenarios) | `#Steps` | `#Calls (tr/te)` | `test_Mtok` | `pair_cos (>=0.7)` | `active` | `quar (fk/idle; sk/mk)` | `dev_skill%` | `test_skill%` | `from_fail%` | `emp/err` |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| `v7_aw_ft_base` (Base (No-Memory)) | **47/168 (27.98%)** | 5/56 (8.93%) | 22.05 | 0.0/22.0 | 15.40 | - | - | - | - | - | - | 2/0 |
| `v7_aw_ft_noprune` (Flat-NoPrune) | **54/168 (32.14%)** | 9/56 (16.07%) | 21.86 | 22.6/21.9 | 19.33 | 0.672 (36.0%) | 185 | 0 (0/0; 0/0) | 29.8% | 15.6% | 84.4% | 10/0 |
| `v7_aw_ft_openloop` (OpenLoop-Prune) | **49/168 (29.17%)** | 7/56 (12.50%) | 21.79 | 21.9/21.8 | 19.13 | 0.578 (19.5%) | 140 | 63 (42/21; 23/40) | 32.7% | 32.3% | 67.7% | 10/0 |
| `v7_aw_ft_mode_a` (TAGE Mode A (0.0)) | **61/168 (36.31%)** | 10/56 (17.86%) | 20.84 | 59.4/20.8 | 18.42 | 0.537 (10.2%) | 129 | 65 (23/42; 15/50) | 41.4% | 41.2% | 58.8% | 19/0 |
| `v7_aw_ft_mode_b` (TAGE Mode B (0.0)) | **69/168 (41.07%)** | 13/56 (23.21%) | 20.72 | 51.4/20.7 | 18.03 | 0.539 (6.2%) | 125 | 73 (54/19; 17/56) | 50.7% | 53.4% | 46.6% | 8/0 |

## Paired Contrasts (Exact McNemar & Leave-One-Scenario-Out Δpp Range)

| Contrast | Δpp | `+/−` | exact McNemar p | Scenario W/T/L | LOSO Δpp range |
|---|---:|---|---:|---|---|
| `v7_aw_ft_mode_a` vs `v7_aw_ft_base` | +8.33 | +24/−10 | 0.024307 | 18/32/6 | [+7.27, +9.70] |
| `v7_aw_ft_mode_a` vs `v7_aw_ft_noprune` | +4.17 | +19/−12 | 0.281042 | 11/39/6 | [+3.03, +4.85] |
| `v7_aw_ft_mode_a` vs `v7_aw_ft_openloop` | +7.14 | +27/−15 | 0.088430 | 19/28/9 | [+6.06, +9.09] |
| `v7_aw_ft_mode_b` vs `v7_aw_ft_base` | +13.10 | +30/−8 | 0.000472 | 15/41/0 | [+11.52, +13.33] |
| `v7_aw_ft_mode_b` vs `v7_aw_ft_noprune` | +8.93 | +24/−9 | 0.013531 | 16/34/6 | [+7.27, +9.70] |
| `v7_aw_ft_mode_b` vs `v7_aw_ft_openloop` | +11.90 | +30/−10 | 0.002221 | 17/35/4 | [+10.91, +13.33] |
| `v7_aw_ft_mode_b` vs `v7_aw_ft_mode_a` | +4.76 | +22/−14 | 0.242985 | 13/35/8 | [+3.03, +6.06] |
