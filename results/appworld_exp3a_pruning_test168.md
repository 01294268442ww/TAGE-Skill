# Experiment 3A: Same-Pool Snapshot Pruning (`colab_v7_aw_exp3a_test168_20261221_r1`, split=`test_normal`)

| Arm | Pool | Kept / Dropped | TGC (SR) | SGC | `#Steps` | `#Calls` | `Mtok` | `pair_cos (>=0.7)` | `skill%` | `from_fail%` | `emp/err` |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `v7_aw_ft_mode_b` (ref: TAGE-Selected) | mode_b | 125 / 73 | **69/168 (41.07%)** | 13/56 (23.21%) | 20.72 | 20.7 | - | - | - | - | 0/0 |
| `v7_aw_ft_noprune` (ref: Keep-All) | noprune | 185 / 0 | **54/168 (32.14%)** | 9/56 (16.07%) | 21.86 | 21.9 | - | - | - | - | 0/0 |
| `exp3a_mb_keepall` (Mode B Pool Keep-All (198/0)) | mode_b | 198 / 0 | **53/168 (31.55%)** | 8/56 (14.29%) | 21.52 | 21.5 | 18.29 | 0.664 (33.3%) | 19.6% | 80.4% | 12/0 |
| `exp3a_mb_rand_s42` (Mode B Pool Random-125 s42) | mode_b | 125 / 73 | **57/168 (33.93%)** | 7/56 (12.50%) | 21.55 | 21.6 | 18.09 | 0.640 (28.5%) | 28.3% | 71.7% | 16/0 |
| `exp3a_mb_rand_s43` (Mode B Pool Random-125 s43) | mode_b | 125 / 73 | **52/168 (30.95%)** | 9/56 (16.07%) | 21.36 | 21.4 | 19.05 | 0.660 (32.8%) | 16.6% | 83.4% | 18/0 |
| `exp3a_mb_rand_s44` (Mode B Pool Random-125 s44) | mode_b | 125 / 73 | **47/168 (27.98%)** | 8/56 (14.29%) | 22.04 | 22.0 | 18.75 | 0.657 (29.6%) | 20.8% | 79.2% | 15/0 |
| `exp3a_mb_inverted` (Mode B Pool Inverted-TAGE (73/125)) | mode_b | 73 / 125 | **50/168 (29.76%)** | 6/56 (10.71%) | 21.64 | 21.6 | 18.80 | 0.687 (44.3%) | 12.5% | 87.5% | 7/0 |
| `exp3a_np_rand_s42` (NoPrune Pool Random-125 s42) | noprune | 125 / 60 | **59/168 (35.12%)** | 8/56 (14.29%) | 21.77 | 21.8 | 18.64 | 0.648 (25.4%) | 20.4% | 79.6% | 12/0 |
| `exp3a_np_rand_s43` (NoPrune Pool Random-125 s43) | noprune | 125 / 60 | **47/168 (27.98%)** | 7/56 (12.50%) | 21.79 | 21.8 | 18.33 | 0.627 (24.2%) | 16.7% | 83.3% | 18/0 |
| `exp3a_np_rand_s44` (NoPrune Pool Random-125 s44) | noprune | 125 / 60 | **59/168 (35.12%)** | 11/56 (19.64%) | 22.08 | 22.1 | 18.89 | 0.670 (36.5%) | 16.7% | 83.3% | 16/0 |

## Random Pruning Seed Aggregates

- `mode_b_random` (3 seeds): TGC **30.95% ± 2.98%**, SGC 14.29% ± 1.79%
- `noprune_random` (3 seeds): TGC **32.74% ± 4.12%**, SGC 15.48% ± 3.71%

## Paired Contrasts (Exact McNemar & LOSO Δpp Range)

| Contrast | Δpp | `+/−` | exact McNemar p | Scenario W/T/L | LOSO Δpp range |
|---|---:|---|---:|---|---|
| `v7_aw_ft_mode_b (TAGE-Selected 125/73)` vs `exp3a_mb_keepall` | +9.52 | +26/−10 | 0.011331 | 17/33/6 | [+8.48, +10.30] |
| `v7_aw_ft_mode_b (TAGE-Selected 125/73)` vs `exp3a_mb_rand_s42` | +7.14 | +28/−16 | 0.096142 | 16/34/6 | [+6.06, +8.48] |
| `v7_aw_ft_mode_b (TAGE-Selected 125/73)` vs `exp3a_mb_rand_s43` | +10.12 | +27/−10 | 0.007632 | 16/36/4 | [+9.09, +10.91] |
| `v7_aw_ft_mode_b (TAGE-Selected 125/73)` vs `exp3a_mb_rand_s44` | +13.10 | +29/−7 | 0.000313 | 19/32/5 | [+12.12, +13.94] |
| `v7_aw_ft_mode_b (TAGE-Selected 125/73)` vs `exp3a_mb_inverted` | +11.31 | +26/−7 | 0.001319 | 22/29/5 | [+10.30, +12.73] |
| `exp3a_np_rand_s42` vs `v7_aw_ft_noprune (Keep-All 185/0)` | +2.98 | +25/−20 | 0.551484 | 13/33/10 | [+1.21, +4.24] |
| `exp3a_np_rand_s43` vs `v7_aw_ft_noprune (Keep-All 185/0)` | -4.17 | +13/−20 | 0.296206 | 10/34/12 | [-4.85, -3.03] |
| `exp3a_np_rand_s44` vs `v7_aw_ft_noprune (Keep-All 185/0)` | +2.98 | +18/−13 | 0.473130 | 14/36/6 | [+1.82, +4.24] |
