# AppWorld External Baselines Summary (`colab_v7_aw_external_test168_20261221_r1`, split=`test_normal`)

| Arm | Train TGC | Pool Size | TGC (SR) | SGC | `#Steps` | `#Calls (tr/te)` | `test_Mtok` | `pair_cos (>=0.7)` | `emp/err` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `v7_aw_ext_ace` (ACE (no-GT, empty-start)) | 44/90 | 214 | **92/168 (54.76%)** | 19/56 (33.93%) | 12.62 | 15.0/12.6 | 24.36 | - | 58/0 |
| `v7_aw_ext_rb` (ReasoningBank (append-only, Q3)) | 37/90 | 266 | **56/168 (33.33%)** | 8/56 (14.29%) | 21.17 | 21.4/21.2 | 19.01 | 0.706 (54.8%) | 14/0 |

## Paired Contrasts vs TAGE-Skill Reference

| Contrast | Δpp | `+/−` | exact McNemar p | Scenario W/T/L | LOSO Δpp range |
|---|---:|---|---:|---|---|
| `v7_aw_ft_mode_b` vs `v7_aw_ext_ace` | -13.69 | +17/−40 | 0.003202 | 9/22/25 | [-15.76, -12.12] |
| `v7_aw_ft_mode_b` vs `v7_aw_ext_rb` | +7.74 | +27/−14 | 0.059584 | 17/31/8 | [+6.06, +9.70] |
| `v7_aw_ft_mode_a` vs `v7_aw_ext_ace` | -18.45 | +17/−48 | 0.000152 | 9/16/31 | [-20.61, -16.97] |
| `v7_aw_ft_mode_a` vs `v7_aw_ext_rb` | +2.98 | +21/−16 | 0.511376 | 13/34/9 | [+1.82, +4.24] |
| `v7_aw_ft_base` vs `v7_aw_ext_ace` | -26.79 | +11/−56 | 0.000000 | 5/17/34 | [-29.09, -25.45] |
| `v7_aw_ft_base` vs `v7_aw_ext_rb` | -5.36 | +15/−24 | 0.199591 | 11/29/16 | [-6.67, -3.64] |
