# Stage-2 (v6) TAGE-Skill v2 Summary (`colab_v6_main_pro6000`)

## ALFWorld-134 Online Evolution (`K=8`, from empty store)

> Verified baselines: `v2_base=78.0%` | `v5_alf_online_hs_full=85.1% (pick_heat=52.2%, look=100.0%, pair_cos=0.395, ovh=2.6c)` | `v5_alf_online_pruned_q3=85.1% (pick_heat=39.1%, look=94.4%, pair_cos=0.721, ovh=1.0c)`

| Arm | N | SR | `#Steps` | `#Calls (act+ovh)` | `pick_heat` / `look_obj` | `pair_cos (>=0.7)` | Q1→Q4 `pair_cos` | `quarantined` | `ovh_c/ep` (`tage_c`) | `diff_ep%` | `err/rt` |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| `v6_alf_q3_tage` | 134 | **89.6%** | 13.00 | 42.9 (13.0+29.9) | 73.9% (23) / 100.0% (18) | 0.662 (35.0%) | 0.67→0.66→0.66→0.66 | 63 | 29.9 (28.9) | 88.1% | 0/0+0 |
| `v6_alf_q3_openloop_prune` | 134 | **82.8%** | 13.60 | 14.6 (13.6+1.0) | 43.5% (23) / 94.4% (18) | 0.668 (35.2%) | 0.66→0.68→0.69→0.65 | 59 | 1.0 (0.0) | 0.0% | 0/0+0 |

### ALFWorld Paired Contrasts

| Contrast | N | Δpp | +/− | exact McNemar p |
|---|---:|---:|---|---:|
| `v6_alf_q3_tage` vs `v6_alf_q3_openloop_prune` | 134 | +6.7 | +12/-3 | 0.03516 |
| `v6_alf_q3_tage` vs `v5_alf_online_pruned_q3` | 134 | +4.5 | +12/-6 | 0.2379 |

## WebShop-100 Raw Unfiltered Acid Test (`K=4`, `max_tokens=256`, NO `realsucc`, NO `MMR`)

> Verified baselines: `v5_ws_base_t256=32.5%/0.597 (bought=83.0%)` | `v5_ws_flat_k4_t256=32.0%/0.569 (bought=81.5%, zero_real=65.6%)` | `v5_ws_q3_k4_realsucc=29.0%/0.547 (sk_cos=0.857)` | `v5_ws_q3_k4_realsucc_mmr=33.0%/0.566 (sk_cos=0.571)`

| Arm | N (r1/r2) | mean SR / rew | `#Steps` | `#Calls (act+tage)` | `bought%` | `inv_eps%` | `zero_real_sk%` | `q3_sk cos` | `quar (zero_real prec)` | `tage_c/ep` | `diff_ep%` | `err/rt` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `v6_ws_q3_raw_tage` | 100/100 | **34.5% / 0.575** | 7.18 | 20.2 (7.2+13.1) | 80.0% | 7.0% | 54.2% | 0.782 | 96 (49% (37/76)) | 13.1 | 59.0% | 0/0+0 |
| `v6_ws_m12_raw_tage` | 100/100 | **30.5% / 0.570** | 7.23 | 20.0 (7.2+12.8) | 80.0% | 9.5% | 54.8% | 0.724 | 78 (57% (36/63)) | 12.8 | 58.5% | 0/0+0 |
