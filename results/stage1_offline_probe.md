# Stage-1 Offline TAGE-Skill v2 Probe (`colab_v6_stage1_probe`)

> Resolved scorer mode: `vllm_prompt_logprobs` | ALFWorld N=30 | WebShop N=30 (syn/uniq/mk/slot conditioned on diff eps)

| Benchmark & Operator | `diff_ep%` (`step%`) | `naive3_miss%` (`C2`) | syn(`cos>=0.8`) med/mean (n) | uniq(`cos<0.6`) med/mean (n) | `mk_hit%` (`C1`) | `slot1 / other` | `mixed_pol%` (`C5`) | `calls / lat(s)` |
|---|---:|---:|---|---|---:|---|---:|---:|
| ALFWorld · Mode A (DiD Margin) | 96.7% (29.0%) | 20.7% | 0.2906/0.4112 (124) | 0.1307/0.1307 (2) | 54.8% (42) | 0.4589 / 0.4064 | 37.8% | 74.0 / 367.31s |
| ALFWorld · Mode A-naive (log p(a_t)) | 96.7% (29.0%) | 20.7% | 0.112/0.2679 (124) | 0.0001/0.0001 (2) | 38.1% (42) | 0.29 / 0.3023 | 37.5% | 74.0 / 367.31s |
| ALFWorld · Mode B (discrete flip) | 96.7% (29.0%) | 20.7% | 1.0/0.7177 (124) | 0.5/0.5 (2) | 64.3% (42) | 0.7931 / 0.7291 | 43.2% | 74.0 / 367.31s |
| WebShop · Mode A (DiD Margin) | 76.7% (17.4%) | 52.2% | 0.4153/0.4902 (4) | 0.3119/0.4431 (27) | 68.8% (16) | 0.3945 / 0.532 | 30.8% | 29.7 / 190.43s |
| WebShop · Mode A-naive (log p(a_t)) | 76.7% (17.4%) | 52.2% | 0.3822/0.3934 (4) | 0.449/0.4465 (27) | 62.5% (16) | 0.3713 / 0.3403 | 19.0% | 29.7 / 190.43s |
| WebShop · Mode B (discrete flip) | 76.7% (17.4%) | 52.2% | 1.0/1.0 (4) | 1.0/0.6667 (27) | 75.0% (16) | 0.7391 / 0.7101 | 25.9% | 29.7 / 190.43s |
