# TAGE-Skill

Disagreement-gated difference-in-differences (DiD) log-odds margin attribution, agreement-anchored difficulty baseline (`C8`), and coverage-scaled aging self-deduplication (`C6/C7`) for online LLM agent skill memory — with no hypergraph maintenance, no merge LLM calls, and no oracle success filter.

## Core Mechanism

1. **Full-trajectory disagreement gate (`C2`)**: Compares executed actions against the no-memory policy `S = empty` across all steps (`actions_equal` supports ALFWorld commands, WebShop query Jaccard, and AppWorld AST/API call signatures).
2. **DiD log-odds decision margin (`C1`)**: Scores each retrieved item `s_i` by leave-one-out change in log-odds margin between `a_t` and `a_alt` (`vllm_prompt_logprobs` with `dM_tot > 0.25` low-margin skip and `1.0`-nat denominator floor; black-box `Mode B` fallback).
3. **Agreement-anchored `r_ref` & asymmetric drift (`C3/C8`)**: Updates the k-NN difficulty baseline only on agreement episodes (`T_diff = empty`) and cold start (`ep < 5`), with `eta_pos = 0.5, eta_neg = 1.0`.
4. **Exposure-triggered aging & single-demotion quarantine (`C6/C7`)**: Coverage-scaled idle decay (`delta_idle * sqrt(n_probed / n_diff)`) with at most one demotion per retrieved set, breaking ties toward newer duplicates.

## Repository Layout

- `tage_skill/core.py`: Core `TageScorer`, `TageLedger`, AST/API-signature `actions_equal`, and `@BATCH` stdio bridge transport.
- `scripts/launch_colab_probes.py`: Parallel SSH stdio-bridge launcher (`gzip` + `Semaphore(12)` + `@BATCH`) for Colab/vLLM OpenAI-compatible endpoints.
- `scripts/probe_v6_tage_offline.py`: Stage-1 offline diagnostic probe (ALFWorld + WebShop).
- `scripts/run_v6_tage_alf.py`: ALFWorld-134 online evolution & ablation runner.
- `scripts/run_v6_tage_ws.py`: WebShop-100 raw unfiltered acid-test runner.
- `scripts/run_v7_appworld.py`: Phase 1 AppWorld online runner (`dev` / `test_normal`).
- `scripts/summarize_v6.py`, `scripts/summarize_v6_ablation.py`, `scripts/summarize_v7_appworld.py`: Result aggregators reporting `SR` / `TGC` / `SGC`, `#Steps`, `#Calls`, and exact McNemar p-values.
- `scripts/run_v5_alf_online.py`: Shared `OnlineFlatStore` and transport helpers.
- `tests/test_v6.py`, `tests/test_v7_appworld.py`: Offline unit, mock, and atomic resume verification tests (0 API calls).
- `results/`: Verified Stage-1 and Stage-2 Markdown summaries.

## Verified Results (`Qwen/Qwen4-35B-A3B-FP8` + `Qwen/Qwen3-Embedding-4B`)

### ALFWorld-134 Online Evolution (from empty store, `K=8`)

| Arm | N | SR | `#Steps` | `#Calls (act+ovh)` | `pick_heat` (23) | `look_obj` (18) | `pair_cos (>=0.7)` | `quar (fk/idle)` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `v5_alf_online_hs_full` | 134 | 85.1% | 13.75 | 16.3 (13.7+2.6) | 52.2% (12/23) | 100.0% (18/18) | 0.395 (5.9%) | — |
| `v5_alf_online_pruned_q3` | 134 | 85.1% | 14.29 | 15.3 (14.3+1.0) | 39.1% (9/23) | 94.4% (17/18) | 0.721 (61.4%) | — |
| `v6_alf_q3_openloop_prune` | 134 | 82.8% | 13.60 | 14.6 (13.6+1.0) | 43.5% (10/23) | 94.4% (17/18) | 0.668 (35.2%) | 59 (21/38) |
| `v6_alf_q3_tage_no_idle` | 134 | 80.6% | 15.15 | 45.5 (15.1+30.3) | 30.4% (7/23) | 88.9% (16/18) | 0.695 (45.7%) | 31 (9/22) |
| `v6_alf_q3_tage_no_c8` | 134 | 83.6% | 13.85 | 43.8 (13.9+30.0) | 43.5% (10/23) | 94.4% (17/18) | 0.646 (28.1%) | 77 (19/58) |
| `v6_alf_q3_tage_mode_b` | 134 | 84.3% | 14.18 | 36.3 (14.2+22.1) | 56.5% (13/23) | 94.4% (17/18) | 0.679 (41.8%) | 84 (28/56) |
| **`v6_alf_q3_tage` (Full)** | 134 | **89.6%** | **13.00** | 42.9 (13.0+29.9) | **73.9% (17/23)** | **100.0% (18/18)** | 0.662 (35.0%) | 63 (14/49) |

Exact McNemar contrasts vs `v6_alf_q3_tage`: `no_idle` (`-9.0 pp, p=0.0075`), `openloop_prune` (`-6.7 pp, p=0.0352`), `no_c8` (`-6.0 pp, p=0.0963`), `mode_b` (`-5.2 pp, p=0.1671`).

### WebShop-100 Raw Unfiltered Acid Test (`K=4`, 2 repeats, no oracle filter, no MMR)

| Arm | N (`r1/r2`) | mean SR / rew | `#Steps` | `#Calls (act+tage)` | `bought%` | `zero_real_sk%` | `q3_sk cos` |
|---|---:|---|---:|---:|---:|---:|---:|
| `v6_ws_q3_raw_tage` | 100/100 | **34.5% / 0.575** | 7.18 | 20.2 (7.2+13.1) | 80.0% | 54.2% | 0.782 |
| `v6_ws_m12_raw_tage` | 100/100 | 30.5% / 0.570 | 7.23 | 20.0 (7.2+12.8) | 80.0% | 54.8% | 0.724 |

Against the oracle-filtered `v5_ws_q3_k4_realsucc` (`29.0%`), `v6_ws_q3_raw_tage` improves by `+5.5 pp` (`+14/-3`, exact McNemar `p=0.0127`).

## Phase 1: AppWorld (`dev=57` Complete)

Full summary: [results/phase1_appworld_dev.md](results/phase1_appworld_dev.md) (`colab_v7_aw_dev_pro6000`, `err/rt = 0/0`).

| Arm | N | TGC (SR) | SGC (scenarios) | `#Steps` | `#Calls (act+ovh)` | `pair_cos (>=0.7)` | `quar (fk/idle)` | `tot_Mtok` |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `v7_aw_base` | 57 | 22.8% | 10.5% (2/19) | 23.09 | 23.1 (23.1+0.0) | - | - | 5.92 |
| `v7_aw_q3_openloop_prune` | 57 | 40.4% | 15.8% (3/19) | 20.32 | 21.3 (20.3+1.0) | 0.529 (9.9%) | 53 (46/7) | 6.54 |
| **`v7_aw_q3_tage`** | 57 | **43.9%** | **26.3% (5/19)** | 20.47 | 58.1 (20.5+37.6) | 0.559 (15.7%) | 42 (28/14) | 17.29 |
| `v7_aw_q3_tage_mode_b` | 57 | 35.1% | 15.8% (3/19) | 21.11 | 50.4 (21.1+29.2) | 0.546 (16.4%) | 49 (45/4) | 14.25 |

Exact McNemar contrasts vs `v7_aw_q3_tage`: `base` (`+21.1 pp, p=0.001831`), `openloop_prune` (`+3.5 pp, p=0.7539`), `mode_b` (`+8.8 pp, p=0.3323`).

```bash
COLAB_API_KEY="$YOUR_KEY" python3 scripts/launch_colab_probes.py \
  --suite v7_appworld \
  --base-url "$YOUR_VLLM_BASE_URL" \
  --model Qwen/Qwen4-35B-A3B-FP8 \
  --embed-model Qwen/Qwen3-Embedding-4B \
  --transport ssh-bridge \
  --split dev \
  --tage-mode logprob \
  --disable-thinking \
  --run-tag colab_v7_aw_dev
```
