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
- `scripts/run_v6_p1_alf.py`, `scripts/summarize_v6_p1_alf.py`: P1 ALFWorld-134 extended ablations (`no_margin`, `no_asym`, `global_decay`, `no_cap`), external baselines (`ReAct`, `ReasoningBank`, `AdMem`), and 3-seed task-order replications.
- `scripts/run_v6_tage_ws.py`, `scripts/run_v6_p2_ws.py`, `scripts/summarize_v6_p2_ws.py`: WebShop-100 raw unfiltered acid-test & P2 baseline runners.
- `scripts/run_v6_p2_exp3b.py`, `scripts/summarize_v6_p2_exp3b.py`: P2 Experiment 3B 6-stage sequential forgetting / BWT runner & analyzer on ALFWorld.
- `scripts/run_v7_appworld.py`: Phase 1 AppWorld online runner with independent C8 train → dev support.
- `scripts/summarize_v6.py`, `scripts/summarize_v6_ablation.py`, `scripts/summarize_v7_appworld.py`: Result aggregators reporting `SR` / `TGC` / `SGC`, `#Steps`, `#Calls`, and exact McNemar p-values.
- `scripts/run_v5_alf_online.py`: Shared `OnlineFlatStore` and transport helpers.
- `tests/test_v6.py`, `tests/test_v6_p1_alf.py`, `tests/test_v6_p2_ws.py`, `tests/test_v6_p2_exp3b.py`, `tests/test_v7_appworld.py`, `tests/test_v8_tau2.py`: Offline unit, mock, and atomic resume verification tests (0 API calls).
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
  --split dev --aw-max-tokens 1024 \
  --tage-mode logprob \
  --disable-thinking \
  --run-tag colab_v7_aw_dev
```

### AppWorld dev C8 sensitivity (cold start)

[Verified dev results and paired comparisons](results/appworld_c8_dev.md)
(`colab_v7_aw_c8_dev_20261220_r1`, one matched pass per threshold).

| Threshold | TGC | SGC | Anchors | Mean calls |
|---:|---:|---:|---:|---:|
| 0.0 | 20/57 (35.1%) | 4/19 (21.1%) | 5 | 58.96 |
| 0.3 | 18/57 (31.6%) | 5/19 (26.3%) | 11 | 58.18 |
| 0.4 | 23/57 (40.4%) | 3/19 (15.8%) | 35 | 59.05 |
| 1.0 | 24/57 (42.1%) | 5/19 (26.3%) | 57 | 60.14 |

The strict arm was rerun for this comparison. Threshold 1.0 removes
anchor filtering while retaining attribution. Its lead over 0.4 is one
task. A single ordering leaves the ranking uncertain.

Use `--suite v7_aw_c8` for four independent TAGE runs with the same dev order
and log-probability attribution. After the first five tasks, admit an anchor
when `n_diff_steps / steps <= threshold`. The denominator includes every actor
step. Threshold 0 retains strict agreement. Threshold 1 admits all outcomes
while keeping the attribution and quarantine logic. For a custom threshold,
use `--c8-diff-threshold` on a TAGE worker or the original `v7_appworld` suite.
Its default is 0. The original Base and OpenLoop definitions are unchanged.

Install `appworld_c8.py` and `summarize_v7_c8.py` beside the remote runner along
with the updated `tage_core.py` and `run_v7_appworld.py`. Set `COLAB_API_KEY`
in the launch environment if the service requires it. Use a new run tag for
each configuration. The following run requires both model services.

```bash
python3 scripts/launch_colab_probes.py \
  --suite v7_aw_c8 --split dev --transport ssh-bridge \
  --base-url "$VLLM_BASE_URL" \
  --model Qwen/Qwen4-35B-A3B-FP8 --embed-model Qwen/Qwen3-Embedding-4B \
  --tage-mode logprob --disable-thinking --temperature 0 \
  --aw-max-steps 25 --aw-max-tokens 1024 --overhead-max-tokens 1024 \
  --run-tag "$RUN_TAG"
```

Each worker has a separate flat store, ledger, JSONL, and `run_config.json`.
Resume with matching settings and the same tag. Legacy directories without
a configuration record are preserved for analysis. The summary checks all
four arms against the 57 dev IDs and writes `v7_aw_c8_sensitivity.md` and
`v7_aw_c8_sensitivity.json` in the remote run directory. The diagnostic
`--dry-run` path uses seven dev tasks per worker with a mock model and
does not publish benchmark results. New records distinguish low margins
from missing log probabilities. Earlier logs only counted unprobed tasks.

### C8 training and frozen dev evaluation

The preceding cold-start result used online updates during dev. The current
protocol freezes each threshold's memory at the end of train. Only comparisons
among the four frozen arms hold the evaluation policy fixed. A difference
from the earlier table combines the change in initialization and the change
in dev updates.

[Full C8 comparison](results/appworld_c8_frozen_dev.md) for one fixed task order.
Each group trained on 90 tasks, then evaluated the same 57 dev tasks across
19 scenarios. All 228 frozen evaluations left the training state unchanged.
No test split was run.

| C8 threshold | Train anchors | Cold online TGC | Frozen TGC after train | Difference (pp) | Cold online SGC | Frozen SGC |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 5 | 20/57 (35.09%) | 19/57 (33.33%) | -1.75 | 4/19 | 3/19 |
| 0.3 | 22 | 18/57 (31.58%) | 14/57 (24.56%) | -7.02 | 5/19 | 2/19 |
| 0.4 | 48 | 23/57 (40.35%) | 13/57 (22.81%) | -17.54 | 3/19 | 2/19 |
| 1.0 | 90 | 24/57 (42.11%) | 15/57 (26.32%) | -15.79 | 5/19 | 3/19 |

The original threshold 0 had the highest frozen dev TGC. It solved eight
tasks that 1.0 missed and missed four that 1.0 solved. Both passed three
whole scenarios. The difference column subtracts the cold online rate from
the frozen rate. Each threshold has only one training trajectory, and the
arms already differed on the first training task before any memory retrieval.

Use the same chat and embedding models and a new tag for a new grid.
Pass the same tag again to resume. The launcher also routes the previous
`v7_aw_c8 --split train_dev` combination to this frozen protocol.

```bash
python3 scripts/launch_colab_probes.py \
  --suite v7_aw_c8_frozen --split train_dev --transport ssh-bridge \
  --base-url "$VLLM_BASE_URL" \
  --model Qwen/Qwen4-35B-A3B-FP8 --embed-model Qwen/Qwen3-Embedding-4B \
  --tage-mode logprob --disable-thinking --temperature 0 \
  --aw-max-steps 25 --aw-max-tokens 1024 --overhead-max-tokens 1024 \
  --max-workers 4 --run-tag "$WARM_RUN_TAG"
```

1. Each threshold (0, 0.3, 0.4, 1.0) independently evolves an empty store
   on all 90 train tasks. The original runner is capped at 90. Its legacy
   run_config.json describes the training invocation and is kept intact.
2. The separate frozen runner records the effective policy, train log and
   checkpoint hashes in each worker's `frozen_dev/run_config.json`. To use
   an existing completed train checkpoint, select `--suite v7_aw_c8_frozen
   --split dev` with that run tag. Test splits are rejected.
3. Every dev task starts from the same worker-specific checkpoint.
   Only active nodes are retrieved. The evaluator never updates memory,
   computes attribution probes, extracts skills, changes quarantine status
   or admits new anchors. Each score is used for reporting only. Task indices
   90 through 146 identify the evaluation rows. Ledger counts remain at 90.
4. The summary validates the 57 dev tasks across 19 scenarios, replays
   retrieval and checks state hashes. It writes
   `v7_aw_c8_frozen_sensitivity.json` under the run tag. No result table is
   published for the mock transport. To reproduce the legacy cold-start
   ablation only, keep using the original `--suite v7_aw_c8 --split dev`.

### Frozen dev mechanistic baselines

Full summary: [results/appworld_frozen_baselines_dev.md](results/appworld_frozen_baselines_dev.md) (`colab_v7_aw_frozen_baselines_20261220_r1`, `err = 0`, 0 dev updates).

| Arm | Train TGC | Frozen Dev TGC (SR) | SGC | `#Steps` | `#Calls (tr/dv)` | `dev_Mtok` | `active` | `quar (fk/idle)` | `dev_skill%` | `from_fail%` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `v7_aw_fb_base` | 0/0 | 15/57 (26.32%) | 3/19 (15.79%) | 23.02 | 0.0/23.0 | 5.95 | - | - | - | - |
| `v7_aw_fb_noprune` | 33/90 | 15/57 (26.32%) | 3/19 (15.79%) | 21.98 | 22.6/22.0 | 6.89 | 185 | 0 (0/0) | 29.8% | 70.2% |
| `v7_aw_fb_openloop` | 38/90 | 15/57 (26.32%) | 1/19 (5.26%) | 22.19 | 21.9/22.2 | 6.93 | 140 | 63 (42/21) | 32.7% | 67.3% |
| **`v7_aw_c8_000 (ref)`** | 26/90 | **19/57 (33.33%)** | 3/19 (15.79%) | 21.14 | 59.4/21.1 | 6.22 | 129 | 65 (23/42) | 41.4% | 58.6% |
| **`v7_aw_fb_mode_b`** | 28/90 | **22/57 (38.60%)** | 3/19 (15.79%) | **20.79** | 51.4/20.8 | 6.65 | 125 | 73 (54/19) | **50.7%** | 49.3% |

Paired exact McNemar contrasts (`N=57`): `Mode B (0.0)` vs `noprune` (`+12.28 pp, +9/-2, p=0.0654`), vs `base` (`+12.28 pp, +11/-4, p=0.1185`), vs `openloop` (`+12.28 pp, +12/-5, p=0.1435`), vs `Mode A (0.0)` (`+5.26 pp, +9/-6, p=0.6072`). Both **Mode A** (`prompt_logprobs` DiD) and **Mode B** (black-box flip) are locked for `test_normal=168` frozen evaluation.

Use `--suite v7_aw_frozen_baselines` to run four matched controls under the
same `train=90 -> frozen dev=57` protocol without modifying any protected C8
source file: `v7_aw_fb_base` (no memory, dev only), `v7_aw_fb_noprune`
(append-only Q3 flat store, no scoring/quarantine), `v7_aw_fb_openloop`
(open-loop pruning, `e_i=1`), and `v7_aw_fb_mode_b` (black-box flip, C8
threshold `0.0`). On completion, `--summarize-only` verifies retrieval replay
and immutable training hashes, and prints paired exact McNemar contrasts and
leave-one-scenario-out delta ranges against the completed `v7_aw_c8_000`
reference checkpoint (`colab_v7_aw_c8_train_dev_20261220_r1` by default).

```bash
python3 scripts/launch_colab_probes.py \
  --suite v7_aw_frozen_baselines --split train_dev --transport ssh-bridge \
  --base-url "$VLLM_BASE_URL" \
  --model Qwen/Qwen4-35B-A3B-FP8 --embed-model Qwen/Qwen3-Embedding-4B \
  --disable-thinking --temperature 0 \
  --aw-max-steps 25 --aw-max-tokens 1024 --overhead-max-tokens 1024 \
  --max-workers 4 --run-tag "$BASELINES_RUN_TAG"
```

## Module 3: tau2-bench (`retail=114`, `airline=50`)

Standalone `tau2_env` runner (zero `networkx` / `skill_evolution` dependencies)
using the official `tau2` `Orchestrator`, `UserSimulator`, `run_simulation`, and
`evaluate_simulation` stack:

- `scripts/tau2_tage_core.py`: Canonical tool/message parser & semantic
  `tau2_actions_equal` (transfer summary invariance, policy-tag & ID/price
  sensitivity, content Jaccard), suffix `prompt_logprobs` DiD scorer, C3/C6/C7/C8
  ledger, and flat Q3-embedded skill/mistake store.
- `scripts/run_v8_tau2.py`: Workers `v8_t2_base`, `v8_t2_noprune`,
  `v8_t2_openloop`, `v8_t2_tage` (Mode A `prompt_logprobs`), and `v8_t2_mode_b`
  (Mode B black-box flip). Supports `--split base` (online evolution) and
  `--split train_test` (official split with frozen `test` evaluation).
- `tests/test_v8_tau2.py`: Offline unit tests and real `airline`/`retail` mock
  integration tests.

```bash
python3 scripts/launch_colab_probes.py \
  --suite v8_tau2 --tau2-domain airline --tau2-split base \
  --transport ssh-bridge --base-url "$VLLM_BASE_URL" \
  --model Qwen/Qwen4-35B-A3B-FP8 --embed-model Qwen/Qwen3-Embedding-4B \
  --disable-thinking --temperature 0 \
  --tau2-max-steps 40 --tau2-max-tokens 1024 --overhead-max-tokens 1024 \
  --max-workers 4 --run-tag "$TAU2_RUN_TAG"
```

### Verified `airline` `train_test` Results (`train=30 -> frozen test=20`)

Full summary: [results/tau2_airline_traintest.md](results/tau2_airline_traintest.md) (`colab_v8_tau2_airline_traintest_20261220_r1`, `err = 0`, frozen `test` state invariant).

| Arm | Train SR (30) | Test SR (20) | `#Turns` (te) | `#Calls` (tr/te) | `test_Mtok` | `pair_cos (>=0.7)` | `quar (fk/idle; sk/mk)` | `anc / r_ref` |
|---|---:|---:|---:|---:|---:|---|---|---|
| `v8_t2_base` | 60.0% (18/30) | 40.0% (8/20) | 14.55 | 21.9 / 23.6 | 2.24 | - | - | 0 / - |
| `v8_t2_openloop` | 60.0% (18/30) | **60.0% (12/20)** | 12.90 | 23.0 / 20.6 | 2.18 | 0.601 (14.1%) | 24 (17/7; 19/5) | 30 / 0.681 |
| `v8_t2_tage` (Mode A) | **70.0% (21/30)** | 50.0% (10/20) | 14.60 | 52.0 / 23.4 | 2.56 | 0.686 (46.3%) | 15 (9/6; 13/2) | 5 / 0.950 |
| `v8_t2_mode_b` (Mode B) | **70.0% (21/30)** | 40.0% (8/20) | 13.90 | 40.6 / 22.6 | 2.45 | 0.704 (53.2%) | 22 (21/1; 19/3) | 5 / 0.950 |

Exact McNemar contrasts on `test` (`N=20`): `tage` vs `base` (`+10.0 pp, p=0.6875`), `tage` vs `openloop` (`-10.0 pp, p=0.6875`), `tage` vs `mode_b` (`+10.0 pp, p=0.6875`), `mode_b` vs `openloop` (`-20.0 pp, p=0.2188`). Forensic check confirmed C8 anchor starvation on `airline`: the first 5 train tasks succeeded 5/5 on all arms (`r_ref=0.950`), and tasks 6–30 had `0/25` zero-disagreement episodes for both TAGE arms (`anc=5`), whereas `openloop` ran no probes and admitted `30/30` anchors (`r_ref=0.681`).

## Module 1: AppWorld Frozen `test_normal=168` Evaluator (Zero Retraining)

`scripts/run_v7_frozen_test.py` (`--suite v7_aw_frozen_test`) mounts all five
existing arms read-only against the official `test_normal` split (168 tasks /
56 scenarios × 3, disjoint from `train` and `dev`): `Base`, `Flat-NoPrune`,
`OpenLoop-Prune`, `TAGE Mode A (0.0)`, and `TAGE Mode B (0.0)`.

```bash
python3 scripts/launch_colab_probes.py \
  --suite v7_aw_frozen_test --split test_normal --transport ssh-bridge \
  --base-url "$VLLM_BASE_URL" \
  --model Qwen/Qwen4-35B-A3B-FP8 --embed-model Qwen/Qwen3-Embedding-4B \
  --disable-thinking --temperature 0 \
  --aw-max-steps 25 --aw-max-tokens 1024 --overhead-max-tokens 1024 \
  --max-workers 5 --run-tag "$TEST168_RUN_TAG"
```

### Verified Frozen `test_normal=168` Results

Full summary: [results/appworld_frozen_test168.md](results/appworld_frozen_test168.md) (`colab_v7_aw_frozen_test168_20261220_r1`, `err = 0`, all 4 `train=90` checkpoint SHA-256s unchanged).

| Arm | TGC (SR) | SGC (scenarios) | `#Steps` | `#Calls (tr/te)` | `test_Mtok` | `pair_cos (>=0.7)` | `active` | `quar (fk/idle; sk/mk)` | `dev_skill%` | `test_skill%` | `from_fail%` |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| `v7_aw_ft_base` | 47/168 (27.98%) | 5/56 (8.93%) | 22.05 | 0.0/22.0 | 15.40 | - | - | - | - | - | - |
| `v7_aw_ft_noprune` | 54/168 (32.14%) | 9/56 (16.07%) | 21.86 | 22.6/21.9 | 19.33 | 0.672 (36.0%) | 185 | 0 (0/0; 0/0) | 29.8% | 15.6% | 84.4% |
| `v7_aw_ft_openloop` | 49/168 (29.17%) | 7/56 (12.50%) | 21.79 | 21.9/21.8 | 19.13 | 0.578 (19.5%) | 140 | 63 (42/21; 23/40) | 32.7% | 32.3% | 67.7% |
| **`v7_aw_ft_mode_a`** | **61/168 (36.31%)** | 10/56 (17.86%) | 20.84 | 59.4/20.8 | 18.42 | 0.537 (10.2%) | 129 | 65 (23/42; 15/50) | 41.4% | 41.2% | 58.8% |
| **`v7_aw_ft_mode_b`** | **69/168 (41.07%)** | **13/56 (23.21%)** | **20.72** | 51.4/20.7 | 18.03 | 0.539 (6.2%) | 125 | 73 (54/19; 17/56) | **50.7%** | **53.4%** | 46.6% |

Paired exact McNemar contrasts (`N=168`, 56 scenarios):
- `Mode B (0.0)` vs `Base`: `+13.10 pp` (`+30/-8`, `p=0.000472`, scenario W/T/L `15/41/0`, LOSO `[+11.52, +13.33]`)
- `Mode B (0.0)` vs `OpenLoop-Prune`: `+11.90 pp` (`+30/-10`, `p=0.002221`, scenario W/T/L `17/35/4`, LOSO `[+10.91, +13.33]`)
- `Mode B (0.0)` vs `Flat-NoPrune`: `+8.93 pp` (`+24/-9`, `p=0.013531`, scenario W/T/L `16/34/6`, LOSO `[+7.27, +9.70]`)
- `Mode B (0.0)` vs `Mode A (0.0)`: `+4.76 pp` (`+22/-14`, `p=0.242985`, scenario W/T/L `13/35/8`, LOSO `[+3.03, +6.06]`)
- `Mode A (0.0)` vs `Base`: `+8.33 pp` (`+24/-10`, `p=0.024307`, scenario W/T/L `18/32/6`, LOSO `[+7.27, +9.70]`)
- `Mode A (0.0)` vs `OpenLoop-Prune`: `+7.14 pp` (`+27/-15`, `p=0.088430`, scenario W/T/L `19/28/9`, LOSO `[+6.06, +9.09]`)
- `Mode A (0.0)` vs `Flat-NoPrune`: `+4.17 pp` (`+19/-12`, `p=0.281042`, scenario W/T/L `11/39/6`, LOSO `[+3.03, +4.85]`)

## P0: Same-Pool Snapshot Pruning (Experiment 3A) & External Baselines (`test_normal=168`)

### Experiment 3A: Same-Pool Snapshot Pruning (`colab_v7_aw_exp3a_test168_20261221_r1`, `err = 0`)

Full summary: [results/appworld_exp3a_pruning_test168.md](results/appworld_exp3a_pruning_test168.md). Holds the exact frozen `train=90` candidate pools fixed and masks entries strictly in memory:

| Arm | Pool | Kept / Dropped | TGC (SR) | SGC | `#Steps` | `Mtok` | `pair_cos (>=0.7)` | `skill%` | `from_fail%` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| **`v7_aw_ft_mode_b` (ref: TAGE-Selected)** | mode_b | 125 / 73 | **69/168 (41.07%)** | **13/56 (23.21%)** | **20.72** | 18.03 | 0.539 (6.2%) | 53.4% | 46.6% |
| `exp3a_mb_keepall` | mode_b | 198 / 0 | 53/168 (31.55%) | 8/56 (14.29%) | 21.52 | 18.29 | 0.664 (33.3%) | 19.6% | 80.4% |
| `exp3a_mb_rand_s42/43/44` (3 seeds) | mode_b | 125 / 73 | 30.95% ± 2.98% | 14.29% ± 1.79% | 21.36–22.04 | 18.09–19.05 | 0.640–0.660 | 16.6–28.3% | 71.7–83.4% |
| `exp3a_mb_inverted` (only quarantined) | mode_b | 73 / 125 | 50/168 (29.76%) | 6/56 (10.71%) | 21.64 | 18.80 | 0.687 (44.3%) | 12.5% | 87.5% |
| `v7_aw_ft_noprune` (ref: Keep-All) | noprune | 185 / 0 | 54/168 (32.14%) | 9/56 (16.07%) | 21.86 | 19.33 | 0.672 (36.0%) | 15.6% | 84.4% |
| `exp3a_np_rand_s42/43/44` (3 seeds) | noprune | 125 / 60 | 32.74% ± 4.12% | 15.48% ± 3.71% | 21.77–22.08 | 18.33–18.89 | 0.627–0.670 | 16.7–20.4% | 79.6–83.3% |

Exact McNemar contrasts vs `v7_aw_ft_mode_b`: `exp3a_mb_keepall` (`+9.52 pp, p=0.011331`), `exp3a_mb_rand_s42` (`+7.14 pp, p=0.096142`), `exp3a_mb_rand_s43` (`+10.12 pp, p=0.007632`), `exp3a_mb_rand_s44` (`+13.10 pp, p=0.000313`), `exp3a_mb_inverted` (`+11.31 pp, p=0.001319`). On the `noprune` pool, random dropping yields no systematic gain vs `v7_aw_ft_noprune` (`p=0.5515 / 0.2962 / 0.4731`).

### External Baselines (`colab_v7_aw_external_test168_20261221_r1`, `err = 0`)

Full summary: [results/appworld_external_test168.md](results/appworld_external_test168.md). `ACE` uses the official `ace-appworld` playbook helpers with empty start and zero ground-truth code; `ReasoningBank` uses append-only Qwen3-Embedding-4B cosine top-8 retrieval.

| Arm | Train TGC | Pool Size | TGC (SR) | SGC | `#Steps` | `#Calls (tr/te)` | `test_Mtok` | `mean_mem_chars` | `pair_cos (>=0.7)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v7_aw_ext_ace` (full-playbook, 24K cap) | 44/90 | 214 | **92/168 (54.76%)** | 19/56 (33.93%) | 12.62 | 15.0/12.6 | 24.36 | 24,000 | - |
| `v7_aw_ext_rb` (append-only top-8, Q3) | 37/90 | 266 | 56/168 (33.33%) | 8/56 (14.29%) | 21.17 | 21.4/21.2 | 19.01 | 4,637 | 0.706 (54.8%) |

Exact McNemar contrasts vs `v7_aw_ft_mode_b` (`69/168, 41.07%, 18.03 Mtok`): vs `v7_aw_ext_rb` (`+7.74 pp, +27/-14, p=0.059584, LOSO [+6.06, +9.70]`); vs `v7_aw_ext_ace` (`-13.69 pp, +17/-40, p=0.003202`). Context-regime caveat: `ACE` injects a 24,000-character full playbook on every Actor step (~35% more test tokens than `Mode B`), and its unbounded `ADD`-only playbook reached the 32K training context window after task 49 (`cur_ok=64/90`, peak playbook 120,416 chars). TAGE targets credit-assigned governance and pruning for compact top-K retrieved skill stores, orthogonal to full-context playbook accumulation.

## P1: AppWorld Frozen `test_challenge=417` & ALFWorld-134 Full Ablations / Multi-Seed

### AppWorld Frozen `test_challenge=417` (`err = 0`, zero retraining)

Full summaries: [results/appworld_frozen_challenge417.md](results/appworld_frozen_challenge417.md) (internal 5 arms) and [results/appworld_external_challenge417.md](results/appworld_external_challenge417.md) (external baselines).

| Arm | TGC (SR) | SGC (139 scenarios) | `#Steps` | `#Calls (tr/te)` | `test_Mtok` | `pair_cos (>=0.7)` | `test_skill%` | `from_fail%` |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `v7_aw_fc_base` (ReAct) | 53/417 (12.71%) | 6/139 (4.32%) | 23.37 | 0.0/23.4 | 44.82 | - | - | - |
| `v7_aw_fc_noprune` (Pruned-HS) | 58/417 (13.91%) | 8/139 (5.76%) | 23.47 | 22.6/23.5 | 54.17 | 0.664 (36.8%) | 14.5% | 85.5% |
| `v7_aw_fc_openloop` (Outcome-only) | 65/417 (15.59%) | 5/139 (3.60%) | 23.11 | 21.9/23.1 | 53.69 | 0.601 (23.1%) | 36.8% | 63.2% |
| **`v7_aw_fc_mode_a` (TAGE Mode A)** | **69/417 (16.55%)** | 7/139 (5.04%) | **22.76** | 59.4/22.8 | **52.48** | 0.568 (14.0%) | 47.3% | 52.7% |
| **`v7_aw_fc_mode_b` (TAGE Mode B)** | **66/417 (15.83%)** | **10/139 (7.19%)** | 23.28 | 51.4/23.3 | 53.91 | **0.546 (7.8%)** | **55.4%** | **44.6%** |
| `v7_aw_ext_rb` (ReasoningBank, top-8 Q3) | 72/417 (17.27%) | 8/139 (5.76%) | 22.65 | 21.4/22.6 | 55.55 | 0.708 (56.0%) | - | - |
| `v7_aw_ext_ace` (ACE, 24K full-playbook) | 99/417 (23.74%) | 12/139 (8.63%) | 18.45 | 15.0/18.4 | 92.81 | - | - | - |

Internal paired exact McNemar contrasts (`N=417`): `Mode A` vs `Base` (`+3.84 pp, +32/-16, p=0.029305, LOSO [+3.38, +4.11]`), `Mode A` vs `Flat-NoPrune` (`+2.64 pp, p=0.1849`), `Mode B` vs `Base` (`+3.12 pp, p=0.1112`, highest internal SGC `10/139 = 7.19%`). `ACE` achieves 23.74% under 24K full-playbook injection at `92.81 Mtok` (`1.77×` `Mode A`'s `52.48 Mtok`).

### ALFWorld-134 Full C1–C8 Ablations & Multi-Seed Task-Order Summary (`err = 0`)

Full summary: [results/alfworld_p1_summary.md](results/alfworld_p1_summary.md) (`colab_v6_p1_alf_20261221_r1`).

- **Seed-1 Complete Component Ablations (all 7 drop vs Full TAGE `89.5% (120/134)`, 5/7 `p < 0.05`)**:
  - `w/o Margin (no_margin, C1)`: **79.8%** (`-9.7 pp, +2/-15, p=0.00235`)
  - `w/o Exposure Decay (no_idle, C6)`: **80.6%** (`-9.0 pp, p=0.0075`)
  - `Global Time Decay (global_decay, C6)`: **81.3%** (`quar=130`, `-8.2 pp, +3/-14, p=0.01273`)
  - `w/o Asym (no_asym, C3)`: **81.3%** (`-8.2 pp, +4/-15, p=0.01921`)
  - `w/o LOO (openloop_prune, C2)`: **82.8%** (`-6.7 pp, p=0.0352`)
  - `w/o C8 (no_c8, C8)`: **83.6%** (`-6.0 pp, p=0.0963`)
  - `Mode B (black-box)`: **84.3%** (`-5.2 pp, p=0.1671`)
  - `w/o Cap (no_cap, C7)`: **85.8%** (`-3.7 pp, +2/-7, p=0.1797`)
- **Multi-Seed Task-Order Summary (`order_seed = 0, 42, 123`)**:
  - `ReAct` (3 seeds): **77.86% ± 3.11%** (`75.4% / 76.9% / 81.3%`)
  - `Outcome-only (OpenLoop)` (3 seeds): **81.59% ± 1.14%** (`82.8% / 80.6% / 81.3%`)
  - `Pruned-HS (Q3)` (3 seeds): **83.83% ± 1.14%** (`85.1% / 83.6% / 82.8%`)
  - `TAGE Mode A` (3 seeds): **84.58% ± 4.37%** (`89.5% / 82.8% / 81.3%`)
  - `TAGE Mode B` (3 seeds): **85.33% ± 3.11%** (`84.3% / 82.8% / 88.8%`)
  - `AdMem (Noisy-OR)` (2 seeds): **87.69% ± 2.64%** (`85.8% / 89.5%`)
  - `ReasoningBank` (2 seeds): **89.55% ± 2.11%** (`88.1% / 91.0%`)

## P2: WebShop-100 Raw Baselines, ALFWorld Exp 3B (6-Stage Forgetting/BWT) & tau2-bench Retail

### WebShop-100 Raw Unfiltered (`K=4`, 2 repeats, `err = 0`)

Full summary: [results/webshop_p2_raw_summary.md](results/webshop_p2_raw_summary.md) (`colab_v6_p2_ws_raw_20261221_r1`).

| Arm | N | SR (r1 / r2) | Mean Rew (r1 / r2) | `#Steps` | `#Calls (act+ovh)` | `pair_cos` | `quar/evict (r1/r2)` | `Mtok` |
|---|---:|---|---|---:|---:|---:|---|---:|
| `v6_ws_p2_react` (ReAct) | 200 | **33.5%** (33.0% / 34.0%) | 0.599 (0.605 / 0.593) | 6.74 | 6.7 (6.7+0.0) | - | 0/0 | 3.01 |
| `v6_ws_p2_rb` (ReasoningBank) | 200 | **32.5%** (31.0% / 34.0%) | 0.591 (0.572 / 0.609) | 7.18 | 8.2 (7.2+1.0) | 0.743 | 0/0 | 4.03 |
| `v6_ws_p2_admem` (AdMem cont. noisy-OR) | 200 | **36.0%** (38.0% / 34.0%) | 0.600 (0.620 / 0.581) | 7.40 | 7.4 (7.4+0.0) | 0.744 | 4/2 | 3.94 |
| `v6_ws_p2_pq3` (Pruned-HS raw) | 200 | **29.0%** (29.0% / 29.0%) | 0.519 (0.513 / 0.524) | 7.75 | 7.8 (7.8+0.0) | 0.835 | 0/0 | 4.26 |
| `v6_ws_p2_openloop` (Outcome-only) | 200 | **32.0%** (32.0% / 32.0%) | 0.571 (0.569 / 0.573) | 7.28 | 7.3 (7.3+0.0) | 0.784 | 38/38 | 3.91 |
| `v6_ws_p2_mode_b` (TAGE Mode B) | 200 | **33.5%** (32.0% / 35.0%) | 0.567 (0.570 / 0.565) | 7.37 | 16.9 (7.4+9.5) | 0.753 | 59/61 | 8.33 |
| **`v6_ws_q3_raw_tage` (TAGE Mode A, ref)** | 200 | **34.5%** (36.0% / 33.0%) | 0.575 (0.596 / 0.554) | 7.18 | 20.2 (7.2+13.1) | 0.770 | 48/48 | 9.79 |

Paired exact McNemar (`N=200`): `TAGE Mode A` significantly outperforms unfiltered `pq3` (`+5.5 pp, +15/-4, p=0.01921`) and oracle-filtered `v5_ws_q3_k4_realsucc` (`+5.5 pp, +14/-3, p=0.01273`); `Mode B` vs `pq3` is `+4.5 pp (+14/-5, p=0.06357)`. Differences vs `ReAct` (`+1.0 pp, p=0.8036`), `RB` (`+2.0 pp, p=0.4807`), and `AdMem` (`-1.5 pp, p=0.6291`) are not statistically significant.

### ALFWorld Experiment 3B: 6-Stage Sequential Forgetting & BWT (`err = 0`)

Full summary & 6×6 transfer matrices: [results/alfworld_exp3b_forgetting.md](results/alfworld_exp3b_forgetting.md) (`colab_v6_p2_exp3b_20261221_r1`, `split_sha256=44d79f6a4aa448ce`, `train=98`, `eval=36/stage`, frozen eval state SHA-256 invariant).

| Method | Final Avg SR | Pos. Transfer (S6/avg) ↑ | Neg. Transfer (S6/avg) ↓ | Forgetting ↓ | BWT ↑ | FWT ↑ | Train SR | `#Active/#Quar` | `pair_cos (S6)` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `exp3b_react` | 77.8% | 0.0% / 0.0% | 0.0% / 0.0% | +0.00 pp | +0.00 pp | +0.00 pp | - | - | - |
| `exp3b_pq3` | 88.9% | 11.1% / 10.2% | 0.0% / 3.7% | +3.33 pp | -3.33 pp | +10.00 pp | 86.7% | 168/0 | 0.709 |
| `exp3b_openloop` | 88.9% | 11.1% / 10.7% | 0.0% / 3.7% | +0.00 pp | +0.00 pp | +3.33 pp | 85.7% | 142/39 | 0.691 |
| `exp3b_admem` | 77.8% | 5.6% / 10.2% | 5.6% / 4.2% | +16.67 pp | -16.67 pp | +13.33 pp | 85.7% | 125/35 | 0.645 |
| `exp3b_tage` (Mode A) | 80.6% | 11.1% / 10.2% | 8.3% / 5.6% | +13.33 pp | -3.33 pp | +13.33 pp | 80.6% | 110/63 | 0.638 |
| `exp3b_mode_b` (Mode B) | 75.0% | 5.6% / 8.3% | 8.3% / 6.5% | +16.67 pp | -13.33 pp | -6.67 pp | 77.5% | 92/80 | 0.618 |

Key failure-mode finding: Under contiguous non-stationary family blocks (easy S1–S3 before hard S4 `pick_heat_then_place_in_recep`), `TAGE Mode A/B` and `AdMem` retain 83–100% on `pick/look/clean/cool` but forget `heat` (`Mode A/B` S6 `heat=0%`, `AdMem` `100% -> 33.3%`), whereas `pq3` (`66.7%`) and `openloop` (`83.3%`) preserve it. High-baseline easy blocks trigger aggressive fast-kill/eviction on harder incoming families (`N=36`, contrasts vs `pq3`/`openloop` not `p<0.05` except `mode_b` `p=0.0625`).

### tau2-bench `retail` (`train=74 -> frozen test=40`, `err = 0`)

Full summary: [results/tau2_retail_traintest_summary.md](results/tau2_retail_traintest_summary.md) (`colab_v8_tau2_retail_traintest_20261221_r1`).

| Arm | Train SR (74) | Test SR (40) | `#Turns` (te) | `#Calls` (tr/te) | `test_Mtok` | `pair_cos (>=0.7)` | `quar (fk/idle; sk/mk)` | `anc / r_ref` | `skip (low/nolp)` |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| `v8_t2_base` (ReAct) | 56.8% (42/74) | 50.0% (20/40) | 14.03 | 24.5 / 22.8 | 4.34 | - | - | 0 / - | 0/0 |
| `v8_t2_noprune` (Pruned-HS) | 48.6% (36/74) | 57.5% (23/40) | 14.65 | 25.0 / 23.8 | 5.22 | 0.719 (61.0%) | 0 (0/0; 0/0) | 0 / - | 0/0 |
| `v8_t2_openloop` (Outcome-only) | 55.4% (41/74) | 45.0% (18/40) | 14.70 | 25.1 / 23.8 | 5.14 | 0.639 (28.5%) | 63 (47/16; 48/15) | 74 / 0.659 | 0/0 |
| `v8_t2_tage` (Mode A) | 51.4% (38/74) | 50.0% (20/40) | 14.28 | 55.5 / 23.3 | 5.05 | 0.668 (37.1%) | 24 (4/20; 22/2) | 5 / 0.600 | 22/0 |
| **`v8_t2_mode_b` (Mode B)** | 47.3% (35/74) | **60.0% (24/40)** | 14.68 | 47.8 / 24.2 | 5.16 | 0.686 (44.6%) | 36 (11/25; 32/4) | 5 / 0.403 | 0/0 |

Paired exact McNemar (`N=40`): `Mode B` leads `OpenLoop` by `+15.0 pp (+9/-3, p=0.1460)`, `Base` by `+10.0 pp (+9/-5, p=0.4240)`, `Mode A` by `+10.0 pp (+9/-5, p=0.4240)`, and `NoPrune` by `+2.5 pp (+8/-7, p=1.0000)`. Unlike `airline` (`r_ref=0.950`), `retail`'s 5 cold-start anchors included mixed outcomes so `r_ref_med` did not saturate (`0.600` Mode A / `0.403` Mode B).
