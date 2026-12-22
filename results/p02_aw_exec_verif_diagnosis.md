# P0-2 AppWorld Executable Memory & Verification Diagnosis (`p02_aw_exec_verif_20261222_r1`)

## 0. Protocol & Data-Boundary Verification
- Source Mode B snapshot: `/root/ww/hyperskill_probes/runs/colab_v7_aw_frozen_baselines_20261220_r1/v7_aw_fb_mode_b` (`train_state_sha256=4f377f3fefcca38bd7783c9d095e3ec617288ee7c1f88ac350e57a1fccd1fe10`)
- Model: `Qwen/Qwen4-35B-A3B-FP8`, Embed: `Qwen/Qwen3-Embedding-4B`, `max_steps=25`, `max_tokens=1024`, `temperature=0.0`, `disable_thinking=True`, `top_k=8`
- Retrieval invariance check: **G1 = 57/57**, **G2 = 57/57** exact Top-8 ID & order match vs G0
- Data boundary: Stage 1 & 2 used **train (90)** ONLY. Zero access to `test_normal`, `test_challenge`, AppWorld ground truth, or dev trajectories.
- PII / literal leak check: **E = 0**, **V = 0**
- Context-length check vs G0 (`4018.0` chars): **G1 = `4188.8` (+4.25%, within +/-5% budget)**, **G2 = `4107.9` (+2.24%, within +/-5% budget)**

## 1. Independent Section II Verification
- Train (90): Mode B `ok=28, wrong_submit=8, unsub=54, avg_steps=21.4` vs ACE `ok=44, wrong_submit=25, unsub=21, avg_steps=13.02`
- ACE-win & Mode-B-fail (`n=22`): Mode B unsub `21/22`, avg steps `24.77` vs ACE `9.82`, doc-only steps `15.68` vs `4.82`, first-5 valid non-login biz calls `0` vs `13`
- Explicit `apis.app.method(` counts: Mode B (198 nodes) = `0`, ReasoningBank store = `61`, ACE tail-24K = `11` (head-24K = `17`, full-120K = `160`)
- Dev Mode B fail & >=1 compact comparator (`base/noprune/openloop/mode_a`) wins (`n=10`): unsub `3`, wrong_submit `7`, retrieved source API overlap `10/10`, wrong-submit API-name coverage `6/7`, AST kw+posarg sig coverage `3/7` (note: slight diff vs quoted 7/7 and 5/7 reflects 800-char code truncation / AST parsing scope & exact comparator set).

## 2. Stage 1 & Stage 2 Audit / Map Coverage
- Nodes audited: **198** (`198/198` exact `(created_ep, created_task)` match; active=125)
- Evidence honesty: `output_logged` = **0/198** nodes (train JSONL stripped outputs & truncated `code[:800]`; nodes whose source episode had >=1 truncated step = **97/198**). Individual call effects are marked `unknown` rather than assumed.
- Source richness (nodes): valid biz APIs=189, pagination=128, invalid->valid recovery=175
- Mechanism E map: eligible=62, rewritten=**60/198** (active=44, dev-unique=10/25, tasks=57/57, slots=231/456, fallbacks=0)
- Mechanism V map: eligible=198, rewritten=**160/198** (active=101, dev-unique=17/25, tasks=57/57, slots=253/456, fallbacks=2)

## 3. Section 9.1 Final Outcomes (Frozen Dev, n=57)
| Arm | TGC | SGC | Wrong Submit | Unsubmitted | Avg Steps | Avg In Tok | Avg Out Tok | Total Tok | Tok / Success | Avg Mem Chars | Offline Tok (Calls) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G0 Original Mode B | 22/57 (38.60%) | 3/19 (15.79%) | 13 | 22 | 20.79 | 114690 | 1946 | 6,648,295 | 302,195 | 4018.0 | 0 (0) |
| G1 Executable Only | 25/57 (43.86%) | 4/19 (21.05%) | 13 | 19 | 17.88 | 108814 | 2584 | 6,349,649 | 253,986 | 4188.8 | 107,177 (78) |
| G2 Verification Only | 21/57 (36.84%) | 3/19 (15.79%) | 9 | 27 | 20.93 | 113299 | 1956 | 6,569,529 | 312,835 | 4107.9 | 276,326 (287) |

## 4. Section 9.2 Execution Efficiency (Apples-to-Apples Compact View + Full-Trace View)
| Metric | G0 (compact) | G1 (compact) | G2 (compact) | G1 (full+output) | G2 (full+output) |
|---|---:|---:|---:|---:|---:|
| First doc-query step | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| First valid login step | 10.61 | 7.50 | 9.67 | 7.50 | 9.67 |
| First valid biz API step | 10.98 | 8.82 | 11.75 | 8.78 | 11.75 |
| First exec-confirmed biz step | unknown | unknown | unknown | 8.78 | 11.75 |
| Biz API by step 5 | 0/57 (0.0%) | 5/57 (8.8%) | 0/57 (0.0%) | 5/57 (8.8%) | 0/57 (0.0%) |
| Biz API by step 10 | 19/57 (33.3%) | 43/57 (75.4%) | 24/57 (42.1%) | 43/57 (75.4%) | 24/57 (42.1%) |
| Doc-only steps | 13.00 | 8.95 | 12.88 | 8.95 | 12.88 |
| Duplicate doc queries | 7.02 | 6.14 | 6.65 | 6.18 | 6.68 |
| Invalid/failed calls | 2.09 | 2.04 | 2.32 | 2.04 | 2.32 |
| Repeated identical ops | 4.96 | 3.02 | 4.14 | 2.88 | 4.11 |
| Hit 25-step cap | 24/57 (42.1%) | 22/57 (38.6%) | 28/57 (49.1%) | 22/57 (38.6%) | 28/57 (49.1%) |
| Unsubmitted | 22/57 (38.6%) | 19/57 (33.3%) | 27/57 (47.4%) | 19/57 (33.3%) | 27/57 (47.4%) |
| Avg static biz APIs | 2.58 | 3.46 | 2.79 | 4.02 | 3.02 |
| Avg exec-confirmed biz APIs | unknown | unknown | unknown | 3.56 | 2.53 |

## 5. Section 9.3 Result Verification
| Metric | G0 (compact) | G1 (compact) | G2 (compact) | G1 (full+output) | G2 (full+output) |
|---|---:|---:|---:|---:|---:|
| Has result check (read+inspect) | 46/46 (100.0%) [unk=11] | 51/51 (100.0%) [unk=6] | 48/48 (100.0%) [unk=9] | 51/57 (89.5%) | 48/57 (84.2%) |
| Post-write state read | 8/8 (100.0%) [unk=49] | 16/16 (100.0%) [unk=41] | 13/13 (100.0%) [unk=44] | 24/57 (42.1%) | 13/57 (22.8%) |
| Fail then direct submit | 2/57 (3.5%) | 4/57 (7.0%) | 3/57 (5.3%) | 4/57 (7.0%) | 3/57 (5.3%) |
| Duplicate write call | 2/15 (13.3%) [unk=42] | 2/18 (11.1%) [unk=39] | 3/20 (15.0%) [unk=37] | 9/57 (15.8%) | 4/57 (7.0%) |
| Recovered after failure | 52/57 (91.2%) | 36/57 (63.2%) | 49/57 (86.0%) | 36/57 (63.2%) | 49/57 (86.0%) |
| Submit success rate | 22/35 (62.9%) | 25/38 (65.8%) | 21/30 (70.0%) | 25/38 (65.8%) | 21/30 (70.0%) |

## 6. Section 9.4 Paired Comparisons & Error Transitions
| Comparison | A vs B | Delta | W/L/T | McNemar p | Scenario W/T/L (sign p) | LOSO Range | Covered (A/B) | Uncovered (A/B) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| G1 vs G0 | 25/22 | +5.26 pp | 10/7/40 | 0.62906 | 5/11/3 (0.72656) | [+1.85, +9.26] | 25/22 (n=57) | 0/0 (n=0) |
| G2 vs G0 | 21/22 | -1.75 pp | 5/6/46 | 1.00000 | 4/9/6 (0.75391) | [-5.56, +0.00] | 21/22 (n=57) | 0/0 (n=0) |
| G1 vs G2 | 25/21 | +7.02 pp | 9/5/43 | 0.42395 | 6/10/3 (0.50781) | [+3.70, +9.26] | — | — |

### Transition Breakdown
- **G1 vs G0**: `{"correct->unsubmitted": 3, "correct->wrong_submit": 4, "same_fail_fewer_steps": 2, "tie_correct": 15, "tie_unsubmitted": 12, "tie_wrong_submit": 2, "unsubmitted->correct": 5, "unsubmitted->wrong_submit": 5, "wrong_submit->correct": 5, "wrong_submit->unsubmitted": 4}`
- **G2 vs G0**: `{"correct->unsubmitted": 3, "correct->wrong_submit": 3, "same_fail_fewer_steps": 2, "tie_correct": 16, "tie_unsubmitted": 18, "tie_wrong_submit": 3, "unsubmitted->correct": 3, "unsubmitted->wrong_submit": 1, "wrong_submit->correct": 2, "wrong_submit->unsubmitted": 6}`
- **G1 vs G2**: `{"correct->unsubmitted": 2, "correct->wrong_submit": 3, "same_fail_fewer_steps": 3, "tie_correct": 16, "tie_unsubmitted": 16, "tie_wrong_submit": 1, "unsubmitted->correct": 5, "unsubmitted->wrong_submit": 6, "wrong_submit->correct": 4, "wrong_submit->unsubmitted": 1}`

## 7. Case Studies
### G1 vs G0
- Rescued (10): `4ec8de5_1` (wrong_submit 21s -> correct 11s, mod=5/8), `b119b1f_1` (unsubmitted 25s -> correct 18s, mod=4/8), `0d8a4ee_2` (unsubmitted 25s -> correct 16s, mod=2/8), `df61dc5_2` (wrong_submit 19s -> correct 11s, mod=3/8), `23cf851_2` (wrong_submit 20s -> correct 8s, mod=4/8), `57c3486_1` (unsubmitted 25s -> correct 22s, mod=5/8)
- Regressed (7): `530b157_1` (correct 21s -> unsubmitted 25s, mod=3/8), `4ec8de5_3` (correct 14s -> wrong_submit 12s, mod=5/8), `d4e9306_1` (correct 10s -> wrong_submit 7s, mod=5/8), `d4e9306_3` (correct 14s -> wrong_submit 9s, mod=5/8), `0d8a4ee_3` (correct 19s -> unsubmitted 25s, mod=3/8), `df61dc5_1` (correct 18s -> wrong_submit 20s, mod=3/8)
- Both failed, >=4 fewer steps (4): `37a8675_3` (unsubmitted 25s -> wrong_submit 19s), `3ab5b8b_1` (wrong_submit 21s -> wrong_submit 11s), `57c3486_3` (unsubmitted 25s -> wrong_submit 19s), `6bdbc26_2` (unsubmitted 25s -> wrong_submit 18s)
### G2 vs G0
- Rescued (5): `37a8675_3` (unsubmitted 25s -> correct 25s, mod=4/8), `23cf851_2` (wrong_submit 20s -> correct 12s, mod=5/8), `6171bbc_1` (unsubmitted 25s -> correct 17s, mod=4/8), `6171bbc_3` (unsubmitted 25s -> correct 23s, mod=4/8), `6c2c621_1` (wrong_submit 21s -> correct 20s, mod=5/8)
- Regressed (6): `fac291d_2` (correct 16s -> wrong_submit 15s, mod=4/8), `4ec8de5_3` (correct 14s -> wrong_submit 14s, mod=4/8), `d4e9306_1` (correct 10s -> wrong_submit 13s, mod=4/8), `df61dc5_1` (correct 18s -> unsubmitted 25s, mod=4/8), `383cbac_1` (correct 15s -> unsubmitted 25s, mod=5/8), `68ee2c9_1` (correct 25s -> unsubmitted 25s, mod=5/8)
- Both failed, >=4 fewer steps (0): none

## 8. Objective Verdict (Section X)
- **Summary**: Mechanism E shows positive TGC and execution-efficiency signal; consider follow-up E+V combined + equal-length placebo.
- **Important Caveats**:
  - `n=57` dev tasks has limited statistical power; non-significant p-values are directional diagnosis, not proof of zero effect.
  - Saved training JSONLs lacked per-call `output` and truncated `code[:800]` (66/67 AST syntax errors arose from truncation); Mechanism E/V could only use verified static AST + `invalid` + `correct` flags.
  - No E+V combined run or equal-length placebo run was executed in this round per protocol.

### G0 Reproducibility Smoke Check (`smoke/eval_g0_verify.jsonl`)
- Protocol matched 100% (`model`, `max_steps=25`, `max_tokens=1024`, `temperature=0.0`, `disable_thinking=True`, `top_k=8`, `world_seed=100`, `train_state_sha256`, exact Top-8 IDs & `memory_chars`).
- Cross-session FP8/batching variance on 4 smoke tasks: saved `1/4` vs repro `2/4`.
  - `50e1ac9_1`: saved=(True, 23s, sub=True) vs repro=(True, 17s, sub=True), ids_match=True
  - `530b157_3`: saved=(False, 21s, sub=True) vs repro=(True, 22s, sub=True), ids_match=True
  - `b119b1f_1`: saved=(False, 25s, sub=False) vs repro=(False, 25s, sub=False), ids_match=True
  - `b119b1f_2`: saved=(False, 25s, sub=False) vs repro=(False, 25s, sub=False), ids_match=True
- Interpret small `±1–3` task deltas against this vLLM FP8 cross-session variance.
