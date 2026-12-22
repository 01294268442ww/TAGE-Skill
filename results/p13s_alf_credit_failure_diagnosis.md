# TAGE-Skill P1-3 Supplementary Offline Audit Report (`p13s_alf_credit_failure_audit_20261222_r1`)

## 0. Audit Boundary, Parity & Integrity Verification
- **Zero online cost**: `llm_calls=0`, `embedding_calls=0`, `env_episodes=0`, runtime=`0.832s`.
- **Exp3B Mode B S6 snapshot SHA-256 unchanged**: `True` (`42493792b1b90b1d873a1c8a182b93078c76448b8d00d34944711dacc4da9539`).
- **6 protected server scripts unchanged**: `True`.
- **Local == server code parity**: verified on all 9 core/audit scripts (`tage_skill/core.py == server tage_core.py`).
- **Join check**: Section II=`641`, Section III=`380`, recovery windows=`19` (goal-aligned=`15`, wrong-item=`4`), mismatches=`0`, smoke_mixed_in=`False`.
- **P1-1 vs P1-3 Step-1 prompt SHA-256 exact match**: `40/40`.
- **`actions_equal` comparison** (`tage_core.py` raw vs `p13_alf_core.actions_equal_alf`): Section II diffs=`0/1922`, Section III diffs=`0/760`.
- **Missing files**: `[]` | **S0 replay max |diff| vs `tage_ledger.json`**: `0.0` (worst node `mk_011fe2a097c8`).
- **Exp 5 Baseline A max |diff| vs logged `tage_r_ref`**: Mode B=`0.0`, Mode A=`0.0`.

## 1. Experiment 1 — Stage-1 Cancellation & Joint Failure/Recovery
### 1.1 Anchor-Role Summary (`all 19` windows vs `15` goal-aligned vs `4` wrong-item)
| Scope | Role | N | FullRepro | Stage1Diff | RelDropH | RelRepH | RelDropR | RelRevR | Cancel_H | Cancel_R |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all19` | `put` | 19 | 19 | 0 | 9 | 11 | 0 | 10 | **9** | **0** |
| `all19` | `failed_heat` | 19 | 19 | 19 | 16 | 19 | 0 | 0 | **0** | **0** |
| `all19` | `open` | 19 | 19 | 0 | 0 | 0 | 0 | 0 | **0** | **0** |
| `all19` | `take` | 19 | 19 | 0 | 0 | 0 | 0 | 7 | **0** | **0** |
| `all19` | `retry` | 19 | 18 | 19 | 3 | 1 | 18 | 16 | **0** | **0** |
| `goal15` | `put` | 15 | 15 | 0 | 6 | 11 | 0 | 6 | **6** | **0** |
| `goal15` | `failed_heat` | 15 | 15 | 15 | 14 | 15 | 0 | 0 | **0** | **0** |
| `goal15` | `open` | 15 | 15 | 0 | 0 | 0 | 0 | 0 | **0** | **0** |
| `goal15` | `take` | 15 | 15 | 0 | 0 | 0 | 0 | 6 | **0** | **0** |
| `goal15` | `retry` | 15 | 14 | 15 | 0 | 1 | 14 | 12 | **0** | **0** |
| `wrong4` | `put` | 4 | 4 | 0 | 3 | 0 | 0 | 4 | **3** | **0** |
| `wrong4` | `failed_heat` | 4 | 4 | 4 | 2 | 4 | 0 | 0 | **0** | **0** |
| `wrong4` | `open` | 4 | 4 | 0 | 0 | 0 | 0 | 0 | **0** | **0** |
| `wrong4` | `take` | 4 | 4 | 0 | 0 | 0 | 0 | 1 | **0** | **0** |
| `wrong4` | `retry` | 4 | 4 | 4 | 3 | 0 | 4 | 4 | **0** | **0** |

### 1.2 Mutually Exclusive `retry` Miss Categories (for Skill R)
- **All 19 windows**: `{'Cat4_Stage2SelectionMiss': 18, 'Cat0_NonReproducible': 1}`
- **Goal-aligned 15 windows (4 tasks)**: `{'Cat4_Stage2SelectionMiss': 14, 'Cat0_NonReproducible': 1}`
- **Wrong-item 4 windows (1 task `mug 3` for `cup`)**: `{'Cat4_Stage2SelectionMiss': 4}`
- **Per-task distribution (`retry`)**:
  - `alfworld_02f08b87268e48d3`: `{'Cat4_Stage2SelectionMiss': 4}`
  - `alfworld_57f3bdca5589b66d`: `{'Cat4_Stage2SelectionMiss': 4}`
  - `alfworld_6a1c88491de97405`: `{'Cat4_Stage2SelectionMiss': 3, 'Cat0_NonReproducible': 1}`
  - `alfworld_897c06eeb0ea8d66`: `{'Cat4_Stage2SelectionMiss': 3}`
  - `alfworld_e9f45e4e1d4402f5`: `{'Cat4_Stage2SelectionMiss': 4}`

### 1.3 `JointFailureRecovery` (`ReliableDropH(failed_heat) AND ReliableDropR(retry)` on Same Instance)
- **All 19 windows** (`5` tasks, `9` unique `failed_heat` prefixes): joint=`15/19`, joint&H_pos=`7`, joint&R_idle_orig=`8`, joint&H_pos&R_idle_orig=`6`, joint&H_pos&R_idle_rel=`6`.
- **Goal-aligned 15 windows** (`4` tasks, `7` unique `failed_heat` prefixes): joint=`13/15`, joint&H_pos=`7`, joint&R_idle_orig=`6`, joint&H_pos&R_idle_orig=`6`, joint&H_pos&R_idle_rel=`6`.
- **Deduplication check on B's `failed_heat` H `credit_pos`**: **`6` episodes collapse to `2` unique history prefixes** (`['3f55b5c5dc98f0a7', '4969d82e8ee194b7']`).

## 2. Experiment 2 — Offline Stage-2 Step Selection Policies (A–H, B Main 20 Episodes)
| Policy | Max | AvgSteps | EstCalls | H Fail Cov | R Rec Cov | R Goal15 | Joint Cov | NonRepro% | ParseFail% | UnknownLOO | Tasks(J) | Joint/100c |
|---|---|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|
| `A_Original` | 1 | 1.0 | 160 | 8/16 (50.0%) | 0/18 (0.0%) | 0/14 | 0/15 (0.0%) | 30.0% | 0.0% | 0 | 0 | 0.0 |
| `B_ReproGatedOrig` | 1 | 1.0 | 244 | 11/16 (68.8%) | 0/18 (0.0%) | 0/14 | 0/15 (0.0%) | 0.0% | 0.0% | 3 | 0 | 0.0 |
| `C_FirstLast` | 2 | 2.0 | 320 | 7/16 (43.8%) | 13/18 (72.2%) | 13/14 | 6/15 (40.0%) | 22.5% | 0.0% | 9 | 2 | 12.5 |
| `D_ReliableFirstLast` | 2 | 1.95 | 396 | 11/16 (68.8%) | 13/18 (72.2%) | 13/14 | 9/15 (60.0%) | 0.0% | 0.0% | 11 | 3 | 15.15 |
| `E_GenericFricRec_InTdiff` | 2 | 1.95 | 312 | 16/16 (100.0%) | 18/18 (100.0%) | 14/14 | 15/15 (100.0%) | 2.6% | 0.0% | 0 | 5 | 32.05 |
| `F_GenericFricRec_AnyStep` | 2 | 1.95 | 312 | 16/16 (100.0%) | 18/18 (100.0%) | 14/14 | 15/15 (100.0%) | 2.6% | 0.0% | 0 | 5 | 32.05 |
| `G_AllTdiff` | unbounded | 4.2 | 672 | 16/16 (100.0%) | 18/18 (100.0%) | 14/14 | 15/15 (100.0%) | 25.0% | 0.0% | 36 | 5 | 14.88 |
| `H_AllVerifiedRec_Oracle` | unbounded | 1.9 | 304 | 16/16 (100.0%) | 18/18 (100.0%) | 14/14 | 15/15 (100.0%) | 2.6% | 0.0% | 0 | 5 | 32.89 |

> Note: Policies B/D include 1 full-memory forward per `T_diff` step to gate reproducibility; unprobed steps' LOO attribution is marked `UNKNOWN` (never fabricated).

## 3. Experiment 3 — Terminal Reward vs Local Evidence Mapping (Rules A–D)
- **All 19 windows**: Rule B `both_H_and_R_pos=13/19`, **`H_fail & R_rec both pos=13/19`**.
  - H Rule A/B/C/D: A=`{'neg': 2, 'idle': 10, 'pos': 7}` | B=`{'neg': 4, 'pos': 14, 'idle': 1}` | C=`{'neg': 2, 'idle': 3, 'vetoed_fail_no_pos': 14}` | D=`{'negative_only': 14, 'mixed_local_effect': 1, 'positive_only': 2, 'no_local_effect': 1, 'unknown': 1}`
  - R Rule A/B/C/D: A=`{'idle': 12, 'pos': 7}` | B=`{'neg': 4, 'pos': 14, 'UNKNOWN': 1}` | C=`{'idle': 4, 'pos': 14, 'UNKNOWN': 1}` | D=`{'positive_only': 18, 'unknown': 1}`
- **Goal-aligned 15 windows**: Rule B `both_H_and_R_pos=13/15`, **`H_fail & R_rec both pos=13/15`**.
  - H Rule C=`{'vetoed_fail_no_pos': 14, 'idle': 1}` | R Rule C=`{'pos': 14, 'UNKNOWN': 1}`
> Caveat: Rules C/D mechanically suppress failure positive credit; that reduction alone does NOT validate online efficacy. Always pair with recovery-credit retention (`R` kept in all reliable recovery steps) and conflict/UNKNOWN rates.

## 4. Experiment 4 — Non-Reproduction & Multi-Skill Flip Structure (40 Stage-2 Selected Steps)
| Subset | N | Mean `m_t` (vs actual) | Med `m_t` | Mean `m_full_t` (vs full) | 8/8 Flip% | >=5/8 Flip% | Mean Unique LOO | Mean Maj Ratio | Orig +/- | Rel +/- | Primary Cases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `all_selected` | 40 | 2.675 | 3.0 | 2.625 | 0.0% | 17.5% | 2.275 | 0.738 | 99/8 | 61/8 | `{'CaseC_NonRepro_FullEqEmpty': 9, 'CaseB_Repro_ManyFlip': 3, 'CaseA_Repro_FewFlip': 24, 'Case0_Repro_ZeroFlip': 4}` |
| `repro_true` | 31 | 2.226 | 1.0 | 2.226 | 0.0% | 9.7% | 2.29 | 0.778 | 61/8 | 61/8 | `{'CaseB_Repro_ManyFlip': 3, 'CaseA_Repro_FewFlip': 24, 'Case0_Repro_ZeroFlip': 4}` |
| `repro_false` | 9 | 4.222 | 4.0 | 4.0 | 0.0% | 44.4% | 2.222 | 0.597 | 38/0 | 0/0 | `{'CaseC_NonRepro_FullEqEmpty': 9}` |
- **Competing explanations verified**: P1-1 Actor `max_tokens=128` vs P1-3/TageScorer `greedy_max_tokens=96`; separate Colab vLLM FP8 sessions (`p11_vs_p13_separate_vllm_sessions=True`); online Exp3B uses `@BATCH` without explicit `seed`; Step-1 prompts match byte-for-byte (`40/40`). Hence 8/8 flips cannot be attributed purely to noise nor purely to 8 indispensable skills.

## 5. Experiment 5 — C8 Anchor Selection Bias & Causal Difficulty Baselines (0..t-1 ONLY)
- **Mode B** (`98` train eps): anchors=`22` (`22` success, `0` failures), `r_ref=0.95` in **`97/98`**, Heat anchors=`0` (SR=`0.4118`), Cool anchors=`0`, `P(R=1|anchor=1)=1.0` vs `P(R=1|anchor=0)=0.7105`, `P(anc|R=1)=0.2895` vs `P(anc|R=0)=0.0`, cold-start 5 rewards=`[1, 1, 1, 1, 1]`.
- **Mode A** (`98` train eps): anchors=`19` (`19` success), `r_ref=0.95` in **`97/98`**, Heat anchors=`0`, Cool anchors=`2`.

| Arm | Baseline | Mean `r_ref` | Std | `=0.95`% | Brier | LogLoss | ECE-10 | Mean `du+`/`du-` | Med BER | Mean `p*` | Heat `r_ref` |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `exp3b_mode_b` | `A_OrigC8_kNN` | 0.9454 | 0.0452 | 99.0% | 0.2071 | 0.7188 | 0.1801 | 0.0273/-0.9454 | 38.0 | 0.9712 | 0.95 |
| `exp3b_mode_b` | `B_AllHist_kNN` | 0.8328 | 0.1564 | 41.8% | 0.1687 | 0.5106 | 0.1246 | 0.0836/-0.8328 | 20.86 | 0.8998 | 0.6367 |
| `exp3b_mode_b` | `C_AllHist_GlobalMean` | 0.875 | 0.0761 | 19.4% | 0.18 | 0.5567 | 0.1097 | 0.0625/-0.875 | 17.67 | 0.9314 | 0.8589 |
| `exp3b_mode_b` | `D_FixedNeutral_0.5` | 0.5 | 0.0 | 0.0% | 0.25 | 0.6931 | 0.2755 | 0.25/-0.5 | 2.0 | 0.6667 | 0.5 |
| `exp3b_mode_b` | `E_Beta11Smoothed_kNN` | 0.8246 | 0.1551 | 35.7% | 0.1698 | 0.516 | 0.1171 | 0.0877/-0.8246 | 16.2 | 0.895 | 0.6341 |
| `exp3b_mode_b` | `F_FamilyHistMean_Oracle` | 0.7419 | 0.2976 | 52.0% | 0.1517 | 0.474 | 0.101 | 0.1291/-0.7419 | 38.0 | 0.8069 | 0.1997 |
| `exp3b_tage` | `A_OrigC8_kNN` | 0.9454 | 0.0452 | 99.0% | 0.1795 | 0.6287 | 0.1495 | 0.0273/-0.9454 | 38.0 | 0.9712 | 0.95 |
| `exp3b_tage` | `B_AllHist_kNN` | 0.8398 | 0.1514 | 39.8% | 0.1457 | 0.465 | 0.0702 | 0.0801/-0.8398 | 19.82 | 0.9042 | 0.6635 |
| `exp3b_tage` | `C_AllHist_GlobalMean` | 0.8749 | 0.0741 | 13.3% | 0.1617 | 0.514 | 0.1007 | 0.0626/-0.8749 | 18.33 | 0.9315 | 0.8571 |
| `exp3b_tage` | `D_FixedNeutral_0.5` | 0.5 | 0.0 | 0.0% | 0.25 | 0.6931 | 0.3061 | 0.25/-0.5 | 2.0 | 0.6667 | 0.5 |
| `exp3b_tage` | `E_Beta11Smoothed_kNN` | 0.832 | 0.1505 | 33.7% | 0.1467 | 0.469 | 0.0519 | 0.084/-0.832 | 15.35 | 0.8997 | 0.6609 |
| `exp3b_tage` | `F_FamilyHistMean_Oracle` | 0.7409 | 0.2971 | 44.9% | 0.1184 | 0.4053 | 0.0825 | 0.1296/-0.7409 | 25.01 | 0.8067 | 0.2143 |

> Caveat: Baselines B/C/E/F reflect post-memory rewards from actual trajectories, NOT no-memory counterfactuals; Baseline F uses task family oracle.

## 6. Experiment 6 — Credit Mass Amplification & Static Score Sensitivity (S0–S7)
- **Mode B real credit totals**: pos=`152` (`+3.8`), neg=`101` (`-95.95`), idle=`511` (`-38.5079`); **`87/101`** neg credits from `m>=5` eps, **`40/101`** from `m=8` eps; all-8 pos=`4` eps, all-8 neg=`5` eps.
- **Mode A real credit totals**: pos=`183` (`+2.2448`), neg=`45` (`-23.6968`); **OpenLoop**: pos=`651` (`+41.1494`), neg=`112` (`-90.7112`).

### Mode B `m` Concentration Buckets
| Bucket | Eps | SR | Mean `r_ref` | Mean `sum(e)` | Mean PosMass | Mean NegMass | QuarRate% | FutRet | FutCred |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `m=1` | 11 | 0.8182 | 0.95 | 1.0 | 0.0205 | -0.1727 | 72.7% | 47 | 10 |
| `m=2` | 6 | 0.6667 | 0.95 | 2.0 | 0.0333 | -0.6333 | 66.7% | 54 | 10 |
| `m=3-4` | 12 | 0.8333 | 0.95 | 3.6667 | 0.075 | -0.6333 | 91.7% | 127 | 61 |
| `m=5-7` | 19 | 0.5789 | 0.95 | 6.0 | 0.0882 | -2.35 | 89.5% | 349 | 118 |
| `m=8` | 9 | 0.4444 | 0.95 | 8.0 | 0.0889 | -4.2222 | 88.9% | 218 | 85 |

### Static Score Sensitivity Replay (`exposed` `n=122` nodes; NOT online performance)
- Exact `S2` sign-matched scaling factors: `pos_scale=0.25`, `neg_scale=0.188119` | `Spearman(S1, S2) = 0.951905` | `Spearman(S6, S7) = 0.972743`.
| Variant | `sum_pos` | `sum_neg` | `u<=0` | `u<=-0.5` | `Spearman vs S0` | `G` final | `H` final | `R_orig` final | `G - H` | `G @ q72` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_Original` | 3.8 | -95.95 | 93 | 60 | 1.0 | -0.642708 | -0.814071 | -0.497093 | 0.171363 | -0.642708 |
| `S1_EqualCreditMass` | 0.95 | -18.05 | 55 | 2 | 0.489676 | 0.147917 | -0.142196 | 0.23386 | 0.290113 | 0.147917 |
| `S2_SignMatchedScale` | 0.95 | -18.05 | 53 | 0 | 0.479928 | 0.091079 | -0.080284 | 0.199194 | 0.171363 | 0.091079 |
| `S3_All8FlipAbstain` | 3.0 | -57.95 | 71 | 34 | 0.687972 | 0.282292 | -0.839071 | -0.547093 | 1.121363 | 0.282292 |
| `S4_SqrtNorm` | 1.799698 | -40.202802 | 82 | 14 | 0.844916 | -0.057245 | -0.367732 | 0.034225 | 0.310487 | -0.057245 |
| `S5_AltDiff_kNN_Only` | 15.07895 | -76.5352 | 81 | 38 | 0.891189 | 0.036492 | -0.380221 | 0.223807 | 0.416713 | 0.036492 |
| `S6_AltDiff_EqualMass` | 3.6624 | -14.1515 | 48 | 1 | 0.376804 | 0.263516 | -0.047734 | 0.350225 | 0.31125 | 0.263516 |
| `S7_AltDiff_MatchedScale` | 3.6624 | -14.1515 | 45 | 0 | 0.365623 | 0.235744 | 0.015412 | 0.360536 | 0.220332 | 0.235744 |

## 7. Experiment 7 — G / H / R Lifecycle & `pos=71` Cross-Method Verification
- **`pos=67` (`alfworld_390d1885bf059fc6`, `heat some egg and put it in garbagecan.`)**: `correct=False`, `did_heat=False`, `took=[]`, `m_neg_credits=8`, `G_upd={'u_before': 0.4673, 'u_after': -0.4827, 'du': -0.95, 'excl': 1.0, 'mode': 'credit_neg'}`, `quarantined=sk_1d787a5cf800`. (Without historical Step-LOO traces, cannot assert G had zero influence on the search failure.)
- **`pos=72` (`alfworld_81b47d4fc5e803d5`, `put a cool lettuce in countertop.`)**: `correct=True`, `G_upd={'u_before': -0.6677, 'u_after': -0.6427, 'du': 0.025, 'excl': 1.0, 'mode': 'credit_pos'}`, `mk_fd8e73f90ccd_upd={'u_before': -0.6557, 'u_after': -0.6307, 'du': 0.025, 'excl': 1.0, 'mode': 'credit_pos'}`, `quarantined=sk_699da2e704cf` (`fast_kill`).
- **`pos=86` (`alfworld_346222ccf0ab4082`, `put a cool tomato in microwave.`)**: `correct=False`, `did_cool=False`, `took=[]`, `m_neg_credits=4`, `H_upd={'u_before': 0.1359, 'u_after': -0.8141, 'du': -0.95, 'excl': 1.0, 'mode': 'credit_neg'}`, `R_upd={'u_before': -0.4394, 'u_after': -0.4971, 'du': -0.0577, 'excl': 0.0, 'mode': 'idle_decay_partial'}`, `quarantined=sk_06e0817c213f`. (No historical step-level LOO log saved; cannot infer which step was selected.)
- **`R_original` vs `R_revised`**: `R_original` only appeared in real Exp3B training (8 exposures: 1 Heat idle, 7 Cool); `R_revised` was ONLY evaluated in P1-1/P1-3 frozen interventions.

### `pos=71` (`alfworld_f2be585853c0208f`, same `initial_state_sha256` across Exp3B)
| Arm | SHA Match | OK | Steps | Heated Items | Heat Rec (`f->r`) | Last Puts | has_R | has_G | has_H | Quarantined |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---|
| `exp3b_mode_b` | 1 | 0 | 30 | `mug 1` | `21->25` | `s19:put mug 1 in/on microwave 1` | 0 | 1 | 1 | `sk_d369639bcaf6` |
| `exp3b_tage` | 1 | 0 | 30 | `` | `` | `s18:put mug 1 in/on microwave 1; s29:put mug 1 in/on cabinet 2` | 0 | 0 | 0 | `` |
| `exp3b_openloop` | 1 | 1 | 25 | `mug 1` | `` | `s25:put mug 1 in/on cabinet 1` | 0 | 0 | 0 | `mk_c961e7d22cec` |
| `exp3b_pq3` | 1 | 1 | 22 | `mug 1` | `` | `s22:put mug 1 in/on cabinet 1` | 0 | 0 | 0 | `` |
| `exp3b_admem` | 1 | 1 | 30 | `mug 1` | `` | `s30:put mug 1 in/on cabinet 1` | 0 | 0 | 0 | `` |

## 8. Experiment 8 — Recovery Prevalence & Cross-Run / Cross-Seed Validation
### 8.1 Strict (`heat/cool/clean/use`) vs Extended (`take/put/open/close/go_to`) Recovery Prevalence
| Protocol | Arm | Scope | Train Eps | Rec Eps (%) | Rec OK / Fail | Windows | Uniq Tasks | Mean ΔSteps | By Family |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| `exp3b_6stage` | `exp3b_mode_b` | `strict` | 98 | 6 (6.12%) | 5/1 | 6 | 6 | 5.17 | `{'pick_cool_then_place_in_recep': 1, 'pick_heat_then_place_in_recep': 5}` |
| `exp3b_6stage` | `exp3b_mode_b` | `extended` | 98 | 20 (20.41%) | 11/9 | 24 | 20 | 5.75 | `{'pick_and_place_simple': 7, 'pick_clean_then_place_in_recep': 2, 'pick_cool_then_place_in_recep': 6, 'pick_heat_then_place_in_recep': 6, 'pick_two_obj_and_place': 3}` |
| `exp3b_6stage` | `exp3b_tage` | `strict` | 98 | 3 (3.06%) | 3/0 | 3 | 3 | 6.67 | `{'pick_cool_then_place_in_recep': 1, 'pick_heat_then_place_in_recep': 2}` |
| `exp3b_6stage` | `exp3b_tage` | `extended` | 98 | 21 (21.43%) | 12/9 | 24 | 21 | 4.88 | `{'pick_and_place_simple': 6, 'pick_clean_then_place_in_recep': 1, 'pick_cool_then_place_in_recep': 7, 'pick_heat_then_place_in_recep': 7, 'pick_two_obj_and_place': 3}` |
| `exp3b_6stage` | `exp3b_openloop` | `strict` | 98 | 2 (2.04%) | 2/0 | 2 | 2 | 3.0 | `{'pick_heat_then_place_in_recep': 2}` |
| `exp3b_6stage` | `exp3b_openloop` | `extended` | 98 | 12 (12.24%) | 5/7 | 14 | 12 | 3.93 | `{'pick_and_place_simple': 6, 'pick_clean_then_place_in_recep': 2, 'pick_cool_then_place_in_recep': 1, 'pick_heat_then_place_in_recep': 3, 'pick_two_obj_and_place': 2}` |
| `exp3b_6stage` | `exp3b_pq3` | `strict` | 98 | 1 (1.02%) | 1/0 | 1 | 1 | 4.0 | `{'pick_heat_then_place_in_recep': 1}` |
| `exp3b_6stage` | `exp3b_pq3` | `extended` | 98 | 11 (11.22%) | 6/5 | 13 | 11 | 6.23 | `{'look_at_obj_in_light': 1, 'pick_and_place_simple': 1, 'pick_clean_then_place_in_recep': 3, 'pick_cool_then_place_in_recep': 1, 'pick_heat_then_place_in_recep': 2, 'pick_two_obj_and_place': 5}` |
| `exp3b_6stage` | `exp3b_admem` | `strict` | 98 | 2 (2.04%) | 2/0 | 2 | 2 | 2.5 | `{'pick_heat_then_place_in_recep': 2}` |
| `exp3b_6stage` | `exp3b_admem` | `extended` | 98 | 8 (8.16%) | 6/2 | 9 | 8 | 4.67 | `{'pick_and_place_simple': 6, 'pick_two_obj_and_place': 3}` |
| `alf134_s0` | `v6_alf_tage` | `strict` | 134 | 4 (2.99%) | 4/0 | 4 | 4 | 3.0 | `{'pick_clean_then_place_in_recep': 1, 'pick_heat_then_place_in_recep': 3}` |
| `alf134_s0` | `v6_alf_tage` | `extended` | 134 | 21 (15.67%) | 17/4 | 22 | 21 | 4.45 | `{'look_at_obj_in_light': 1, 'pick_and_place_simple': 6, 'pick_clean_then_place_in_recep': 5, 'pick_cool_then_place_in_recep': 6, 'pick_heat_then_place_in_recep': 1, 'pick_two_obj_and_place': 3}` |
| `alf134_s0` | `v6_alf_ab_mode_b` | `strict` | 134 | 8 (5.97%) | 7/1 | 8 | 8 | 4.62 | `{'pick_clean_then_place_in_recep': 1, 'pick_heat_then_place_in_recep': 7}` |
| `alf134_s0` | `v6_alf_ab_mode_b` | `extended` | 134 | 15 (11.19%) | 9/6 | 20 | 15 | 3.6 | `{'pick_and_place_simple': 3, 'pick_clean_then_place_in_recep': 1, 'pick_cool_then_place_in_recep': 8, 'pick_heat_then_place_in_recep': 4, 'pick_two_obj_and_place': 4}` |
| `alf134_s2` | `v6_alf_s2_tage` | `strict` | 134 | 2 (1.49%) | 2/0 | 2 | 2 | 10.0 | `{'pick_heat_then_place_in_recep': 2}` |
| `alf134_s2` | `v6_alf_s2_tage` | `extended` | 134 | 17 (12.69%) | 8/9 | 22 | 17 | 6.45 | `{'pick_and_place_simple': 2, 'pick_clean_then_place_in_recep': 3, 'pick_cool_then_place_in_recep': 2, 'pick_heat_then_place_in_recep': 9, 'pick_two_obj_and_place': 6}` |
| `alf134_s2` | `v6_alf_s2_mode_b` | `strict` | 134 | 4 (2.99%) | 2/2 | 4 | 4 | 5.25 | `{'pick_heat_then_place_in_recep': 4}` |
| `alf134_s2` | `v6_alf_s2_mode_b` | `extended` | 134 | 15 (11.19%) | 8/7 | 17 | 15 | 4.12 | `{'look_at_obj_in_light': 2, 'pick_and_place_simple': 2, 'pick_clean_then_place_in_recep': 3, 'pick_cool_then_place_in_recep': 1, 'pick_heat_then_place_in_recep': 6, 'pick_two_obj_and_place': 3}` |
| `alf134_s3` | `v6_alf_s3_tage` | `strict` | 134 | 2 (1.49%) | 2/0 | 2 | 2 | 2.5 | `{'pick_heat_then_place_in_recep': 2}` |
| `alf134_s3` | `v6_alf_s3_tage` | `extended` | 134 | 15 (11.19%) | 6/9 | 18 | 15 | 3.89 | `{'pick_and_place_simple': 2, 'pick_clean_then_place_in_recep': 2, 'pick_cool_then_place_in_recep': 2, 'pick_heat_then_place_in_recep': 9, 'pick_two_obj_and_place': 3}` |
| `alf134_s3` | `v6_alf_s3_mode_b` | `strict` | 134 | 7 (5.22%) | 5/2 | 7 | 7 | 3.0 | `{'pick_heat_then_place_in_recep': 7}` |
| `alf134_s3` | `v6_alf_s3_mode_b` | `extended` | 134 | 16 (11.94%) | 11/5 | 18 | 16 | 5.0 | `{'pick_and_place_simple': 6, 'pick_clean_then_place_in_recep': 2, 'pick_cool_then_place_in_recep': 4, 'pick_heat_then_place_in_recep': 2, 'pick_two_obj_and_place': 4}` |

### 8.2 Cross-Run / Cross-Seed Validation (Protocols Strictly Separated)
| Run ID | Arm | Protocol | Seed | Mode | C8 | N | SR% | Anchors (OK%) | H/C Anc | `r_ref=0.95`% | Pos/Neg Mass | `>=5`% | All8 | EligActive | StrictRec |
|---|---|---|---|---|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|
| `colab_v6_p2_exp3b_20261221_r1` | `exp3b_mode_b` | `exp3b_6stage` | 2026 | `blackbox` | `c8_strict_0.0` | 98 | 77.6% | 22 (100.0%) | `0/0` | 99.0 | 3.8/-95.95 | 49.1 | 9 | 10 | 6 |
| `colab_v6_p2_exp3b_20261221_r1` | `exp3b_tage` | `exp3b_6stage` | 2026 | `logprob` | `c8_strict_0.0` | 98 | 80.6% | 19 (100.0%) | `0/2` | 99.0 | 2.24/-23.7 | 32.8 | 3 | 1 | 3 |
| `colab_v6_p2_exp3b_20261221_r1` | `exp3b_openloop` | `exp3b_6stage` | 2026 | `openloop` | `none` | 98 | 85.7% | 98 (85.7%) | `17/15` | 54.1 | 41.15/-90.71 | 97.9 | 93 | 1 | 2 |
| `colab_v6_p2_exp3b_20261221_r1` | `exp3b_pq3` | `exp3b_6stage` | 2026 | `pq3_no_prune` | `none` | 98 | 86.7% | — | `` |  | — |  |  |  | 1 |
| `colab_v6_p2_exp3b_20261221_r1` | `exp3b_admem` | `exp3b_6stage` | 2026 | `admem` | `none` | 98 | 85.7% | — | `` |  | — |  |  |  | 2 |
| `colab_v6_main_pro6000` | `v6_alf_tage` | `alf134_online` | 0 | `logprob` | `c8_strict_0.0` | 134 | 89.6% | 20 (90.0%) | `0/2` | 20.9 | 13.61/-24.97 | 36.3 | 6 | 1 | 4 |
| `colab_v6_main_pro6000` | `v6_alf_openloop` | `alf134_online` | 0 | `openloop` | `none` | 134 | 82.8% | 134 (82.8%) | `23/21` | 14.9 | 82.61/-127.01 | 98.5 | 129 | 2 | 1 |
| `colab_v6_ablation_pro6000` | `v6_alf_ab_mode_b` | `alf134_online` | 0 | `blackbox` | `c8_strict_0.0` | 134 | 84.3% | 19 (89.5%) | `0/1` | 11.2 | 19.71/-52.72 | 36.9 | 10 | 10 | 8 |
| `colab_v6_ablation_pro6000` | `v6_alf_ab_no_c8` | `alf134_online` | 0 | `logprob` | `disabled` | 134 | 83.6% | 134 (83.6%) | `23/21` | 54.5 | 8.05/-33.4 | 33.3 | 4 | 6 | 2 |
| `colab_v6_ablation_pro6000` | `v6_alf_ab_no_idle` | `alf134_online` | 0 | `logprob` | `c8_strict_0.0` | 134 | 80.6% | 23 (91.3%) | `0/3` | 18.7 | 8.05/-38.11 | 36.8 | 1 | 0 | 5 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_ab_global_decay` | `alf134_online` | 0 | `logprob` | `c8_strict_0.0` | 134 | 81.3% | 34 (97.1%) | `0/4` | 77.6 | 4.78/-43.18 | 40.3 | 2 | 85 | 4 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_ab_no_asym` | `alf134_online` | 0 | `logprob` | `c8_strict_0.0` | 134 | 81.3% | 25 (92.0%) | `0/2` | 59.7 | 7.75/-15.94 | 44.8 | 5 | 4 | 4 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_ab_no_cap` | `alf134_online` | 0 | `logprob` | `c8_strict_0.0` | 134 | 85.8% | 25 (88.0%) | `0/1` | 29.1 | 12.86/-30.38 | 39.3 | 5 | 0 | 1 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_ab_no_margin` | `alf134_online` | 0 | `logprob_no_margin` | `c8_strict_0.0` | 134 | 79.9% | 26 (92.3%) | `0/2` | 53.0 | 3.9/-28.34 | 33.3 | 1 | 2 | 4 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_s2_tage` | `alf134_online` | 42 | `logprob` | `c8_strict_0.0` | 134 | 82.8% | 24 (100.0%) | `1/1` | 99.3 | 4.32/-47.58 | 50.0 | 12 | 0 | 2 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_s2_mode_b` | `alf134_online` | 42 | `blackbox` | `c8_strict_0.0` | 134 | 82.8% | 28 (100.0%) | `2/2` | 99.3 | 5.4/-69.35 | 33.8 | 11 | 4 | 4 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_s2_openloop` | `alf134_online` | 42 | `openloop` | `none` | 134 | 80.6% | 134 (80.6%) | `23/21` | 39.6 | 40.82/-155.38 | 98.5 | 130 | 6 | 2 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_s2_pq3` | `alf134_online` | 42 | `pq3_no_prune` | `none` | 134 | 83.6% | — | `` |  | — |  |  |  | 7 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_s2_admem` | `alf134_online` | 42 | `admem` | `none` | 134 | 89.6% | — | `` |  | — |  |  |  | 6 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_s3_tage` | `alf134_online` | 123 | `logprob` | `c8_strict_0.0` | 134 | 81.3% | 26 (96.2%) | `2/3` | 6.0 | 8.24/-40.11 | 42.2 | 6 | 1 | 2 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_s3_mode_b` | `alf134_online` | 123 | `blackbox` | `c8_strict_0.0` | 134 | 88.8% | 26 (96.2%) | `2/2` | 7.5 | 15.93/-57.04 | 51.8 | 12 | 3 | 7 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_s3_openloop` | `alf134_online` | 123 | `openloop` | `none` | 134 | 81.3% | 134 (81.3%) | `23/21` | 11.9 | 67.98/-148.34 | 99.2 | 130 | 5 | 3 |
| `colab_v6_p1_alf_20261221_r1` | `v6_alf_s3_pq3` | `alf134_online` | 123 | `pq3_no_prune` | `none` | 134 | 82.8% | — | `` |  | — |  |  |  | 7 |
| `colab_v5_dual_pro6000` | `v5_alf_pq3` | `v5_alf134_online` | 0 | `pq3_no_prune` | `none` | 134 | 85.1% | — | `` |  | — |  |  |  | 7 |

## 9. H1–H10 Final Verdicts
| Hypothesis | Verdict | Key Quantitative Evidence & Denominators | Scope | Caveat |
|---|---|---|---|---|
| `H1_Stage1_Cancellation` | **`PARTIALLY SUPPORTED`** | retry Cancel_R=0/18 (goal15=0/14); all-5-role Cancel_R=0, Cancel_H=9 | P1-3 B 19 recovery windows (5 tasks; 15 goal-aligned, 4 tasks) | Does not prove Stage-1 never cancels on other ALFWorld task families without LOO probes. |
| `H2_Stage2_Selection_Failure` | **`SUPPORTED`** | retry Cat4_Stage2SelectionMiss=18/18 reliable flips (goal15=14/14); Cat5_Selected=0 | P1-3 B 19 recovery windows (max_stage2_steps=1) | Action flip shows local sensitivity only, not counterfactual trajectory completion. |
| `H3_Terminal_Reward_Misassignment` | **`SUPPORTED`** | Rule B (2-step max Excl + terminal R): H_fail&R_rec both pos=13/19 (goal15=13/15) | P1-3 B 19 recovery windows (Section III real H/R LOO) | Rule C/D mechanically suppress failure pos credit; does not prove net negative skill utility. |
| `H4_NonReproduction_Confounding` | **`PARTIALLY SUPPORTED`** | repro=False (n=9): mean m_t=4.222, 8/8=0.0%, m_full=4.0 vs repro=True (n=31): mean m_t=2.226, 8/8=0.0% | P1-3 B/D 40 Stage-2 selected steps | Separate Colab FP8 sessions & Actor max_tokens=128 vs scorer=96 remain competing explanations. |
| `H5_Difficulty_Baseline_Collapse` | **`SUPPORTED`** | Mode B: 22/22 anchors ok, r_ref=0.95 in 97/98, Brier A=0.2071 vs B=0.1687; Mode A: 19/19 ok, r_ref=0.95 in 97/98 | Exp3B Mode B & Mode A (98 online train eps each, 0..t-1 causal) | All-hist baselines B/C/E reflect post-memory rewards, not no-memory counterfactuals. |
| `H6_Credit_Mass_Amplification` | **`SUPPORTED`** | Mode B: pos=152 (+3.8), neg=101 (-95.95), 87/101 neg from m>=5 eps, all8_pos=4 ep, all8_neg=5 ep | Exp3B Mode B (and Mode A / OpenLoop comparison) | Multi-skill flip is not automatically erroneous; quantifies amplification & exposure risk. |
| `H7_Normalization_vs_SimpleShrinkage` | **`NOT SUPPORTED`** | S1 vs S2 (exposed n=122): Spearman=0.951905, S1 G-H=0.290113 vs S2 G-H=0.171363, S1 pos/neg_scale=0.25/0.188119 | Static offline replay on Mode B (fixed retrieval/exclusivity) | Simple shrinkage accounts for most rank/threshold shift (Spearman>=0.95); S1 retains a modest +0.119 wider G-H gap vs S2. Static replay is NOT online performance. |
| `H8_Cross_Context_Contamination` | **`PARTIALLY SUPPORTED`** | H credits: Heat=0, Cool=3; R_orig credits: Heat=0, Cool=5 | Exp3B Mode B real ledger (98 train eps) | Skewed Cool exposure is verified, but lacks counterfactual Cool LOO to prove opposite-sign harm. |
| `H9_Quarantine_Execution_Lag` | **`SUPPORTED`** | Mode B C6 backlog: 10 eligible-yet-active nodes (pos=86 shielded H at u=-0.8141; pos=72 quarantined G despite +0.025) | Exp3B Mode B real ledger + cross-run validation | Backlog alone does not prove active eligible nodes are harmful; cap also protects falsely penalized nodes. |
| `H10_Generalizability` | **`PARTIALLY SUPPORTED`** | Across 12 C8-strict ALFWorld runs (Exp3B + ALF-134 Seeds 0/42/123): r_ref=0.95>=80% in 4/12, >=5-credit eps>=30% in 12/12; Mode B strict recovery=6/98 (6.12%) | Strictly separated protocols (exp3b_6stage vs alf134_online Seeds 0/42/123) | Single model family (Qwen4-35B-A3B-FP8); Heat-specific recovery events are rare across full training. |

## 10. Priority Ranking of 6 Candidate Repair Directions (Evidence-Driven)
| Rank | Repair Direction | Real-Train Coverage | Evidence Strength | Extra LLM Calls | Competing-Explanation Risk | Mis-Kill Risk | Rationale |
|---:|---|---|---|---|---|---|---|
| 1 | **Difficulty Baseline Recalibration** (replace strict C8=0 all-success anchors with Beta-smoothed / all-outcome k-NN) | **97/98 (99%)** Exp3B eps & **99.3%** ALF-134 `s2` saturated at 0.95 whenever anchors are 100% ok (4/12 C8-strict runs; vs 6–21% when >=1 failure enters in Seed 0/123) | **High** (H5 `SUPPORTED`, H10 bimodal fragility across seeds) | **0** | Low (pure calibration fix, directly changes `p*` & Brier/ECE) | Low (reduces `-0.95` vs `+0.025` 38:1 cliff) | Eliminates bimodal C8 anchor-lottery lock-in at zero extra inference cost. |
| 2 | **Reproduction-Aware Attribution** (gate Stage-2 on `full_repro_ok`, re-select valid diff step) | **6/20 B, 3/20 D** P1-3 Stage-2 selected steps non-repro (note: P1-3 `8/8`=0%, whereas Exp3B online had `9/98` all-8 eps, `40/101` neg credits) | **Moderate–High** (H4 `PARTIALLY SUPPORTED`) | Moderate (`+1` full forward per diff step) | Moderate (FP8 / `max_tokens=128 vs 96` parity check needed first) | Low (eliminates spurious LOO flips) | Removes false flips like `R`'s 6/7 bogus B positives before spending credit. |
| 3 | **Multi-Skill Credit Mass Normalization** (`du / m` or `sqrt(m)` vs simple shrinkage) | **87/101** neg credits from `m>=5` eps | **Mixed / Cautious** (H6 `SUPPORTED`, **check H7 `Spearman(S1,S2)`!**) | **0** | **High** (simple shrinkage `S2` mimics much of `S1`) | Low (softens mass blasts) | Must compare against matched-shrinkage control before attributing gains to `1/m` allocation. |
| 4 | **Deferred Quarantine Management** (C6 cap / batching / cooling period) | **6 fast_kill / 10 any-elig** active nodes (`41–75/288` slots) | **Moderate** (H9 `SUPPORTED`, descriptive only) | **0** | Moderate (interacts with H5/H6 noise) | **High** (removing cap before fixing H5/H4 kills `G` faster!) | Do NOT loosen C6 cap before fixing reference calibration & non-repro flips. |
| 5 | **Recovery-Aware Step Selection** (Policy E/F, max 2 steps) | **Only 6/98 (6.1%)** strict recovery eps in Exp3B Mode B | **High on Heat subset** (`18/19` retry miss), **low general coverage** | Low–Mod (`+8` LOO calls on recovery eps only) | Low | Low | Solves Heat retry blindness cleanly, but limited general coverage across 98 train eps. |
| 6 | **Local Evidence-Grounded Credit** (veto pos credit on explicit failure / signed local evidence) | **6/98 (6.1%)** strict recovery eps; **0/96** goal-aligned fail-after-heat in P1-1 | **High on P1-1 B (`Rule B` double-reward)**, **low general coverage** | Low (needs step selection first) | High (mechanical veto; unproven online net effect) | Moderate (mixed skills lose partial credit) | Essential for Heat-like recovery conflicts, but narrow unless paired with broader local failure signals. |

### Recommended Next Minimal Experiment (NOT Auto-Launched)
- **One Minimal Repair Mechanism**: **Difficulty Baseline Recalibration** (replace strict `n_diff == 0` C8 gating with causal `0..t-1` **All-Outcome Beta(1,1)-Smoothed k-NN**; `0` extra LLM calls, eliminates bimodal `99.0–99.3%` lock-in at `0.95` when early anchors are all-success and removes the 38:1 `-0.95 / +0.025` cliff).
- **One Key Competing-Explanation Control**: **Fixed Neutral Baseline (`r_ref = 0.5`) / Sign-Matched Constant Shrinkage** — verifies whether gains come from *adaptive task-difficulty k-NN calibration* vs merely lowering the penalty magnitude / removing the `0.95` cliff.
- **Explicit Stopping Criterion**: If causal Beta-smoothed all-outcome k-NN does NOT outperform fixed `r_ref = 0.5` (and original C8=0) by reducing `Exp3B` Heat forgetting / raising final SR across >=2 independent seeds without increasing wrong-item/non-repro quarantine rate (exact McNemar / task-level CI), stop treating difficulty calibration as the primary performance bottleneck and pivot to **Reproduction-Aware Attribution** + **Evidence-Grounded Skill Extraction** (P0-1).

> **Reminder**: No repair experiment was launched. All existing snapshots, stores, ledgers, caches, and reports remain untouched.
