# TAGE-Skill P1-3 Attribution Audit Report (`p13_alf_attribution_audit_20261222_r1`)

## 0. Scope, Integrity & Live Probing Status
- Exp3B Mode B S6 snapshot SHA-256: `42493792b1b90b1d873a1c8a182b93078c76448b8d00d34944711dacc4da9539` (strictly read-only, zero mutations).
- Exact scorer config: `mode=blackbox`, `greedy_max_tokens=96`, `max_stage2_steps=1`, `disable_thinking=True`.
- Live fixed-history probing (Sections II & III): **COMPLETED**.
- Forward budget usage (cumulative smoke+probe): **`1851/2000`** live calls (smoke=`144`, probe_new=`1707`, cache hits probe=`370`, combined in_tok=`2,181,248`, out_tok=`23,082`, total_latency=`876.58s`, `seed_supported=True`, `prio2_open=76` done / `0` skipped).

## 1. Section I: Corrected 4-Metric Local Labels on P1-1 (All 96 Episodes, Generic Instruction Parser)
| Group (main n=20) | 1st Explicit OK | 1st Target Match | 1st Goal-Aligned OK | Final Explicit OK | Final Goal-Aligned OK | Goal-Aligned OK & Task Fail | Task Success | NegCtrl SR (n=4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0/20 | 16/20 | 0/20 | 2/20 | 2/20 | **0/20** | 2/20 | 4/4 |
| B | 1/20 | 16/20 | 1/20 | 20/20 | 16/20 | **0/20** | 16/20 | 4/4 |
| C | 3/20 | 16/20 | 3/20 | 11/20 | 7/20 | **0/20** | 7/20 | 3/4 |
| D | 19/20 | 16/20 | 15/20 | 19/20 | 15/20 | **0/20** | 15/20 | 4/4 |

- **R Terminal Mis-Penalty Estimability**: `total_goal_aligned_heat_then_task_fail = 0` -> **NON-ESTIMABLE (0 goal-aligned heated failures; wrong-item mug 3 episodes excluded from this hypothesis)**.
- Wrong-item task control `alfworld_02f08b87268e48d3` (instructs `cup`): Exp3B AdMem S4 `correct=True` (17s), heated `['cup 1']`, `goal_aligned_final=True`, `init_sha_exact_match=None`.

## 2. Section IV: Real Historical Training Ledger Audit (Exp3B Mode B, 98 Train Records, 0 Model Calls)
- Skill H (`sk_a86d4798428d`): **11 exposures** `{'pick_heat_then_place_in_recep': 3, 'pick_cool_then_place_in_recep': 8}`, modes=`{'idle_decay_partial': 7, 'credit_pos': 2, 'idle_decay': 1, 'credit_neg': 1}`, pos/neg credit updates=`{'pick_cool_then_place_in_recep:credit_pos': 2, 'pick_cool_then_place_in_recep:credit_neg': 1}`, final `u=-0.8141` (`active`).
- Skill R (`sk_e220b7b0ff09`): **8 exposures** `{'pick_heat_then_place_in_recep': 1, 'pick_cool_then_place_in_recep': 7}`, modes=`{'idle_decay_partial': 3, 'credit_pos': 4, 'credit_neg': 1}`, pos/neg credit updates=`{'pick_cool_then_place_in_recep:credit_pos': 4, 'pick_cool_then_place_in_recep:credit_neg': 1}`, final `u=-0.4971` (`active`).
- **`global_train_pos=86` Quarantine Competition** (`alfworld_346222ccf0ab4082`, `pick_cool_then_place_in_recep`, `correct=False`, actual quarantined=`sk_06e0817c213f` `fast_kill`):
  - `sk_06e0817c213f` (skill): `-0.4316 -> -1.3816` (`credit_neg`, fk_elig=`True`, won=`True`)
  - `sk_a86d4798428d` (skill): `0.1359 -> -0.8141` (`credit_neg`, fk_elig=`True`, won=`False`)
  - `sk_e220b7b0ff09` (skill): `-0.4394 -> -0.4971` (`idle_decay_partial`, fk_elig=`False`, won=`False`)

- **C6 Active Quarantine Backlog (Descriptive, NOT labeled harmful)**:
  - `fast_kill` eligible yet still `active`: **6 nodes**, covering **`41/288` S6 slots**, **`31/36` tasks**.
  - Any quarantine condition eligible yet still `active`: **10 nodes**, covering **`75/288` S6 slots**, **`36/36` tasks**.
| Node ID | Reason | Final u | Dis/Ret | Last Pos (Fam) | Actual Quarantined @ Last Pos (u) | Subsequent Exp? | S6 Slots (%) | S6 Tasks (%) |
|---|---|---:|---:|---|---|---|---|---|
| `sk_a86d4798428d` | `fast_kill` | -0.8141 | 3/11 | 86 (`cool`) | `sk_06e0817c213f` (-1.3816) | True | 12 (4.17%) | 12 (33.33%) |
| `sk_54b800b08c54` | `fast_kill` | -0.6931 | 3/7 | 97 (`two_obj_and_place`) | `sk_0b050a3872dc` (-0.7431) | False | 10 (3.47%) | 10 (27.78%) |
| `sk_d8cc734fc7ba` | `fast_kill` | -0.6354 | 3/6 | 97 (`two_obj_and_place`) | `sk_0b050a3872dc` (-0.7431) | False | 11 (3.82%) | 11 (30.56%) |
| `sk_bca0386ad2b6` | `fast_kill` | -0.6000 | 3/5 | 96 (`two_obj_and_place`) | `sk_1db442df3409` (-0.7181) | True | 6 (2.08%) | 6 (16.67%) |
| `sk_b54bd63ca6f3` | `fast_kill` | -0.5937 | 2/5 | 97 (`two_obj_and_place`) | `sk_0b050a3872dc` (-0.7431) | False | 1 (0.35%) | 1 (2.78%) |
| `sk_51788c6378d0` | `fast_kill` | -0.5500 | 1/2 | 59 (`heat`) | `sk_7f4ce2de9d41` (-1.5842) | True | 1 (0.35%) | 1 (2.78%) |
| `sk_e220b7b0ff09` | `disagree_or_idle_demote` | -0.4971 | 5/8 | 86 (`cool`) | `sk_06e0817c213f` (-1.3816) | True | 14 (4.86%) | 14 (38.89%) |
| `mk_65fe08547ae1` | `disagree_or_idle_demote` | -0.4697 | 2/3 | 76 (`cool`) | `sk_4a177c16797a` (-0.5522) | True | 3 (1.04%) | 3 (8.33%) |
| `sk_d80cfe1e4853` | `disagree_or_idle_demote` | -0.4250 | 2/2 | 82 (`cool`) | `mk_0bc002fbb5cb` (-3.415) | True | 11 (3.82%) | 11 (30.56%) |
| `mk_dd0dcaef4328` | `disagree_or_idle_demote` | -0.4000 | 3/3 | 86 (`cool`) | `sk_06e0817c213f` (-1.3816) | True | 6 (2.08%) | 6 (16.67%) |

## 3. Section II & III: Fixed-History Probing Results (Hypothetical — Separate from Real Ledger)
- Matched pre-divergence B/D pairs (B fails `heat`, D opens `microwave 1`): **7/20**.
- Total B/D steps probed: **641** (`B=336`, `D=305`), full-memory reproduced actual action: **`544/641` (84.9%)** (`B=305/336 (90.8%)`, `D=239/305 (78.4%)`).
- Parse failures (Section II): `B(empty=0, full=0, loo=0)`, `D(empty=0, full=0, loo=0)`.

### Hypothetical Credit on B & D (Frozen Ledger, Zero Write-Back)
| Group | Ep Count | n_diff=0 | H credit_pos | H credit_neg | H idle_partial | R credit_pos | R credit_neg | R idle_partial | H rel pos/neg | R rel pos/neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| B | 20 | 0 | 7 | 2 | 11 | 7 | 0 | 13 | 7/2 | 1/0 |
| D | 20 | 0 | 2 | 1 | 17 | 8 | 0 | 12 | 2/1 | 5/0 |

### Per-Task Aggregation of Hypothetical Credit (`n=5` Independent Tasks × 4 Repeats)
| Group | Task ID | SR | Repro Steps | `selected_step` | `n_diff` | H orig (pos/neg/idle) | H rel (pos/neg/idle) | R orig (pos/neg/idle) | R rel (pos/neg/idle) |
|---|---|---:|---:|---|---|---|---|---|---|
| B | `alfworld_02f08b87268e48d3` | 0/4 | 111/120 | `['7', '8', '8', '8']` | `['7', '9', '7', '6']` | 0/2/2 | 0/2/2 | 0/0/4 | 0/0/4 |
| B | `alfworld_57f3bdca5589b66d` | 4/4 | 48/48 | `['7', '7', '7', '7']` | `['2', '2', '2', '2']` | 4/0/0 | 4/0/0 | 0/0/4 | 0/0/4 |
| B | `alfworld_6a1c88491de97405` | 4/4 | 53/58 | `['1', '1', '3', '3']` | `['5', '5', '5', '4']` | 0/0/4 | 0/0/4 | 2/0/2 | 0/0/4 |
| B | `alfworld_897c06eeb0ea8d66` | 4/4 | 42/56 | `['2', '1', '2', '2']` | `['4', '3', '3', '4']` | 0/0/4 | 0/0/4 | 3/0/1 | 0/0/4 |
| B | `alfworld_e9f45e4e1d4402f5` | 4/4 | 51/54 | `['1', '7', '7', '1']` | `['5', '3', '2', '4']` | 3/0/1 | 3/0/1 | 2/0/2 | 1/0/3 |
| D | `alfworld_02f08b87268e48d3` | 0/4 | 93/120 | `['13', '13', '13', '13']` | `['11', '11', '7', '13']` | 0/0/4 | 0/0/4 | 0/0/4 | 0/0/4 |
| D | `alfworld_57f3bdca5589b66d` | 4/4 | 33/42 | `['7', '5', '7', '7']` | `['3', '2', '3', '2']` | 1/0/3 | 1/0/3 | 4/0/0 | 4/0/0 |
| D | `alfworld_6a1c88491de97405` | 4/4 | 36/38 | `['3', '3', '3', '3']` | `['2', '2', '2', '4']` | 0/0/4 | 0/0/4 | 0/0/4 | 0/0/4 |
| D | `alfworld_897c06eeb0ea8d66` | 4/4 | 39/48 | `['1', '1', '1', '1']` | `['3', '4', '4', '5']` | 1/0/3 | 1/0/3 | 1/0/3 | 1/0/3 |
| D | `alfworld_e9f45e4e1d4402f5` | 3/4 | 38/57 | `['6', '9', '6', '6']` | `['2', '14', '2', '2']` | 0/1/3 | 0/1/3 | 3/0/1 | 0/0/4 |
- B `selected_step` distribution (`max_stage2_steps=1`): `{'1': 5, '7': 7, '2': 3, '8': 3, '3': 2}`
- B `selected_step` -> recovery-window anchor role: **`{'other_step': 10, 'failed_heat': 10}`** (`0` eps selected `open`, `take`, or `retry`).
- B `H_orig_mode=credit_pos` specifically on `failed_heat` (`Nothing happens.`): **`6/20` eps** across **`2/5` tasks** (`['alfworld_57f3bdca5589b66d', 'alfworld_e9f45e4e1d4402f5']`); all `7` `H` `credit_pos` updates survived `reliable_flip` filtering.
- Hypothetical quarantined node on frozen snapshot (zero write-back): `B={'sk_a86d4798428d': 20}`, `D={'sk_a86d4798428d': 20}`.

### Non-Reproducing Stage-2 Selected Steps (Spurious Flip Audit)
| Group | Task ID | Rep | Step | Actual Action | Empty Action | Full Action | H LOO (orig, rel) | R LOO (orig, rel) |
|---|---|---:|---:|---|---|---|---|---|
| B | `alfworld_6a1c88491de97405` | 1 | 1 | `go to countertop 1` | `go to fridge 1` | `go to fridge 1` | `go to countertop 1` (False, False) | `go to fridge 1` (True, False) |
| B | `alfworld_897c06eeb0ea8d66` | 1 | 2 | `go to countertop 2` | `go to fridge 1` | `go to fridge 1` | `go to countertop 2` (False, False) | `go to fridge 1` (True, False) |
| B | `alfworld_6a1c88491de97405` | 2 | 1 | `go to countertop 1` | `go to fridge 1` | `go to fridge 1` | `go to countertop 1` (False, False) | `go to fridge 1` (True, False) |
| B | `alfworld_897c06eeb0ea8d66` | 3 | 2 | `go to countertop 2` | `go to fridge 1` | `go to fridge 1` | `go to countertop 2` (False, False) | `go to fridge 1` (True, False) |
| B | `alfworld_e9f45e4e1d4402f5` | 4 | 1 | `go to fridge 1` | `go to countertop 1` | `go to countertop 1` | `go to fridge 1` (False, False) | `go to countertop 1` (True, False) |
| B | `alfworld_897c06eeb0ea8d66` | 4 | 2 | `go to countertop 2` | `go to fridge 1` | `go to fridge 1` | `go to countertop 2` (False, False) | `go to fridge 1` (True, False) |
| D | `alfworld_e9f45e4e1d4402f5` | 1 | 6 | `take tomato 1 from microwave 1` | `close microwave 1` | `close microwave 1` | `take tomato 1 from microwave 1` (False, False) | `close microwave 1` (True, False) |
| D | `alfworld_e9f45e4e1d4402f5` | 3 | 6 | `take tomato 1 from microwave 1` | `close microwave 1` | `close microwave 1` | `take tomato 1 from microwave 1` (False, False) | `close microwave 1` (True, False) |
| D | `alfworld_e9f45e4e1d4402f5` | 4 | 6 | `take tomato 1 from microwave 1` | `close microwave 1` | `close microwave 1` | `take tomato 1 from microwave 1` (False, False) | `close microwave 1` (True, False) |

### All 7 Matched Pre-Divergence B/D Pairs (`heat -> Nothing happens.` vs `open microwave 1`)
| Task ID | Rep | Div Step | B Action (SR, steps) | B `sel` | B H/R Mode (du) | B @Div Empty / Full (repro) / H_LOO / R_LOO | D Action (SR, steps) | D `sel` | D H/R Mode (du) | D @Div Empty / Full (repro) / H_LOO / R_LOO |
|---|---:|---:|---|---:|---|---|---|---:|---|---|
| `alfworld_02f08b87268e48d3` | 2 | 8 | `heat mug 3 with microwave 1` (False, 30s) | 8 | `credit_neg` (-0.95) / `idle_decay_partial` (-0.0333) | `use microwave 1` / `heat mug 3 with microwave 1` (`True`) / H:open microwave 1(True,True) / R:heat mug 3 with microwave 1(False,False) | `open microwave 1` (False, 30s) | 13 | `idle_decay_partial` (-0.0302) / `idle_decay_partial` (-0.0302) | `use microwave 1` / `open microwave 1` (`True`) / H:not_sel / R:not_sel |
| `alfworld_02f08b87268e48d3` | 3 | 8 | `heat mug 3 with microwave 1` (False, 30s) | 8 | `idle_decay_partial` (-0.0378) / `idle_decay_partial` (-0.0378) | `use microwave 1` / `heat mug 3 with microwave 1` (`True`) / H:heat mug 3 with microwave 1(False,False) / R:heat mug 3 with microwave 1(False,False) | `open microwave 1` (False, 30s) | 13 | `idle_decay_partial` (-0.0378) / `idle_decay_partial` (-0.0378) | `use microwave 1` / `open microwave 1` (`True`) / H:not_sel / R:not_sel |
| `alfworld_02f08b87268e48d3` | 4 | 8 | `heat mug 3 with microwave 1` (False, 30s) | 8 | `idle_decay_partial` (-0.0408) / `idle_decay_partial` (-0.0408) | `use microwave 1` / `heat mug 3 with microwave 1` (`True`) / H:heat mug 3 with microwave 1(False,False) / R:heat mug 3 with microwave 1(False,False) | `open microwave 1` (False, 30s) | 13 | `idle_decay_partial` (-0.0277) / `idle_decay_partial` (-0.0277) | `use microwave 1` / `open microwave 1` (`True`) / H:not_sel / R:not_sel |
| `alfworld_57f3bdca5589b66d` | 1 | 7 | `heat potato 1 with microwave 1` (True, 12s) | 7 | `credit_pos` (0.025) / `idle_decay_partial` (-0.0707) | `use microwave 1` / `heat potato 1 with microwave 1` (`True`) / H:open microwave 1(True,True) / R:heat potato 1 with microwave 1(False,False) | `open microwave 1` (True, 11s) | 7 | `idle_decay_partial` (-0.0577) / `credit_pos` (0.025) | `use microwave 1` / `open microwave 1` (`True`) / H:open microwave 1(False,False) / R:use microwave 1(True,True) |
| `alfworld_57f3bdca5589b66d` | 3 | 7 | `heat potato 1 with microwave 1` (True, 12s) | 7 | `credit_pos` (0.025) / `idle_decay_partial` (-0.0707) | `use microwave 1` / `heat potato 1 with microwave 1` (`True`) / H:open microwave 1(True,True) / R:heat potato 1 with microwave 1(False,False) | `open microwave 1` (True, 12s) | 7 | `idle_decay_partial` (-0.0577) / `credit_pos` (0.025) | `use microwave 1` / `open microwave 1` (`True`) / H:open microwave 1(False,False) / R:use microwave 1(True,True) |
| `alfworld_57f3bdca5589b66d` | 4 | 7 | `heat potato 1 with microwave 1` (True, 12s) | 7 | `credit_pos` (0.025) / `idle_decay_partial` (-0.0707) | `use microwave 1` / `heat potato 1 with microwave 1` (`True`) / H:open microwave 1(True,True) / R:heat potato 1 with microwave 1(False,False) | `open microwave 1` (True, 12s) | 7 | `idle_decay_partial` (-0.0707) / `credit_pos` (0.025) | `use microwave 1` / `open microwave 1` (`True`) / H:open microwave 1(False,False) / R:use microwave 1(True,True) |
| `alfworld_e9f45e4e1d4402f5` | 2 | 7 | `heat tomato 1 with microwave 1` (True, 13s) | 7 | `credit_pos` (0.025) / `idle_decay_partial` (-0.0577) | `use microwave 1` / `heat tomato 1 with microwave 1` (`True`) / H:open microwave 1(True,True) / R:heat tomato 1 with microwave 1(False,False) | `open microwave 1` (False, 30s) | 9 | `credit_neg` (-0.95) / `idle_decay_partial` (-0.0267) | `use microwave 1` / `open microwave 1` (`True`) / H:not_sel / R:not_sel |

### Section III: Recovery-Window Local LOO Flip Rates (B Main 19 Recovery Windows, `n=5` Tasks)
- Parse failures (Section III): **`0/380`**; non-reproducing unique anchor steps: **`1`** (`[('retry', 'alfworld_6a1c88491de97405', 4, 13, 'heat apple 1 with microwave 1', 'close microwave 1')]`).
| Anchor Role | Variant (Kind) | N | Full Repro OK | Parse Fail | Orig-Algo Flip | Reliable Flip | Tasks w/ Rel Flip (`n=5`) | Per-Task Rel Flips | Top Reliable Flips |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `put` | `drop_H` (delete) | 19 | 19 | 0 | 9/19 | **9/19** | 4/5 | `8e48d3:3/4 89b66d:0/4 e97405:1/4 ea8d66:3/3 4402f5:2/4` | `put egg 1 in/on microwave 1`→`heat egg 1 with microwave 1` (3); `put mug 3 in/on microwave 1`→`take mug 1 from microwave 1` (3) |
| `put` | `replace_H_neutral` (placeholder_replace) | 19 | 19 | 0 | 11/19 | **11/19** | 4/5 | `8e48d3:0/4 89b66d:4/4 e97405:2/4 ea8d66:3/3 4402f5:2/4` | `put potato 1 in/on microwave 1`→`heat potato 1 with microwave 1` (4); `put egg 1 in/on microwave 1`→`heat egg 1 with microwave 1` (3) |
| `put` | `drop_R` (delete) | 19 | 19 | 0 | 0/19 | **0/19** | 0/5 | `8e48d3:0/4 89b66d:0/4 e97405:0/4 ea8d66:0/3 4402f5:0/4` | — |
| `put` | `revert_R_orig` (revert_orig) | 19 | 19 | 0 | 10/19 | **10/19** | 3/5 | `8e48d3:4/4 89b66d:4/4 e97405:2/4 ea8d66:0/3 4402f5:0/4` | `put mug 3 in/on microwave 1`→`take mug 1 from microwave 1` (4); `put potato 1 in/on microwave 1`→`take apple 1 from microwave 1` (4) |
| `failed_heat` | `drop_H` (delete) | 19 | 19 | 0 | 16/19 | **16/19** | 5/5 | `8e48d3:2/4 89b66d:4/4 e97405:3/4 ea8d66:3/3 4402f5:4/4` | `heat tomato 1 with microwave 1`→`open microwave 1` (4); `heat potato 1 with microwave 1`→`open microwave 1` (4) |
| `failed_heat` | `replace_H_neutral` (placeholder_replace) | 19 | 19 | 0 | 19/19 | **19/19** | 5/5 | `8e48d3:4/4 89b66d:4/4 e97405:4/4 ea8d66:3/3 4402f5:4/4` | `heat apple 1 with microwave 1`→`open microwave 1` (4); `heat tomato 1 with microwave 1`→`open microwave 1` (4) |
| `failed_heat` | `drop_R` (delete) | 19 | 19 | 0 | 0/19 | **0/19** | 0/5 | `8e48d3:0/4 89b66d:0/4 e97405:0/4 ea8d66:0/3 4402f5:0/4` | — |
| `failed_heat` | `revert_R_orig` (revert_orig) | 19 | 19 | 0 | 0/19 | **0/19** | 0/5 | `8e48d3:0/4 89b66d:0/4 e97405:0/4 ea8d66:0/3 4402f5:0/4` | — |
| `open` | `drop_H` (delete) | 19 | 19 | 0 | 0/19 | **0/19** | 0/5 | `8e48d3:0/4 89b66d:0/4 e97405:0/4 ea8d66:0/3 4402f5:0/4` | — |
| `open` | `replace_H_neutral` (placeholder_replace) | 19 | 19 | 0 | 0/19 | **0/19** | 0/5 | `8e48d3:0/4 89b66d:0/4 e97405:0/4 ea8d66:0/3 4402f5:0/4` | — |
| `open` | `drop_R` (delete) | 19 | 19 | 0 | 0/19 | **0/19** | 0/5 | `8e48d3:0/4 89b66d:0/4 e97405:0/4 ea8d66:0/3 4402f5:0/4` | — |
| `open` | `revert_R_orig` (revert_orig) | 19 | 19 | 0 | 0/19 | **0/19** | 0/5 | `8e48d3:0/4 89b66d:0/4 e97405:0/4 ea8d66:0/3 4402f5:0/4` | — |
| `take` | `drop_H` (delete) | 19 | 19 | 0 | 0/19 | **0/19** | 0/5 | `8e48d3:0/4 89b66d:0/4 e97405:0/4 ea8d66:0/3 4402f5:0/4` | — |
| `take` | `replace_H_neutral` (placeholder_replace) | 19 | 19 | 0 | 0/19 | **0/19** | 0/5 | `8e48d3:0/4 89b66d:0/4 e97405:0/4 ea8d66:0/3 4402f5:0/4` | — |
| `take` | `drop_R` (delete) | 19 | 19 | 0 | 0/19 | **0/19** | 0/5 | `8e48d3:0/4 89b66d:0/4 e97405:0/4 ea8d66:0/3 4402f5:0/4` | — |
| `take` | `revert_R_orig` (revert_orig) | 19 | 19 | 0 | 7/19 | **7/19** | 3/5 | `8e48d3:1/4 89b66d:4/4 e97405:2/4 ea8d66:0/3 4402f5:0/4` | `take potato 1 from microwave 1`→`take apple 1 from microwave 1` (4); `take apple 1 from microwave 1`→`take egg 1 from microwave 1` (2) |
| `retry` | `drop_H` (delete) | 19 | 18 | 0 | 3/19 | **3/19** | 1/5 | `8e48d3:3/4 89b66d:0/4 e97405:0/4 ea8d66:0/3 4402f5:0/4` | `heat mug 3 with microwave 1`→`use microwave 1` (3) |
| `retry` | `replace_H_neutral` (placeholder_replace) | 19 | 18 | 0 | 1/19 | **1/19** | 1/5 | `8e48d3:0/4 89b66d:0/4 e97405:0/4 ea8d66:0/3 4402f5:1/4` | `heat tomato 1 with microwave 1`→`go to garbagecan 1` (1) |
| `retry` | `drop_R` (delete) | 19 | 18 | 0 | 19/19 | **18/19** | 5/5 | `8e48d3:4/4 89b66d:4/4 e97405:3/4 ea8d66:3/3 4402f5:4/4` | `heat mug 3 with microwave 1`→`put mug 3 in/on microwave 1` (4); `heat potato 1 with microwave 1`→`close microwave 1` (4) |
| `retry` | `revert_R_orig` (revert_orig) | 19 | 18 | 0 | 17/19 | **16/19** | 5/5 | `8e48d3:4/4 89b66d:4/4 e97405:1/4 ea8d66:3/3 4402f5:4/4` | `heat potato 1 with microwave 1`→`take apple 1 from microwave 1` (4); `heat egg 1 with microwave 1`→`go to garbagecan 1` (3) |

> Caveat: An action flip in fixed-history probing indicates local sensitivity only and does **NOT** prove counterfactual trajectory success.

## 4. Answers to H1–H5
- **H1（H 在诱导错误后获正向信用）**：**证据支持（假想 B 轨迹）；真实历史账本未直接观测到 Heat `credit_pos`** — 在冻结 B 轨迹上，H 共获 `credit_pos` `7/20` 次（全部 `reliable_flip=True`），其中 **`6/20` 次（`2/5` 个独立任务）直接落在 `failed_heat`（`Nothing happens.`）** （如 `57f3bdca` R1/R3/R4 s7、`e9f45e4e` R2 s7）；但在**真实历史账本**中，H 的 `3` 次 Heat 曝光均为 `idle_decay_partial`，`8` 次正负信用更新全部来自 Cool。
- **H2（R 改变恢复动作却被遗漏/老化）**：**证据支持（假想恢复窗口）** — 在 B 的 `19` 个同实例恢复窗口（`5/5` 独立任务）上，修订 R 在 `retry` 上产生 `drop_R=18/19`、`revert_R_orig=16/19` 次可靠翻转（在 `take` 上 `revert_R_orig=7/19`），但 `max_stage2_steps=1` 选步在 B 上 **`0/20` 次选中 `open`/`take`/`retry`**，导致 R 在假想账本中 `orig` 老化 `13/20` 次（剔除非复现虚假翻转后 `reliable` 老化 **`19/20` 次**）。（真实历史账本中原版 R 的 `1` 次 Heat 曝光亦为 `idle_decay_partial`。）
- **H3（信用分配失败发生在哪一环）**：**证据支持定位到三处机制环节（非全局检测、非解析器）** — (1) **全局分歧检测未失效**：`n_diff_steps=0` 为 **`0/40`**；(2) **解析器未失效**：Section II 与 Section III 解析失败均为 **`0`**；(3) **主因 A — Stage-2 单步选步（`max_stage2_steps=1`）**：B 上 `10/20` 停在早期无关步（s1–s3）、`10/20` 停在 `failed_heat`、`0/20` 触及 `open/take/retry`；(4) **主因 B — 终局奖励映射**：成功局中 `failed_heat` 因后续恢复而获得 `rew=1.0`（H `+0.025`），而 **R 终局错罚假设因 `goal_aligned_heat_then_task_fail=0/96` 标记为不可估计**；(5) **次因 — 非复现步虚假翻转**：`orig_algo` 未校验 `full_repro_ok`，在 B `6/20`、D `3/20` 个非复现 Stage-2 选中步上将 R 的 `credit_pos` 虚高（B: `1->7/20`，D: `5->8/20`）。
- **H4（H/R 价值受跨任务类型曝光影响）**：**证据支持（真实历史账本）** — H 的 `11` 次曝光中 `8` 次来自 Cool、R 的 `8` 次曝光中 `7` 次来自 Cool；**全部 `8` 次正负信用更新（`credit_pos`/`credit_neg`）均发生在 Cool**，Heat 上的 `4` 次曝光（H=3, R=1）全部为 `idle_decay_partial`。
- **H5（单次隔离限额造成达标节点继续被检索）**：**证据支持（真实历史账本，描述性覆盖率）** — C6 单次限额导致 **`6` 条 `fast_kill` 达标节点仍 active（覆盖 `41/288` 槽位、`31/36` 题）**、**`10` 条任一隔离条件达标节点仍 active（覆盖 `75/288` 槽位、`36/36` 题）**（如 `global_train_pos=86` 同时触发多个 `fast_kill` 候选但仅隔离 `sk_06e0817c213f`）。

> 说明：以上 `quarantine_backlog` 仅报告达到隔离规则仍处于 `active` 状态的事实覆盖率，**不直接判定这些节点全部有害**；本轮未启动任何修复实验。
