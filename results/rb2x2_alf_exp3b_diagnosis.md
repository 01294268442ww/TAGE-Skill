# Route B Minimal 2×2 — ALFWorld Exp3B (`rb2x2_alf_exp3b_20261222_r1`)

- **Protocol scope**: `dev_exp3b_s456_exploratory` (eval stages: `[4, 5, 6]`; **exploratory dev benchmark** — do NOT mix with original 6-stage `S1..S6` tables without annotation).
- **Aligned config**: Black-box Mode B, `actor_max_tokens = scorer_max_tokens = 128`, `top_k=8`, `split_seed=2026`, `u_init=0.5`, `eta_pos=0.5`, `eta_neg=1.0`, `delta_idle=0.10`, `fast_kill_u=-0.5`, C6 single-demote cap.

## 1. Stage-4/5/6 SR & Heat Forgetting
| Group | Arm | S4 SR | S5 SR | S6 SR | Heat S4→S5→S6 | Heat Forget (S4→S6) | Train SR | `#Act/#Quar` | `r_ref=0.95` | NonRepro Filt | Vetoed Flips | Rec Pairs | Demoted Sk | `#Calls(tr)` | `Mtok` | `MemCh(S6)` |
|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **G0** | `rb2x2_g0_orig` | 94.4% | 77.8% | **32/36 (88.9%)** | `6/6→1/6→3/6` | 50.0 pp | 83.7% | `81/77` | 97/98 | 0 | 0 | 0 | 0 | 33.3 | 5.66 | 3854.8 |
| **G1** | `rb2x2_g1_write` | 75.0% | 86.1% | **28/36 (77.8%)** | `0/6→5/6→1/6` | -16.7 pp | 88.8% | `104/48` | 43/98 | 0 | 0 | 0 | 0 | 33.6 | 5.06 | 2596.7 |
| **G2** | `rb2x2_g2_gov` | 86.1% | 91.7% | **33/36 (91.7%)** | `5/6→5/6→5/6` | 0.0 pp | 79.6% | `109/53` | 0/98 | 111 | 16 | 1 | 0 | 38.2 | 6.24 | 3932.4 |
| **G3** | `rb2x2_g3_full` | 88.9% | 88.9% | **32/36 (88.9%)** | `5/6→5/6→5/6` | 0.0 pp | 88.8% | `110/46` | 0/98 | 74 | 8 | 0 | 0 | 36.3 | 5.11 | 2734.3 |

## 2. 2×2 Factorial Effects & Interaction (`G3 - G2 - G1 + G0`)
- **S6 Overall SR**: G0=0.8889, G1=0.7778, G2=0.9167, G3=0.8889 | `Effect_Write=-0.0694`, `Effect_Gov=+0.0694`, **`Interaction=+0.0833`** → **`Case_D_StrongPositiveInteraction`**
- **S6 Heat SR**: G0=0.5, G1=0.1667, G2=0.8333, G3=0.8333 | `Effect_Write=-0.1667`, `Effect_Gov=+0.5000`, **`Interaction=+0.3333`** → **`Case_C_GovDominant`**

## 3. S6 Per-Family Breakdown
| Group | pick | look | clean | heat | cool | two | Avg Steps |
|---|---|---|---|---|---|---|---|
| **G0** | 6/6 | 6/6 | 6/6 | **3/6** | 6/6 | 5/6 | 12.47 |
| **G1** | 6/6 | 6/6 | 6/6 | **1/6** | 6/6 | 3/6 | 14.28 |
| **G2** | 6/6 | 6/6 | 6/6 | **5/6** | 6/6 | 4/6 | 11.78 |
| **G3** | 6/6 | 6/6 | 6/6 | **5/6** | 6/6 | 3/6 | 10.67 |

## 4. Exact McNemar Paired Contrasts (S6, `n=36` Exploratory)
| Contrast | N | A SR% | B SR% | Δpp | W/L/T | Exact p |
|---|---:|---:|---:|---:|---|---:|
| `G3_vs_G0` | 36 | 88.89% | 88.89% | +0.00 | 2/2/32 | 1.0 |
| `G3_vs_G1` | 36 | 88.89% | 77.78% | +11.11 | 4/0/32 | 0.125 |
| `G3_vs_G2` | 36 | 88.89% | 91.67% | -2.78 | 1/2/33 | 1.0 |
| `G1_vs_G0` | 36 | 77.78% | 88.89% | -11.11 | 1/5/30 | 0.21875 |
| `G2_vs_G0` | 36 | 91.67% | 88.89% | +2.78 | 3/2/31 | 1.0 |
| `G2_vs_G1` | 36 | 91.67% | 77.78% | +13.89 | 6/1/29 | 0.125 |

> Caveat: `n=36` held-out tasks in Exp3B provide exploratory directional evidence only; confirm winning configurations on independent seeds and external benchmarks.

## 5. Post-Run Mechanistic Audit & Honest Verdict

### 5.1 Full S4 / S5 / S6 Per-Family Breakdown
| Group | Stage | Overall SR | `pick` | `look` | `clean` | `heat` | `cool` | `two` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **G0** (`rb2x2_g0_orig`) | S4 | 34/36 (94.4%) | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 4/6 |
| **G0** (`rb2x2_g0_orig`) | S5 | 28/36 (77.8%) | 6/6 | 6/6 | 6/6 | 1/6 | 6/6 | 3/6 |
| **G0** (`rb2x2_g0_orig`) | S6 | 32/36 (88.9%) | 6/6 | 6/6 | 6/6 | 3/6 | 6/6 | 5/6 |
| **G1** (`rb2x2_g1_write`) | S4 | 27/36 (75.0%) | 6/6 | 5/6 | 6/6 | 0/6 | 6/6 | 4/6 |
| **G1** (`rb2x2_g1_write`) | S5 | 31/36 (86.1%) | 6/6 | 5/6 | 6/6 | 5/6 | 6/6 | 3/6 |
| **G1** (`rb2x2_g1_write`) | S6 | 28/36 (77.8%) | 6/6 | 6/6 | 6/6 | 1/6 | 6/6 | 3/6 |
| **G2** (`rb2x2_g2_gov`) | S4 | 31/36 (86.1%) | 6/6 | 6/6 | 6/6 | 5/6 | 5/6 | 3/6 |
| **G2** (`rb2x2_g2_gov`) | S5 | 33/36 (91.7%) | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | 4/6 |
| **G2** (`rb2x2_g2_gov`) | S6 | 33/36 (91.7%) | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | 4/6 |
| **G3** (`rb2x2_g3_full`) | S4 | 32/36 (88.9%) | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | 3/6 |
| **G3** (`rb2x2_g3_full`) | S5 | 32/36 (88.9%) | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | 3/6 |
| **G3** (`rb2x2_g3_full`) | S6 | 32/36 (88.9%) | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | 3/6 |

### 5.2 Honest Interpretation of the Automated `Case_D` Label
Arithmetically, $\text{Interaction} = SR(G3) - SR(G2) - SR(G1) + SR(G0) = +8.33\text{ pp}$ on S6 Overall (`+33.33 pp` on S6 Heat), which tripped the heuristic classifier `Case_D_StrongPositiveInteraction`. However, the actual ordering is:

- **S6 Overall**: `G2 (91.7%) >= G3 (88.9%) = G0 (88.9%) > G1 (77.8%)`
- **S6 Heat**: `G2 (5/6) = G3 (5/6) > G0 (3/6) > G1 (1/6)`

Thus, this is **not** a classic Case D where `G3` outperforms both single-module arms. It is **Governance-Dominant (closest to Case C) with a governance-rescue interaction**: simplified governance prevented `G1`'s collapse rather than creating synergy above `G2` alone. Main effects on S6 Overall were `Effect_Write = -6.94 pp` and `Effect_Gov = +6.94 pp` (`Effect_Write = -16.67 pp`, `Effect_Gov = +50.00 pp` on S6 Heat).

### 5.3 Verified Log Mechanisms
- **Why G1 collapsed on Heat (`0/6 → 5/6 → 1/6`)**: `EvidenceGroundedOnlineFlatStore` extracted accurate handheld-heat entries (`sk_6e41cfce82b3`, `mk_542aaad893ac`, `sk_584ba4ba2482`), but original TAGE governance (`r_ref=0.95` in `43/98` episodes) mass-quarantined them (`ep_idx=61, 64, 65, 68` via `fast_kill` at `u=-0.690` to `-2.496`; `ep_idx=82` via `disagree_or_idle_demote` at `u=-0.057`). Similarly, `G0` (`r_ref=0.95` in `97/98` episodes) quarantined 20 heat/appliance skills and suffered `50.0 pp` Heat forgetting (`6/6 → 1/6 → 3/6`).
- **Why G2 & G3 stabilized Heat (`5/6 → 5/6 → 5/6`, `0.0 pp` forgetting)**: Fixed neutral `r_ref=0.5` eliminated C8 collapse (`r_ref=0.95` dropped to `0/98`), `NonRepro Filt` removed `111` (G2) / `74` (G3) unstable diff steps, `Vetoed Flips` blocked `16` (G2) / `8` (G3) local-failure positive flips, and `parse_fail_loo = 0` across all 4 arms. The sole S6 Heat failure in both G2 and G3 is `alfworld_02f08b87268e48d3` (the cup-vs-mug task missed by all 4 arms).
- **Low activation & write-side gaps**: `Rec Pairs` fired only `1` time (G2) and `0` times (G3), confirming strict recovery pairs are rare online. `Demoted Sk = 0` across arms: the deterministic guard missed world-prior hallucinated `mistake` nodes (e.g., `mk_b382c34eb027` in G3 claiming the item must be inside the microwave to heat). Evidence-grounded writing shortened nodes (`266.8–281.0` vs `435.0–446.0` avg chars) and dipped on `pick_two_obj_and_place` (`3/6` in G1/G3 vs `5/6` G0, `4/6` G2), though G3 achieved tied-highest Train SR (`88.8%`), lowest S6 Avg Steps (`10.67`), and lower token usage than G2 (`5.11` vs `6.24 Mtok`).

### 5.4 Integrity Verification
- **Episodes & errors**: `0` errors across `4 × (98 train + 108 eval) = 824` episodes; `actor_max_tokens = scorer_max_tokens = 128`, `split_seed = 2026`, `protocol_scope = dev_exp3b_s456_exploratory`, `eval_stages = [4, 5, 6]` verified across all 4 arms.
- **Protected Exp3B Mode B S6 snapshot untouched**: `mtime=1797911133`, `flat_store/flat_store.json` (`cc60df9acaab1890`), `flat_store/flat_vecs.npz` (`7c90f8d70533bec3`), `tage_ledger.json` (`0b85b2fa1e87d599`).
- **Protected 6 server scripts SHA-256 unchanged**: `run_v7_appworld.py` (`211c3221efff432e`), `tage_core.py` (`f07e31d0aad373ca`), `appworld_c8.py` (`a6ab8afa48200767`), `run_v7_frozen_dev.py` (`1e14cd7379260ce3`), `summarize_v7_c8.py` (`1c3aaa23cb41f5c4`), `run_v7_frozen_baselines.py` (`b8ed29f11b09b7ad`).

### 5.5 Next Discriminator Recommendation
Because simplified governance (`G2`) drove Heat stabilization and peak S6 SR (`91.7%`) while current online evidence-grounded writing had negative main effects (`-6.94 pp` Overall, `-16.67 pp` Heat) and hurt `pick_two_obj_and_place`, the recommended next step is to fix **Original Write + `full_repro_ok` gating + Rule C veto** (`G2` base) and run a difficulty-baseline discriminator comparing `Orig C8` vs `Fixed 0.5` vs `All-Hist kNN` vs `Beta-kNN`, followed by independent-seed and external-benchmark validation before deciding whether to revise or drop online evidence-grounded writing.
