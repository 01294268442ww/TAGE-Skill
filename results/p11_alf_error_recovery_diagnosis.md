# P1-1 ALFWorld Error-Inducing vs Recovery Skill Intervention (`p11_alf_error_recovery_20261222_r1`)

## 0. Protocol, Retrieval Invariance & Seed Audit
- Model: `Qwen/Qwen4-35B-A3B-FP8`, `max_steps=30`, `max_tokens=128`, `temperature=0.0`, `disable_thinking=True`, `concurrency=1`
- Explicit backend `seed` supported: **`True`** (if `False`, repeats measure FP8/batching variability, NOT independent model seeds).
- Episodes verified: **96** (`6` tasks × `4` groups × `4` repeats), retrieval ID/order invariance: **`96/96`**
- Negative control (`alfworld_d3f283e809af359b`) exact Step-1 prompt SHA-256 checks (`A==C` & `B==D`): **`4/4`**
- Untouched other P0-1 G2 skills in Group B/D: `['sk_a39ad75b7ce0', 'sk_e2fa129c5d35', 'sk_b05a6282010c']`
- Neutral H=0 placeholder (`General Task Observation`): `412` chars (orig `412`), hygiene violations=`0`

## 1. Main Intervention Subset (`n=5` tasks with H & R, `20` eps/group)
| Group (H,R) | SR | Heat OK | First-Try OK | Not Attempted | Placed Before 1st | 1st Fail | Rec (All Tasks) | Rec (Cond. Desc.) | Rec ΔSteps | Open→Take→Retry | Clear Unrelated | Steps | Inv | NH | Rep | Mem Chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A (1,0) | 2/20 (10.0%) | 2/20 (10.0%) | 0/20 (0.0%) | 0/20 | 20/20 | 20/20 | 2/20 (10.0%) | 2/20 (10.0%) | 7.50 | 2/20 | 12/20 | 29.0 | 5.4 | 5.4 | 0.75 | 3968.4 |
| B (1,1) | 16/20 (80.0%) | 20/20 (100.0%) | 1/20 (5.0%) | 0/20 | 19/20 | 19/20 | 19/20 (95.0%) | 19/19 (100.0%) | 3.37 | 19/20 | 0/20 | 16.8 | 1.65 | 1.65 | 2.25 | 4063.4 |
| C (0,0) | 7/20 (35.0%) | 11/20 (55.0%) | 3/20 (15.0%) | 0/20 | 20/20 | 17/20 | 8/20 (40.0%) | 8/17 (47.1%) | 4.00 | 8/20 | 12/20 | 24.8 | 3.95 | 3.95 | 1.35 | 3968.4 |
| D (0,1) | 15/20 (75.0%) | 19/20 (95.0%) | 19/20 (95.0%) | 0/20 | 12/20 | 1/20 | 0/20 (0.0%) | 0/1 (0.0%) | — | 0/20 | 0/20 | 15.25 | 1.05 | 1.05 | 1.55 | 4063.4 |

## 2. Negative Control Subset (`n=1` task without H, `4` eps/group; `A==C`, `B==D`)
| Group (H,R) | SR | Heat OK | First-Try OK | Rec (All Tasks) | Steps | Inv | NH | Mem Chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A (1,0) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 0/4 (0.0%) | 14.75 | 1.0 | 1.0 | 3810.0 |
| B (1,1) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 0/4 (0.0%) | 9.75 | 0.25 | 0.25 | 3905.0 |
| C (0,0) | 3/4 (75.0%) | 3/4 (75.0%) | 3/4 (75.0%) | 0/4 (0.0%) | 17.75 | 1.75 | 1.75 | 3810.0 |
| D (0,1) | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 0/4 (0.0%) | 12.25 | 0.25 | 0.25 | 3905.0 |

## 3. Task-Level 2×2 Factorial Effects (`n=5` Independent Main Tasks — NOT 96 i.i.d.)
| Metric | Mean A/B/C/D | C−A | D−B | Effect_remove_H [min, max] (pos/tie/neg, p) | B−A | D−C | Effect_revise_R [min, max] (pos/tie/neg, p) | Interaction |
|---|---|---|---|---|---|---|---|---|
| `first_attempt_success` | 0.00/0.05/0.15/0.95 | +0.15 | +0.90 | **+0.53** [+0.38, +0.75] (5/0/0, p=0.0625) | +0.05 | +0.80 | **+0.42** [+0.00, +0.62] (4/1/0, p=0.1250) | +0.75 (4/1/0) |
| `recovery_all_tasks` | 0.10/0.95/0.40/0.00 | +0.30 | -0.95 | **-0.33** [-0.50, +0.00] (0/1/4, p=0.1250) | +0.85 | -0.40 | **+0.23** [+0.00, +0.50] (4/1/0, p=0.1250) | -1.25 (0/0/5) |
| `explicit_heat_success` | 0.10/1.00/0.55/0.95 | +0.45 | -0.05 | **+0.20** [-0.12, +0.50] (4/0/1, p=0.3750) | +0.90 | +0.40 | **+0.65** [+0.50, +0.88] (5/0/0, p=0.0625) | -0.50 (1/0/4) |
| `task_success_sr` | 0.10/0.80/0.35/0.75 | +0.25 | -0.05 | **+0.10** [-0.12, +0.25] (3/1/1, p=0.6250) | +0.70 | +0.40 | **+0.55** [+0.00, +0.88] (4/1/0, p=0.1250) | -0.30 (1/1/3) |
| `invalid_actions` | 5.40/1.65/3.95/1.05 | -1.45 | -0.60 | **-1.02** [-2.00, -0.12] (0/0/5, p=0.0625) | -3.75 | -2.90 | **-3.33** [-5.38, -1.50] (0/0/5, p=0.0625) | +0.85 (4/0/1) |
| `total_steps` | 29.00/16.80/24.80/15.25 | -4.20 | -1.55 | **-2.88** [-6.25, +0.88] (1/1/3, p=0.6250) | -12.20 | -9.55 | **-10.88** [-15.12, +0.00] (0/1/4, p=0.1250) | +2.65 (3/1/1) |

## 4. Per-Task Summary (Aggregated Across Repeats)
| Task ID | NegCtrl | A/B/C/D SR | A/B/C/D 1st-OK | A/B/C/D Rec-All | A/B/C/D Heat-OK | A/B/C/D Steps |
|---|---:|---|---|---|---|---|
| `alfworld_6a1c88491de97405` | N | 0.00/1.00/0.50/1.00 | 0.00/0.00/0.00/1.00 | 0.00/1.00/0.50/0.00 | 0.00/1.00/0.50/1.00 | 30.0/14.5/23.5/9.5 |
| `alfworld_e9f45e4e1d4402f5` | N | 0.00/1.00/0.75/0.75 | 0.00/0.00/0.75/0.75 | 0.00/1.00/0.00/0.00 | 0.00/1.00/0.75/0.75 | 30.0/13.5/16.8/14.2 |
| `alfworld_02f08b87268e48d3` | N | 0.00/0.00/0.00/0.00 | 0.00/0.00/0.00/1.00 | 0.00/1.00/1.00/0.00 | 0.00/1.00/1.00/1.00 | 30.0/30.0/30.0/30.0 |
| `alfworld_897c06eeb0ea8d66` | N | 0.25/1.00/0.00/1.00 | 0.00/0.25/0.00/1.00 | 0.25/0.75/0.00/0.00 | 0.25/1.00/0.00/1.00 | 26.2/14.0/30.0/12.0 |
| `alfworld_57f3bdca5589b66d` | N | 0.25/1.00/0.50/1.00 | 0.00/0.00/0.00/1.00 | 0.25/1.00/0.50/0.00 | 0.25/1.00/0.50/1.00 | 28.8/12.0/23.8/10.5 |
| `alfworld_d3f283e809af359b` | Y | 1.00/1.00/0.75/1.00 | 1.00/1.00/0.75/1.00 | 0.00/0.00/0.00/0.00 | 1.00/1.00/0.75/1.00 | 14.8/9.8/17.8/12.2 |

## 5. Objective Interpretation & Limitations (Section 12)
- Removing H raises first-attempt success (Effect_remove_H=+0.525), consistent with H inducing first-attempt errors (H1).
- Revising R also lifts first-attempt success (Effect_revise_R=+0.425; recovery=+0.225), indicating both preventive and recovery effects.
- **Neutral Placeholder Limitation**: Replacing Skill H with a 412-char neutral observation entry removes H's erroneous sequence without reordering Top-8, but a neutral slot itself may mildly alter attention compared to an informative skill.
- **Attribution Scope (H4)**: P1-1 tests behavioral local causation (H1–H3) only; do NOT claim credit-assignment failure without pairing with P1-3's attribution audit.
- **Conditional Recovery Note**: `Rec (Cond. Desc.)` conditions on the post-intervention subset that failed first and is strictly descriptive.
- **Statistical Power**: Only `n=5` independent main tasks receive H+R; exact sign-test p-values are directional only.
