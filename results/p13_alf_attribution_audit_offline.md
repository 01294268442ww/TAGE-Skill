# TAGE-Skill P1-3 Attribution Audit Report (`p13_alf_attribution_audit_20261222_r1`)

## 0. Scope, Integrity & Live Probing Status
- Exp3B Mode B S6 snapshot SHA-256: `42493792b1b90b1d873a1c8a182b93078c76448b8d00d34944711dacc4da9539` (strictly read-only, zero mutations).
- Exact scorer config: `mode=blackbox`, `greedy_max_tokens=96`, `max_stage2_steps=1`, `disable_thinking=True`.
- Live fixed-history probing (Sections II & III): **PENDING (Colab offline — Sections I & IV completed 100% offline)**.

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
- Live forward probing was NOT executed in this pass because the Colab endpoint was offline. Run `p13_alf_smoke` + `p13_alf_probe` once a live endpoint is available to populate `step_probes_bd.jsonl`, `hypothetical_credit_bd.csv`, `paired_bd_audit.csv`, and `recovery_window_probes.jsonl`.

## 4. Answers to H1–H5
- **H1（H 在诱导错误后获正向信用）**：待在线前向探测（H 在真实历史 Heat 3 次曝光均为 `idle_decay_partial`，无 `credit_pos`；假想 B 轨迹探测需 Colab 在线）
- **H2（R 改变恢复动作却被遗漏/老化）**：待在线前向探测（R 在真实历史 Heat 1 次曝光为 `idle_decay_partial`；假想恢复窗口 LOO 探测需 Colab 在线）
- **H3（信用分配失败发生在哪一环）**：待在线前向探测（结合真实账本：Heat 4/4 次曝光全部落在 `idle_decay_partial`，待 B/D 641 步探测区分全局分歧检测 vs Stage-2 选步 vs 留一翻转）
- **H4（H/R 价值受跨任务类型曝光影响）**：**证据支持（真实历史账本）** — H 的 `11` 次曝光中 `8` 次来自 Cool、R 的 `8` 次曝光中 `7` 次来自 Cool；**全部 `8` 次正负信用更新（`credit_pos`/`credit_neg`）均发生在 Cool**，Heat 上的 `4` 次曝光（H=3, R=1）全部为 `idle_decay_partial`。
- **H5（单次隔离限额造成达标节点继续被检索）**：**证据支持（真实历史账本，描述性覆盖率）** — C6 单次限额导致 **`6` 条 `fast_kill` 达标节点仍 active（覆盖 `41/288` 槽位、`31/36` 题）**、**`10` 条任一隔离条件达标节点仍 active（覆盖 `75/288` 槽位、`36/36` 题）**（如 `global_train_pos=86` 同时触发多个 `fast_kill` 候选但仅隔离 `sk_06e0817c213f`）。

> 说明：以上 `quarantine_backlog` 仅报告达到隔离规则仍处于 `active` 状态的事实覆盖率，**不直接判定这些节点全部有害**；本轮未启动任何修复实验。
