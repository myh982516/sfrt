# G3 阶段总结：SFT 网格（E1/E2/H6）+ 冻结（SFRT 2.6）

| 字段 | 值 |
|---|---|
| 阶段 | G3（E1 网格、E2 网格、H6/Channel B、E 臂 SFT） |
| 版本 | v1.0.1（audit-revised，2026-12-27；旧版 `archive_v1.0/`） |
| 日期 | 2026-12-26 16:54 → 21:58 |
| 状态 | **完成**（360/360 强制行；0 缺失；无失败） |
| 负责人 | Lead |
| 依据 | `gates.md` G3、`sfrt2.5.md` §5.5、`sfrt2.6.md` §2、`sft_run_list.csv`（375 行） |

## 1. 规模与完成度
- **SFT 强制行 360/360 全部完成**：E1 165（A 150 + E 15）、E2 165（A 150 + E 15）、H6 30（B）；其中 60 行是 G1 校准的 seed0 复用（`g1_calib=yes`），9 行 H7-E1 提前跑，其余 291 行为 G3 新跑。
- 每行：611 步（20,021,248 tokens）、微批 64×512、`--wrap`（sft 15.82M→1.26 epoch；new_task 18.90M→1.06 epoch）、post_wd=0.01、SFT lr 网格 {1e-4,3e-4,1e-3}；E1/H6 在 sft 集上以 ood_code 331,486 tokens 作最终评估（仅末步）；E2 在 new_task 上以 new_task_eval 前 80k tokens 每 12 步评估（51 点）。
- **完整性**：`runs/g3/completeness.json`：`sft_done=360, sft_missing=[], checkpoint_missing=[]`。
- 无失败：`EXECUTE done; fails: []`。

## 2. 冻结（用户要求）
- `runs/g3/FREEZE/`：
  - `g3_logs.sha256`：600 个（每个 run 的 `train_log.jsonl` + `stdout.log`）
  - `g2_checkpoints.sha256`：97 个 G2 检查点 SHA256
  - `_pilot_10m.yaml`、`_gates.md`、`_preregistration.json`、`_preregistration.sha256`、`_sft_run_list.csv`、`_exp_matrix.csv`、`_run_list.csv`、`_sfrt2.6.md`、`_DECISIONS.md`
  - `FREEZE_MANIFEST.sha256`、`FREEZE.md`
- `runs/g1/checkpoints.sha256`：14 个 G1 检查点（含 seed0 的 10 个 T_norm/T_ext 与 4 个 midWD T_norm）。
- 冻结后未再写入任何 run 目录。

## 3. 分析（脚本 `scripts/g6_analysis.py`，结果 `runs/g3/g6_results.json`）
- **正式（预注册）**：H7 主（E1）、H7 副（E2）、复现族 H2/H3/H4/H6（Holm）、V、E3 —— 结果见 `G6_RESULTS.md`。
- **探索（非预注册，单列）**：argmin WD 随进度移动（1.0→0.3，复现 Han 2026 方向）、ΔE1(log WD) 二次项 (+0.0186, t=3.13)。
- 统计环境：scipy 1.18.1（安装于 G6 之前）；`scripts/survival_analysis.py`（KM/RMST/logrank/bootstrap）单测 7 项此前已通过。

## 4. 关键结果（来自 G6）
| 项 | 结果 |
|---|---|
| H4 (E1 T_ext vs WD 二次) | 二次项 ≈ −0.00075（p=0.536），顶点在外，端点−最优 0.0414<SESOI → 无 U 形 |
| H2 (ΔRMST) | mean −8.23M tokens（CI −8.71…−7.90M），p=1.0（预测>0）→ 方向相反 |
| H3 (ΔRMST~logWD 二次) | coef −1.04e6，t≈−2.40，单侧 p=0.069，2df p=0.256 → 不显著 |
| H6 (2df 交互) | F=0.0032，p=0.997 → 无交互 |
| V | +6.6e-5，CI 跨 0 |
| E3 | 验损选格 regret 0.0098；Spearman 0.636 |
| H7（主/副） | 见 `H7_RESULT.md` / `G6_RESULTS.md`（主：Δ+0.00938，p=1.0；副：Δ −235,930 tokens，p=0.50） |

## 5. 备注/偏差
- E1 的 OOD 集仅 331,486 tokens、E2 eval 每点仅前 80k tokens（G1 校准沿用）；`sft_run_list` 的 X 15 行（anchor 探索）未跑（非强制）。
- H6：预注册只登记 2 df 主交互（`preregistration.json` L127/L148）；设计文档的“二次 pre × post 4 df”未入预注册；原 G6 的“3 df”实现（x²、x²×post1、x²×post2）并非该 4 df，其显著来自 pre 二次主效应（x² 单项 F=116.8）——v1.0.1 已按审计更正（`G6_RESULTS.md` §1.3/§1.6）。预注册主检验不变：2df F=0.00299、p=0.9970（df2=35）。
- 研究尺度与统计功效受限（10M、0.8B tokens、n=5），见 FINAL_REPORT 的局限。
