# G1 阶段总结：10M 预实验 + 校准块（SFRT 2.5/2.6）

| 字段 | 值 |
|---|---|
| 阶段 | **G1 — 10M 预实验（含校准块）** |
| 日期 | 2026-12-25 |
| 状态 | **数值通过**（H1a 通过；校准块完成；`preregistration.json` 已冻结并哈希）；**G2 暂缓**（见 `G1_AUDIT_REPORT.md`） |
| 负责人 | Lead（用户授权自主执行） |
| 依据 | `gates.md` §G1、`sfrt2.5.md` §11、`sfrt2.6.md`（主问题改 E 臂，H7） |
| 关联 | `runs/g1/state.json`、`h1a_results.json`、`h1b_results.json`、`preregistration.json`（sha `5f9c1ea6…`） |

## 0. 一句话

**G1 通过**：η_peak=6e-4 已定；**H1a 操纵检查通过**（5 个 WD 的 ‖θ‖₂ 严格单调下降：ρ=−1，精确单侧置换 p=1/120=0.0083，相对极差 80.4%）；**lr\*=1e-4**（E1 校准）、**SESOI_E1=0.0642**、**L\*=3.15766**、**SESOI_E2=2,005,402 tokens**、**seed SD(E1)=0.01669**；校准块 30+30+4 全跑完；prereg 已冻结。

## 1. 执行与结果

### 1.1 LR sweep（η_peak）
3 个短跑（各 611 步 = 2×10^7 tokens，wd=0.1，seed 0；20M/32768=610.35→611 步）：

| lr | val loss（100k tokens） |
|---|---|
| 3e-4 | 5.0581 |
| **6e-4** | **4.8502** ← 最优 |
| 1.2e-3 | 4.9658 |

→ **η_peak = 6e-4**，η_min = 6e-5（= η_peak/10，2.5 冻结比例）。3e-4 表现差、1.2e-3 也差，网格内最优。

### 1.2 H1a 操纵检查（gate，seed 0，T_norm）
‖θ‖₂ @ T_norm（step 6104）：

| WD | 0.01 | 0.03 | 0.1 | 0.3 | 1.0 |
|---|---|---|---|---|---|
| ‖θ‖₂ | 172.570 | 167.026 | 149.222 | 112.945 | 65.258 |

- Spearman ρ(‖θ‖₂, log WD) = **−1.0**；n=5 精确置换（120 种）单侧 **p = 0.00833**；相对极差 = (172.57−65.26)/133.42 = **80.4%** ≥ 5%。
- **判定：通过**（不进多重性校正的 gate；确认分析解锁）。

### 1.3 H1b 记忆探针（次要机制，不阻断）
1024 train probes（pretrain 文档末 32 token，前缀 128）/ 1024 control（test 文档同样构造），5 个 T_norm 检查点：

| WD | train NLL | ctrl NLL | gap (ctrl−train) |
|---|---|---|---|
| 0.01 | 3.5662 | 3.6720 | 0.1058 |
| 0.03 | 3.5695 | 3.6706 | 0.1012 |
| 0.1 | 3.5695 | 3.6674 | 0.0978 |
| 0.3 | 3.5631 | 3.6694 | 0.1063 |
| 1.0 | 3.6111 | 3.7083 | 0.0973 |

- Spearman(train NLL, log WD)=**+0.40**（不单调；0.3 处反而最低），gap 与 log WD 的 ρ=−0.40。
- **判定：H1b 机制预测（WD↑→记忆↓）未获支持**；不视为操纵失败、不阻断 H2–H7。记录在案（`runs/g1/h1b_results.json`）。

### 1.4 E1 校准（seed 0 的 10 检查点 × 3 LR，sft 集，611 步）
最终 OOD loss（ood_code 331,486 tokens）按 LR 对 10 个检查点取均值：

| lr | 均值 E1 |
|---|---|
| **1e-4** | **3.21039** ← lr\* |
| 3e-4 | 3.22350 |
| 1e-3 | 3.43524 |

→ **lr\* = 1e-4**（1e-4 与 3e-4 仅差 0.013，1e-3 明显差）；**SESOI_E1 = 2% × 3.21039 = 0.06421**（分母 = G1 校准集 mean OOD loss@lr\*）。

### 1.4.1 审计后披露（G1 校准 → G2 的复用与限制）

- 这 30 个 E1 run 是 G2「E1 150-run 网格」的 **seed0 子集**（`sft_run_list.csv` 的 `g1_calib=yes` 共 60 行 = E1 30 + E2 30；D-008 明确复用）。**seed0 既参与 lr\* 选择、也将进入 G2 的 5-seed 主分析**；排除 seed0 的 4 对只作描述性敏感性（最小单侧 p=1/16=0.0625，不能作主检验）。
- **lr\*=1e-4 不是“唯一最优”**：1e-4 与 3e-4 的配对差 = −0.01311，95% CI [−0.0591, 0.0328] 含 0，1e-4 仅赢 3/10 个检查点；按进度拆：T_norm 最优 3e-4（3.2367 vs 3.2500）、T_ext 最优 1e-4（3.1708 vs 3.2103）。按预注册“对 10 检查点取均值取最小”规则选 1e-4。
- SFT 用 `--wrap` 达成 20M 名义预算：`sft` 15,823,797 tokens → **1.26 epoch**；`new_task` 18,896,667 tokens → **1.06 epoch**（`train_log` start 的 `wrap:true`）。
- H1b 主指标在 2.5 未定义（train NLL 或 gap）；本报告同时给出（train NLL ρ=+0.40；gap ρ=−0.40），结论一致：**当前 G1 数据未支持预设的单调机制预测，不等于机制不存在**。
- G1 是 10M 小规模预实验与操纵检查：**不能证明大模型规模下的规律；H2–H6（复现）与 H7（E 臂主检验）均未检验**，G2 未启动。

### 1.5 E2 校准（同 10 检查点 × 3 LR，new_task 集，611 步，每 12 步 eval）
- 10 条（检查点 × 3 LR 的包络）曲线，51 个评估点（12…600、611）。
- 选 L\* 使校准集中位达标时间落在预算 40–70%：**L\* = 3.15766**；中位达标步 = 306 → **10,027,008 tokens**（20M 预算的 50.1%）✓ 落在 40–70%。
- **SESOI_E2 = 20% × 10,027,008 = 2,005,402 tokens**。

### 1.6 seed SD（E1，mid WD=0.1，T_norm，lr\*=1e-4，5 个 seed）
seed E1：3.26950 / 3.27826 / 3.23999 / 3.26944 / 3.28285；
**seed SD = 0.016692**（ddof=1）；均值 3.2680。n_seeds=5（按 2.5 §8 条件扩 8 规则）。

## 2. 计算结果/运行账（GPU）
| 项 | 时长 |
|---|---|
| LR sweep 3 短跑 | 234 s |
| 训练阶段：5×WD seed0 全程 24415 步 + 4×seed midWD T_norm 6104 步 | **14,462 s ≈ 4.02 h**（双卡并行，`a_wd0.01_s0` 4936s、`a_wd0.03_s0` 4452s、`a_wd0.1_s0` 8905s（含排队）、`a_wd0.3_s0` 10039s、`a_wd1_s0` 13346s；seed runs 1109–1275 s） |
| E1 校准 30 run | 1,849 s ≈ 31 min |
| E2 校准 30 run + seed SD 4 run | 987 s + 1,345 s（停电后续跑）≈ 39 min |
| H1b 探针（5 检查点） | ~1 min |
- 硬件：2× RTX 2080 Ti；fp16 AMP+GradScaler；micro 64 seq×512（=32768 tokens/步，accum 1）；实测 ~150–170k tok/s/卡。
- 尾批（审计更正）：T_norm 的 6104 步为**满批**（6104×32768 = 200,015,872 tokens，名义 2e8 之外 +15,872）；T_ext 的最后一步为**部分批**（8e8 % 32768 = 2,048 tokens），pad id 0 + loss −100 掩码、跳过全 pad micro-batch；无重复数据。

## 3. 事件与自检
- **停电**：约 05:37 终止（E2 校准跑到 15/30 完成、2 个半截）。17:33 恢复后：`run_g1.py` 加「已完成任务自动跳过 + 半截日志清理重跑」→ 补跑 15 个 E2 任务 + 4 个 seed SD 任务（1,345 s），无数据损失、无重复记录。
- **发现/修正**：`--init-from`（SFT 只载模型权重、优化器新建，避免误用 pretrain 优化器状态）；SFT warmup 按 ceil 取 13 步（2.5 冻结块）；`eval-every` 补末步评估；lr 日程 decay 起点取 90%（5493）与 2.5 一致。
- **未做（记录）**：α（参数锚定，Level 3 探索臂）未校准 —— 非 G1 确认性门，`preregistration.pending_g1.anchor_alpha_levels=null` + 说明，留 G7；eval-cost 记账未单列；H1a 的 95% CI 按预注册留到 G2 5 seed。

## 4. G1 门（对照 gates.md）
- H1a 两条判据同时通过 ✓
- 所有待回填字段有值并带理由 ✓（`preregistration.json`：peak_lr、min_lr、lr_star、L_star、ood_domain、new_task_dataset、retention_dataset、memory_probe_set、seed_sd_estimate、n_seeds_required、data_sha256）
- 校准块算力已记账 ✓（见 §2）
- **preregistration.json 冻结（sha256）= `5f9c1ea6a45297b7e36a041d0dd119080297cc261dfcb5c7219ea5ee6a294161`**（`preregistration.sha256`）✓
- → **G1 通过**

## 5. 产物
- `runs/g1/state.json`（eta_peak、lr_sweep、e1_calib 30 值、E1 均值、lr\*、SESOI_E1、L\*、E2 曲线 10 条、seed SD 等）
- `runs/g1/a_wd{0.01,0.03,0.1,0.3,1}_s0/ckpt_{6104,24415}.pt`（10 个检查点，含优化器/数据游标）
- `runs/g1/a_wd0.1_s{1..4}_tnorm/ckpt_6104.pt`（seed SD 用）
- `runs/g1/lrsw_*`, `e1_*`(30), `e2_*`(30), `e1seed_*`(4) 训练日志
- `runs/g1/h1a_results.json`、`h1b_results.json`、`preregistration.sha256`
- 日志：`logs/g1_lr.log`、`g1_train.log`、`g1_calib_e1.log`、`g1_calib_e2*.log`、`g1_analyze.log`
- 文档：`sfrt2.6.md`、`preregistration.json`（2.6 修订）、`DECISIONS.md`（D-015–D-018）

## 6. 下一步（G2，未启动，待用户确认算力）
- **A 臂**：seed0 的 5 WD 已跑到 T_ext ✓；还需 **seeds 1–4 × 5 WD 的 T_ext run**（20 个，其中 `a_wd0.1_s{1..4}_tnorm` 可 `--resume` 续到 24415；其余 16 个从头跑）——估计 ~12–14 h（双卡）。
- **SFT 网格**：E1 150 run（50 检查点×3 LR）+ E2 150 run；其中 seed0 的 30+30 已作为校准完成（复用）。其余 ~240 个 SFT run ≈ 8–9 h（双卡）。
- **E 臂**（2.6 主问题，强制）：5 个 seed，从 `A-0.1@6104` 续训到 T_ext、λ_ext=0（+1.8e17，已计入预算）——1.8e18 的剩余部分。
- **H7 主检验**需要 E 臂 5 个 + A-0.1 的 5 seed 的 E1（SFT 后的 ood loss）。
- 2.6 的标题/报告结构已备（见 `sfrt2.6.md`）。
