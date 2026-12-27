# G2 Readiness Report（SFRT 2.6）

| 字段 | 值 |
|---|---|
| 版本 | 1.0 |
| 日期 | 2026-12-25 |
| 状态 | 工程前置完成（B-4/B-5）；**G2 未启动，待用户决定** |
| 负责人 | Lead |
| 依据 | 用户 2026-12-25 决定（D-021，7 条）；`G1_AUDIT_REPORT.md`；`sfrt2.5.md`+`sfrt2.6.md` |
| 关联 | `configs/pilot_10m.yaml`（v2.6）、`gates.md`（v2.6）、`scripts/run_g2.py`、`scripts/survival_analysis.py`、`scripts/test_survival_analysis.py`、`audit_g1/` |

---

## 0. 结论（先读）

- **B-1**：用户决定已记录（接受 D-008 seed0 复用 + 披露 + 排除 seed0 描述性敏感性；**不改 H7**）→ 已写入 `gates.md`/`configs/pilot_10m.yaml`/`audit_g1/PREREG_ADDENDUM_LSTAR.md`；主分析保留 5 seed（含 seed0）。
- **B-3 核实完成**：0.17%/1.30% 为 **eval 侧 13-gram 命中位置比例**；换成 token 覆盖为 **0.67% / 3.44%**；文档层面 39/163 与 443/2387；样例为 boilerplate（Django import 行、维基章节/单位模板）。**主要测试集（test/val/retention）与 SFT/new_task 重叠 ≤0.001% 位置、≤14 docs —— 未发现实质性/系统性泄漏**。按用户决定：披露、不剔除、不重跑。
- **B-4/B-5 前置**：config→2.6、gates→2.6、`run_g2.py`（dry-run 默认）、E 臂 E2 15 行提案核对、RMST/KM 代码 + 7 项单测——**全部完成**（详见 §3）。**未启动任何训练**；只做了不耗 GPU 的 dry-run。
- **预算勾稽**：见 §4。结论：**1.816e18 = 2.5 强制 1.7976e18 + E 臂 E2 15 行 1.8e16**；`1.614e18 + 1.8e16 = 1.632e18` 不是同一基线（漏了 D2 批准的 E2 new_task 网格 1.8e17 与 G1 LR sweep 3.6e15）。**E 臂 E2 的 1.8e16 尚未获批，未计入已批准强制预算。**
- **G2 启动**：仍待用户决定。

---

## 1. 用户决定执行台账（D-021）

| # | 用户决定 | 执行状态 |
|---|---|---|
| 1 | B-1 接受 seed0 复用 + 披露 + 排除 seed0 描述性敏感性；不得擅改 H7 | ✅ 记入 `audit_g1/PREREG_ADDENDUM_LSTAR.md` §2、`gates.md`（G3）、config；未改 H7 |
| 2 | B-3 接受 residual；须核实口径/分母/数据范围/系统性泄漏 | ✅ §2 完成；`audit_g1/b3_verification.json` |
| 3 | G2 暂缓；做 B-4/B-5 工程前置 | ✅ §3（config/gates/run_g2/E2 15 行/RMST 代码+测试） |
| 4 | 不批准 E 臂 E2 预算；先核对 1.614e18/1.8e16/1.816e18 算术 | ✅ §4 勾稽；不申请/不批准；budget 字段标记 pending |
| 5 | 工程预跑暂不启动；可 dry-run；20 A 预训练需单独申请 | ✅ 仅 dry-run（无 GPU）；未跑预训练 |
| 6 | 预跑须标 engineering_pre-run、不读 OOD/new_task、不用于确认性 | ✅ 写入 `run_g2.py` 文档/约束与 config note；dry-run 的 A 任务只读 pretrain.bin+val.bin |
| 7 | 冻结假设/终点/统计/R Optional 继续有效；不得扩确认性范围 | ✅ 未改假设/终点/统计/预算；R optional 不变；未扩确认性范围 |

> 版本命名：决定第 7 条写「SFRT 2.3 的冻结假设…」；按 D-019 的映射，清单的 2.3/2.4 为历史版本，现行批准版本为 2.5+2.6（H7 主、H2–H6 复现）。本次未改任何假设/终点/统计方法。如需以 2.3 为唯一基线，请另行指示。

---

## 2. B-3 核实（口径 / 分母 / 数据范围 / 主要测试集 / 系统性）

**定义**：13-gram（token 级）命中；`hit fraction = 命中窗口数 / 该集 13-gram 窗口数`；`covered tokens` = 命中窗口覆盖的 token 并集；文档 = `*.docs.npy` 边界。

| 对 | eval tokens | 窗口数 | 命中窗口 | 命中比例 | 覆盖 tokens | token 覆盖 | 文档命中 | top doc 占比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ood_code vs sft**（E1 主终点） | 331,486 | 331,474 | 565 | **0.170%** | 2,209 | **0.667%** | 39/163 | 0.227 |
| **new_task_eval vs new_task**（E2 副终点） | 308,343 | 308,331 | 4,008 | **1.300%** | 10,609 | **3.441%** | 443/2,387 | 0.075 |
| val vs sft | 2,467,678 | 2,467,666 | 20 | 0.0008% | 140 | 0.0057% | 8/3760 | 0.450 |
| val vs new_task | 2,467,678 | 2,467,666 | 8 | 0.0003% | 80 | 0.0032% | 6/3760 | 0.250 |
| **test vs sft**（主测试集） | 2,476,486 | 2,476,474 | 16 | 0.0006% | 76 | 0.0031% | 5/3784 | 0.562 |
| **test vs new_task** | 2,476,486 | 2,476,474 | 6 | 0.0002% | 66 | 0.0027% | 4/3784 | 0.333 |
| retention vs sft | 2,462,647 | 2,462,635 | 26 | 0.0011% | 218 | 0.0089% | 14/3850 | 0.115 |
| retention vs new_task | 2,462,647 | 2,462,635 | 1 | 0.00004% | 13 | 0.0005% | 1/3850 | 1.0 |

**样例性质**（`audit_g1/b3_verification.json` 的 samples）：
- ood↔sft：`from django.http import Http...` 一类代码 import 行（SFT 数据里含代码片段）。
- new_task_eval↔new_task：wiki 标记与单位模板（`= = Life cycle = =`、`15 mm ( 0 @.@ 59 in )`）。

**判断**：
1. **0.17%/1.30% 是窗口命中比例**，不是 token 比例；token 覆盖为 **0.67%/3.44%**（更保守的读法）。分母分别是 ood 331,474 窗口与 new_task_eval 308,331 窗口。
2. **数据范围**：主要在 E1 OOD（331k tokens/163 docs）与 E2 eval（308k/2387 docs）；**主 test/val/retention 与 SFT/new_task 几乎无重叠**（≤0.001% 位置、≤14 docs）。
3. **非系统性泄漏**：命中为 boilerplate 型（import 行、wiki 模板/单位），无长段实质内容/答案泄漏；但**不可忽视**：E2 eval 有 3.44% token 覆盖、443/2387 docs；E1 OOD 有 0.67% token、39/163 docs。
4. 结论（符合用户"暂不剔除、不重跑"的决定）：**披露 + G2 敏感性**（在 E1/E2 分析中对命中的 token 位置做 mask/剔除的敏感性），不改主分析。**未发现需要"立即单独报告"的实质性泄漏。**

---

## 3. B-4 / B-5 工程前置完成

### 3.1 config → 2.6：`configs/pilot_10m.yaml`
- `version: "2.6"`；`research_question`（H7 主问题）；`g1_frozen`（η_peak=6e-4、lr*=1e-4、L*=3.1576595684、SESOI_E1=0.06420777、SESOI_E2=2,005,401.6、seed_sd=0.0166923、H1a 值、prereg sha=5f9c1ea6…）。
- 补全之前缺失的 eval 协议/实现参数：`micro_seqs=64, accum=1`、`micro` 批、`val_eval_tokens=50000`、`ood_eval_tokens=331486`、`new_task_eval_tokens=80000`、`eval_every`（A 50 / SFT 12）、`seeds`、`wd_levels`、`init`、`rmsnorm_eps`、`rope_theta`、`wrap: true`、`bitwise_resume: false`（ENG-02）。
- `budget` 块：`mandatory_2_5_flops=1.7976e18`、`optional_D=2.58e17`、`optional_R=5.94e17`、**`e_arm_e2_pending_15_sft_flops=1.8e16`（未批）**、`mandatory_with_e_arm_e2=1.8156e18`。
- `pending_g1` 保留兼容并填值（`anchor_alpha_levels=null` + 说明：Level-3 探索，留 G7）。

### 3.2 gates → 2.6：`gates.md`
- 标题/版本 2.6；G2 = A 臂（H7 对照）；G4 = E 臂/H7 主检验（含 ENG-01 断言要求）；G5 = H6 复现（family 单独 Holm）；G6 = H7 主 + H2–H6 复现 + H5/E3/V；G1 审计约束写入 G1/G2/G3；G1 目标去掉 α 的要求（deferred G7）；G2 记录 ENG-04 已知偏差。

### 3.3 `scripts/run_g2.py`（dry-run 默认；`--execute` 显式）
- 读 `run_list.csv`（A/E/D/R）与 `sft_run_list.csv`（E1/E2/H6/E/X），跳过 `g1_calib=yes`；支持 `--sft-extra`（E 臂 E2 提案，未批不默认）；`--channels`/`--sft-channels`/`--stages`；输出 `runs/g2/PLAN_DRY_RUN.json/.txt`。
- **dry-run 结果（未用 GPU、未执行训练）**：315 任务 = `skipped_done_G1 5` + `pretrain ready 25`（20 A + 5 E）+ `sft ready 38` + `missing_ckpt 247`；`flops_ready=1.138e18`。加 `--sft-extra E_ARM_E2_15ROWS_PROPOSAL.csv` → 330 任务（+15 未就绪，用 E ckpt）。
- **未调用 `--execute`；未启动任何工程预跑。**
- 约束（用户 #5/#6）：未来若跑预跑须标 `engineering_pre-run`、不读 OOD/new_task（A 任务只读 pretrain+val）、不用于确认性、不进 G3/不改 H7。

### 3.4 E 臂 E2 15 行核对
- 现状：`sft_run_list.csv` 360 行中 **`phase=E2, channel=E` 行数 = 0**（缺 15）。
- 提案（未并入冻结 CSV、待预算批准）：`audit_g1/E_ARM_E2_15ROWS_PROPOSAL.csv`——`S2-E-ext-wd0-s{0..4}-lr{0,1,2}`（5 seed × 3 LR = 15 行），source `E-ext-wd0`，`sft_dataset=new_task`，611 步，eval_every 12。
- FLOPs：15 × 1.2e15 = **1.8e16**；加入后强制 = **1.8156e18**（≈1.816e18）。role 标 `proposed`（非 mandatory），未计入已批准预算。

### 3.5 RMST / KM 分析代码 + 测试（B-5）
- `scripts/survival_analysis.py`：`tokens_to_target`（右删失）、`kaplan_meier`、`rmst`、`median_survival`（KM 中位）、`logrank`、`bootstrap_rmst_diff`。
- `scripts/test_survival_analysis.py`：**7 项单测全通过**（无删失 RMST=2.5、带删失 2.75、全删失、tokens_to_target、样本中位 306 vs KM 中位 228、logrank、bootstrap CI）。
- 说明：L* 用**样本中位**（306）；KM 中位（228）仅用于 G2 cell 级（5 seed）分析——见 addendum。

---

## 4. 预算勾稽（逐臂 / 总 / 差额）

公式：每 token FLOPs ≈ 6×N，`N=1e7`；A run 8e8 tokens → 4.8e16；E 延长段 6e8 tokens → 3.6e16；任一 SFT 611 步=2.0e7 tokens → 1.2e15。

### 4.1 逐臂（make_matrix 复算，CSV 字节一致）
| 项 | 数量 | 单元 FLOPs | 合计 |
|---|---:|---:|---:|
| A 预训练（5 WD×5 seed） | 25 | 4.8e16 | 1.200e18 |
| E 预训练（延长段 λ=0） | 5 | 3.6e16 | 1.800e17 |
| E1 SFT（A 50 ckpt×3 LR） | 150 | 1.2e15 | 1.800e17 |
| E2 SFT（new_task 50 ckpt×3 LR） | 150 | 1.2e15 | 1.800e17 |
| E 臂 E1 SFT | 15 | 1.2e15 | 1.800e16 |
| H6 SFT（B 新增 6 格×5 seed） | 30 | 1.2e15 | 3.600e16 |
| G1 LR sweep | 3 | 1.2e15 | 3.600e15 |
| **2.5/2.6 强制合计** | | | **1.7976e18**（报 1.798e18） |
| 可选 D（预训练 2.4e17+SFT 1.8e16） | — | — | 2.580e17 |
| 可选 R（预训练 5.4e17+SFT 5.4e16） | — | — | 5.940e17 |
| **待批：E 臂 E2** | 15 | 1.2e15 | **1.800e16** |
| 若批准后强制合计 | | | **1.8156e18**（报 1.816e18） |

### 4.2 与 1.614e18 / 1.8e16 的差额解释
- **1.614e18 是 SFRT 2.3 的旧强制预算** = A 1.2e18 + E 1.8e17 + E1_SFT 1.8e17 + E_SFT 1.8e16 + B 3.6e16 = 1.6140e18。
- 2.4：+G1 校准块 2.16e16 → **1.636e18**。
- 2.5（用户批准的 D1–D3）：+E2 new_task 网格 1.8e17（D2），−G1 SFT 校准重复计费 1.8e16，+G1 LR sweep 3.6e15 → **精确 1.7976e18**（= 1.614e18 + 1.8e17 + 3.6e15；报告 1.798e18）。
- 2.6：**加 E 臂 E2 15 行 = 1.8e16 → 1.8156e18**（≈1.816e18）。
- 因此 **1.614e18 + 1.8e16 = 1.632e18 与 1.816e18 不可比**：差额 = **D2 批准的 E2 new_task 网格 1.8e17 + G1 LR sweep 3.6e15 = 1.836e17**。勾稽明细见 `audit_g1/BUDGET_RECONCILIATION.json`。
- 已用/剩余：G1 已用 **3.684e17**（A seed0 5×4.8e16=2.4e17；seed1–4 mid T_norm 4×1.2e16=4.8e16；LR sweep 3.6e15；E1 30=3.6e16；E2 30=3.6e16；seed SD 4=4.8e15）。相对 1.7976e18 剩余 **1.4292e18**；若 E 臂 E2 获批（1.8156e18）剩余 1.4472e18。
- **E 臂 E2 的 1.8e16 仍未获批准**；config 中标 `pending`；`sft_run_list.csv` 未改。

---

## 5. dry-run 结果与状态（无训练预算消耗）

- `python scripts/run_g2.py` → dry-run（默认）：315 任务；`skipped_done_G1=5`、`pretrain ready=25`、`sft ready=38`、`missing_ckpt=247`；`flops_ready=1.138e18`；产物 `runs/g2/PLAN_DRY_RUN.*`。
- 加 `--sft-extra audit_g1/E_ARM_E2_15ROWS_PROPOSAL.csv` → 330 任务（15 个 E2+E 仍 `missing_ckpt`，因 E ckpt 未跑）。
- **未用 GPU；未 `--execute`；未启动任何工程预跑。** 若将来批准 A 预训练：在 `--out` 下加 `engineering_pre-run` 标记、只用 pretrain/val、不得当确认性证据、不得据此进入 G3 或改 H7。

---

## 6. 仍未完成/待用户（G2 启动前）

1. **预算**：E 臂 E2 15 行（1.8e16）是否批准？若批准：更新 `sft_run_list.csv`（并入 15 行）+ `mandatory=1.8156e18`；若不批准：H7 的 E2 副终点只作描述或不分析，需在报告中写明。
2. **G2 启动批准**（本报告唯一的"是否启动"决策）。
3. 其余非阻断但记录：ENG-04（seed0 A 缺 3 个中间 ckpt，已登记）、ENG-02（续训统计等价口径，已写入 config）、8-seed 条件触发/功效未写（G2 前补）、checkpoint 离线副本未做（有 sha 清单）。
4. 待 G2/G3 期间补：H7/H2–H6 的分析脚本（`analyze_g2.py` 尚未写；RMST/KM 已就绪）、E2 的逐点 eval 量 80k 与 G1 校准一致（已写 config）。

---

## 7. 本次新增/修改文件（Lead）

- `configs/pilot_10m.yaml`（2.6 冻结版本）、`gates.md`（2.6）
- `scripts/run_g2.py`（dry-run 调度器）、`scripts/survival_analysis.py` + `scripts/test_survival_analysis.py`
- `audit_g1/b3_verify.py|json`、`audit_g1/BUDGET_RECONCILIATION.json`、`audit_g1/E_ARM_E2_15ROWS_PROPOSAL.csv|json`、`audit_g1/PREREG_ADDENDUM_LSTAR.md`、`audit_g1/overlap_*`
- `runs/g2/PLAN_DRY_RUN.json|txt`（dry-run only；无 GPU）
- `DECISIONS.md` D-019–D-022；`G2_READINESS_REPORT.md`（本文件）
- 未改：`preregistration.json`（sha 仍 `5f9c1ea6…`）、`exp_matrix.csv`/`run_list.csv`/`sft_run_list.csv`（E 臂 E2 仍为提案）、H7/H2–H6 定义、R Optional。
