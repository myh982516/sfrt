# SFRT 最终报告（Staged Fitting Regulation Training）

| 字段 | 值 |
|---|---|
| 版本 | **1.0.2（audit-revised，2026-12-28）**；v1.0.1 / v1.0 存档 `archive_v1.0/FINAL_REPORT.md` |
| 日期 | 2026-12-26（原版）/ 2026-12-27（修订） |
| 状态 | 全部算力完成（G0–G6）；报告完成；独立审计完成（0 阻断 / 4 重要 / 8 一般，见 `audit_final/FINAL_INDEPENDENT_AUDIT.md`） |
| 审计 | `audit_final/FINAL_INDEPENDENT_AUDIT.md`（只读独立复算；H7 完全复现）；v1.0.1 已并入其更正（H3 两口径、H6 df/次要、mask、E2 次要、m-1…m-8） |
| 基线 | SFRT 2.5 + 2.6 修订（2.6 主问题改 E 臂 / H7 主确认性；H2–H6 复为复现）；2.6.1（用户批准 E 臂 E2 预算） |
| 负责人 | Lead（理论/工程/统计/独立评审为 4 位成员） |
| 依据 | `sfrt2.5.md`、`sfrt2.6.md`、`preregistration.json`（2.6.1，sha `7c6a3ae8…`）、`G1_AUDIT_REPORT.md`、`G2_READINESS_REPORT.md` |

---

## 0. 一句话结论

在 **10M 参数、0.8B tokens（80 tok/param）、2×RTX 2080 Ti** 的边界上：
**H7（延长段 WD 时序的因果效应，E vs A-0.1）未获支持，且方向相反（E 的 E1 更差 0.0094，5/5 seed 同号，0.29% ≪ SESOI 2%）；四个复现假设 H2/H3/H4/H6 无一显著（H3 依赖口径：cell 级 RMST p=0.069；25 值 per-seed OLS p=0.019，但 Holm 校正 0.076 仍不显著）；V 约为 0；E3 显示验损与 E1 排序中等相关（ρ=0.64）。** 未观察到原 SFRT“WD×进度交互 / 倒 U / 两阶段协同”的确认性证据；唯一明确的发现是“在测试网格内，最优 WD 随进度右移→左移（1.0→0.3）”，这属对 Han 2026 的**复现**（非新规律）。

## 1. 设计与预注册
- 结构：**G0** 数据 → **G1** 10M 预实验/校准（lr 扫描、seed0 5WD、E1/E2 校准 30+30、seed SD）→ **G2** A 臂 25 run → **G3** SFT 网格（E1/E2/H6/E 臂总计 360 强制 run）→ **G4** E 臂 5 run → **G5** H6（含在 G3）→ **G6** 分析。
- 2.6 修订（用户批准）：主问题 = 延长段 WD 时序（E 臂，`ext_wd=0`）vs A-0.1（`ext_wd=0.1`），**H7 唯一主确认性**（单侧、配对、5 seed 精确符号翻转）；**H2–H6 降为复现/诊断**；E2 改「适应速度（tokens-to-target）」；10M 定位为 boundary/replication。
- E1 = `sft` 集 611 步 SFT、post_wd=0.01、共享 lr*=1e-4 → `ood_code`(331,486 tokens) loss；E2 = `new_task` 集 611 步 SFT → 每 12 步评估的 tokens-to-target（L*=3.15766，右删失 B=20M，RMST）。
- 预注册冻结：`preregistration.json` 2.6.1 sha256=`7c6a3ae80583256c5b88456c69ec5fd376e8c639f0d73d956fb17c20d092981f`；G1 冻结 sha `5f9c1ea6…` 副本在 `audit_g1/preregistration_G1_frozen_copy.json`。

## 2. 数据（G0）
- tokenizer：SentencePiece BPE 8192（byte_fallback），vocab 8192。
- 去污染：13-gram token 级，pretrain→eval 命中 2,219,470 位置；整文档剔除后 train→eval = 0；eval 集间 residual（ood↔sft 0.17% 窗口 / 0.67% token 覆盖；new_task_eval↔new_task 1.30% 窗口 / 3.44% token 覆盖）已量化并披露（D-020 B-3 接受）。审计复算一致：ood↔sft **hit 565 / covered 2,209**（331,486 tokens 中）；new_task_eval↔new_task **4,008 / 10,609**。`audit_g1/PREREG_ADDENDUM_LSTAR.md` L33–L34 的 2,207/10,605 为 2–4 token 的笔误（以 2,209/10,609 为准）。
- 数据量：pretrain 8e8；val 2,467,678；test 2,476,486；retention 2,462,647；ood_code 331,486；sft 15,823,797；new_task 18,896,667；new_task_eval 308,343；记忆探针 1024+1024。
- 文件：`data_spec.md` v1.0、`data/tok/stats.json`、`decontam_report.json`、`mem_probe.npz`、脚本 `scripts/{download_data.ps1,tokenize_data.py,decontam.py,make_memory_probe.py}`。

## 3. 模型与训练
- 10M：6 层、8 头、d=320、d_ff=853、vocab 8192、tied embedding、RoPE、RMSNorm、SwiGLU、dropout 0、seq 512；参数 9,996,480（含 final norm；2.5 文本的 9,996,160 不含 final norm，已注明）。
- AdamW(0.9,0.95,eps 1e-8)、grad clip 1.0、decoupled WD（ndim≥2）、fp16 AMP + GradScaler。
- WSD：warmup 2%（122 步）→ 稳定到 90%（5493）→ 余弦到 6104（min 6e-5）→ 延长段恒定 6e-5。batch 32768 tokens/步；micro 64（后期暂用 32+accum 2，等效）→ 恢复 64。
- SFT 冻结块：611 步、warmup 2%（13 步）后恒定、lr 网格 {1e-4,3e-4,1e-3}、post_wd 0.01、每 12 步评估（E2）/末步（E1）、`--wrap`（sft 15.82M→1.26 epoch；new_task 18.90M→1.06 epoch）。
- 预算：强制 **1.8156e18 FLOPs**（= 2.5 的 1.7976e18 + E 臂 E2 15 行 1.8e16，2026-12-25 用户批准，D-023）；从臂分解 A 1.2e18 + E 0.18e18 + E1_SFT 0.18e18 + E2_SFT 0.18e18 + E-E1 0.018e18 + E-E2 0.018e18 + B 0.036e18 + lr 0.0036e18。
- 实际消耗核对（v1.0.1 修正）：按**已完成的 run 计数**——A 25（4.8e16/个，含 seed0 的 T_norm+T_ext）、E 5（3.6e16/个）、SFT 360 行（1.2e15/行，含 60 行 G1 校准复用只计一次）、LR 扫 3 个（3.6e15）——合计 **1.8156e18 FLOPs**，与强制预算相等。**v1.0 原句“G1 0.3684 + G2/G4 1.14 + G3 0.432 + LR 0.0036 = 1.8156”分项加总为 1.944e18，有重复计入（60 行校准与 mid-WD 的 tnorm 分段），已删除该表述；以本行为准。**

## 4. 结果

### 4.1 G1 校准（已冻结于 prereg）
- η_peak=6e-4；H1a 通过（ρ=−1，精确 p=1/120=0.0083，极差 80.4%）；H1b 未支持（ρ=+0.40，不阻断）。
- E1 校准 30 run → lr*=1e-4（3.21039 vs 3.22350 vs 3.43524），SESOI_E1=0.064208。
- E2 校准 30 run → L*=3.15766（step 312 中位 loss），中位 ttt=306（= (228+384)/2），10,027,008 tokens，SESOI_E2=2,005,402 tokens。
- seed SD(E1)=0.016692（5 seed，mid-WD T_norm）。
- 证据：G1_SUMMARY.md、runs/g1/*、preregistration.json。

### 4.2 H7 主检验（E1，5 seed 配对）
Δ=+0.009376（各 seed：+0.01054/+0.01114/+0.00772/+0.01094/+0.00655；全部 >0），SD 0.0021，t=9.98；**单侧精确符号翻转 p=1.00**（预测方向）；双侧 p=0.0625；bootstrap 95% CI [+0.00766,+0.01094]；SESOI 0.0642 → **未获支持，方向相反，效应 0.29% ≪ SESOI**。
- H7 副（E2）：Δ=ttt_E−ttt_A = −235,930 tokens（E 略快），双侧 p=0.50 → 无差异。
- 备注：seed0 的 A-0.1 E1 来自 G1 校准（g1_calib 复用，D-008）；n=5。

### 4.3 复现族 H2–H6（Holm）
| 假设 | 统计量 | p | 判定 |
|---|---|---:|---|
| H2 延长→适应效率↓ | mean ΔRMST = −8.23M tokens（CI −8.71…−7.90M）；25 值口径截距 −7.94M | 1.00（预测>0）；25 值口径 ≈1.0 | 不支持，方向相反（T_ext 的 RMST 更小/更快） |
| H3 WD 调节（**口径 A**，cell 级 RMST，报告采用） | ΔRMST_w 二次项 −1.04e6（t≈−2.40, df=2） | 0.069；2df p=0.256 | 方向符合，不显著 |
| H3（**口径 B**，25 值 per-seed OLS + C(seed)，预注册 L146 字面） | 二次项 −1.04e6（df=18） | **0.019**（名义）；Holm 0.076 | 名义信号、不稳健；**必报，不得当确认性** |
| H4 WD×OOD 倒 U | 二次项 −0.00075（p=0.536），顶点在外，端点−最优 0.0414<SESOI | — | 不支持 |
| H6 pre×post 交互（**预注册主检验** 2df） | F=0.00299（df 2,35） | 0.9970 | 无交互 |
| H6 设计文档 4df 次要（**未入预注册**，层级模型） | F=0.0065（df 4,32） | 0.9999 | 交互不支持 |
| H6 诊断 | x² 主效应 F=116.8；线性×post / 二次×post / post 主效应 2df p≥0.987 | — | 只有 pre 二次主效应显著，非交互 |

Holm（复现族 {H2,H3,H4,H6}，单独校正）：口径 A（H3 p=0.069）→ 无一显著（最小校正 0.276）；口径 B（H3 p=0.019）→ **0.076，仍不显著**。

> v1.0.1 修正：原表中的“H6 2df F=0.0032”与“H6 次要 3df F=42.36、p<1e-11”已改：2df 的正确 df2=35（F=0.00299, p=0.9970；v1.0 用 37 是笔误）；“3df” 实为 `g6_analysis` 在无 x² 主效应模型上的次要项（x²、x²×post），不是设计文档的 4df 交互，其显著来自 pre 二次主效应（x² 单项 F=116.8）。详见 `G6_RESULTS.md` §1.3/§1.6 与 `audit_final/FINAL_INDEPENDENT_AUDIT.md` §B-2。

### 4.4 次要/诊断
- **V**：+6.6e-5，CI [−1.2e-5, +1.6e-4] 跨 0（LOSO；描述性）。
- **E3**：regret（按验损选格）0.00978；按 E1 选格 0.02014；Spearman(验损, E1)=0.636（10 格 5-seed 均值）。

### 4.5 探索性（非预注册）
- argmin WD：T_norm **1.0**（边界）→ T_ext **0.3**（5 水平网格内）；**复现 Han 2026 的 WD 最优值随进度下移方向**（replication，不称新发现）。
- ΔE1(log WD) 二次项 +0.0186（t=3.13，p_one(>0)≈0.003）：延长带来的 E1 改善在 WD=0.3 最大、1.0 最小。
- 这些不作为确认性结论；正式推断以 4.2–4.4 为准。

### 4.6 独立审计要点（v1.0.1 新增；详见 `audit_final/FINAL_INDEPENDENT_AUDIT.md`）
- **H7 复算完全一致**（Δ=+0.0093755、SD 0.0021007、t=9.98、单侧 p=1.00、双侧 0.0625、CI [+0.007658,+0.010937]）；E 初始化检查点 5/5 = A-0.1 的 T_norm 检查点；seed0 留一敏感性：均值 0.0089–0.0101（n=4，单侧最小 p=0.0625）。
- **H2/H3 两口径**：见 §4.3；H2 两口径均 null；H3 口径 A p=0.069、口径 B p=0.019（Holm 0.076）→ 结论**对口径敏感、不稳健**。
- **E2 删失/网格**：删失 **0/50**；ttt 范围 5,111,808–19,660,800 tokens；B=20,000,000（611×32768=20,021,248>B，跨于 611 才删失）；reach at B=1.0；评估间隔 12 步 → 粒度 393,216 tokens、±196,608 = SESOI_E2 的 9.8%；L*=3.15766。E2 的 KM/log-rank/AUC **未计算（未验证）**。
- **H6**：预注册主检验 2df F=0.00299、p=0.9970（df2=35）；文档 4df 次要（未入预注册）层级 F=0.0065、p=0.9999；post 主效应 p=0.997；x² 主效应 F=116.8 → **只有 pre 二次主效应，不是交互**。`g6_results.json` 的 `H6.means` 字段实为“每格最后 seed 值”（重复键错误），已标注。
- **mask 敏感性**：重叠计数复算一致（2,209 / 10,609）；**pre-SFT T_ext 检查点**掩码代理：单点 E1 变化 ≤0.00082，H7_pre Δ=+0.002455（同向，p=1.00/0.0625）。**post-SFT E1 与 E2 的掩码敏感性未验证**（SFT 未保存检查点）。
- **训练动态（只作机制线索）**：decay 范数 6104→24415 变化：0.01 +2.1%、0.03 +0.3%、0.1 −5.1%、0.3 −15.5%、1.0 −25.1%、**E +4.0%**；相对更新 ‖Δθ‖/‖θ₆₁₀₄‖ 0.440–0.628（E=0.493）；晚期 grad_norm 0.64→2.81。**参数范数变化 ≠ 可塑性，不能用来解释 H7**。
- 审计问题分级：**0 阻断 / 4 重要 / 8 一般**；全部在 v1.0.1 处理或明确标“未验证”。

### 4.7 审计后补算（v1.0.2；脚本 `audit_final/followup_v102.py`）
- **H2 起始-loss ANCOVA**（n=50，start_loss=step 12 envelope loss）：未校正 prog 系数 −8,226,079（t=−32.2）；加入 start_loss 后 **−6,219,249（t=−4.30，p=1.1e−4）**，方向不变。起始 loss 均值 T_ext 3.4645 vs T_norm 3.5640。结论：T_ext 更快并非仅因起始 loss 更低；但 start_loss 为代理变量、与 prog 共线，属描述性。
- **E2 次要**：log-rank pooled χ²=56.10, p=6.9e−14（各 WD χ²≈9–9.9, p≈0.002–0.0027，均 T_ext 更快）；reach-fraction AUC（eval 12..611 均值）：T_norm .153/.212/.239/.353/.227，T_ext .592/.604/.643/.729/.667。KM 曲线见 `followup_v102.json`。
- **H4(T_norm) 次要**：二次项 −0.01936（t=−3.59，p(>0)=0.999；即显著负二次）→ 不满足 U；均值随 WD 单调下降。

## 5. 主张与解读
- **没有**证据支持原 SFRT 的 Level-1（WD×进度）或 Level-2（两阶段协同）主张；在 10M/0.8B 边界上亦未检出延长段 WD 的因果效应。
- 数据与 2024–2026 文献（Han 2026、Zyphra 2026、Good Pretraining 2026、Rofin 2026、Power Lines/Wang & Aitchison）**一致的方向**：更多训练 → 更高 WD 更好/最优点下移；但这属**已知结论的复现/边界**（2.6 已定位 replication）。
- H1a 操纵检查通过，说明 WD 操纵有效（范数降低 80%）；H1b 未获支持，机制解释未建立。
- 主要价值定位：**预注册的 10M 边界复现 + E 臂的干净因果检验（零结果）+ 完整可复现管线和审计记录**；不主张新规律。

## 6. 审计、偏差与整改
- G1 审计（`G1_AUDIT_REPORT.md`）：4 份独立审计（stats/eng/theory/indep）+ Lead 复算；数值全通过；B-1..B-5 待用户裁决（用户决定：B-1 接受复用、B-2 冻结 L* 口径、B-3 接受披露、B-4/B-5 工程前置、预算算术核对）。
- 审计后修复：ENG-01（resume 时 optimizer wd 被 ckpt 覆盖 → 已加覆写并用真实 ckpt 验证；E 臂 `stdout` 打印 `resume wd: ckpt 0.1 -> args.wd 0.0`）；`logits.float()` 去除（~4% 加速，数值等同）；run_g2 的 resume/跳过/GPU-slots 支持；E2 候选步网格修正。
- 偏差登记（v1.0.1 更新）：seed0 复用（D-008/D-020）；residual 13-gram（D-020 B-3）；seed0 A 缺 3 个中间检查点（ENG-04）；H3 两种预注册口径（§4.3/§4.6）；H6 原 3 df 实现非文档 4 df、df2 误用 37（已更正为 35）、`g6_results.json` 的 `means` 字段错误；E2 每点评估 80k tokens、KM/log-rank/AUC 未计算；X 15 行未跑；E 臂 E2 15 行获批后已跑（D-023）；mask 仅 pre-SFT 代理。
- **独立审计（`audit_final/FINAL_INDEPENDENT_AUDIT.md`）**：0 阻断 / 4 重要 / 8 一般；H7 完全复现；已按审计全部处理（见 §4.6 与 `AUDIT_RESPONSE_v1.0.1.md`）。
- 停电/加风扇/改显存策略等运行事故均有记录（`run_g2_progress.md`、`logs/`、D-018/D-025）。

## 7. 局限
- 仅 10M 参数、0.8B tokens（80 tok/param，远低于 literature 的 plasticity onset；不可外推大模型）。
- n=5 seeds（精确单侧最小 p=0.03125）；SESOI 由 G1 校准定；无 design-based 功效/MDE 模拟。
- OOD 集仅 331,486 tokens；E2 eval 每点 80k tokens；SFT 用 `--wrap`（1.26/1.06 epoch）。
- H1b 未支持、M1–M4 机制未做；α 未校准（Level-3 探索，留 G7）。
- 数据 residual 13-gram 未剔除（D-020 披露）；审计已补 **pre-SFT 检查点**掩码代理（单点影响 ≤8e-4、H7 方向不变），**post-SFT E1 与 E2 的掩码敏感性未验证**（SFT 未存 ckpt）。

## 8. 复现与文件索引
- 代码：`scripts/{train_lm.py,run_g1.py,run_g2.py,eval_lm.py,eval_mem_probe.py,analyze_h1a.py,survival_analysis.py,g6_analysis.py,analyze_h7.py,test_survival_analysis.py,g3_progress.py,g2_progress.py}`、`make_matrix.py`、`make_sft_list.py`、`audit_g1/*`。
- 数据：`data/tok/*.bin`、`*.docs.npy`、`stats.json`、`decontam_report.json`、`mem_probe.npz`、`data_spec.md`。
- 运行：`runs/g1/`（校准/检查点）、`runs/g2/`（A/E 运行、97 检查点）、`runs/g3/`（360 SFT run、`g6_results.json`、`FREEZE/`）。
- 冻结：`runs/g3/FREEZE/{g3_logs.sha256,g2_checkpoints.sha256,FREEZE_MANIFEST.sha256,FREEZE.md}`、`runs/g1/checkpoints.sha256`、`preregistration.sha256`。
- 文档：`G0_SUMMARY.md`、`G1_SUMMARY.md`、`G2_SUMMARY.md`、`G3_SUMMARY.md`、`G1_AUDIT_REPORT.md`、`G2_READINESS_REPORT.md`、`H7_RESULT.md`、`G6_RESULTS.md`（v1.0.1）、`DECISIONS.md`（D-001–D-028）、`MANIFEST.sha256`。
- 审计：`audit_final/FINAL_INDEPENDENT_AUDIT.md` + 脚本/结果 JSON（`audit_a1_a4_a6.py`、`audit_b.py`、`a5_mask_eval.py`、`audit_h6_hier.py`、`audit_results_*.json`、`a5_mask_*.json`、`covered_ood.npy`）；`AUDIT_RESPONSE_v1.0.1.md`；v1.0 存档 `archive_v1.0/`。
- 预注册：`preregistration.json`（2.6.1，sha 7c6a3ae8…）、`preregistration_addendum`风格文件 `audit_g1/PREREG_ADDENDUM_LSTAR.md`。

## 9. 结论
预注册的 10M 研究没有支持 SFRT 的原主张（WD×进度交互、倒 U、两阶段协同、延长段 WD 的因果效应）。最稳定的信号是“**更高 WD 在本尺度下总体更好；最优 WD 随进度下移（复现 Han 2026）**”，以及 H1a 操纵有效。独立审计（`audit_final/FINAL_INDEPENDENT_AUDIT.md`）**完全复现 H7 数值、无阻断问题**；v1.0.1 已并入其 4 项重要更正（H3 两口径、H6 次要/自由度、mask 代理、E2 次要输出）与 8 项一般更正。若继续该课题：扩大规模（≥0.5B）、E2 起始-loss ANCOVA、post-SFT mask 与 E2 mask（都需新的 SFT 运行）、并申请独立复现。
