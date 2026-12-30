# SFRT 研究方案设计（定稿）

- **版本**：v1.0（定稿），**2026-12-30**
- **范围**：10M 主研究（已完成）+ 100M 规模桥（进行中）
- **依据**：`sfrt2.5.md`、`sfrt2.6.md`、`preregistration.json`（2.6.1，sha `7c6a3ae8…`，未改）、`SCALE_DESIGN_100M.md` v1.1、`preregistration_100m.json` v1.1、`PREREG_100M_ADDENDUM_2026-12-29.md`。
- 本文件是**方案层面的定稿汇编**（不替代上述冻结预注册；冲突时以预注册文件为准）。

---

## 0. 一句话

SFRT = Staged Fitting Regulation Training，核心问题：**预训练权重衰减（WD）与训练进度的交互、以及后训练（SFT）阶段 WD 的作用**，对 LLM 可塑性/泛化的影响。主研究 10M/0.8B tokens（预注册 2.6.1，主确认 H7）已完成并独立审计；100M 规模桥（新预注册）在跑。

---

## 1. 10M 主研究：研究问题与假设

### 1.1 主张分层（2.6）
| 层级 | 内容 |
|---|---|
| **唯一主确认性** | **H7**（延长段 WD 时序：E vs A-0.1 的 E1） |
| 复现/诊断（replication） | H2、H3、H4、H6（原对比、原终点、原判定；Holm 校正） |
| 次要机制（不阻断） | H1b 记忆探针、V/E3、E2（术语「适应速度」） |
| gate（操纵检查） | **H1a**（WD→‖θ‖₂），不满足则阻断确认分析 |

### 1.2 假设定义（2.5 + 2.6）
| 假设 | 方向性预测 | 预注册对比 | 主要结局 | 证伪/判定 |
|---|---|---|---|---|
| **H1a** 操纵检查 | WD↑→‖θ‖₂↓ | G1（seed0，5 水平）：Spearman ρ<0 且精确置换 p<0.05；相对极差 (max−min)/mean ≥5% | ‖θ‖₂ @T_norm | 任一不满足 → 操纵失败（gate 阻断） |
| **H1b** 记忆机制 | WD↑→记忆探针↓ | 5 水平 log WD 线性趋势 | memorization score @T_norm | 不单调/无变化 → 仅该机制预测不支持，不阻断 |
| **H2** 延长→适应效率↓ | ΔRMST(B) = RMST(T_ext)−RMST(T_norm) 增大 | 5 WD 等权平均，seed 内配对，单侧 | **E2**（tokens-to-target） | CI 下界>SESOI→支持；上界≤SESOI→证伪；否则未决 |
| **H3** WD 调节延长效应 | ΔRMST_w 的 `poly(log WD,2)` 二次项 <0 | 主检验二次项单侧；次要 2df 联合 | E2 | 二次项显著<0→支持；>0→相反；否则未检测到 |
| **H4** WD 与 OOD 泛化倒 U | 中部 WD 的 OOD loss 最低 | T_ext 上 `E1 ~ poly(log WD,2)+C(seed)`：二次项显著>0、顶点在范围内、两端−最优≥SESOI（三条同时） | **E1** | 任一不满足→未检测到；二次项显著<0→与 H4 相反 |
| **H5/E3** 选模排序 | 最低验证损失 ≠ 最低 E1 | LOSO regret（argmin E1 / argmin 验损）；Spearman+置换 | E3 | 仅诊断，不作确认性判定 |
| **H6** 两阶段交互 | 预训练 WD 调制后训练 WD 对 E1 的效应 | T_norm 3×3：pre∈{0.01,0.1,1.0}×post∈{0,0.01,0.1}；`E1~log10(pre)×post_cat+C(seed)`；主检验 2df 联合交互；次要 4df | E1（T_norm） | p<0.05→支持；否则未检测到；不得以不显著宣称独立 |
| **H7** 延长段 WD 因果效应（2.6 主） | E（λ_ext=0）的 E1 更低（或不劣） | T_ext 上 E_s vs A-0.1_s，seed 内配对；前缀一致（同数据游标/优化器状态） | **E1**（SFT 611 步、lr*、post-WD=0.01 → ood_code loss） | **支持**：Δ≤−SESOI（即 −Δ≥SESOI）且单侧精确配对符号翻转 p<0.05；**证伪**：−Δ 的 95% CI 上界 < SESOI（即 Δ 的 CI 下界 > −SESOI）；其余未决（方向照实报） |

**多重性（2.5）**：确认性 = H2、H3、H4、H6（4 个，Holm α=0.05）；H1a 为 gate 不进校正；H5/E3、H1b、V 只报效应量/CI，不作「成立」判定。H7 单独 family，不通过不消耗 α。

### 1.3 关键符号
- **E1**：统一 SFT（sft.bin，611 步，lr*，post_wd=0.01，batch 32768）后 ood_code（331,486 tokens）的 loss（loss 越低越好）。
- **E2**：new_task 上的 tokens-to-target（截尾 → 用 RMST 分析）。
- **SESOI**：E1 = 2% 相对（分母 = G1 校准集 mean E1@lr* = 3.21039 → 0.0642078）；E2 = 20% 相对中位 ttt（2,005,401.6 tokens）。
- **Δ_s** = E1(E_s) − E1(A-0.1_s)（H7）；**ΔRMST**（H2）；**V**（LOSO 选模 regret）；**E3**。
- 三态判定：支持 / 证伪 / 未决（方向照实报）。

### 1.4 方向与 SESOI 的符号约定（H7 与 100M 同样适用）

- 记 **Δ_s = E1(E_s) − E1(A-0.1_s)**（loss 差），H7 预测 **Δ<0**（E 的 loss 更低）。
- 用「利益量」**G = −Δ**（G>0 表示 E 更优），避免只看 |Δ| 的歧义。
- 判定（单侧、方向固定）：
  - **支持**：G 的 95% CI **下界** ≥ SESOI（即 CI 的 Δ 全 ≤ −SESOI），且单侧 p<0.05；
  - **证伪**：G 的 95% CI **上界** < SESOI（即 CI 的 Δ 下界 > −SESOI）——即使按置信上限，E 的相对收益也达不到 SESOI；方向可正可负，按数据报告；
  - **其余**：未决。
- 10M H7 代入：Δ=+0.009376 → G=−0.009376，G 的 CI 上界=−0.006767 < SESOI 0.0642 → **证伪**（方向相反）。
- 100M（s0–s2）：Δ=+0.0061/+0.0079/+0.0098 → G 全为负；若 5 seed 同量级，G 的 CI 上界 < 0.0554 → 同样落入 **证伪**（不会误判成未决/支持）。

---

## 2. 10M 实验设计（2.5 / 2.6.1）

### 2.1 模型与数据
- 模型 **9,996,480** 参数：L=6, d=320, H=8, ff=853, V=8192，RoPE、RMSNorm、SwiGLU、dropout 0、tied emb、seq 512。
- 数据：FineWeb **0.8B tokens**（80 tok/param），BPE 8192，13-gram 去污染（train→eval 0 命中）。
- 训练：AdamW(0.9,0.95,eps 1e-8)，grad clip 1.0，WD 仅 ndim≥2；**WSD**：warmup 2%（122 步）→ 稳定到 90%（5493）→ 余弦到 **6104 步**；peak lr **6e-4**、min **6e-5**；之后恒定；batch 32768 tokens/步。
- **T_norm = 6104 步（0.2B tokens）；T_ext = 24415 步（0.8B tokens）**；5 seeds；平台 2×2080Ti 22G（fp16 AMP）。
- 预注册：`preregistration.json` **2.6.1**（sha `7c6a3ae8…`，冻结未改）。

### 2.2 臂与网格
- **A 组**：5 个 WD（0.01/0.03/0.1/0.3/1.0）×5 seeds，跑满 T_ext（24415 步）。
- **E 臂**：从 A-0.1 的 T_norm ckpt（6104）续训到 T_ext，**wd=0**（λ_ext=0），5 seeds；前缀与 A-0.1 逐位一致。
- **Channel A**：统一 SFT 网格（源 T_norm 与 T_ext 各 5 WD × 5 seeds，lr∈{1e-4,3e-4,1e-3} × post_wd∈{0,0.01,0.1}，611 步）→ E1；E2（new_task，611 步，tokens-to-target）。
- **Channel B（Level 2）**：T_norm 3×3 pre×post 设计（H6）；**D/R 臂**：可选探索（本报告未用）。
- **SFT 冻结块**：611 步 = 20,021,248 tokens；lr 网格、post_wd=0.01 主；eval 于每 12 步 + 末步。

### 2.3 统计与判定
- 5 seeds 配对；H7 精确配对符号翻转（最小单侧 p=1/32=0.03125）；H2 单侧；H3 二次项单侧；H4 三条合取；H6 2df 交互。
- CI 用配对 t（主）与 bootstrap（次）；SESOI 在检验前回填。
- 三态判定 + 方向照实报。

---

## 3. 100M 规模桥（定稿 v1.2 = SCALE v1.1 + 2026-12-29/30 披露）

> 版本说明：本文件整体是 **v1.0**；本节的 100M 子方案是 **v1.2**（= `SCALE_DESIGN_100M.md` v1.1 + 平台事后偏离披露 / pre-SFT OOD 等 12-29/30 补充）。「总文档版本」与「子方案版本」区分，不冲突。

### 3.1 目的与定位
- 检验 10M 的 **H7 零结果是否在 100M 复现**（新预注册，不改 2.6.1）。
- ⚠️ **fixed-token / undertrained scale bridge**：10M 为 80 TPP；100M 复用同一 0.8B tokens → **2→8 TPP**（远低于 Chinchilla 20）。**只回答「固定数据预算下放大 10 倍，H7 是否复现」**，不得外推 matched-TPP / 过训练区。写作须把 TPP 下降写进局限。

### 3.2 模型/数据/配方
- **100.68M**（L=10,d=768,H=12,ff=3072,V=8192，RoPE/RMSNorm/SwiGLU，tied），`nparams=100,679,424`。
- 同一 `pretrain.bin` 0.8B tokens、同一 tokenizer；batch 32768 = micro 16×accum 4×512。
- T_norm 6104 步 → T_ext 24415 步；WSD 同 10M（warmup 2%、cos 10%、peak 6e-4、min 6e-5，`--lr-norm-steps 6104`）。
- 臂：A-0.1（wd 0.1）与 E（从 ckpt_6104，`--wd 0`），5 seeds。

### 3.3 校准（已完成）
| 项目 | 结果 |
|---|---|
| peak lr（611 步扫描，seed0） | 3e-4 **4.72679**；**6e-4 4.72131**；1.2e-3 4.77370；2.4e-3 4.99881 → **6e-4** |
| 6104 步复核 | 3e-4 **3.3902** vs 6e-4 **3.3615** → 维持 **6e-4** |
| SFT lr* | 1e-4 **2.769114**；3e-4 2.832746；1e-3 3.083342 → **lr\*=1e-4** |
| SESOI（100M） | 2%×2.769114 = **0.0553823**（检验前冻结） |

### 3.4 主检验（H7 的 100M 复刻）
- E1_100M：从 T_ext ckpt 出发，sft.bin 611 步 SFT（lr*=1e-4、post_wd=0.01、batch 32768），评 ood_code（331,486 tokens）。
- Δ_s = E1(E_s) − E1(A_s)，单侧精确符号翻转（2^5=32，预测 Δ<0）；配对 t（df=4）、配对 t 的 95% CI（主）、bootstrap 20000（次）、留一 seed。
- 判定（与 §1.4 一致，Δ<0 为预测方向）：**支持** = Δ 的 CI 全 ≤ −SESOI 且单侧 p<0.05；**证伪** = −Δ 的 95% CI 上界 < SESOI（即 Δ 的 CI 下界 > −SESOI）；其余未决。
- `no_confirmatory_100M = [H2–H6, E2, V, E3]`。

### 3.5 平台分块（⚠️ 事后偏离披露）
- 原预注册：5+5 全在 192G AMD（MI308X，bf16/ROCm）。
- 实际：**s0、s3、s4 → MI308X bf16**；**s1、s2 → 本机 2×2080Ti 22G（fp16/CUDA，AMP+GradScaler）**。
- ⚠️ 属 **post-hoc protocol deviation disclosure**（写于 2026-12-29 23:15，当时 s0–s2 E1 已观测），不是 pre-analysis amendment；见 `PREREG_100M_ADDENDUM_2026-12-29.md`。
- 同 seed 的 A/E 严格同平台 → 配对 Δ 内平台主效应抵消；检验形式/SESOI/n 不变；平台作 block，5-seed 汇总须给**按平台分层描述统计**。
- 已知风险：bf16 vs fp16+GradScaler 可能的「平台×臂」微弱交互（s0 基线更低、Δ 略小）；若做平台项模型仅 exploratory。

### 3.6 附加（非确认性，写进报告须标 exploratory）
- **pre-SFT OOD 检查**（2026-12-29 补做）：24415 ckpt 直接评 ood_code（fp32，fp16 复核差<1e-5）：
  | seed | A | E | Δ_pre |
  |---|---:|---:|---:|
  | s0 | 3.017617 | 3.019704 | +0.002087 |
  | s1 | 3.025906 | 3.028460 | +0.002554 |
  | s2 | 3.029282 | 3.031540 | +0.002258 |
  → pre-SFT 已差 ~+0.0023（约 post-SFT Δ 的 30%）；SFT 放大到 0.006–0.010。归因 = 预训练 OOD 表征差异 + SFT 放大。
- 机制副分析（Tier 0：‖θ‖、‖Δθ‖/‖θ_6104‖；Tier 1：有效秩 / dormant SwiGLU fraction，τ 固定 0.1）仅 exploratory，不入 confirmatory（见 `repo_survey/theory.md`）。

### 3.7 限制
TPP 2→8（欠训练）；平台分块（post-hoc，bf16/fp16）；seed0 用于 lr* 选择且计入检验（披露）；n=5；无 H2–H6/E2/V/E3；机制未确证；无断点 hash 校验（如实记）。

---

## 4. 变更/披露时间线

| 日期 | 事件 |
|---|---|
| 2026-12-27 | 10M 研究完成（v1.0.1）；100M 提出（SCALE v1.0、preregistration_100m v1.0） |
| 2026-12-28 | 100M 桥 v1.1（复核修订：peak lr 暂定+复核、TPP 说明、续训协议、SFT lr* 重扫）；s0 在 MI308X 完成；s1/s2 起在本机 |
| 2026-12-29 | 100M E1 s0/s1/s2 观测；`PREREG_100M_ADDENDUM_2026-12-29.md`（post-hoc 偏离披露）；pre-SFT OOD 检查补做；文档矛盾修订 |
| 2026-12-30 | 本定稿 v1.0；s3/s4：A-0.1 完成，E 在 ~15–16k 处被 4h 窗口切断（待续） |

---

## 5. 当前状态（2026-12-30 17:26）

- 10M：全部完成、审计/发布完毕（Zenodo DOI 10.5281/zenodo.25720424；GitHub main 4f24b23 / v1.0.3）。
- 100M：
  | seed | 平台 | A-0.1 | E | E1 |
  |---|---|---|---|---|
  | s0 | MI308X bf16 | ✅ | ✅ | ✅ E1(A)=2.769114, E1(E)=2.775228, Δ=+0.006114 |
  | s1 | 2080Ti fp16 | ✅ | ✅ | ✅ 2.791594 / 2.799461, Δ=+0.007867 |
  | s2 | 2080Ti fp16 | ✅ | ✅ | ✅ 2.782164 / 2.791940, Δ=+0.009776 |
  | s3 | MI308X bf16 | ✅ | ⏳ ~15–16k（断） | — |
  | s4 | MI308X bf16 | ✅ | ⏳ ~15–16k（断） | — |
- 待办：启动 192G → 续 E-s3/E-s4（从 ckpt_15000）到 24415 → 4 个 E1 SFT → 5-seed 汇总 & `analyze_h7_100m.py` → 更新报告 + 新 Zenodo 版本。
- 磁盘：本机 C 空闲 ~107GB、E 112GB（项目已搬 E:\SFRT，junction）；MI308X `runs100` 已从 75G 清到 15G（规则：保留 6104/最终/最新）。

---

## 6. 文件索引（方案相关）
- 10M 设计：`sfrt2.5.md`、`sfrt2.6.md`、`preregistration.json`（2.6.1）、`gates.md`、`exp_matrix.csv`、`run_list.csv`
- 10M 结果：`FINAL_REPORT.md` v1.0.2、`G6_RESULTS.md` v1.0.2、`H7_RESULT.md`、`audit_final/`、`audit_g1/`
- 100M：`SCALE_DESIGN_100M.md` v1.1、`preregistration_100m.json` v1.1、`run_list_100m.csv`、`sft_list_100m.csv`、`RESUME_PLAYBOOK_100M.md`、`PREREG_100M_ADDENDUM_2026-12-29.md`、`PROJECT_SUMMARY_FULL_2026-12-29.md`（本定稿为其方案部分汇编）
- 仓库调研：`repo_survey/{eng,theory,indep_review}.md`
- 发布：`C:\Users\myh\Desktop\SFRT_public_v1.0.3\` + zip（86 文件）；Zenodo DOI 10.5281/zenodo.25720424；GitHub `myh982516/sfrt`
