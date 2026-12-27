# SFRT 2.6 — 主问题改为「延长段 WD 时序」（E 臂）

| 字段 | 值 |
|---|---|
| 版本 | 2.6（设计修订；用户 2026-12-25 批准「可以，G0 大概要多长时间」之前的提议） |
| 日期 | 2026-12-25 |
| 状态 | 设计定稿；G1 数值待回填（η_peak=6e-4 已校准；lr*、L*、SESOI 待 G1 校准块） |
| 负责人 | Lead（据 Independent Reviewer 新颖性审查，用户批准） |
| 依据 | `NOVELTY_REVIEW_SFRT2.5.md`、D-014、D-017；用户指示「可以」 |
| 关联 | `sfrt2.5.md`（保留，不被覆盖）、`DECISIONS.md`、`preregistration.json`（待同步） |

> **2.6 只改「主张/主问题/分析地位」，不改实验矩阵、数据、日程、预算与 H2–H6 的定义。**
> 具体：E 臂仍为强制（+1.8e17，已计入 1.798e18）；A/B/D/R 不变；H2–H6 的对比与终点公式不变，但**从确认性 family 降为复现/诊断**（多重性 family 另列）。
> 2.6 不新增 run；E 臂 5 个 run（seed 0–4，从 A-0.1-T_norm 全状态续训、延长段 λ_ext=0）已在 `run_list.csv`。

---

## 0. 本版相对 2.5 的变化

| # | 变更 |
|---|---|
| 1 | **主问题**：由「预训练 WD × 进度（H2–H4）+ 两阶段协同（H6）」的 SFRT 框架 → **「延长段（T_norm→T_ext）的 WD 时序是否有因果效应？」**（E vs A-0.1，prefix-identical）。 |
| 2 | **新增 H7（唯一主确认性假设）**：E 臂（延长段 λ_ext=0）与 A-0.1（延长段 λ=0.1）在 T_ext 的 E1 比较；主检验为**配对（按 seed）单侧**，方向：E 的 OOD loss 更低。 |
| 3 | **H2–H6 降为复现/诊断**（replication），不进入主确认性 family；仍按原定义计算与报告；H1a 仍为操纵检查门。H1b 为次要机制探针。 |
| 4 | **多重性**：主 family = {H7}（Holm 退化为单检验）；复现/诊断 family = {H2,H3,H4,H6} 单独 Holm 并标注「探索性复现」；不得把复现 family 的显著性与 H7 合并解释。 |
| 5 | **术语**：E2 =「固定预算下的适应速度（tokens-to-target）」，**不写「可塑性」**；T_ext =「延长预训练」；10M 定位为 **boundary/replication**。 |
| 6 | **主张限度**：不称「SFRT 框架」为新原理；不称「两阶段协同」；标题/摘要以 E 臂为主问题，H2–H6 为 secondary。 |
| 7 | 保留 2.5 的 E1/E2/V/E3 定义、SESOI、两层分析、SFT 冻结块、预算 1.798e18、D/R optional 状态。 |

**2.6 不改**：数据（G0 冻结）、模型/优化器/日程（5.1–5.3）、SFT 冻结块（5.5）、E1/E2/V/E3 公式、H2–H6 的对比与判定、预算、gates（G0–G7 仍适用；G2 通过条件改为：H7 的结果 + 复现 family 照常报告）。

---

## 1. 研究问题与主张分层（2.6）

- **P1（主确认性）**：给定相同前缀（λ=0.1，逐位同轨）与相同总 tokens（8×10^8），延长阶段的 WD 时序（λ_ext=0 vs 0.1）是否改变 SFT 后的 OOD 泛化（E1）？
  - 方向（预注册，单侧）：由 Straight to Zero 的「WD 只在 LR decay 下有益」提示，**λ_ext=0（E）在恒定低 LR 延长段的 E1 不劣于 / 优于 λ_ext=0.1（A-0.1）**；主检验为 E1(E) < E1(A-0.1)（配对、单侧）。
  - **副终点**：E2（tokens-to-target，固定预算下的适应速度；起点 loss 作协变量）；知识保留（retention loss，次要）。
- **R1（复现/诊断，H2–H6）**：预训练 WD × 进度、预训练 WD × 后训练 WD 的效应（**已知结论的 10M 复现与边界**）；照原定义报告，不作主确认。
- **探索（Level 3）**：M1–M4 机制诊断、锚定 α、DPO；不变。

**预先声明**：若 H7 不成立（或方向相反），论文写成「延长段 WD 的因果效应未检测到 / 方向相反（10M、0.8B 边界）」；不得用「10M 太小」回避，应把 0.8B 与文献 onset（Zyphra ~40B 等）并列作为边界结果。

---

## 2. 新假设 H7 的预注册检验

| 字段 | 内容 |
|---|---|
| 假设 | **H7**：延长段 WD 的因果效应存在，方向为 E（λ_ext=0）的 E1 更低（或至少不劣）。 |
| 对比 | T_ext 上 **E_s vs A-0.1_s**，同 seed 配对；E 臂与 A-0.1 的前缀在 seed 内逐位一致（同前缀、同优化器状态、同数据游标）。 |
| 主要结局 | **E1**：统一 SFT（sft 集，611 步，lr*，post-WD=0.01）后的 `ood_code` loss（2% 相对 SESOI，分母 = G1 校准集 mean E1@lr*）。 |
| 统计 | 5 个 seed 的配对差 Δ_s = E1(E_s) − E1(A-0.1_s)；**单侧**；主检验：**精确配对符号翻转置换**（2^5=32 个符号分配；p 最小 1/32=0.03125）；同时报告配对 t 与 bootstrap CI（描述）。 |
| SESOI | 与 2.5 的 E1 相同（2% 相对，分母 = G1 校准集 mean OOD loss）——E 臂只比较差值，SESOI 沿用。 |
| 判定（三态） | 单侧 p<0.05 且 |Δ|≥SESOI → 支持（E 更好）；CI 上界 ≤SESOI 且方向相反/不显著 → 证伪（方向按数据报告）；其余「未决」。 |
| 次要 | E2 配对（E vs A-0.1，tokens-to-target，起点 loss 协变量）；retention loss；E 臂的 ‖Δθ‖/‖θ‖ 描述。 |
| 备注 | 主 family 只有 H7；H7 不通过不发生 alpha 消耗（单独 family），如实报告。 |

**α 校准、H1a gate**：H1a 仍要求 seed0 5 WD 的 ‖θ‖₂ 精确置换 p<0.05 且相对极差 ≥5% 才进入确认分析（E 臂的 λ_ext=0 不改变 H1a 的判定——H1a 只看 T_norm 的 A 组）。

---

## 3. 与 2.5 的假设/分析对应

| 2.5 假设 | 2.6 地位 | 说明 |
|---|---|---|
| H1a（范数操纵检查） | **gate（不变）** | 阻断确认分析；只看 T_norm 的 A 组 5 WD |
| H1b（记忆探针） | 次要机制（不变） | 不阻断 |
| H2、H3、H4 | **复现/诊断**（replication） | 原对比、原终点、原判定照旧；不作为主确认 |
| H6 | **复现/诊断** | 同上；2.6 不再称「两阶段协同」 |
| H5/E3 | 探索诊断（不变） | 原 2.5 已降级 |
| E1/E2/V/E3 | 定义不变 | 仅 E2 术语改「适应速度」；V/E3 仍为实践/诊断指标 |
| **H7** | **唯一主确认性** | 见 §2 |

**SESOI/分母**：E1 = 2% × G1 校准集 mean OOD loss@lr*；E2 = 20% × 中位 tokens-to-target（G1 校准）。均在 G1 结束后回填 `preregistration.json`。

---

## 4. 论文/报告结构（不得超卖）

1. **主问题**：延长段 WD 时序（E arm）
2. 方法：10M、5 WD × 5 seed、嵌套 T_norm/T_ext、E/D/R 控制、SFT 冻结块、预注册
3. 结果：H7 主检验（E vs A-0.1）；H1a 操纵检查；H2–H6 复现/边界（明确标注 replication）；E2 适应速度（不写可塑性）
4. 局限：10M / 0.8B tokens 远低于文献 onset；web 语料 n-gram 残余；ood_code 仅 33 万 tokens；单 epoch
5. 结论：**「在 10M、0.8B 的边界上，延长段 WD 是否有因果效应」**，不写成「SFRT 框架」。

**允许的标题**：*Does weight decay during extended pretraining matter? A pre-registered 10M causal decomposition.*
**禁用**：「SFRT 框架」「两阶段正则化协同」「staged training」作新原理；「可塑性」用于 E2。

---

## 5. 未决/待补

- [ ] G1 校准完成后回填：lr*、L*、SESOI_E1、SESOI_E2、seed SD（`preregistration.json`、§7）
- [ ] G0 数据实际数量/SHA 回填 `data_spec.md`（已做，v1.0）
- [ ] `preregistration.json` 增加 H7 条目、family 改为 {H7}（主）与 {H2,H3,H4,H6}（复现），并记 2.6 变更
- [ ] `gates.md` 的 G2 通过条件按 2.6 更新（H7 主；H2–H6 复现）
- [ ] 相关文档的 SFRT 品牌表述统一降级（README/报告模板）

---

**一句话**：2.6 把「SFRT 框架」降级为 10M 复现与边界，把唯一主确认问题收敛到**延长段 WD 时序**（E vs A-0.1，prefix-identical），H2–H6 保留为复现/诊断，实验与预算不变。
