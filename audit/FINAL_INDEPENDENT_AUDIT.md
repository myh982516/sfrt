# SFRT 1.0 Final Independent Audit — 审计报告

| 字段 | 值 |
|---|---|
| 日期 | 2026-12-26/27 |
| 范围 | 数值复算（H7/H6/E2/H4/H7-E2）、预注册偏差、训练动态、数据污染敏感性、Channel B、冻结与完整性 |
| 约束 | 只读；未训练、未用 GPU、未下载数据；仅写 `sfrt/audit_final/`；不覆盖原始日志/检查点/预注册/正式结果；不改确认/探索分类 |
| 审计方式 | **独立重写计算**（不复用 `g6_analysis.py` 的统计函数与结果数值；脚本见 §8） |
| 限制说明 | 同一操作者、同一机器；加强版“独立复算”，不等同于外部第三方审计 |
| 结论（一句话） | **H7 主结果完全复现；无阻断性问题；有 4 项重要问题（报告口径/完整性）必须先更正，才建议作为“最终可公开复现版本”。** |

---

## 0. 材料与冻结核对

| 清单 | 条目 | 校验通过 | 备注 |
|---|---:|---:|---|
| `runs/g1/checkpoints.sha256` | 14 | 14 | 全部一致 |
| `runs/g3/FREEZE/g2_checkpoints.sha256` | 97 | 97 | 全部一致 |
| `runs/g3/FREEZE/g3_logs.sha256` | 600 | 600 | 全部一致 |
| `MANIFEST.sha256`（sfrt/） | 102 | 101 | **1 处变化**：`scripts/__pycache__/train_lm.cpython-313.pyc`（审计导入 train_lm 触发重编译）→ 属 pycache 不应入清单（m-5） |
| `preregistration.sha256` vs `preregistration.json` | 1 | 1 | `7c6a3ae80583256c5b88456c69ec5fd376e8c639f0d73d956fb17c20d092981f` 一致（2.6.1） |
| `runs/g3/completeness.json` | — | — | `sft_done=360/360`，`sft_missing=[]`，`checkpoint_missing=[]` |

记录：`audit_final` 下新增文件不在任何原始清单中（符合只读要求）；上述 pycache 变化由本次审计导入触发，已披露。

---

## A. 数值复算对照表（复算值 vs FINAL_REPORT/G6_RESULTS/H7_RESULT）

| 统计量 | 报告值 | 独立复算 | 一致? |
|---|---:|---:|---|
| H7 均值 Δ（E1(E)−E1(A-0.1)） | +0.009376 | **+0.00937554** | ✅ |
| H7 SD(Δ) | 0.0021 | 0.00210065 | ✅ |
| H7 t | 9.98 | 9.9799 | ✅ |
| H7 单侧精确符号翻转 p（预测方向） | 1.00 | **1.00**（32 分配全 ≥ 观测；5/5 seed Δ>0） | ✅ |
| H7 双侧精确 p | 0.0625 | 0.0625 | ✅ |
| H7 bootstrap 95% CI（20000 次） | [+0.00766, +0.01094] | [+0.007658, +0.010937] | ✅ |
| H7 逐 seed Δ | — | +0.010542, +0.011137, +0.007716, +0.010935, +0.006547 | ✅（与 H7_RESULT） |
| H7-E2 均值 Δ（tokens） | −235,930 | **−235,929.6** | ✅ |
| H7-E2 双侧 p / 单侧(E faster) | 0.50 / 0.25 | 0.50 / 0.25 | ✅ |
| H4 二次项（E1 T_ext, lr*） | −0.00075 (SE 0.0081, t=−0.09), p=0.536 | −0.000746 (SE 0.008132, t=−0.0917), p=0.5360；顶点 −32.71（在范围外）；ends−best=0.041448 | ✅ |
| H6 主检验（2 df 交互） | F=0.0032, p=0.997 | 正确 df：**F=0.002992 (df 2,35), p=0.997013**；报告值用了 df2=37（F=.003163,p=.996842） | ⚠ 数值微差（df2 误用，m-1） |
| H6 文档次要 4 df（层级模型） | 未报告（G6 做了 3 df） | **F=0.006 (df 4,32), p=0.9999**（不显著） | ⚠ 见 I-2 |
| H2 mean ΔRMST | −8.23M（CI [−8.71,−7.90]M; p=1.00） | **−8,226,078.72**；CI [−8,713,666.56, −7,895,777.28]（5000 次 paired bootstrap，seed index 共用）；p(≤0)=1.0 | ✅ |
| H3 ΔRMST_w 二次项（5 点 OLS） | coef −1.04e6; t≈−2.40; 单侧 p=0.069; 联合 2df F=2.91,p=.256 | coef −1,039,941.36; SE 432,514.59; p=0.069022; F=2.91236,p=.255600 | ✅ |
| H3 另口径（25 值 per-seed Δ，C(seed)） | 未报告 | 二次项 −1,039,941.36，t 使 **p=0.01902**（df=18）；H2 截距 −7,942,963，单侧 p≈1.0 | ⚠ 重要（I-1） |
| E2 删失 | — | **0/50**；ttt 范围 5,111,808–19,660,800 tokens；B=20,000,000 | ✅ 无删失 |
| E2 评估间隔/网格 | 12 步 | 51 点（12..600,611）；ttt 离散 393,216 tokens；±196,608 = SESOI_E2 的 9.8% | 说明 |
| 完整性 | 360/360 强制 SFT；0 缺失 | 复核 `completeness.json` + 50 个 E2 单元的 51 点×3LR 齐 | ✅ |
| V / E3 | +6.6e-5；regret .0098/.0201；ρ=.636 | **本轮未独立重算（未验证）** | — |

定位：H7 数值见 `sfrt/H7_RESULT.md` L21–L28 与 `FINAL_REPORT.md` L49；G6 数值见 `G6_RESULTS.md` L21, L43–L47；复算：`audit_final/audit_results_a1_a4_a6.json` 的 `A1_H7/A2_H6/A3_E2`、`audit_results_b.json` 的 `H4/H7_E2`。

---

## B. 预注册偏差清单

### B-1（重要 I-1）H2/H3 的统计规格存在二义，且另口径下 H3 变为名义显著
- 预注册 `preregistration.json` **L146**（analysis_plan.layers.within_run）写：`Delta y_{w,s} = y(T_ext) - y(T_norm) (25 values); H2: intercept of Delta ~ 1 + C(seed), one-sided; H3: Delta ~ poly(log WD,2) + C(seed), primary quadratic<0`。
- 同文件 **L171–L179**（H2/H3 条目）写：H2 对比 = `Delta RMST(B) = RMST(T_ext)-RMST(T_norm)，5 WD 等权平均，paired by seed`；H3 = `Delta RMST_w ~ poly(log WD, 2)`。**两处不是同一个回归**（25 值带 seed 固定效应 vs 5 个 cell 级 RMST）。
- 我们报告的口径 = cell 级 `RMST(B)`（每 cell 5 seed KM 得 1 个 RMST，Δ_w 5 个值，OLS 无 seed 解释变量）；由 `g6_analysis.py` L101–L136（ttt/km/rmst）+ L169–L215（H2/H3）实现。
- 审计另按 L146 字面口径重算：**H3 二次项 p=0.019（单侧，df=18）→ 名义显著**；H2 仍 null（p=1.0）。**这不改变本审计结论（2.6 已将 H2–H6 降为 replication，不作确认性），但意味着“H3 不显著(p=0.069)”依赖于口径选择，必须在最终报告写明并给出两种结果。**

### B-2（重要 I-2）H6 次要分析：预注册只有 2 df；文档 4 df；实现 3 df；另有 df 误用
- 预注册仅登记 **primary 2 df interaction**：`preregistration.json` **L127**（frozen_design.channelB_H6.model）与 **L148**（analysis_plan.layers.level2）；**不含 4 df 次要项**。
- “次要：二次 pre × post（4 df）、post-WD 主效应（2 df）”仅见于设计文档 `sfrt2.5.md` **L223**（非 preregistration.json）。
- `g6_analysis.py` **L218–L246** 实际做的“3 df”是：在**无 x² 主效应**的 base 上加入 `x²、x²×post1、x²×post2`（L243 `F62`），并非文档的 4 df 交互（×(x,x²)×post）；且其 `F62` 分母用 `dfr6=37`（L243）而正确 df2 应为 **32**（45−13）：正确值 F=36.64, p=1.83e-10；报告值 F=42.36, p=4.73e-12。
- 审计复核：该 3 df 的显著性主要来自 **pre 的二次主效应**（x² 单项 F=116.8）；层级模型（主效应含 x、x²、post、seed 虚拟）下交互全不显著：线性×post 2df F=0.013 p=.987；二次×post 2df F=0.01 p=.990；文档 4df F=0.006 p=.9999。**H6 主检验（2df）与预注册一致且不显著（结论不变）。**
- 注：`G6_RESULTS.md` **L73** 与 `FINAL_REPORT.md` **L81** 已披露“4 df vs 3 df”的差异；但未披露 df2 误用与“主效应驱动”这一解释。

### B-3（重要 I-3）addendum 承诺的 mask 敏感性未做；G6 也未报告
- `audit_g1/PREREG_ADDENDUM_LSTAR.md` **L36**：*“G2 reports include sensitivity (mask/remove matched positions) for E1/E2.”*
- `G6_RESULTS.md` / `FINAL_REPORT.md` 中无 E1/E2 mask 敏感性结果 → **未兑现**。审计已在独立副本完成“pre-SFT 检查点”的 E1 掩码复算（§D），但 **post-SFT E1 的掩码敏感性 = 未验证**（SFT 无保存 ckpt，需要重跑 SFT，超出约束）；E2 掩码 = 同样未验证。

### B-4（重要 I-4）E2 预注册次要输出未报告
- `preregistration.json` **L193–L205**（E2_analysis.secondary）要求：KM curve、log-rank（paired/permutation）、censoring fraction、AUC、reach fraction at B。
- `G6_RESULTS.md` 只报了 RMST 差与 CI。审计补了 censoring fraction（0/50）与 reach fraction at B（=1.0；所有 ttt ≤19.66M<B）；**log-rank 与 AUC 未计算（未验证）**。

### B-5（一般 m-1…m-8）
| ID | 事项 | 定位 | 影响 |
|---|---|---|---|
| m-1 | H6 primary p 用 df2=37（应 35） | `g6_analysis.py` L237–L238（`dfr6` 传入 F 与 p）、L243 | 可忽略（F .00316→.00299，p .99684→.99701） |
| m-2 | `g6_results.json` 的 `H6.means` 是每格“最后一个 seed”的值而非均值（dict 重复键覆盖） | `g6_analysis.py` L244–L246 `{f"{k[0]}-{k[1]}": float(v) for k,v in ok}` | 报告未引用该字段；仅 JSON 标注错（复算的真实格均值：0.01: 3.29458/3.29450/3.29379；0.1: 3.26804/3.26801/3.26752；1.0: 3.19293/3.19299/3.19309） |
| m-3 | FINAL_REPORT 预算分项加总错（列出的各项相加 = 1.944e18，却写 1.8156e18；G1/G2/G3 分项重复计入 60 行校准与 tnorm） | `FINAL_REPORT.md` L37 | 设计预算 1.8156e18 本身对；需改写展示 |
| m-4 | addendum 的 covered tokens 记 2,207 / 10,605，与 `b3_verification.json` 的 2,209 / 10,609 不一致（0.67%/3.44% 相同） | `PREREG_ADDENDUM_LSTAR.md` L33–L34 vs `audit_g1/b3_verification.json` | 文档笔误量级 |
| m-5 | MANIFEST 含 `scripts/__pycache__/train_lm.cpython-313.pyc` 且审计期变化（101/102） | `MANIFEST.sha256` | 应排除 `__pycache__` 重签 |
| m-6 | H2 bootstrap 2000 次 vs 预注册 5000 次 | `g6_analysis.py` L187 vs `preregistration.json` L197 | 5000 次复算 CI 同（离散分布）；无实质影响 |
| m-7 | 设计文档 H4(T_norm) 次要分析未见报告 | `sfrt2.5.md` L255（H4/H6 的 T_norm 次要） | 未验证；不影响主结论 |
| m-8 | seed0 敏感性仅描述性（n=4：单侧最小 p=0.0625、双侧最小 0.125；LOO 均值 0.0089–0.0101） | `PREREG_ADDENDUM_LSTAR.md` L26–L28；`audit_results_a1_a4_a6.json` `A1_H7.loo` | 与披露一致 |

---

## C. 训练动态审计（只从既有日志/检查点提取；**不把参数范数变化等同于可塑性**）

**范数（decay 组，与 `train_lm.param_norm` 同定义，`train_lm.py` L275–L276）**：

| WD | 6104 均值 | 24415 均值 | 变化 | 6104→24415 相对更新 ‖Δθ‖/‖θ‖ |
|---|---:|---:|---:|---:|
| 0.01 | 176.62 | 180.31 | **+2.1%** | 0.440 |
| 0.03 | 170.25 | 170.81 | +0.3% | 0.446 |
| 0.1 | 151.76 | 144.03 | −5.1% | 0.482 |
| 0.3 | 114.02 | 96.37 | −15.5% | 0.543 |
| 1.0 | 65.75 | 49.27 | −25.1% | 0.628 |
| **E (ext wd=0)** | 151.8 | 157.93 | **+4.0%** | **0.493** |

（E 的 6104 = A-0.1 T_norm 初始范数均值 151.8；E 的 24415 均值 157.93。）

**轨迹（seeds1–4 均值）**：0.01: 165.7→177.6→179.2→180.6→181.3；0.03: 161.1→171.1→171.4→171.7→171.6；0.1: 152.4→149.8→147.5→144.6；0.3: 116.0→114.3→107.6→102.0→96.7；1.0: 70.8→65.9→58.0→53.3→49.4（保存点 4578/6104/12208/18311/24415）。
→ 延长段中 **低 WD（0.01/0.03）范数上升、0.1 以上持续下降**；E（wd=0）在延长段范数 **上升**（+4.0%），与 A-0.1（−5.1%）方向相反，符合“延长段 WD 仍在塑造权重”的操纵逻辑。

**梯度范数（每 500 步记录，`train_lm.py` L300–L302）**：早期（≤1000 步）均值 0.86–0.94 各 WD 接近；晚期（≥20000 步）随 WD 升高：0.636 / 0.673 / 0.797 / 1.209 / 2.810（E=0.745）。→ 高 WD 后期梯度更大，提示优化景观/尺度差异；**不能**解读为可塑性。

**损失**：val@6100 均值 3.6570/3.6570/3.6543/3.6537/3.6939；val@24400 3.5374/3.5354/3.5272/3.5110/3.5542（WD=1.0 变差）；train loss 末值 3.520/3.519/3.512/3.497/3.536；E val@24400 = 3.5256。
**累计 WD 剂量**（Σ lr_t·wd，按 `lr_at` 日程解析）：norm 段 0.0346/0.1038/0.3461/1.0382/3.4608；延长段 0.0110/0.0330/0.1099/0.3296/1.0987（E 延长段 =0）。

**未验证**：`update norm` 逐步值无日志（只能由相邻检查点差分，已在表中给 6104→24415）；`grad_norm` 是裁剪前范数（`clip_grad_norm_` 返回值）且每 500 步采样；无逐层分解。来源：`audit_results_a1_a4_a6.json` 的 `A4_dynamics`、`audit_results_b.json` 的 `norm_trajectory/dynamics_summary`。

---

## D. 数据污染敏感性（D-020 residual）

**核对（重算 13-gram hash，独立实现）**：ood_code vs sft：hit 565/331,474（FINAL_REPORT 0.17%）、covered **2,209**/331,486（0.666%）、docs 39/163；new_task_eval vs new_task：hit 4,008/308,331、covered **10,609**/308,343（3.44%）、docs 443/2387。与 `b3_verification.json` 一致；addendum 的 2,207/10,605 有 2–4 token 笔误（m-4）。

**掩码敏感性（独立副本，CPU，无 GPU）**：对 H7 的 10 个 **T_ext 预训练检查点**在 ood_code 上计算“去掉 2,209 个覆盖 token 后的 loss”（其余 329,277 个 target）：

| 量 | 结果 |
|---|---|
| 掩码对单检查点 E1 的影响（masked−full，CPU fp32） | −0.00082 至 −0.00011（最大 0.00082） |
| E1_pre(E) − E1_pre(A-0.1)（未掩码） | +0.002455（5 seed：+0.00188/+0.00355/+0.00304/+0.00240/+0.00140） |
| 掩码后 H7 Δ | **+0.002455**；单侧 p=1.00，双侧 0.0625（方向/结论不变） |

**未验证（重要）**：真正的 **post-SFT E1** 掩码敏感性未做（SFT 未存 ckpt，重建需重跑 SFT，违反约束）；**E2 掩码**同样未验证。因此 D-020 addendum 承诺的“E1/E2 mask sensitivity”目前只能提供 pre-SFT 代理结果。

---

## E. 问题分级

**阻断性（blocking）：0 项。** H7 主结论（Δ=+0.00938、p=1.0、CI、SESOI）独立复算逐位吻合；360/360 SFT、检查点、g1/g2/g3 哈希（14+97+600）全部通过；无伪造/缺失迹象。

**重要（4 项，必须先更正/披露）**
1. **I-1**：H2/H3 预注册内部两种规格；25 值口径下 H3 p=0.019（名义显著），报告写 H3 p=0.069 系 cell 级 RMST 口径 → 最终报告须并列两口径并说明采用理由。
2. **I-2**：H6 次要分析（3 df 实现 vs 文档 4 df）、df2 误用（37 vs 32）、且 3 df 显著来自 pre 二次主效应；主 H6（2 df）与预注册一致且 null。G6_RESULTS 已有“3df vs 4df”一句披露，但仍须补 df 修正与解释。
3. **I-3**：addendum 承诺的 mask 敏感性未出现在 G6 报告；已做 pre-SFT 代理；post-SFT E1 与 E2 仍“未验证”。
4. **I-4**：E2 预注册次要输出（KM、log-rank、censoring fraction、AUC、reach fraction）缺报；审计补 censoring=0、reach=1.0；log-rank/AUC 未验证。

**一般（8 项）**：m-1..m-8（见 §B-5）。

---

## F. 独立评审意见：是否建议把 SFRT 1.0 作为“最终可公开复现版本”？

**建议：条件通过（conditional pass）。** 在完成以下文档更正（无需重跑任何实验）后，可发行为最终可复现版本：
1. 在 FINAL_REPORT/G6_RESULTS 并列 H2/H3 两口径结果（I-1）；
2. 更正 H6 次要描述与 df（I-2），并更新 `g6_analysis.py` 的 df2 计算与 `g6_results.json` 的 `H6.means`（或标注错误）；
3. 补写 mask 敏感性一节：报 pre-SFT 代理结果 + 明确“post-SFT E1/E2 未验证”（I-3）；
4. 补 E2 次要项（至少 censoring fraction=0/50、reach=1.0；log-rank/AUC 标注未验证）（I-4）；
5. 修 m-3（预算分项加总）、m-4（addendum token 数）、m-5（MANIFEST 去 `__pycache__` 重签）。

在更正前，**不建议**以“final public reproducible version”发布；但 **H7 主结果可以作为最终结论使用**（独立复算一致、哈希完整、预注册一致）。

---

## 8. 审计脚本与产物（均在 `sfrt/audit_final/`）
- `audit_a1_a4_a6.py` → `audit_results_a1_a4_a6.json`（H7、H6、E2、dynamics、Channel B）
- `audit_b.py` → `audit_results_b.json`（H4、H7-E2、范数轨迹、new_task 重叠）
- `a5_mask_eval.py` + `covered_ood.npy` → `a5_mask_eval.json`、`a5_mask_h7.json`（CPU 掩码敏感性）
- 引用行号：`preregistration.json` L60–L62/L88–L102/L114–L128/L146–L157/L171–L179/L193–L205/L207–L213；`g6_analysis.py` L101–L136/L148/L169–L215/L218–L246；`train_lm.py` L173–L195/L267–L276/L300–L302；`sfrt2.5.md` L117/L223；`PREREG_ADDENDUM_LSTAR.md` L9/L13/L26–L28/L33–L36；`G6_RESULTS.md` L21/L43–L47/L52–L53/L73；`FINAL_REPORT.md` L17/L37/L49/L57/L81；`H7_RESULT.md` L21–L28。

## 9. 未能核实 / 未验证清单
- post-SFT E1 与 E2 的 mask 敏感性；log-rank、AUC；H4(T_norm) 次要分析；V、E3 的独立重算；逐步 update norm；逐层梯度/范数分解；外部第三方审计。
