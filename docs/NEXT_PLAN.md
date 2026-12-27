# SFRT 后续工作计划（阶段性清单 · 代理分工 · 工时）

| 字段 | 值 |
|---|---|
| 日期 | 2026-12-26 |
| 当前状态 | 10M 研究结束（G0–G6、360 SFT、冻结、报告）；待审计与成文 |
| 本机 | 2×RTX 2080 Ti 22GB（不再用于 0.5B） |
| 估算口径 | 1 人天 = 8h 有效工作；日历天含并行；租卡成本按 GPU-hour × 单价估算，单价为变量 |

## 0. 阶段总览（先做 P0–P4，不需租卡；P5 才需租卡）

| 阶段 | 内容 | 代理 | 日历天 | 需 GPU |
|---|---|---|---:|---|
| P0 | 审计前补丁（ANCOVA、功效、变更登记） | stats-patch, eng-patch | 1 | 否 |
| P1 | 独立审计（统计/工程/口径 三条线并行）+ Lead 汇总 | stat-audit, eng-audit, prereg-audit, lead | 3 | 否 |
| P2 | 负结果技术报告（写、图、审、定稿） | writer, viz, reviewer | 3–4 | 否 |
| P3 | 0.5B 功效与规模迁移设计 + 租卡方案 | scale-designer | 1.5–2 | 否 |
| P4 | 独立复现申请包（协议 + 材料 + proposal） | replication-officer | 1.5 | 否 |
| P5 | （条件）0.5B 预注册 + pilot + 主实验 | lead, stats, eng, writer | 见 §5 | **是** |

并行排期：P0(1d) → P1(3d) → [P2(3–4d) ∥ P3(2d)] → P4(1.5d) ≈ **8–10 日历天**（无租卡）。

## 1. P0 审计前补丁（1 天）
| ID | 任务 | 代理 | 产出 | 工时 | 依赖 |
|---|---|---|---|---:|---|
| P0-1 | **H2 起始 loss 混杂**：E2 的 tokens-to-target 做起始 loss 协变量校正（ANCOVA/分层），标 secondary/exploratory | stats-patch | `audit_final/P0_ancova.json` + 报告段落 | 0.5d | G3 logs 已有 |
| P0-2 | **MDE/功效表**：配对 t MDE、符号翻转最小 p；H3 补置换检验 | stats-patch | `POWER_NOTES.md` | 0.5d | 已有结果 |
| P0-3 | 冻结后变更登记（D-027、G*_SUMMARY、g6_results、FREEZE 自身）+ MANIFEST 复核 | eng-patch | `FREEZE_CHANGELOG.md` | 2h | — |

**验收（DoD）**：三个文件写进 `audit_final/`；不改变任何确认性结论。

## 2. P1 独立审计（3 天；审计员为全新代理、只拿原始材料）
| ID | 审计线 | 代理 | 输入（只给这些） | 产出 | 工时 |
|---|---|---|---|---:|
| P1-1 | 统计复算 | stat-audit（新） | 预注册 + `runs/g1|g2|g3` 原始日志 + `g6_results.json` | `audit_final/STAT_AUDIT.md`：独立重算 H7/H2/H3/H4/H6/V/E3，pass/fail + 差异 | 2d |
| P1-2 | 工程/冻结/完整性 | eng-audit（新） | 全部 SHA256 清单 + run 目录 + 报告 | `audit_final/ENG_AUDIT.md`：逐条重算哈希、360/360、5 seeds、ckpt 0 缺失、freeze 后变更 | 1d |
| P1-3 | 预注册-报告一致性 | prereg-audit（新） | `preregistration.json`(2.6.1) + 报告/摘要 + `g6_analysis.py` | `audit_final/PREREG_AUDIT.md`：主终点是否被换、SESOI/规则是否事后改、探索性是否被写成确认性、偏离披露 | 1.5d |
| P1-4 | 汇总 + 修复 + 裁决 | lead | 三份审计 | `FINAL_AUDIT_REPORT.md`（issue 表：severity/action/owner） | 0.5d |

**审计员独立性要求**：不改我们的代码；不看我们的结论/讨论；自己写重算脚本；只报告原始事实。
**Gate G-A**：没有任何 severity=high 的未处理项 → 才能进入 P2。

## 3. P2 负结果技术报告（3–4 天）
| ID | 任务 | 代理 | 产出 | 工时 |
|---|---|---|---|---:|
| P2-1 | 主文（Abstract→Intro→Method→Results→Limitations→Appendix 提纲与正文） | writer | `NEGATIVE_RESULT_REPORT.md` 初稿 | 2d |
| P2-2 | 图：H7 配对森林图、WD×progress 曲线（E1/E2）、H2/H3、H4、H6 热图、审计流程 | viz | `figures/*.png`（6–8 张） | 0.5–1d |
| P2-3 | 内部审阅（统计 + 理论各一份，只挑错） | reviewer | `audit_final/REVIEW_REPORT.md` | 0.5d |
| P2-4 | 定稿（含 confirmatory/replication/diagnostic/exploratory 标签表） | writer | 最终 PDF/MD | 0.5d |

**硬要求**：主假设写明“未获支持、方向相反、<SESOI”；argmin 移动 = replication；探索性单列，不得升格。
**Gate G-B**：reviewer 无未解决 high 级意见 → 交付。

## 4. P3 0.5B 设计与 P4 复现申请（可并行）
| ID | 任务 | 代理 | 产出 | 工时 |
|---|---|---|---|---:|
| P3-1 | `SCALE_DESIGN.md`：0.5B 定义、TPP 目标、主假设/端点、SESOI 来源、n 种子、MDE 表、设计矩阵 | scale-designer | `SCALE_DESIGN.md` | 1d |
| P3-2 | 算力/租卡方案表（§5 公式 → 选 2–3 档） | scale-designer + lead | `RENTAL_PLAN.md` | 0.5d |
| P4-1 | `REPLICATION_PROTOCOL.md` + 复现包（数据/代码/哈希/环境/判定规则） | replication-officer | `REPLICATION_PACKAGE/` | 1d |
| P4-2 | 1 页对外 proposal（负结果 track / replication fund） | replication-officer | `REPLICATION_PROPOSAL.md` | 0.5d |

## 5. 0.5B 算力与租卡（P5 条件）
**公式**：每 run FLOPs = 6·N·D；D = TPP × 0.5e9。
10 个主 run（2 臂 × 5 seed）+ pilot（lr 扫≈8 短 run）+ SFT 网格（≈10% 主实验）≈ 主算力 × 1.4。

| TPP 档 | tokens/run | 每 run FLOPs | 10 run 总 FLOPs | 8×H100 估算* | 租卡 GPU-h |
|---|---:|---:|---:|---:|---:|
| 20 | 10B | 3.0e19 | 3.0e20 | **~3–4 天** | ~770–1000 |
| 50 | 25B | 7.5e19 | 7.5e20 | ~8–10 天 | ~1900–2500 |
| 100 | 50B | 1.5e20 | 1.5e21 | ~16–20 天 | ~3800–5000 |

\* 假设单卡 H100 bf16 有效 ~150 TFLOPS、8 卡线性、含 40% 开销；A100 80GB 约为 H100 的 0.6×（时间 ×1.7）。
**成本 ≈ GPU-h × 单价**（竞价/按需差异大：$2–10/GPU-h → 20 TPP 档约 $1.5k–10k；50 TPP 档约 $4k–25k）。*单价为变量，以询价为准。*
内存：0.5B 参数（bf16 1GB + fp32 master 2GB + Adam 4GB + 激活）单卡 24GB 可跑；推荐 8×A100-80GB 或 8×H100。

**设计上必须回答的三件事（P3 交付）**：
1. 0.5B 到底检验什么：仍是“延长段 WD 的因果效应（E vs A-0.1，E1）”？primary endpoint 如何在 0.5B 定义（lr* 需重校准）。
2. TPP 门槛：20 TPP 只是“同 TPP 的规模边界放大”（10M 结论的 scale 外推）；要达到文献 plasticity onset（100–1000 TPP）则算力 ×5–50，需明确是否要做。
3. 种子数：按 10M 的 SD(Δ)=0.0021（0.066% of loss）占位，n=5/8/10 → MDE 0.0035/0.0024/0.0021（SESOI 2% 下都够）；符号翻转单侧最小 p：0.03125/0.0039/0.00098 → **建议 n≥8**（若预算紧可 5，但判定力弱）。

## 6. 不需要/不做
- 不再在 10M 上加 seed（效应已在 SESOI 内，收益小）。
- 不把探索性（argmin 移动、ΔE1 交互）写成确认性。
- 0.5B 的预注册与 SESOI 必须先钉死才能跑 pilot。
