# AUDIT_RESPONSE v1.0.1（SFRT 1.0.1，audit-revised）

| 字段 | 值 |
|---|---|
| 日期 | 2026-12-27 |
| 依据 | `audit_final/FINAL_INDEPENDENT_AUDIT.md`（SFRT 1.0 Final Independent Audit） |
| 原则 | 只改报告/说明/版本/清单；**不改** `preregistration.json`（sha `7c6a3ae8…`）、不改确认性结论、不改原始日志/检查点/正式结果；旧版存档 `archive_v1.0/` |
| 版本 | 文档 `v1.0.1`；`preregistration` 仍为 2.6.1 |

## 1. 审计问题 → 处理对照

| ID | 级别 | 问题 | v1.0.1 处理 | 位置 |
|---|---|---|---|---|
| I-1 | 重要 | H2/H3 两种预注册口径（L146 25 值 vs L171–179 cell RMST）；H3 口径 B p=0.019 | 两口径并列；口径 A p=0.069（df2=2）、口径 B p=0.019（df=18）、Holm 0.076；声明“口径敏感、不稳健、非确认性” | `G6_RESULTS.md` §0/§1.3/§1.6/§2；`FINAL_REPORT.md` §0/§4.3/§4.6 |
| I-2 | 重要 | H6：预注册仅 2df；文档 4df 未入预注册；原 3df 实现非 4df、df2 误用 37、显著来自 x² 主效应；`g6_results.H6.means` 字段错 | 更正为：主检验 F=0.00299, p=0.9970 (df2=35)；文档 4df 层级 F=0.0065, p=0.9999；x² 主效应 F=116.8；撤下 G6 的 3df 行；标注 json 字段错（json 未改） | `G6_RESULTS.md` §1.3/§1.6；`FINAL_REPORT.md` §4.3/§4.6/§6；`G3_SUMMARY.md` §5 |
| I-3 | 重要 | addendum L36 承诺 mask 敏感性未做 | 新增：重叠复算一致（2,209 / 10,609）；**pre-SFT 代理**（单点 E1 变化 ≤8.2e-4；H7_pre Δ=+0.002455，p=1.00/0.0625）；**post-SFT E1 与 E2 未验证** | `G6_RESULTS.md` §1.6；`FINAL_REPORT.md` §7/§4.6 |
| I-4 | 重要 | E2 预注册次要输出缺报 | 补：删失 0/50；ttt 范围 5,111,808–19,660,800；reach=1.0；评估间隔 12 步→粒度 393,216（±196,608 = SESOI_E2 9.8%）；KM/log-rank/AUC **未验证** | `G6_RESULTS.md` §1.6；`FINAL_REPORT.md` §4.6 |
| m-1 | 一般 | H6 主检验 df2 37（应 35） | 数字已改（F .00316→.00299；p .99684→.99701） | `G6_RESULTS.md` §1.3；`FINAL_REPORT.md` §4.3 |
| m-2 | 一般 | `g6_results.json` 的 `H6.means` 是每格最后 seed 值 | 报告已标注；**不改冻结 json**（如需新 json，另生成 v1.0.1 副本） | `G6_RESULTS.md` §1.3 说明；审计 §A |
| m-3 | 一般 | FINAL_REPORT 预算分项加总错（1.944e18 写 1.8156e18） | 已删旧句，改为 run 计数口径：A 25 + E 5 + SFT 360 + LR 扫 = 1.8156e18 | `FINAL_REPORT.md` §3 |
| m-4 | 一般 | addendum covered 2,207/10,605 vs 2,209/10,609 | 以 2,209/10,609 为准并注明笔误；**addendum 原文不改**（历史记录） | `FINAL_REPORT.md` §2；审计 §D |
| m-5 | 一般 | MANIFEST 含 `__pycache__` 且 1/102 变化 | 重新生成 MANIFEST（排除 `__pycache__`/`.pyc`） | `MANIFEST.sha256`（新） |
| m-6 | 一般 | H2 bootstrap 2000 vs 预注册 5000 | 已注明；5000 复算 CI 相同 | `G6_RESULTS.md` §1.6 |
| m-7 | 一般 | H4(T_norm) 次要分析未报 | 标“未验证” | `FINAL_REPORT.md` §4.6 未验证列表 |
| m-8 | 一般 | seed0 敏感性仅描述性 | 已注明（LOO 均值 0.0089–0.0101；n=4 最小单侧 p=0.0625） | `FINAL_REPORT.md` §4.6 |
| m-9 | 一般 | 审计额外发现：`runs/g3/FREEZE/FREEZE_MANIFEST.sha256` 中 `FREEZE.md` 一项陈旧（脚本先算 manifest 后写 FREEZE.md），其余 11/12 一致；数据/日志哈希（600/600、97/97、14/14）不受影响 | `FREEZE.md` 追加 audit revision 注；重新生成 `FREEZE_MANIFEST.sha256`（12/12 验过） | `runs/g3/FREEZE/` |

## 2. 没改的东西（保证可追溯）
- `preregistration.json`：**未改**，sha256 `7c6a3ae80583256c5b88456c69ec5fd376e8c639f0d73d956fb17c20d092981f`。
- `audit_g1/*`（含 `PREREG_ADDENDUM_LSTAR.md`、`b3_verification.json`、冻结副本）：**未改**；笔误在报告与审计中更正。
- `runs/g1|g2|g3` 原始日志/检查点/`g6_results.json`/`completeness.json`/`FREEZE/`：**未改**。
- 确认性结论（H7 及 H2–H6 的正式判定）：**未改**。
- 补做的审计产物均在 `audit_final/`（只读复算脚本与 JSON、mask 结果）。

## 3. 复核命令（可复现）
```
python sfrt/audit_final/audit_a1_a4_a6.py     # H7/H6/E2/dynamics/ChannelB 独立复算
python sfrt/audit_final/audit_b.py            # H4/H7-E2/范数轨迹/new_task 重叠
python sfrt/audit_final/audit_h6_hier.py      # H6 层级分解
python sfrt/audit_final/a5_mask_eval.py       # 掩码敏感性（CPU，pre-SFT 检查点）
```
哈希复核：g1 14/14、g2 97/97、g3 日志 600/600 通过；MANIFEST 新版见其文件（排除 pycache）。
