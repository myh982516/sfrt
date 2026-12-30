# SFRT 10M 独立复现协议（草案 v0.1）

> 目的：让**外部团队**在不知道我们探索性结果的情况下，独立复现 10M 研究的 H7 主检验与 H2–H6 复现族，避免"同一工程/同一数据再跑一遍"的自我验证。

## 1. 复现什么
1. **H7 主（必做）**：E vs A-0.1 的 E1，5 seeds 配对；预注册方向 Δ<0；单侧精确配对符号翻转（2^5=32）+ 配对 t/CI。
2. **H1a 操纵检查**（gate）：5 个 WD 的 ‖θ‖₂ 与 log WD 的 Spearman + 相对极差 ≥5%。
3. **H2–H6（replication，可选但建议）**：按 `preregistration.json` 2.6.1 的原定义（含 H3 两口径并列）。
4. 可选的 E2（tokens-to-target）与 V/E3。

## 2. 材料（我们提供）
- 预注册：`prereg/preregistration.json`（2.6.1；sha `7c6a3ae80583256c5b88456c69ec5fd376e8c639f0d73d956fb17c20d092981f`）、`docs/sfrt2.5.md`、`docs/sfrt2.6.md`、`prereg/preregistration.sha256`。
- 数据：`data/tok/*.bin` 或按 `docs/data_spec.md` + `code/{download_data.ps1,tokenize_data.py,decontam.py,make_memory_probe.py}` 从公开源重建（SHA 见 `data/tok/stats.json`、`prereg/preregistration.json`）。
- 代码：`code/train_lm.py`、`code/eval_lm.py`、`code/g6_analysis.py`、`code/analyze_h7.py`、`code/survival_analysis.py`、`code/make_matrix.py`、`code/run_g1.py`、`code/run_g2.py`。
- 冻结：`runs/g1/checkpoints.sha256`、`runs/g3/FREEZE/*`、`results/completeness.json`。
- 报告/审计：`docs/FINAL_REPORT.md`（v1.0.2）、`docs/G6_RESULTS.md`、`audit/FINAL_INDEPENDENT_AUDIT.md`、`docs/AUDIT_RESPONSE_v1.0.1.md`。

## 3. 独立性标准
- **不同团队**；**独立实现**（不直接调用我们的 `train_lm.py`/`g6_analysis.py`，可参考数据/配置）；
- 硬件/框架不同没关系（记录：精度/平台；100M bf16 对照 10M fp16 时另行标注"新预注册"）；
- **新随机种子**（概念复现：seeds 0–4 之外的新种子）；直接复现可沿用 seeds 0–4 以对齐初始化；
- **盲分析**：先按本协议预注册分析计划并冻结，**不看**我们的探索性结果（argmin、ΔE1 等）；
- 我们只回答材料/环境问题，不指导分析或结果解读。

## 4. 必报内容
- H7：5 个 Δ、均值、SD、t、单侧精确 p（预注册方向）、双侧 p、CI（t 法；bootstrap 次要）、留一 seed；
- H1a：θ‖₂ 五个水平、Spearman、精确 p、相对极差；
- H2–H6：各自的检验统计量、p（单/双侧写明）、CI、判定；H3 两口径并列；
- 所有偏离（对照 prereg）与未验证项；
- 完整的运行清单、日志、检查点 SHA、代码版本。

## 5. 算力预算（最小 H7 复现，10M）
5 个 A-0.1（5×4.8e16）+ 5 个 E（5×3.6e16）+ SFT（10–50 个 ×1.2e15）≈ **4.4–4.8e17 FLOPs**（约 1/4 个 10M 项目）；2×2080Ti 级别约 1–2 天；或集群更快。
（完整 H2–H6 + G1 校准 ≈ 1.8e18 FLOPs，约两天 2×2080Ti。）

## 6. 交付
- 独立复现报告（预注册 + 结果 + 偏离表）；
- 代码/数据/日志/检查点哈希；
- 结论：H7 是否复现（方向、效应量 vs SESOI）、H2–H6 的一致性、任何与我们的分歧。

## 7. 申请方式
- 联系人：myh982516
- 联系渠道：GitHub Issues（<https://github.com/myh982516/sfrt/issues>）
- 提交：一页 proposal（团队、算力、时间表、独立性声明）→ 我们发材料包 → 对方预注册 → 执行 → 独立报告。
- 版本：2026-12-28 v0.1。
