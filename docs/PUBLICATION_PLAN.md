# SFRT 发布计划（GitHub / Zenodo / arXiv）v0.1

| 平台 | 放什么 | 不放什么 | 目的 |
|---|---|---|---|
| **GitHub** | 代码、文档（报告/预注册/审计/总结）、配置、manifest、**小 JSON**（g6_results、h7_primary、followup_v102、audit_final/*.json 脱敏后）、run lists、脚本 | 检查点大文件、原始数据大文件、个人会话/cookie、含本机绝对路径的日志、截图/监控日志 | 公开代码与文档、可复现流程 |
| **Zenodo** | GitHub release 的 DOI 快照 + 数据/检查点（可选）：`data/tok/*.bin`（~1.7GB）、tokenizer、**10M 检查点**（111 个、~10.85GB；或只放 seed0 的 T_ext 5 个 + E 5 个）、指标 JSON、审计、来源/许可证说明 | 同上敏感物 | 长期存档 + DOI |
| **arXiv**（cs.LG / stat.ML） | preprint：10M 预注册边界研究（负结果 + 复现）；100M 出结果后 v2 | — | 抢时间戳、引用 DOI |

## 建议顺序
1. **先脱敏**（见下）→ 写 README、LICENSE、CITATION.cff、.gitignore。
2. **GitHub 公开仓库**（代码+文档+小 JSON）打 tag `v1.0.2`；开 GitHub–Zenodo 集成 → release 自动得 DOI（或手动 deposit）。
3. **Zenodo 追加存档**：数据（若许可证允许）与检查点（10.85GB 在 Zenodo 单记录 50GB 默认上限内）；写清数据许可证与来源（FineWeb ODC-By 1.0、codeparrot、WikiText-103 CC-BY-SA 3.0、Alpaca CC-BY-NC 4.0、Dolly/OASST1 许可证）。
   - 数据可**只发 tokenizer + 重建脚本 + SHA + stats**，不重分发原数据（更省事、避开混合许可证）。
   - 检查点可只发**每个 seed 的 T_ext 版**（`ckpt_24415.pt`，A-0.1 与 E 共 10 个，~1.2GB）或全 111 个。
4. **arXiv**：现在就可投 10M 版（标题含 "boundary / pre-registered / negative result"；摘要写明 H7 未支持、方向相反、0.29%≪SESOI、replication 定位；引用 Zenodo DOI）。100M 桥完成后上 v2。cs.LG 首次投稿可能需 endorsement。
5. 后续可选：workshop（failure modes / negative results track）。

## 发布前必须脱敏/排除（本机已发现）
- `%TEMP%\browser_profile`（含登录 cookies）——**绝不能**上传。
- `amd_pool_monitor.md`、`amd_login.log`、`amd_login_text.txt`、`amd_pool_probe.json/png`、`amd_pool_status.json`、`amd_click_after.*`、`screen*.png`、`terminal_monitor*.log`、`terminal_monitor_job.log`——含账号信息（手机尾号/用户名/会话）与截图。
- `runs/**/train_log.jsonl` 的 `args` 里有 `<home>\...` 绝对路径 → 公开前替换为相对路径。
- `audit_final/*.json/md` 可能含绝对路径 → 统一脱敏（`C:\Users\...` → `<local>`）。
- `sfrt/runs/g1/state.json`：检查是否含任何个人信息（应无）。
- `audit_g1/*` 中的脚本/日志：可公开（学术用途），但先过一遍路径与个人名。

## 建议的许可证/引用
- 代码：MIT 或 Apache-2.0
- 文档/预注册：CC-BY-4.0
- 数据：按源许可证（不重分发则由用户照说明自行重建）
- CITATION.cff：title "SFRT: a pre-registered boundary study of weight-decay schedules and plasticity (10M)"; 作者/单位/版本 v1.0.2；DOI 待 Zenodo 生成后填。

## 我可以准备的（不需要你动手）
- `README.md`（一页：问题/结果摘要/图表链接/运行复现命令/数据来源+许可证/引用）
- `LICENSE`、`CITATION.cff`、`.gitignore`
- `sanitize_for_public.py`（复制一份公开快照并脱敏/排除）
- arXiv 摘要 + 章节提纲（基于 `NEGATIVE_RESULT_REPORT.md`）
- Zenodo 元数据（标题/描述/关键词/相关标识符）

需要的话我先把这些"发布包"文件准备好。
