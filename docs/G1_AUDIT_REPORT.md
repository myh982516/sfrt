# SFRT G1 审计报告（Lead 汇总）

| 字段 | 值 |
|---|---|
| 版本 | 1.0 |
| 日期 | 2026-12-25 |
| 状态 | 完成（只读审计；未修改冻结设计；**G2 未启动**） |
| 负责人 | Lead（汇总 4 份成员审计 + 独立复算） |
| 依据 | `SFRT_2.4_G1审计问题清单.md`（任务清单/模板）；`sfrt2.5.md`、`sfrt2.6.md`、`gates.md`、`preregistration.json`、`DECISIONS.md`（D-007–D-018） |
| 成员审计 | `audit_g1/STATS_AUDIT.md`（task-6）、`ENG_AUDIT.md`（task-7）、`THEORY_AUDIT.md`（task-8）、`INDEP_AUDIT.md`（task-9） |
| Lead 复算 | `audit_g1/lead_recompute.json`、`h1a_permutation.json`、`overlap_coverage.json`、`overlap_eval_side.json`、`runs/g1/e2_L_star_provenance.json`、`runs/g1/run_manifest.csv`、`runs/g1/checkpoints.sha256` |

## 0. 结论（先读）

1. **G1 数值：独立复算全部通过，未发现算术错误。** LR sweep、H1a（ρ=−1、精确 p=1/120、极差 80.44%）、E1 均值/lr*/SESOI、E2（L*=3.157660@step312、样本中位 ttt=306、10,027,008 tokens、SESOI=2,005,402）、seed SD=0.016692、H1b（ρ=+0.40 非单调）、预算 1.798e18、日志清洁度（76/76 run：1 start+1 done；e2 30/30 各 51 个 val_loss）均复算一致。
2. **但按审计清单“阻断项全部完成”的判据：暂缓进入 G2。** 原因不是数值，而是：**B-1 校准/确认复用不可分离**（2.5 D-008 的 seed0 子集与清单“只用于 lr*”的字面冲突）、**B-2 L\* 选择规则未预注册**（现已归档 provenance）、**B-3 数据 residual train→eval**（ood↔sft 0.17%、new_task_eval↔new_task 1.30%）、**B-4 G2 冻结物未就绪**（config/gates/调度器/E 臂 E2 作业）、**B-5 E2 的 RMST/KM 代码未实现**。
3. **H7/E 臂有一个必须修的工程缺陷（ENG-01）**：`--resume` 时 `opt.load_state_dict` 会把 `weight_decay` 恢复成 0.1，导致 `--wd 0` 的 E 臂实际与 A-0.1 相同 → H7 对照失效。**已在本次审计中修复并验证**（`audit_g1/wd_resume_test.py`：before [0,0] → after load [0.1,0] → override [0,0]）。
4. **可选的过渡期工程预跑**：A 臂预训练不读 `ood_code`/`new_task`；如用户同意，可先跑剩余 20 个 A run（16 新 + 4 个 seed 续训）作为“暂缓期工程预跑”，**不得据此进入 G3/H7 分析，也不把当前 lr*/L*/SESOI 当最终值**。是否开跑由用户定（见 §7）。
5. **审计清单的基线写法过时**：清单写“以 SFRT 2.4 为唯一正式基线”“与 SFRT 2.3 一致/2.3 预算”；当前已批准基线是 **2.5 + 2.6 + D-007–D-018**（2.4/2.3 仅历史）。本审计按 2.5+2.6 映射清单（差异表见 `audit_g1/THEORY_AUDIT.md` §1.2）。

## 1. 审计组织

- **task-6 stats-reviewer**：从 `runs/g1/*/train_log.jsonl`、`logs/g1_memprobe.log` 独立复算全部数字（不看 `G1_SUMMARY` 结论）。
- **task-7 eng-reviewer**：核对训练栈/编排/配置/矩阵/预算/日志/备份，并做了两项实测（resume 一致性 96 步、优化器 wd 恢复）。
- **task-8 theory-reviewer**：核对预注册方向性/措辞/主张限度/基线冲突。
- **task-9 indep-reviewer**：从零独立复核 + G2 建议（**暂缓**）。
- **Lead**：复算全部数字、量化 residual 覆盖、归档 L*/置换分布、修 ENG-01、补检查点哈希/run manifest、写本报告。
- 所有成员审计为只读，只写各自 `audit_g1/*_AUDIT.md`。

## 2. 复算结果（Lead + 4 份审计一致）

| 量 | 复算值 | 来源/复算 |
|---|---|---|
| LR sweep | 3e-4=5.058059；6e-4=4.850204；1.2e-3=4.965794 | `audit_g1/lead_recompute.json`；lrsw_* logs |
| H1a norms | 172.56963 / 167.02565 / 149.22194 / 112.94466 / 65.25839 | a_wd*_s0 log step 6104 param_norm |
| H1a 统计 | ρ=−1；120 置换 p=1/120=0.008333；极差 0.804408（mean 133.40405、range 107.31123） | `h1a_permutation.json`（120 个 ρ 已归档） |
| E1 均值 | 1e-4=3.210388；3e-4=3.223500；1e-3=3.435236；lr*=1e-4；SESOI=0.0642078 | 30 个 e1_* logs；`state.json` |
| E2 | L*=3.1576595684 @ **step 312**；样本中位 ttt=306（=(228+384)/2）；306×32768=10,027,008；占 611×32768=20,021,248 的 50.08%，占 20,000,000 的 50.14%；SESOI=2,005,401.6→2,005,402 | `e2_L_star_provenance.json`；30 个 e2_* logs |
| seed SD | 5 值 3.269502/3.278258/3.239990/3.269436/3.282848；ddof=1 SD=0.0166923 | `state.json` |
| H1b | train NLL 3.566208/3.569462/3.569538/3.563098/3.611055；ρ=+0.40；非单调 | `h1b_results.json`（0.03 与 0.1 仅第 5 位小数差） |
| 预算 | 强制 1.798e18；D 2.58e17；R 5.94e17；G1 已用约 3.68e17 | `make_matrix.py` 复算 CSV 字节一致；`make_sft_list.py` 360 行一致 |
| 日志清洁 | 76/76 run 1 start+1 done；e2 30/30 各 51 val | `run_manifest.csv`、`lead_recompute.json` |

## 3. 问题清单（合并分级）

### 3.1 阻断 G2（须关闭）

| ID | 来源 | 问题 | 现状 |
|---|---|---|---|
| **B-1** | indep/stats/theory | E1 30-run 校准 = G2 网格 seed0 子集（`sft_run_list` 360 行中 `g1_calib=yes` 60 行；D-008 明确复用），清单“只用于 lr*、不混入确认性”字面不可满足；H7 5 对含 seed0，排除后 4 对最小单侧 p=1/16=0.0625 | 未决（需 Lead 裁决/用户知情） |
| **B-2** | indep/stats | L\* 选择规则不在预注册（2.5 只写 40–70%）；旧版 `analyze_e2` 候选步 `range(244,428,12)` 与 eval 网格（12 的倍数）错位 → 走 fallback（step 312）；`target_step`/10 条 ttt 未入 `state.json`；`run_g1.py` mtime 晚于首轮 E2 | **已归档 provenance**（`runs/g1/e2_L_star_provenance.json`，15 个候选）；仍需写入冻结记录（not yet） |
| **B-3** | indep/stats/eng | 数据 residual train→eval：`ood_code↔sft` **565/331,474=0.17%**（OOD 侧 13-gram 位置）、`new_task_eval↔new_task` **4,008/308,331=1.30%**（E2 eval 侧）；另有 new_task↔sft 2,451、retention↔test 2,405 等 | 已量化；需裁决（接受披露 或 剔除重跑校准 ~7.2e16） |
| **B-4** | indep/eng | G2 冻结物未就绪：`configs/pilot_10m.yaml` 仍 2.5 且 `pending_g1=null`；`gates.md` 仍 2.5（H6 确认性、无 H7）；无 `run_g2.py`；`sft_run_list` 无 E 臂 E2 15 行（缺 1.8e16）；`run_list` A 存 5 点 vs G1 只存 2 点；无 git | 部分（`g2_snapshot/` 已建；其余待做） |
| **B-5** | indep/stats/eng | 无 RMST/KM/log-rank/删失/bootstrap/AUC 分析代码 | 未实现（G3 前必须） |

### 3.2 工程/统计（G2 前或 G4 前）

| ID | 级别 | 问题 | 处理 |
|---|---|---|---|
| **ENG-01** | 对 G2 无阻断，对 **H7/E 臂**是阻断 | `--resume` 后优化器 `weight_decay` 被 ckpt 恢复（0.1），`--wd 0` 被忽略 → E 臂与 A-0.1 相同 | **已修**（resume 后覆写 group0=args.wd/group1=0 并打印）；已用真实 ckpt 验证；G4 前须加单测 |
| ENG-02 | 重要 | 续训非逐位一致（实测 Δloss ~1e-6：6150 步 3.6423705 vs 3.6423669；6200 步 3.6408811 vs 3.6408878）；未调用 `use_deterministic_algorithms`、无 CUDA RNG；**不能写 bitwise** | G2 前把 G4/附录 E 口径改为“漂移量化+统计等价”；本次 96 步测试留档 |
| ENG-03 | 重要 | 审计期间（19:48）`run_g1.py` 被改（修 E2 候选步；重算结果不变），与 MANIFEST 不一致；`state.json` 被重写 | 已记录；MANIFEST 需刷新 |
| ENG-04 | 重要 | seed0 的 5 个 A run 只存 6104/24415（缺 4578/12208/18311；log_every=500）——与 run_list/gates G2 不一致 | 建议登记不重跑；剩余 20 A run 按 5 点 |
| ENG-05 | 重要 | 14 个 ckpt（1.57GB）无哈希/备份 | **已补** `runs/g1/checkpoints.sha256`（14 个，1604MB）；离线副本仍缺 |
| ENG-06 | 重要 | 无时间戳/代码版本/GPU/数据哈希；无 `record.md`；停电中断 run 的半截日志被删 | `run_manifest.csv` 已生成（从日志派生）；G2 起每 run 增加元数据 |
| ENG-07 | 一般（已更正） | 文档尾批数字错：T_norm 6104 步为满批（200,015,872 tokens），T_ext 尾批 **2,048**（非 2,064） | `data_spec.md`/`G1_SUMMARY.md` 已更正 |
| ENG-08 | 重要 | eval 协议（50k/100k/331,486/80k、eval_every）只在 `run_g1.py`，YAML 无字段；无脚本读 YAML | G2 前写入配置 |
| ENG-09 | 记录 | E2 候选网格 bug（见 B-2）；修复前后结果一致 | 已记录；provenance 已归档 |
| ENG-10 | 一般 | residual 覆盖已量化（0.17%/1.30%） | 已归档 `overlap_coverage.json`/`overlap_eval_side.json` |
| ENG-11 | 一般 | R 臂“2e8 重复 3 epoch”当前 `--wrap` 只能以 8e8 整文件为周期 → 现不可实现 | R 仍 optional；如升级需改脚本 |
| ENG-13/14 | 一般 | SUMMARY 用了编排器累计 elapsed（应 per-run done.elapsed）；参数量 9,996,480（含 final norm）vs 文档 9,996,160；FLOPs 以 1e7 计（+0.035%） | 记录；报告注明 |
| **S-01** | 阻断（E2 校准） | 见 B-2；另：**样本中位 ttt=306** vs KM 中位口径会不同（228/384 → 37.3%/62.9%，SESOI 1,494,221/2,516,582） | 冻结口径（见 §4） |
| **S-04** | 重要 | lr* 非“唯一最优”：1e-4−3e-4 配对差 −0.01311，95% CI [−0.0591, 0.0328] 含 0，1e-4 仅赢 3/10 检查点；按进度：T_norm 最优 3e-4、T_ext 最优 1e-4 | 按预注册规则 lr*=1e-4；报告需写敏感性（per-progress） |
| S-06 | 重要 | 无 design-based power/MDE；H7 5 对精确最小 p=0.03125；seed SD 不是 H7 的差方差；8-seed 触发/预算未写 | G2 前补 power 记录 |
| S-05 | 重要 | H1a 完整 120 个 ρ 未在 G1 自产（现归档在 `audit_g1/h1a_permutation.json`） | 已归档；`analyze_h1a.py` 补写 |
| S-07 | 重要 | 版本/证据链（无 git、MANIFEST 不含 runs/logs、run_g1 hash 失配） | 部分处理（snapshot+清单） |
| I-3 | 重要 | SFT 15.82M → `--wrap` 1.26 epoch；new_task 18.90M → 1.06 epoch；20M 为名义预算 | 报告必须披露 |
| I-8 | 重要 | E1 的 OOD 仅 331,486 tokens / 163 docs；精度弱 | 报告限定 |
| I-9 | 重要 | α 未校准（Level 3 探索）；`gates.md` G1 目标仍列 α | 记 deferred（不改设计） |

### 3.3 一般/记录

- H1b 措辞/定位通过；建议 D-018 补“当前 G1 数据未支持预设的单调机制预测（不等于机制不存在）”，并明确主指标（train NLL 或 gap）。
- `G1_SUMMARY` 0.03/0.1 均写 3.5695 → 应写全精度（3.569462 / 3.569538）；结论不变。
- G1 无 E 臂、无 G2：**H7 未检验**；G1 审计不能证明/否证 H7。
- 主张限度：未发现“SFRT 核心假设已验证”的越界表述；建议在 G1_SUMMARY 明写“小规模预实验不能证明大模型规模规律”。

## 4. Lead 裁决（D-020）

1. **B-1（校准复用）**：**维持 D-008 现行设计**（不改假设/终点/预算）。G2 的 H7 主检验用 5 个 seed（含 seed0）；报告必须写明“seed0 既是 lr*/L*/SESOI 的校准集、也在 5-seed 主分析中”；排除 seed0 的 4 对只作**描述性敏感性**（最小单侧 p=0.0625，不能作主检验）。若用户要求改 H7（例如换 6 seed）属 2.6.x 设计变更，需你批准。
2. **B-2（L\* 规则）**：冻结为：10 条包络（每检查点 3 LR 取 min）→ 候选 target step 取 eval 网格上 40–70% 的步（15 个）→ L 取该步 10 条包络 loss 的中位数 → 选中位首次达标步（ttt）最接近 50%（305.5）的候选（本次 target_step=312）。结果 **L\*=3.1576595684，样本中位 ttt=306（=(228+384)/2；n=10 偶数中位）、tokens=10,027,008、SESOI_E2=2,005,401.6**；完整候选表见 `runs/g1/e2_L_star_provenance.json`。**SESOI 不缩**；G2 cell 级 KM 中位只用于 5-seed 分析、不用于校准。G2 前把此定义写进配置 addendum（不改 2.5/2.6 冻结定义）。
3. **B-3（residual 数据）**：Lead 建议**接受为已披露局限，不重跑 G1 校准**（覆盖率：E1 OOD 侧 0.17%、E2 eval 侧 1.30%）；G2 报告须写明并在 E1/E2 中做“剔除命中段”的敏感性分析（不改主分析）。**若用户选严格版**：剔除 OOD/SFT 与 new_task/new_task_eval 的命中文档并重跑 seed0 30+30（约 7.2e16）——需你拍板。
4. **B-4/B-5（G2 前置）**：G2 启动前必须：更新 `configs/pilot_10m.yaml` 到 2.6 冻结值（lr*=1e-4、L*=3.15766、SESOI、seed SD、H7）；更新 `gates.md` 到 2.6（G2/H7 + 复现 family）；写 `run_g2.py`（读 `run_list.csv`/`sft_run_list.csv`，含 save_at 与 eval 协议）；补 E 臂 E2 15 行 + 1.8e16 预算（**强制总额 1.816e18，需你批准**）；实现并单测 RMST/KM/log-rank/删失/bootstrap/AUC（G3 前）。
5. **ENG-01**：已修（`train_lm.py` resume 后覆写 wd）；G4/E 臂前加边界单测（`--wd 0` 断言）。
6. **文档/记录**：`data_spec.md` 尾批数、`G1_SUMMARY.md`（状态改“数值通过；G2 暂缓”、尾批、E1 复用披露、wrap epoch、限缩语句）已更正；`MANIFEST.sha256` 已刷新；`runs/g1/{checkpoints.sha256,run_manifest.csv,e2_L_star_provenance.json}` 已补。

## 5. G2 启动决策表（清单 §5）

| 核查项 | 状态 | 证据/文件 | 备注 |
|---|---|---|---|
| H1a 检验方向与复算 | ☑ | `h1a_results.json`、`audit_g1/h1a_permutation.json`、`lead_recompute.json` | 方向事前；120 置换已归档 |
| E1 校准隔离与 lr* 冻结 | ☐（值 ☑ / 规则与隔离披露待补） | `state.json`、`run_g1.py`、`sft_run_list.csv` | 复用属 D-008；需披露与敏感性 |
| E2 阈值、换算与删失规则 | ☐（数值 ☑ / 规则固化 + 代码缺） | `e2_L_star_provenance.json`；无 RMST 代码 | B-2 已归档；B-5 待做 |
| G2 矩阵与 FLOPs 预算 | ☐（算术 ☑ / 配置/gates 未同步） | 复算 log；`configs`、`gates`（2.5） | 见 B-4 |
| H1b 结果记录 | ☑ | `h1b_results.json` | — |
| Seed SD 口径 | ☐（数值 ☑ / 无功效、非 H7 方差） | `state.json` | S-06 |
| 数据隔离与评估流程 | ☐（已量化、待裁决） | `overlap_*.json` | B-3 |
| 代码、配置和数据备份 | ☐（部分） | `g2_snapshot/`、`checkpoints.sha256`、`run_manifest.csv` | 无 git/离线副本 |

**决策：暂缓进入 G2。**（Not a verdict on 数值；数值全部通过。）
**允许的例外**：仅做剩余 20 个 A 臂预训练（不读 ood/new_task）作为工程预跑——需用户明确同意；不得据此进入 G3/H7。

## 6. 本次 Lead 完成/归档

- 四份审计：`audit_g1/{STATS,ENG,THEORY,INDEP}_AUDIT.md`（task-6..9）
- 复算与证据：`lead_recompute.py|json`、`h1a_permutation.json`、`overlap_coverage.*`、`overlap_eval_side.py|json`、`e2_lstar_provenance.py`、`runs/g1/e2_L_star_provenance.json`、`runs/g1/run_manifest.csv`、`runs/g1/checkpoints.sha256`
- 修复：`scripts/train_lm.py`（ENG-01 resume wd 覆写）、`scripts/run_g1.py`（E2 候选步网格，已改）、`audit_g1/wd_resume_test.py`（验证）
- 文档更正：`data_spec.md`（尾批/参数注）、`G1_SUMMARY.md`（状态/尾批/披露）、`g2_snapshot/`（快照 + `SNAPSHOT.md`）
- 预注册冻结值未改（sha `5f9c1ea6…` 仍有效）；2.6 设计未改。

## 7. 待用户拍板（3 项）

1. **B-1**：接受 D-008 的 seed0 复用 + 披露 + 描述性敏感性（推荐）；还是改 H7（需 2.6.x 批准）？
2. **B-3**：接受 residual 作为已披露局限（推荐，不重跑）；还是剔除并重跑 G1 校准（~7.2e16）？
3. **G2 是否启动**：按清单我建议**暂缓**，先做 B-4/B-5 的工程前置（config/gates/run_g2/E 臂 E2 15 行 +1.8e16 预算 → 1.816e18）；或同意先跑剩余 20 个 A 预训练作工程预跑？若启动正式 G2 需你批准（含 +1.8e16 预算）。

## 8. 证据索引（主要）

- 复算：`audit_g1/lead_recompute.json`、`h1a_permutation.json`、`overlap_eval_side.json`、`overlap_coverage.json`
- 运行：`runs/g1/state.json`、`{h1a,h1b}_results.json`、`e2_L_star_provenance.json`、`run_manifest.csv`、`checkpoints.sha256`、`*/train_log.jsonl`
- 日志：`logs/g1_lr.log`、`g1_train.log`、`g1_calib_e1.log`、`g1_calib_e2{.log,_resume.log}`、`g1_analyze.log`、`g1_memprobe.log`（UTF-16）
- 脚本：`scripts/{train_lm.py,run_g1.py,analyze_h1a.py,g1_finalize.py,eval_lm.py,eval_mem_probe.py}`、`make_matrix.py`、`make_sft_list.py`
- 冻结：`preregistration.json`（sha `5f9c1ea6…`）、`preregistration.sha256`、`g2_snapshot/`
- 数据：`data_spec.md`、`data/tok/stats.json`、`decontam_report.json`、`mem_probe.npz`
- 审计清单：`<home>\Documents\xwechat_files\...\SFRT_2.4_G1审计问题清单.md`
