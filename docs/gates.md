# SFRT 2.6 Gate 清单（七要素）

每个 Gate 含：目标 / 输入文件 / 执行步骤 / 输出文件 / 验收标准 / Gate 通过条件 / 失败处理。
对应 `sfrt2.6.md`（2.5 的修订）+ `G1_AUDIT_REPORT.md`；任何 Gate 未通过不得进入下一阶段。
> 2.6 同步：主问题 = 延长段 WD 时序（E 臂 vs A-0.1，**H7 主确认性**）；H2–H6 = 复现/诊断；H5/E3/V = 诊断/次要。
> 基线命名：清单模板中的「SFRT 2.3/2.4」为历史版本；现行版本 = **2.5 + 2.6**（D-019/D-020）。R 臂保持 Optional。
> G1 审计（2026-12-25）：G1 数值通过；**G2 暂缓**（B-1..B-5 见 `G1_AUDIT_REPORT.md`）；用户决定 G2 前先做 B-4/B-5 工程前置。

---

## G0 — 数据管线与数据集隔离

- **目标**：建成可复现的数据管线；冻结数据集规格与哈希。
- **输入**：`sfrt2.5.md` §5.2；`data_spec_template.md`；原始语料；tokenizer（vocab=8192）。
- **执行步骤**：
  1. 选源、清洗、训练集内部去重；
  2. 七套集切分：pretrain / val / test / OOD / SFT / new-task(+eval) / retention；
  3. 对每一评测集做与预训练的 n-gram 污染检查（13-gram，命中整文档剔除）；
  4. 分词写入 uint16 memmap（2×10^8/8×10^8 tokens）；生成切分索引与文档边界；
  5. 计算 SHA256（`data/tok/stats.json`）；smoke（读批/前向/loss 有限）。
- **输出**：`data/tok/*.bin`、`data_spec.md` v1.0、`stats.json`、`decontam_report.json`、`mem_probe.npz`、管线脚本。
- **验收标准**：`pretrain` vs 每个 eval 集 13-gram = 0；SHA 可复现；token 数一致；eval 集间残余重叠已量化披露（0.17%/1.30%，D-020 接受为局限）。
- **Gate 通过条件**：以上全部 + `data_spec.md` 冻结（v1.0，2026-12-25）+ G0_SUMMARY。
- **失败处理**：污染/泄漏不过 → 回步骤 1；不可修 → 换源；不得带病进入 G1。
- **G0 完成记录**：pretrain 8e8；val 2,467,678 / test 2,476,486 / retention 2,462,647 / ood 331,486 / sft 15,823,797 / new_task 18,896,667 / new_task_eval 308,343；SentencePiece BPE 8192；13-gram 命中剔除后 train→eval=0。

## G1 — 10M 预实验（含校准块）

- **目标**：冻结可执行超参（η_peak、lr*、SESOI、L*、seed SD 估计、种子规则）；通过 H1a 操纵检查。
  （α 属 Level-3 探索，**不是 G1 gate**；`anchor_alpha_levels=null`，留 G7 —— D-019）
- **输入**：G0 产物；`configs/pilot_10m.yaml`；`exp_matrix.csv`、`run_list.csv`、`sft_run_list.csv`。
- **执行步骤**：
  1. LR sweep 3 个短跑（各 2×10^7 tokens，1 WD，seed 0）→ η_peak；
  2. seed 0 的 5 个 WD 完整 run（→ T_ext）→ H1a/H1b 与初步曲线；
  3. seed 0–4 的 mid WD T_norm 检查点（属 A 的 25 run，提前跑）→ seed SD 估计；
  4. SFT 校准：E1 30 run（seed 0 的 10 检查点×3 LR，`sft` 集）+ E2 30 run（同检查点×3 LR，`new_task`）→ lr*、E1/E2 的 SESOI、L*；
  5. 填并冻结 `preregistration.json`。
- **输出**：`runs/g1/*`（记录、检查点、日志）、`G1_SUMMARY.md`、`preregistration.json`（sha `5f9c1ea6…`）、`G1_AUDIT_REPORT.md`。
- **验收标准（G1 结果，2026-12-25）**：H1a 通过（5 范数 172.57/167.03/149.22/112.94/65.26；ρ=−1；精确单侧 p=1/120=0.00833；相对极差 80.44%）；η_peak=6e-4；lr*=1e-4（SESOI_E1=0.064208，分母 3.21039）；L*=3.1576595684（step 312；样本中位 ttt=True306→10,027,008 tokens；SESOI_E2=2,005,402）；seed SD(E1)=0.016692；H1b 记录（ρ=+0.40，非单调，未获支持，不阻断）；待回填字段有值；校准块算力已记（G1 已用 ≈3.684e17）。
- **Gate 通过条件**：H1a 通过 + `preregistration.json` 冻结（hash）+ 校准块完成。**G1 数值已通过；G2 启动另按 G1 审计条件（用户 2026-12-25：暂缓，先做 B-4/B-5 工程前置）。**
- **失败处理**：H1a 不通过 → 本 Gate 内重设 WD 水平（记录）重跑；不得进入 G2。
- **G1 审计后约束（D-019/D-020）**：seed0 复用（校准=网格 seed0 子集）须在 G2 报告披露；排除 seed0 仅描述性敏感性；L* 规则以 `runs/g1/e2_L_star_provenance.json` 为准；RMST/KM 代码须先实现并单测。

## G2 — A 臂主实验（25 个 A run；H7 的对照组 A-0.1 等）

- **目标**：产出 5 WD × 5 种子、嵌套 T_norm/T_ext 的全套检查点（A 臂）；为 H7（E vs A-0.1）提供配对对照。
- **输入**：G1 冻结配置（`configs/pilot_10m.yaml` v2.6）；`run_list.csv` 的 A 部分（25 行；`steps_to_run`=24415；`save_at_steps=4578;6104;12208;18311;24415`）。
- **执行步骤**：按 `run_list.csv` 展开；**不读 OOD/new_task**（只用 val 做验证）；每 50 步 val；保存 6104/24415 以及 §5.3 中间检查点（含续训状态：model+opt+scaler+step+pos+RNG）；记录中介量。
- **已知偏差（ENG-04，登记不重跑）**：G1 已跑的 seed0 5 个 A run 只存 6104/24415（缺 4578/12208/18311）；其余 20 个 A run 按 run_list 5 点保存。
- **输出**：`runs/g2/A/...`、检查点哈希清单、`runs/g2/record.md`（每 run）、日志。
- **验收标准**：25 run 全部完成（seed0 5 个已由 G1 完成）；每格 5 seed；检查点含附录 E 状态；无 NaN/发散；H1a（seed0）仍成立；ENG-01 的 `--wd` 覆写在 G4 前必须有断言测试。
- **Gate 通过条件**：以上全部 + 检查点清单与 hash 表生成 + 用户批准启动（预算见 `G2_READINESS_REPORT.md`）。
- **失败处理**：发散 → 查 GradScaler/lr；不得改 WD 水平；重跑该 seed 并记录；某水平不可稳定 → 记技术失败。

## G3 — E1 网格（`sft` 集）与 E2 网格（`new_task` 集）

- **目标**：对 50 个检查点 × 3 LR 在 `sft` 上 SFT（150）→ E1（共享 lr* 的 OOD loss）；
  对同一 50 个检查点在 `new_task` 上微调（150）→ E2（RMST 生存结局）。
- **输入**：G2 检查点；`sft`/`new_task` 集；G1 冻结 lr*、L*、SESOI；`sft_run_list.csv`（E1 165 / E2 150 等；G1 校准 60 行标 `g1_calib=yes`）。
- **执行步骤**：两套网格各 50 检查点×3 LR=150；SFT 冻结块（batch 32768、611 步、warmup 2%（13 步）后恒定、post_wd=0.01、每 12 步评估 + 末步 611）；E1 取共享 lr*；E2 按 §8 生存流程（tokens-to-target→右删失→KM→RMST；需 `scripts/survival_analysis.py` 测试通过）；报告 per-LR 曲线与包络。
- **输出**：`runs/g3/sft_e1/`、`runs/g3/sft_e2/` 结果表、学习曲线、E1/E2 汇总（每 seed 值）。
- **验收标准**：300 个 A 网格 SFT run 完成（E1 150+E2 150）+ E 臂 E1/E2 各 15（用户 2026-12-25 批准 E 臂 E2 15 行，1.8e16，D-023；sft_run_list 375 行含 15 行 E2+E）；E1/E2 每格每 seed 有值；lr* 全组共享；每 12 步有评估点；删失比例报告。
- **Gate 通过条件**：以上全部 + 与 `preregistration.json` 一致（未改 lr*/L*）+ RMST 代码单测通过。
- **失败处理**：缺检查点/评估点 → 补齐重跑；不得用部分 seed 结果替代全量。
- **审计后约束**：校准 30+30 为 seed0 子集（D-008 复用）；披露；排除 seed0 仅描述性敏感性；E1/E2 的 residual 13-gram（OOD 0.67% token covered / E2 eval 3.44% token covered）披露 + 敏感性。

## G4 — E 臂（H7 主检验；可选 D / R / 鲁棒日程臂）

- **目标**：**H7**：延长段 WD 时序的因果效应（E：ext_wd=0 vs A-0.1：ext_wd=0.1，prefix-identical）。
- **输入**：`A-0.1` 各 seed 的 T_norm 完整状态检查点（含 opt/scaler/pos/RNG）；`run_list.csv` E 部分（5 行；`steps_to_run`=18311；`resume_from=A-0.1-s{s}@step6104`）。
- **执行步骤**：先做前缀一致性/续训漂移测试（统计等价口径，ENG-02）；按 E 臂配置续训（**ext_wd=0**、lr=min_lr 恒定、数据游标连续）；**必须确认 ENG-01 修复生效**（resume 后 wd 覆写为 0 并断言）；可选 D/R 按 `run_list.csv`（R 仍 optional；当前 `--wrap` 不支持 2e8 周期，若升级需改脚本）。
- **输出**：`runs/g4/E/*` 检查点、漂移报告、G4 记录。
- **验收标准**：E 臂 D_WD 增量 = 0（Σλη 记录）；`ckpt` 中 optimizer wd 为 0；前缀一致性/漂移量化通过；D 臂若跑，D_WD 与目标偏差 <2%。
- **Gate 通过条件**：以上全部 + 报告明确 E 臂「能回答/不能回答」边界（2.5 §5.4/2.6）。
- **失败处理**：前缀不一致 → 记录漂移、改统计等价口径；仍不通过 → 技术失败，不得以 E 差值作机制证据。

## G5 — Channel B 两阶段交叉（H6，**复现/诊断**，非主确认性）

- **目标**：H6 复现：pre-WD × post-WD × E1 的交互（2.6 中为 replication family 之一）。
- **输入**：T_norm 检查点（pre ∈ {0.01,0.1,1.0}）；post ∈ {0,0.01,0.1}；`exp_matrix.csv` B 行（共享 lr*，1 个 LR）。
- **执行步骤**：复用 A 的 3 格（post=0.01）；跑新增 6 格×5 seed；按 §8 H6 模型（log-pre 线性 × post_cat 的 2 df 联合交互）。
- **输出**：B 格 E1 表、H6 检验、复现报告。
- **验收标准**：9 格×5 seed 齐全；只用共享 lr*；H6 仅在 replication family 内做 Holm（不与 H7 混合）。
- **Gate 通过条件**：以上全部 + 结论按「复现/诊断」措辞。
- **失败处理**：H6 不成立 → 按 2.6 §3「复现未检出」表述；不得与 H7 合并解释。

## G6 — 统计分析与报告

- **目标**：按预注册完成 H7（主）+ H2–H6（复现）+ V（次要）+ H5/E3（诊断），输出报告。
- **输入**：G3/G4/G5 结果；冻结的 `preregistration.json`；`scripts/survival_analysis.py`。
- **执行步骤**：H7：5 个 seed 配对差（E−A-0.1），单侧精确符号翻转置换（2^5=32），E1 主；E2 配对次；H2：ΔRMST 单侧；H3：poly(logWD,2) 二次<0；H4：poly(logWD,2) 二次>0 + 顶点在范围内 + 端点-顶点≥SESOI；H6：2 df；V 见 2.5 §10；H5/E3 诊断；多重性：H7 单独 family（单检验），{H2,H3,H4,H6} 单独 Holm 并标复现；E2 用 KM→RMST + seed 配对 bootstrap。
- **输出**：分析代码（带 hash）、结果表、图、报告（含全部非显著/相反结果）。
- **验收标准**：与预注册一致；效应量+95% CI+每格 mean±SD+n+删失比例+预算；只报全量 seed；披露 seed0 复用与 residual 重叠。
- **Gate 通过条件**：预注册对照检查通过；逐条「支持/未支持/证伪」。
- **失败处理**：与预注册不一致 → 停止并按版本规则处理。

## G7 — 探索性研究与更大规模验证

- **目标**：锚定（α 3 档）、DPO、机制深化、50M 缩版复现（仅当 G6 出现可复制效应后）。
- **输入**：G6 结果；扩展预算。
- **执行步骤**：锚定（α 3 档；`anchor_alpha_levels` 待 G7 校准）、DPO（SFT→DPO 两臂）、50M 缩版（3 WD×3 seed×T_norm only）。
- **输出**：探索报告（明确标注 exploratory，不进确认性结论）。
- **验收标准**：探索项单独成章；预算记账。
- **Gate 通过条件**：仅当 G6 出现可复制效应 + 用户批准后进入。
- **失败处理**：若 G6 无效应 → 不进入 G7。
