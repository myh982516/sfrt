# SFRT 2.5 新颖性审查报告（Independent Reviewer）

| 字段 | 值 |
|---|---|
| 版本 / 日期 | 1.0 / 2026-12-25 |
| 状态 | 完成（只读审查；不改设计） |
| 负责人 | Independent Reviewer（indep-reviewer）；Lead 落盘并抽检 |
| 依据 | 用户指令「让团队中的 Independent Reviewer 做一次 SFRT 新颖性审查：逐项对照已有论文，判断哪些是已知结论、哪些是增量贡献、哪些仍然存在真正的研究空白」；task-5 |
| 关联 | `sfrt2.5.md`、`DECISIONS.md`（D-007–D-013）、2.5 附录 B；Lead 抽检：N1/N2/N3/N6 经 web_search 可查（arXiv/DBLP 摘要一致） |

> **Lead 说明**：本报告由 Independent Reviewer 独立完成（未修改任何文件）；Lead 仅以 web_search 抽检了其中 4 篇新文献的存在性与摘要措辞，其余引用状态以报告中的 `[已核]/[部分]/[未核]` 标注为准。报告中的「建议」若涉及改主问题/假设，属设计级变更，需用户批准（2.6），不在本次执行。

---

## 1. 范围与依据

- 已读：`sfrt/sfrt2.5.md`（§0–§12、附录 A–F）、`DECISIONS.md`（D-007–D-013）、2.5 附录 B 文献表、`data_spec.md`（G0 现状）。
- 检索方法：web_search / web_fetch 核对原论文摘要/HTML，并主动检索 weight decay × plasticity、overtraining、checkpoint selection、post-training/fine-tuning weight decay、continual/extended pretraining、WD scaling laws、cooldown/WSD、hyperparameter transfer 等。
- 引用标记：`[已核]`=抓到摘要/正文并核对结论；`[部分]`=抓到结构化摘要/检索片段；`[未核]`=仅题录。

### 1.1 关键新增文献（本轮检索）

| 编号 | 文献 | 链接 | 核验 |
|---|---|---|---|
| S1 | Springer et al. 2025, Overtrained LMs Are Harder to Fine-Tune, ICML 2025 | [arXiv:2503.19206](https://arxiv.org/abs/2503.19206) | 已核 |
| S2 | Han et al. 2026, Weight Decay Improves Language Model Plasticity, ICML 2026 | [arXiv:2602.11137](https://arxiv.org/abs/2602.11137) | 已核/部分（v2 §E.2 数值待回原文） |
| S3 | Kim et al. 2026, Pre-training under infinite compute, ICLR 2026 | [arXiv:2509.14786](https://arxiv.org/abs/2509.14786) | 已核 |
| S4 | Dohare et al. 2024, Loss of plasticity in deep continual learning, Nature | [DOI](https://doi.org/10.1038/s41586-024-07711-7) | 已核 |
| S5 | Tirumala et al. 2022, Memorization Without Overfitting | [arXiv:2205.10770](https://arxiv.org/abs/2205.10770) | 已核 |
| S6 | Nakkiran et al. 2020, Deep Double Descent | [arXiv:1912.02292](https://arxiv.org/abs/1912.02292) | 未核 |
| S7 | Chang et al. 2024, How Do LLMs Acquire Factual Knowledge | NeurIPS 2024 | 部分（DOI 未核） |
| N1 | Hernandez-Garcia et al. 2026, Can Scale Save Us From Plasticity Loss in LLMs? | [arXiv:2606.24752](https://arxiv.org/abs/2606.24752) | 已核（Lead 抽检可查） |
| N2 | Rofin et al. 2026, (How) Learning Rates Regulate Catastrophic Overtraining | [arXiv:2604.13627](https://arxiv.org/abs/2604.13627) | 已核（Lead 抽检可查） |
| N3 | Maskey et al. 2026, Good Pretraining, Bad SFT: Checkpoint Quality Across the Training Stack | [arXiv:2609.08966](https://arxiv.org/abs/2609.08966) | 已核（Lead 抽检可查） |
| N4 | Bergsma et al. 2025, Power Lines: scaling laws for weight decay and batch size | NeurIPS 2025 | 已核 |
| N5 | Wang & Aitchison 2024/2025, How to set AdamW's weight decay as you scale | [arXiv:2405.13698](https://arxiv.org/abs/2405.13698) | 已核 |
| N6 | Bergsma et al. 2025, Straight to Zero | [arXiv:2502.15938](https://arxiv.org/abs/2502.15938) | 已核 |
| N7 | D'Angelo et al. 2023, Why Do We Need Weight Decay in Modern Deep Learning? | [arXiv:2310.04415](https://arxiv.org/abs/2310.04415) | 已核 |
| N8 | Dremov et al. 2025, Training Dynamics of the Cooldown Stage in WSD | [arXiv:2508.01483](https://arxiv.org/abs/2508.01483) | 已核 |
| N13 | Shen et al. 2022, Staged Training for Transformer LMs | [arXiv:2203.06211](https://arxiv.org/abs/2203.06211) | 未读全文（术语冲突） |

## 2. 逐项对照表

| 对象 | 已有文献结论 | SFRT 2.5 的增量 | 判定 |
|---|---|---|---|
| **整体 SFRT 框架** | Han 2026：0.5B–4B，20/140 TPP 最优 WD ≈1.0/0.3，v2 §E.2 联合变化 fine-tuning WD/LR/batch（216 个 OLMo-2-1B-20x）；Wang & Aitchison：最优 WD 随 D 降、随 N 升；Power Lines：τ=B/(ηλD) 幂律；Straight to Zero：WD 只在 LR decay 下有益；D'Angelo：WD 不是显式正则化而是优化动力学；WSM/Model Merging：decay-free 替代；Good Pretraining：跨阶段排名反转 | 10M、3×3 pre×post、5 WD×5 seed、T_norm/T_ext 嵌套、E/D/R 控制臂、正式预注册 | **已知/可能已被覆盖**；"SFRT" 不是新原理；只有延长段 WD（E 臂）是空白 |
| **H1a** WD→范数 | Han §F.3：WD 降范数（未 decay 的 input layer 例外）；Dohare：范数/大小是塑性相关量；Zyphra：平均参数幅度与塑性损失不一致 | 10M、5 水平、G1 精确置换门 | **已知（非新颖）**；只是 gate |
| **H1b** WD→记忆探针 | Tirumala：记忆可先于过拟合；Han §5.3：WD↑→train-val gap↓ | 10M/20 TPP 记忆探针 | **已知/复现** |
| **H2** 延长→适应效率↓ | Zyphra：5M–314M 在 continual 与 stationary 多语言训练中均出现塑性损失，5M/12M 约 40B tokens（第一个 cycle 后）出现；Springer：1B/2.3T→3T；Han：20→140 TPP；Rofin：LR decay→sharpness→SFT 遗忘 | 10M、0.2B→0.8B tokens、E2 tokens-to-target（右删失 RMST） | **已知现象；当前尺度大概率检不到**：0.8B 比 Zyphra 的 ~40B 短约 50×，比 Springer 3T 短约 3750× |
| **H3** WD 调节延长 | Han：20/140 TPP 最优 WD 1.0/0.3；Wang/Power Lines：最优 WD 随 D/N 变化；Straight to Zero：constant LR 下 WD 无益 | 5 水平×80 TPP 的 E2（适应速度） | **已知延伸/复现**（H2 若空 H3 无对象） |
| **H4** WD 与 OOD 倒 U | Han：20 TPP 最优 1.0、140 TPP 最优 0.3，下游呈 U 形；Wang/Power Lines：最优 WD 随 D 降；Good Pretraining：更 sharp checkpoint 在 SFT 后更差 | 10M、80 TPP、5 水平、code OOD loss | **已知/复现** |
| **H5/E3** 选模排序分离（已降诊断） | Good Pretraining：30B MoE，Cooldown 预训练最好、SFT 后 Constant 反超（预训练分数不预测下游）；Select Before Use ACL 2026；Han Finding 2 | 10M、10 格、LOSO regret 诊断 | **已知/已被覆盖**（2.5 降级正确） |
| **H6** pre×post 交互 | **Han 2026 v2 §E.2**：216 个 OLMo-2-1B-20x、4 个 pre-WD，联合变化 fine-tuning WD/LR/batch；结论「更高 pre-WD 在所有 fine-tuning 设置下提高性能」；§E.1 pre-WD × pretraining LR 扫描 | 10M 的 3×3；正式 2 df 交互检验 | **可能已被覆盖**（主效应/联合扫描）；只有 pre=0.01 的弱端角落与正式交互检验可能是小增量 |
| **V** 分阶段 vs 单一选模 | Good Pretraining / Select Before Use：选模应计入后续训练、最小 val loss 不是好选择；Han E.2：post-WD 调整不改变 pre-WD 主效应；Power Lines/Wang：HP scaling | LOSO S(3 格) vs F(9 格) 的 E1 差；"同预训练算力" | **实践指标/小增量**；F 比 S 多 3× SFT 格，"同总 FLOPs" 不严格成立 |
| **E 臂** 延长段 λ=0 | Straight to Zero：WD 只在 LR decay 下有益；Cooldown 2025：cooldown 阶段 AdamW 超参（含 WD）显著；Han：pre-WD 常数；WSM/Model Merging：decay-free | **prefix-identical** 的延长段 λ=0 vs 0.1 因果分解；D 剂量匹配、R 重复数据 | **未知空白（小）**：现有文献无直接对应；但 Straight to Zero 已给"constant LR 下 WD 无益"的预期，属对已知原理的因果检验，而非新原理 |
| **D 臂** 剂量匹配 | Wang & Aitchison：ηλ/EMA timescale；Power Lines：τ=B/(ηλD) | λ_match=0.0759 | **已知/方法控制**（非贡献） |
| **R 臂** 重复数据 | Kim：固定数据多 epoch 最终过拟合、最优 WD≈30×；Springer；Zyphra | 固定 2e8 数据 4 epoch、3 WD | **已知/可选控制**（非确认性） |
| **5 WD 水平** | Han 用 0.1/0.3/1.0；Power Lines/Wang scaling；AlphaDecay module-wise | 0.01/0.03/0.1/0.3/1.0、10M、5 seed | **方法细节**；0.01/0.03 弱端是 Han 未覆盖的角落 |
| **5 seeds/预注册/盲审/Holm** | 标准统计严谨性；Han n≤10 自述 correlational；Good Pretraining 单模型 pipeline | 5 WD×5 seed、精确置换、盲审 5→8、Holm 4、SESOI | **非新颖（rigor）**；可作可信度卖点，非主贡献 |
| **10M 规模** | Zyphra 5M–314M；Han 0.5B–4B；Springer 1B–7B | 10M 为确认性固定规模 | **非新颖/限制**；不能写 "LLM 级结论" |
| **T_norm=20 / T_ext=80 TPP** | Han 20/140 TPP；Power Lines D/N scaling；Straight to Zero 80/200 TPP；Springer 3T tokens | 10M 的 20→80 TPP (0.2B→0.8B tokens) | **已知/复现**；"80 TPP" 与 "0.8B tokens" 需并列，否则误导 |
| **tokens-to-target / 右删失 RMST** | Zyphra 用 5B probe 的 validation-loss AUC；tokens-to-target 在 scaling 常见；RMST 标准 | E2 用 WikiText 20M 的 tokens-to-target、RMST、L* | **方法细节**；起始 loss 混杂；不能写"可塑性↓" |
| **学习率包络** | Han 多 LR 扫描；envelope 是乐观 oracle | 3 LR per-point 包络 | **非新颖** |
| **D_WD/D*_WD；AdamW decoupled** | Wang & Aitchison：ηλ/EMA timescale；Power Lines：τ；Correction of Decoupled WD 2025 | 记录 D_WD、D*_WD | **已知/可能不准确**："decoupled"≠与 LR/范数无关 |
| **M1** 有效步长/范数 | Dohare；Han §F.3；Zyphra（幅度与塑性不一致）；D'Angelo | 10M/80 TPP ‖θ‖、‖Δθ‖/‖θ‖ | **已知机制/复现** |
| **M2** 表示塌缩 | Zyphra dormant units/attention head collapse；Han attention rank/线性可分；Dohare | effective rank、dead-unit、方差 | **已知机制/复现** |
| **M3** sharpness | Rofin：LR decay→sharpness→SFT 遗忘；Good Pretraining：sharp checkpoint 在 SFT 后差；Neural Thickets：solution density | 固定相对扰动 5 方向 sharpness | **已知效果/复现**；T_norm 是 LR-decay 端点、T_ext 是 constant min-LR 续训 → schedule 混淆 |
| **M4** 记忆-泛化解离 | Tirumala；Chang；Han §5.3 train-val gap↓；D'Angelo | memorization probe | **已知/复现**；10M 单 epoch 可能地板 |
| **"staged training"/术语** | Shen 2022 的 staged training 是模型增长；two-stage/dynamic WD 是实践 | SFRT 名字 | **非新颖/术语风险** |

## 3. 总体新颖性判断

### 3.1 一句话

**SFRT 2.5 不是新框架、也不是全新的科学问题：它是一个 10M 规模、预注册的「已知 WD×进度/两阶段效应」复现，加上一个真正狭窄的新问题（延长段 WD 时序，E 臂）和一个次要选模指标（V）。** 若按当前 2.5 的「两阶段协同（H6）+ 倒 U（H4）+ 选择性（H5/E3）+ 机制（M1–M4）」来写，主要结论均被 2024–2026 工作覆盖（Han 2026 最关键），且 0.8B tokens 的低尺度会使 H2/H3 很可能为零结果。

### 3.2 最可辩护的 3 个贡献

1. **E 臂：prefix-identical 的"延长段 WD"因果分解（配 D 剂量匹配、R 重复数据）** —— 唯一明确不在现有文献直接对应的工作。建议上升为主问题（"Does weight decay during extended pretraining matter?"），预注册方向（Straight to Zero 提示 constant-min-LR 段 λ=0 可能更好）、终点（E1/E2，起始 loss 校正）、SESOI。
2. **10M 规模的 5 水平 × 5 seed × 预注册复现/稳健性证据** —— 价值在"可复现的负/小效应边界"，不是新发现；须标注为 replication/negative。
3. **V / E2-RMST 作为决策/测量工具** —— 实践/测量贡献，不是现象；V 有「F 比 S 多 3× SFT 格」的混杂，不能支持"同总 FLOPs 的分阶段价值"。

> 若 H6 在 pre=0.01 弱端出现「低 pre-WD 从更高 post-WD 获益更多」的**方向性**交互，可能是第二个小增量；但 2.5 的 H6 是「2 df 任意交互」，且 Han E.2 的 4 个 pre-WD 是否含 0.01 待核。

### 3.3 最小可发表单元

- 现实：**workshop/short paper**：*"Does weight decay during extended pretraining matter? A pre-registered 10M causal decomposition"* — E 臂主、D/R 控制、H1a/H3/H4 复现、H2 短 horizon 零结果、V 次要。
- 若坚持主会：当前 2.5 不够；需（a）把主问题换成 E 臂/低-WD 交互，或（b）规模提到 0.5B+，或（c）给出与 Han/Zyphra 不同的尺度边界/机制结论。
- 若全部不支持：只能写预注册负结果/尺度边界；不要用"10M 太小所以不显著"回避，应把「0.8B 远低于 onset」作为可引用的边界结果。

### 3.4 被 scoop 风险

| 风险 | 工作 | 覆盖内容 |
|---|---|---|
| 最高 | **Han 2026 v2** | H3/H4、H5/E3 的 val loss≠下游、H6 的 pre×post 联合扫描、H1a、M1/M2/M4、fine-tuning WD 稳健性 |
| 高 | **Zyphra 2026（N1）** | H2 的 extended→塑性损失（5M–314M，stationary+continual）、adaptation efficiency 的 AUC |
| 高 | **Good Pretraining（N3）** | H5/E3 的预训练分数不预测下游、跨阶段排名反转 |
| 高 | **Rofin 2026（N2）** | M3 sharpness→overtraining；LR decay 机制；H2 schedule 混淆 |
| 高 | **Power Lines / Wang & Aitchison** | 最优 WD 随 D/N 变化；D_WD/ηλ/EMA |
| 中高 | **Straight to Zero（N6）** | E 臂的「WD 只在 LR decay 下有益」预期 |
| 中 | **Select Before Use 2026 / Good Pretraining** | H5/E3 选模；V 的选模部分 |
| 中 | **WSM / Model Merging / Cooldown** | decay-free 替代；T_norm 的 cooldown 端点、schedule 混淆 |

### 3.5 建议弱化/不作主张

- 不要把「SFRT 框架」「两阶段正则化协同」「staged training」当新原理；H6 与 Han E.2 重叠；"staged training" 是 2022 模型增长术语。
- 不要把 H2/H3/H4 写成「新发现」；写成 10M 复现/边界；H2 零结果写成「短 horizon 边界」。
- 不要把 H5/E3 当确认性；2.5 已降级，保持；Good Pretraining 已覆盖。
- 不要把 V 当主标题；F 比 S 多 3× SFT 格，"同总 FLOPs" 口径不成立。
- 不要把 M1–M4 当新机制；作为探索性诊断可以。
- 不要把 10M/80 TPP 当贡献；写「限制」，"80 TPP" 与 "0.8B tokens" 并列。
- 不要把 D_WD/D*_WD、AdamW decoupled 当新概念；「decoupled」≠与 LR/范数无关。
- 不要把预注册/5 seeds/Holm/盲审当科学新颖性（rigor 卖点）。
- 不要把「WD 作用范围含 embedding」与 Han/Springer 的 input-layer 不 decay 混为一谈（干预定义不同）。
- 不要把 E2 的 tokens-to-target 写成「可塑性」；写「固定预算下的适应速度」。

### 3.6 真正的空白（按当前证据）

1. **延长/续训阶段的 WD 时序**（E 臂）：相同前缀、相同总 tokens 下延长段 WD 的因果效应——最干净的空白。
2. **低 pre-WD（0.01）角落的 post-WD 补偿**（H6 方向性版本）：若 Han E.2 未覆盖 0.01。
3. **短 horizon（0.8B tokens）的适应速度边界**：对 literature 的 scope 约束（非新现象）。
4. **V 在严格总 FLOPs（含 SFT 搜索）下的价值**：实践问题，不是科学空白。
5. **WD schedule 的一般理论**：现有 Power Lines/Wang 是常数 λ，Straight to Zero 是 WD×LR decay；分段/动态 WD 最优调度仍开放。

## 4. 不确定/无法核实项

- Han 2026 v2 §E.2 的 4 个 pre-WD 具体值、fine-tuning WD 网格、是否正式报告交互——需读 v2 原文/附录表；若含 0.01，H6 的「弱端角落」也可能被覆盖。
- Han 20/140 TPP 的最优 1.0/0.3 来自 v1；v2 的 E.2 用 WSD/OLMo-2，与 SFRT 的 WSD 10M 不完全同协议。
- Straight to Zero 的「WD 只在 LR decay 下有益」来自 PDF 检索片段，正文范围需回原文。
- Zyphra 的 onset ~40B（5M/12M）为量级推断；「stationary 27M 475B」已核。
- Good Pretraining 细节未读全文；其 solution density 被作者自述「descriptive, two tasks, no causation」。
- Select Before Use、Neural Thickets、WSM、Model Merging、Staged Training、Mid-Training Survey、AlphaDecay、Correction of Decoupled WD、Rethinking Hyperparameters 仅题录/引用，未读全文。
- SFRT 自身 10M 的 H1a/H2/H3/H4/H6 尚无结果；data_spec 仍 DRAFT；「0.8B 下 H2 空」是文献外推。
- 「SFRT 1.798e18」等预算数字本轮未重算；数据/清单文件未读。

**一句话总结**：**SFRT 2.5 的新颖性不在「SFRT 框架」；唯一干净的空白是「延长段 WD 时序」（E 臂），其次可能是「低 pre-WD 角落的 post-WD 补偿」（H6 方向性）。若坚持当前 2.5 的 H6/H4/H5/M1–M4 主张，scoop 风险最高的是 Han 2026（ICML 2026，v2 §E.2 与 20/140 TPP）；H2 被 Zyphra 2026 覆盖；H5/E3 被 Good Pretraining 2026 覆盖。**
