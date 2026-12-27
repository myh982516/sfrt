# SFRT 2.5 G0 数据规格（`data_spec.md`）

| 字段 | 值 |
|---|---|
| 版本 | 1.0（G0 冻结版） |
| 日期 | 2026-12-25 |
| 状态 | 已冻结（待 G0 复核：Lead 自查通过） |
| 负责人 | Lead |
| 依据 | `sfrt2.5.md` §5.2/§5.5、`data_spec_template.md`；DECISIONS D-013/D-015 |
| 关联 | `scripts/*`, `data/tok/stats.json`, `data/tok/decontam_report.json` |

## 0. 元信息

| 字段 | 值 |
|---|---|
| 语料来源 | **FineWeb** `sample/10BT` shard `000_00000.parquet`（HuggingFaceFW/fineweb，ODC-By 1.0；处理管线 `huggingface/datatrove`）；README: 10BT sample |
| tokenizer | **SentencePiece BPE**，`vocab_size=8192`，`byte_fallback=True`，`character_coverage=1.0`；由 `scripts/train_tokenizer_spm.py` 在 FineWeb shard 前 202,315,730 字符上训练（`data/tokenizer/spm.model`，meta `spm_meta.json`） |
| 特殊 token | unk=0, bos=1, **eos=2**, pad 未登记（-1）；文档之间以 **eos=2** 分隔；训练 loss 用 `-100` 忽略填充位置 |
| 训练集切分 | FineWeb shard 按文档顺序的 token 流：`pretrain` 取前 8×10^8 tokens；其后为 `val`(5M 目标)、`test`(5M)、`retention`(5M)，均按文档边界切分、逐文档记录边界（`*.docs.npy`） |
| 许可备注 | FineWeb ODC-By 1.0；codeparrot-clean-valid（The Stack 衍生，受 The Stack 访问/opt-out 条款）；WikiText-103 CC-BY-SA 3.0；Alpaca CC-BY-NC 4.0；Dolly-15k CC-BY-SA 3.0；OASST1 Apache-2.0 |

> 说明：由于 tokenizers 1.0.1（本机版本）无训练 API，tokenizer 用 sentencepiece 0.2.3 训练；与 2.5 §5.2 的 "BPE 8192" 等价（byte-level fallback 覆盖全部字节，无 OOV）。语义 token 的 id 约定见 `spm_meta.json`。

## 1. 数据集（最终，含 decontam 之后；7 套 + 2 个附属）

| # | 数据集 | 用途 | 来源 | tokens | docs | 文件 | SHA256 (前 16) |
|---|---|---|---|---|---|---|---|
| 1 | `pretrain` | 预训练（T_norm 取前 2×10^8；T_ext 取 8×10^8） | FineWeb 000 | 800,000,000 | 947,637 | `data/tok/pretrain.bin` | `7004b9a4f6afa27f` |
| 2 | `val` | 预训练验证（选模；eval 用前 100k tokens） | FineWeb 000 之后 | 2,467,678 | 3,760 | `data/tok/val.bin` | `4129a7032106c15c` |
| 3 | `test` | 预训练最终测试 | FineWeb 000 之后 | 2,476,486 | 3,784 | `data/tok/test.bin` | `8fd5449e56ff9bd4` |
| 4 | `retention` | 知识保留测试集（同分布） | FineWeb 000 之后 | 2,462,647 | 3,850 | `data/tok/retention.bin` | `cdfeead79ef7bd34` |
| 5 | `ood_code` | **E1 主终点 OOD 评估（代码域）** | codeparrot-clean-valid（python） | 331,486 | 163 | `data/tok/ood_code.bin` | `9f09554a80c8a078` |
| 6 | `sft` | Channel A/B 统一 SFT（预算 20M） | Alpaca + Dolly-15k + OASST1 | 15,823,797 | 100,353 | `data/tok/sft.bin` | `a5453b53100df103` |
| 7 | `new_task` | **E2 微调集（train）** | WikiText-103 train | 18,896,667 | 147,765 | `data/tok/new_task.bin` | `65f0614debeff84b` |
| 附1 | `new_task_eval` | **E2 评估集（eval）** | WikiText-103 validation | 308,343 | 2,387 | `data/tok/new_task_eval.bin` | `d9eb25a05618b3d1` |
| 附2 | `mem_probe` | H1b/M4 记忆探针（1024 train + 1024 control；ctx 128, suf 32） | `pretrain` / `test` 文档 | — | 2048 probes | `data/tok/mem_probe.npz` | — |

其他 SHA 见 `data/tok/stats.json`；tokenizer：`spm.model` = `e7433fba04e5f8d1…`, `spm.vocab` = `33d4d4338ccd12d2…`。

**注**：
- val/test/retention/ood/sft/new_task 的数字是 **13-gram 去污染剔除之后** 的值；去污染前目标为 5M/5M/5M/2M/20M/20M。被剔文档数见 `data/tok/decontam_report.json`。
- 故 `sft` 15.82M tokens 与 `new_task` 18.90M tokens **小于 20M 预算**：训练时按预算 20M tokens 走（`train_lm.py --wrap`），重复率分别约 1.26 / 1.06 epoch，记录在训练日志与报告中。
- `ood_code` 去污染后仅 331,486 tokens（163 文件）——E1 的 OOD loss 在此集合上计算；评审时须注明其规模。

## 2. 隔离与污染检查（`scripts/decontam.py`）

**规则**：13-gram（token 级）命中即污染；对每个评测集与 `pretrain` 的 13-gram 命中，按文档边界做**整文档剔除**，然后重建 `.bin` / `.docs.npy`。

**结果**（详见 `data/tok/decontam_report.json`）：
- `pretrain` × eval 集的 13-gram 命中：**2,219,470 个位置 / 314,887 个唯一 hash**；剔除文档：val 2165、test 2212、retention 2277、ood_code 357、new_task 4897、new_task_eval 74、sft 9929。
- 剔除后 `pretrain` 与每个 eval 集的 13-gram 命中 = **0**（按构造：所有命中 hash 的文档均已删）。
- **评测集之间的 13-gram 仍有小量重合**（例如 new_task vs new_task_eval 4008 hashes、retention vs test 2405、new_task vs sft 2451、ood vs sft 565；其余 <60）。来源为网页/Wikipedia 样板文本。**Lead 决定（D-015）**：不再为此剔除（否则集合会严重缩水）；记录并作为局限在报告中声明（`data/tok/decontam_report.json` 有完整表）。**注意**：`ood_code` 与 `sft` 的 565 个 hash 重合在 E1 的 SFT→OOD 评估路径上，评审时须说明。
- 记忆探针使用 `pretrain`/`test` 文档（去污染后），未与 eval 集交叉。

## 3. 数据顺序与批次边界（冻结）

- 顺序：各 `.bin` 为固定顺序（token 流）；seed 只控制模型初始化与优化器随机性；数据顺序对所有 arm 相同（`train_lm.py` 顺序读）。
- 步数：T_norm=6104 步、T_ext=24415 步（batch 32,768 tokens/步 = 64×512）。**审计后更正**：T_norm 的 6104 步为满批（6104×32768 = 200,015,872 tokens；名义 2e8 = 200,000,000，超出 15,872）；T_ext 的最后一步为部分批（8e8 % 32768 = **2,048** tokens）；`train_lm.py` 对部分批做 pad（id 0）+ loss `-100` 掩码，且跳过全 pad 的 micro-batch。T_norm 未设 2e8 边界，名义「前 2e8」按 batch 对齐。
- 数据游标：`.docs.npy` 为累计边界；训练日志记录 `pos`；checkpoint 存 `pos`、`step`、模型/优化器/scaler/rng（full state 仅 T_norm 与 T_ext 必须）。
- 预处理/训练端：`train_lm.py`（--wrap 用于 SFT/new_task 的 20M 预算）。

## 4. 冻结 / 已完成事项

- [x] 七套 + 2 附属集的 token/文档/SHA（`stats.json`）
- [x] tokenizer 训练与 SHA
- [x] 13-gram 去污染（train→eval 命中 0；eval 间小量残留记录）
- [x] 记忆探针（`mem_probe.npz`）
- [x] 数据顺序/末批规则
- [x] 六/七套口径：按 **7 项**（pretrain, val, test, retention, ood, sft, new_task）+ new_task_eval + mem_probe

## 5. 局限（保留）

- 13-gram token 级规则令 val/test/retention/ood/sft/new_task 均有缩水；尤其 `ood_code` 仅 33 万 tokens，E1 精度有限。
- 评测集之间的 13-gram 小量重合未消除（D-015）。
- 未做 tokenizer 与 OOD（代码）token 覆盖率的专门评估；`byte_fallback` 使 OOV=0，但代码 token 分布与预训练差异大。
- 未做 `val/test/retention` 的 doc-id 级去重（仅 token 流切分 + 13-gram 剔除）。

---

**G0 结论**：数据规格已冻结；train→eval 13-gram 污染 0；集合/边界/SHA/探针齐备；本文件与 `data/tok/stats.json` 构成 G0 交付。可以进入 G1 预实验（LR sweep → H1a seed0 → 校准块）。
