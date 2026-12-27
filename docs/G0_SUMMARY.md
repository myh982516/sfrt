# G0 阶段总结：数据规格冻结（SFRT 2.5）

| 字段 | 值 |
|---|---|
| 阶段 | **G0 — 数据规格（D.4/§5.2）** |
| 日期 | 2026-12-25 |
| 状态 | **通过（可进入 G1）** |
| 负责人 | Lead（自主执行，用户授权 "不影响总体方案的问题自行解决"） |
| 依据 | `sfrt2.5.md` §5.2/§5.5、`data_spec_template.md`、D-013、D-015 |
| 关联 | `data_spec.md`（v1.0 冻结）、`data/tok/stats.json`、`data/tok/decontam_report.json`、`scripts/*` |

## 1. 做了什么

1. **下载**（`scripts/download_data.ps1`，hf-mirror）：FineWeb `000_00000.parquet` 2.05GB；WikiText-103 train×2/validation/test；codeparrot-clean-valid（133MB gz，代码 OOD，替代 gated 的 the-stack-smol）；Alpaca/Dolly-15k/OASST1。
2. **Tokenizer**：tokenizers 1.0.1 无训练 API → 改用 **sentencepiece 0.2.3 训练 byte-level BPE，vocab 8192**，在 FineWeb 前 2.02 亿字符上训练（4.2s）；特殊 token：unk=0、bos=1、eos=2（文档间用 eos 分隔）。`data/tokenizer/spm.model` sha=`e7433fba04e5f8d1…`。
3. **分词**（`scripts/tokenize_data.py`，16 进程 sentencepiece）：产出 uint16 memmap + 每集文档边界 `*.docs.npy`；FineWeb 单 shard 够 8×10^8 + 15M tokens（未换 shard）。整轮 ~2 分钟。
4. **去污染**（`scripts/decontam.py`）：token 级 13-gram 多项式哈希，`pretrain` × 各评测集扫描 → 命中后整文档剔除。**2,219,470 命中位置 / 314,887 唯一 hash**；删除 val 2165、test 2212、retention 2277、ood_code 357、new_task 4897、new_task_eval 74、sft 9929 篇文档。剔除后 train→eval 13-gram = **0**（按构造）。
5. **记忆探针**（`scripts/make_memory_probe.py`）：从 `pretrain` 抽 1024 篇（ctx 128 + suf 32）、从 `test` 抽 1024 篇对照 → `data/tok/mem_probe.npz`。
6. **冻结**：`data_spec.md` v1.0（含实际 token/文档数、SHA、末批规则、局限）；`stats.json`；`decontam_report.json`。

## 2. 最终数据（去污染后）

| 集 | tokens | docs | 备注 |
|---|---:|---:|---|
| pretrain | 800,000,000 | 947,637 | T_norm 用前 2e8 |
| val | 2,467,678 | 3,760 | 原目标 5M |
| test | 2,476,486 | 3,784 | 原目标 5M |
| retention | 2,462,647 | 3,850 | 原目标 5M |
| ood_code | 331,486 | 163 | 原目标 2M；**E1 主终点集合偏小** |
| sft | 15,823,797 | 100,353 | 预算 20M → 重复率 ~1.26 epoch（记录） |
| new_task | 18,896,667 | 147,765 | 预算 20M → 重复率 ~1.06 epoch（记录） |
| new_task_eval | 308,343 | 2,387 | E2 eval |

## 3. 自检结论 / 与 2.5 的偏差（均记录、不影响总体方案）

- **tokenizer 由 HF tokenizers 改为 sentencepiece**：本机 tokenizers 1.0.1 无 `trainers` 模块；spm BPE 8192 + byte_fallback 满足 §5.2。
- **OOD 由 the-stack-smol 改为 codeparrot-clean-valid**：前者 gated=auto（403）。
- **去污染后数据集缩水**：val/test/retention ~2.47M（原 5M）、ood 331k（原 2M）、sft 15.8M / new_task 18.9M（原 20M）。**决定**：接受，不再扩展数据（时间/网络约束），在 `data_spec.md` 标注；SFT/new_task 以 `--wrap` 达到 20M 预算并记录重复率。
- **eval 集之间 13-gram 小量残留**（如 new_task vs new_task_eval 4008、retention vs test 2405、new_task vs sft 2451、ood vs sft 565）：**D-015 决定不再剔除**（否则集合过小）；已写局限。**特别**：ood_code 与 sft 的 565 hash 重合位于 E1 的 SFT→OOD 路径，报告时须说明。
- `train_lm.py` 补了 **wrap 模式**（SFT 20M 预算）与 **跳过全 pad micro-batch**（末批）；末批按 ceil 步数：T_norm 6104 步（剩 16,896 tok）、T_ext 24415 步（剩 2,064 tok）。
- 去污染脚本第一次运行在 Windows 写 memmap 已映射文件时报 `OSError 22` → 已改为先 copy 到数组、`os.replace`；**当时未写入任何数据，无损失**。第二次运行因最后一行 `if hit_vals`（numpy 数组）报错，但**全部剔除与 pairwise 统计已完成**，报告已按日志手工落盘。
- 训练用 **torch 2.6.0+cu124**（py3.13 wheel，2415MB；下载：单连接 & 阿里云镜像均 ~0.4MB/s，改 8 段并行后 ~2-3 分钟/段完成）。**2× RTX 2080 Ti** 环境不变。

## 4. 环境与耗时

- 机器：Ryzen 9 5950X（16C/32T）、31.9GB RAM、110GB 空闲盘；**2× RTX 2080 Ti 22GB**。
- G0 实际：下载 ~2h（多数时间在等网络）、tokenizer 4s、分词 ~2min、去污染扫描 ~20min×2（第一次崩）、统计/探针 ~2min。

## 5. 下一步（G1 预实验）

1. 安装 torch（下完 8 段后 `pip install 本地 wheel`，验证 `torch.cuda.is_available()` 与 2080Ti 名称）；装 sympy/networkx/jinja2/setuptools（已装）。
2. 冒烟测试：10M 模型（6 层/8 头/320/853，RoPE/RMSNorm/SwiGLU，tied embed，9,996,480 参数含 final norm）、512 seq、32768 tokens/步、fp16 AMP+GradScaler、AdamW(0.9/0.95, eps 1e-8, WD ndim≥2)、grad clip 1.0、WSD 调度（s_norm=6104）。
3. **LR sweep 3 短跑**（20M tokens 各，wd=0.1，seed 0）→ η_peak。
4. **H1a**：seed 0、5 个 WD 水平跑到 T_ext（24415 步），取 T_norm（6104）的 ‖θ‖₂ 做精确置换 p+相对极差≥5% 门；同时产出 seed0 的 10 个检查点（5 WD × 2 progress）供校准。
5. **seed SD**：mid WD 的 seed 1–4 到 T_norm（6104 步）。
6. **校准**：E1（10 检查点×3 LR，sft 611 步→ood loss）定 lr* 与 SESOI 分母；E2（同检查点×3 LR，new_task 611 步，每 12 步 eval）定 L* 与 SESOI。
7. G1 通过后 → G2 正式 A 臂（25 run）+ G3。

> 用户要求："每个阶段结束后写 md 简要总结" —— 本文件为 G0 总结；G1 结束写 `G1_SUMMARY.md`。
