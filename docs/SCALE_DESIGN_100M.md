# SFRT-100M Bridge — 设计与预注册（v1.0，2026-12-27）

| 字段 | 值 |
|---|---|
| 目的 | 检验 10M 的 H7 零结果（E vs A-0.1：延长段 wd=0 的因果效应）在 **100M 模型、同数据同 token 预算**下是否复现 |
| 平台 | ModelScope AMD MI300X（ROCm 7.2，torch 2.12，**bf16**，单 GPU） |
| 与 2.6.1 的关系 | **新规模、新预注册**（不改 `preregistration.json` 2.6.1；bf16/ROCm/100M 不与 10M 的 fp16/CUDA 结果混比） |
| 数据 | 与 10M 完全相同的 `pretrain.bin`（800M tokens）、同一 tokenizer `spm.model`（BPE 8192） |

## 1. 模型（100.68M 参数）
L=10, d=768, H=12, ff=3072, V=8192, tied embedding, RoPE, RMSNorm, SwiGLU, dropout 0, seq 512
（`nparams = 100,679,424`，由 `train_lm_rocm.py --layers 10 --d 768 --heads 12 --ff 3072` 实测确认）。

## 2. 训练配方
- 数据：`pretrain.bin` 800M tokens；batch **32768 tokens/步** = micro 16 × accum 4 × 512。
- 进度：**T_norm = 0.2B tokens = 6104 步**；**T_ext = 0.8B = 24415 步**（= 2→8 TPP；与 10M 的 20→80 TPP 用同一批 0.2B/0.8B 绝对 token）。
- 优化器：AdamW(β1=0.9, β2=0.95, eps 1e-8)，grad clip 1.0，WD 仅 ndim≥2 参数（含 embedding）；**bf16**，GradScaler disabled。
- 日程：WSD：warmup 2%（122 步）→ 稳定到 90%（5493）→ 余弦到 6104；**peak_lr=6e-4**；**min_lr=6e-5**；延长段恒定 6e-5。`--lr-norm-steps 6104`。
- **peak_lr 选择依据**（100M，611 步扫描，seed 0，wd=0.1，val 100k tokens）：
  | lr | val_loss@611 |
  |---:|---:|
  | 3e-4 | 4.72679 |
  | **6e-4** | **4.72131** |
  | 1.2e-3 | 4.77370 |
  | 2.4e-3 | 4.99881 |
  → 取 6e-4（最佳）。

## 3. 臂与种子
- **A-0.1**：wd=0.1 全程（step 0→24415），5 seeds（seed 0–4，决定初始化）。
- **E**：从 A-0.1 的 **T_norm 检查点（step 6104）** 以 `--resume` 续训到 24415，且 **`--wd 0`**（延长段 WD=0）；5 seeds，前缀与 A-0.1 相同（同数据同起点）。
- 共 10 个 run；A-0.1 每个 ~2.9h（24415×0.357s），E 每个 ~2.0h（18311 步）。

## 4. 主终点（新规模上的 H7 复刻）
- **E1_100M**：从 T_ext 检查点出发，在 `sft.bin` 上 611 步 SFT（batch 32768、warmup 13 步后恒定 lr、post_wd=0.01、lr 统一为 lr*），在 `ood_code.bin`（331,486 tokens）上算最终 val loss。
- **lr* 校准**（在 H7 检验前做，不用于筛选 E1）：对 seed0 的 A-0.1 T_ext 检查点，SFT lr ∈ {1e-4, 3e-4, 1e-3} 各 611 步，取 ood_code val_loss 最小者作为 lr*（记录）。
- **检验**：Δ_s = E1(E_s) − E1(A-0.1_s)，s=0..4；单侧精确 paired sign-flip permutation（2^5=32），预测方向 **E 更低**（与 10M 的 H7 相同）；报告 paired t、bootstrap 95% CI（20000 次）。
- **SESOI**：2%（相对）。分母 = seed0 A-0.1 T_ext 在 lr* 下的 E1（校准参照）；**SESOI 在检验前冻结**。
- **判定（同 2.6 三态）**：单侧 p<0.05 且 |Δ|≥SESOI → 支持；CI 上界 ≤ SESOI 且方向相反/不显著 → 证伪（方向按数据报）；其余未决。

## 5. 报告与限制
- 同时报告 5 seeds 的逐个 Δ、均值、SD、exact p（单侧/双侧）、CI；留一 seed 敏感性。
- 只做 H7 复刻（不做 100M 上的 H2–H6、E2、V、E3）；**10M–100M 的绝对值不可直接比**（数据相同但模型尺度/精度/硬件不同）。
- bf16、ROCm、单卡；n=5；seed0 用于 lr* 选择且计入检验（披露）；不得把本结果当“新规律”，只说“10M 的 H7 结论在 100M 是否复现”。
- 预注册时间：2026-12-27；数据/配置以本文件 + 提交的命令为准。

## 6. v1.1 修订（2026-12-28，针对复核意见）

1. **peak_lr 6e-4 为暂定**：611 步、单 seed、4 点扫描（3e-4 4.7268；6e-4 4.7213；1.2e-3 4.7737；2.4e-3 4.9988）；3e-4 与 6e-4 差 0.0055 在噪声内。**正式起 5 seeds 前，在 T_norm 步数（6104 步）下复核 3e-4 vs 6e-4 至少两点**；若改变则记录 amendment。
2. **TPP=8**（0.8B / 100.68M），低于 10M 的 80；模型规模与数据充分度同时变 → **只检验方向稳健性**（10M 的 H7 是否复现），不做剂量/剂量-响应结论；也不是"塑性窗口"。
3. **续训协议**（4h 单次、1h idle 自动关）：每 1500 步存 ckpt（约 9 分钟）；断点续 `--resume <latest ckpt>` 恢复 model/opt/scaler/step；数据位置=step×32768（固定顺序、无 shuffle）；lr 按 step 用同一 WSD 公式重算；wd 由 `--wd` 重写（审计修 ENG-01）；**RNG 未恢复**（dropout 0、顺序固定 → 无影响）；**未做断点前后 hash 校验**（如实记缺口）。
4. **SFT**：`post_wd=0.01` 沿用 10M；**SFT lr\* 在 100M 上重扫**：取 seed0 的 A-0.1 T_ext 检查点，lr∈{1e-4,3e-4,1e-3}，各 611 步，取 ood_code val_loss 最小者。
5. **平台**：只用 MI300X 192GB；**不用 55G 卡**（等 192G 实例）。同 seed 的 A-0.1 与 E 必须同卡。
6. 文件：本 md v1.1 + `preregistration_100m.json` + `run_list_100m.csv` + `analyze_h7_100m.py`。
7. 主终点检验的会话统计量：Δ、SD（配对差）、t(df=4)、精确配对符号翻转（2^5=32）单侧（预注册 Δ<0）与双侧、配对 t 的 95% CI、bootstrap CI 作为次要、留一 seed。SESOI 在检验前由 seed0 A-0.1 T_ext 的 E1 冻结（2%）。


## 7. v1.2 补记（2026-12-30）

1. **梯度累积 / 裁剪口径披露**：归档代码中 microbatch loss 在 `--accum` 次上**求和**后再
   `clip_grad_norm_(..., 1.0)`（不是除以 accum）。因此相对"平均梯度"的有效裁剪阈值为
   `grad_clip / accum`：
   - **10M**：micro 64 × accum 1 → 有效 1.0；
   - **100M**：micro 16 × accum 4 → 有效 **0.25**（SFT 同）。
   100M 的 5 个 seed 内部一致（都 0.25）；但 10M↔100M 的"配方等同性"因此有限，须在
   limitations 中列为实现差异（与 seg 对齐：README Notes 的 Gradient-accumulation disclosure）。
2. **平台分块（post-hoc 偏离披露，2026-12-29 23:15，写时 s0–s2 E1 已观测）**：
   s0/s3/s4 = 192G AMD(bf16)；s1/s2 = 本机 2×2080Ti(fp16/CUDA)。
   见 `docs/PREREG_100M_ADDENDUM_2026-12-29.md`。同 seed 的 A/E 同平台，配对 Δ 内平台效应抵消；
   须报按平台分层描述统计；不得称"预注册平台分块"。
3. **SESOI 冻结**：2% × seed0 A-0.1 T_ext E1@lr* = **0.0553823**；SFT lr* = 1e-4（1e-4 2.769114 /
   3e-4 2.832746 / 1e-3 3.083342）；peak lr 复核（6104 步）：3e-4 3.3902 vs 6e-4 3.3615 → 维持 6e-4。
4. **pre-SFT OOD 对照**（24415 ckpt，fp32 评 ood_code）：Δ_pre(s0/s1/s2)= +0.002087/+0.002554/+0.002258，
   约 post-SFT Δ 的 30% → 归因 = 预训练 OOD 表征差异 + SFT 放大。
5. **定位**：fixed-token / undertrained scale bridge（2→8 TPP；10M 80 TPP）——只问"H7 是否复现"，
   不得外推 matched-TPP / 过训练区。
6. 相关文档：`docs/STUDY_DESIGN_FINAL_2026-12-30.md`、`docs/CONCLUSIONS_CURRENT_2026-12-30.md`、
   `docs/PROJECT_SUMMARY_FULL_2026-12-29.md`。
