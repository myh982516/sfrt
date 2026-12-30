# SFRT-100M 桥：预注册补充与事后偏离披露

- 时间：**2026-12-29 23:15（Asia/Shanghai）**
- 依据：`preregistration_100m.json` v1.1（2026-12-27）；`SCALE_DESIGN_100M.md` v1.1。
- 性质：**post-hoc protocol deviation disclosure（事后方案偏离披露）**，不是 pre-analysis amendment。

## 1. 原预注册写了什么
- 5 seeds（0–4），A-0.1 与 E 两臂，**全部在 192G AMD（MI308X，bf16/ROCm）**上执行；
- H7 主检验：Δ_s = E1(E_s) − E1(A-0.1_s)，单侧精确符号翻转（2^5 = 32），预测 Δ<0；
- SESOI（100M）= 0.0553823（2% × seed0 A-0.1 T_ext E1@lr*，即时冻结）；
- `no_confirmatory_100M = [H2–H6, E2, V, E3]`；机制副分析仅 exploratory。

## 2. 实际执行的偏离
| seed | 平台 | 状态 |
|---|---|---|
| s0 | MI308X（bf16） | 2026-12-28 完成 A/E/E1 |
| s1 | 本机 2×RTX 2080Ti 22G（fp16/CUDA，AMP+GradScaler） | 2026-12-29 完成 A/E/E1 |
| s2 | 本机 2×RTX 2080Ti 22G（fp16/CUDA） | 2026-12-29 完成 A/E/E1 |
| s3, s4 | MI308X（bf16） | 2026-12-29 夜间进行中 |

偏离原因：ModelScope 免费 192G 实例单次 4h 窗口 + 1h 空闲自动关闭，且需人工过滑块才能启动；本机 2080Ti 可连续跑。

## 3. 关键时间事实（写此时的观测状态）
本文件写于 **2026-12-29 23:15**；此时以下 E1 已被观测：
- s0：A 2.769114，E 2.775228（Δ = +0.006114）
- s1：A 2.791594，E 2.799461（Δ = +0.007867）
- s2：A 2.782164，E 2.791940（Δ = +0.009776）

因此：**平台分块不是事前设计**，不能写作「预注册的平台分块」。

## 4. 影响与处理
- 同一 seed 的 A-0.1 与 E 严格同平台 → 配对 Δ 内平台主效应抵消；H7 的检验形式、SESOI、n=5 均不变。
- 平台作 block：最终 5-seed 汇总须给出**按平台分层的描述统计**（MI308X: s0/s3/s4；2080Ti: s1/s2）；不得声称平台等价。
- 已知风险：bf16 vs fp16+GradScaler 可能有微弱「平台×臂」交互（如小 WD 更新下溢差异）；现有 3 seed 中 s0 基线更低（A 2.769 vs 2.792/2.782）、Δ 略小（+0.0061 vs +0.0079/+0.0098）。正式模型若要加平台项，仅作 exploratory。
- 100M 定位：**fixed-token / undertrained scale bridge（2→8 TPP；10M 为 80 TPP）**，不得外推 matched-TPP / 过训练区的大规模含义。

## 5. 补充（预注册未涵盖、本次补记）
- **pre-SFT OOD 检查（2026-12-29 23:1x 补做）**：在 24415 预训练 ckpt 上直接评 `ood_code.bin`（fp32，fp16 复核差<1e-5）：
  - s0：A 3.017617，E 3.019704（Δ_pre = +0.002087）
  - s1：A 3.025906，E 3.028460（Δ_pre = +0.002554）
  - s2：A 3.029282，E 3.031540（Δ_pre = +0.002258）
  → pre-SFT 时 A/E 的 OOD 已差 ~+0.0023（同向，约为 post-SFT Δ 的 30%），SFT 放大到 0.006–0.010；归因须含「预训练 OOD 表征差异 + SFT 阶段放大」两部分，不能只归因 SFT 可塑性。
- 机制副分析仍仅 exploratory，不进入 confirmatory；未改 H7/SESOI/seeds。
- 本文件与 `PROJECT_SUMMARY_FULL_2026-12-29.md`、`SCALE_DESIGN_100M.md` 的措辞已统一（「高 WD 整体更优；T_ext 0.3 与 1.0 几乎持平，未见明确最优点下移」）。
