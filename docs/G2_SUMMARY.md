# G2 阶段总结：A 臂 + E 臂预训练（SFRT 2.6）

| 字段 | 值 |
|---|---|
| 阶段 | G2（A 臂主实验）与 G4（E 臂，提前并行） |
| 日期 | 2026-12-25 20:34 → 2026-12-26 16:50 |
| 状态 | **完成**（无失败） |
| 负责人 | Lead |
| 依据 | `gates.md` G2/G4、`sfrt2.6.md`、`run_list.csv`、`DECISIONS.md` D-018/D-023/D-024/D-025 |

## 1. 做了什么
- **A 臂**：25 个 run（5 WD × 5 seed，T_norm=6104 步、T_ext=24415 步）全部完成。其中 seed0 的 5 个在 G1 已跑到 T_ext；G2 补跑其余 20 个。检查点：25×2（ckpt_6104/24415，seeds1-4 另存中间点）全部齐。
- **E 臂（H7 处理组）**：5 个 run，从 `A-0.1` 的 T_norm 完整状态（`ckpt_6104`，seed0 在 G1、seed1-4 在 G1 的 tnorm 运行）续训到 24415，`ext_wd=0`（`--wd 0`）；`stdout` 打印 `resume wd: ckpt 0.1 -> args.wd 0.0`，确认 ENG-01 修复生效。
- 期间完成了 **H7 的 9 个 E1 SFT**（E 5 + A-0.1 T_ext seed1-4；seed0 复用 G1 校准），并提前得到 H7 主检验（`H7_RESULT.md`、D-024）。

## 2. 结果（详见 `G6_RESULTS.md`）
- **H7 主（E1）**：Δ=E−A-0.1 = **+0.00938**（5/5 seed 同号，E 更差），单侧 p=1.0，CI [+0.00766,+0.01094]，0.29% ≪ SESOI 0.0642 → **未获支持，方向相反**。
- H7 副（E2）：均值 Δ −235,930 tokens，双侧 p=0.50 → 无差异。
- A 臂 E1 均值（lr*，5 seed）：T_norm 3.2945/3.2830/3.2680/3.2265/3.1930；T_ext 3.2128/3.2040/3.1802/3.1304/3.1310；argmin WD：1.0（边界）→0.3。

## 3. 过程记录（自检）
- 调度：`run_g2.py --channels A --stages runs`（每卡 1 个 run，micro 64）；H7 优先（先 A-0.1 seeds、再 E 臂）。
- 显存/占用调整多次（C/D 切换、micro 32↔64、暂停加风扇 13:05–15:03）；续跑均从最近检查点（损失见 `run_g2_progress.md`）。
- 两次断电式中断（12-25 05:37、12-26 12:5x 停/恢复），均已从检查点恢复，无数据缺失。
- 功耗上限 250W→280W（用户 admin 设置，重启后失效再设）。
- 无 NaN、无失败 run（`logs/g2_A_*.log` 末尾 `EXECUTE done; fails: []`）。

## 4. 产物
- `runs/g2/A-{wd}-s{seed}/ckpt_*.pt`（seeds1-4）与 `runs/g1/a_wd*_s0/`（seed0）；`runs/g2/E-s*/ckpt_24415.pt`。
- 日志：`logs/g2_A_*.log`（lr → train → C/D → resume2）、`run_g2_progress.md`。
- 冻结：`runs/g3/FREEZE/` 内 `g2_checkpoints.sha256`（97 个）；`runs/g1/checkpoints.sha256`（14 个）。
- `H7_RESULT.md`、`DECISIONS.md` D-024/D-025。

## 5. 备注/偏差（已登记）
- ENG-04：seed0 五个 A run 只存 6104/24415（缺 4578/12208/18311），其余 run 按 5 点保存。
- E 臂 5 个 run 的 `--wd 0` 生效经 `stdout` 的 `resume wd` 行验证；`train_lm.py` 的 ENG-01 修复在 E 臂启动前已应用。
- H7 主分析用 lr*=1e-4 的共享 SFT；seed0 的 A-0.1 T_ext E1 来自 G1 校准（D-008/D-020 披露）。
