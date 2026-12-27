# 100M 桥 · MI300X 192G 实例启动后操作手册

> 适用：AMD MI300X（ROCm/bf16、192GB 显存）实例刚启动时。目标：把 100M 规模桥（`SCALE_DESIGN_100M.md`）跑到 5 个 A-0.1 + 5 个 E，并做 E1 检验。
> 单次实例限 4h、1h 无操作自动关闭；`--save-every 1500`（≈9 分钟）存一次，断了从最新 `ckpt_*` 续。

## 0. 目录与文件确认
```bash
cd /mnt/workspace
ls -l train_lm_rocm.py pretrain.bin val.bin ood_code.bin sft.bin new_task.bin new_task_eval.bin spm.model
ls -l runs100/A-0.1-s0/ | tail -5
ls -l runs100/E-s0/ 2>/dev/null | tail -5
tail -2 runs100/A-0.1-s0/train_log.jsonl
tail -2 runs100/E-s0/train_log.jsonl 2>/dev/null
rocm-smi 2>/dev/null | head -20
```
- 记下各自**最新 `ckpt_*.pt`**（文件名里的数字即 step）。
- 确认 `A-0.1-s0/ckpt_6104.pt` 存在（E 臂的 T_norm 起点）。

## 1. 续跑 A-0.1-s0（wd=0.1，从最新 ckpt）
```bash
cd /mnt/workspace
nohup python train_lm_rocm.py --data pretrain.bin --val val.bin --out runs100/A-0.1-s0 \
  --layers 10 --d 768 --heads 12 --ff 3072 --wd 0.1 \
  --lr 6e-4 --lr-min 6e-5 --warmup-frac 0.02 --cos-frac 0.10 --lr-norm-steps 6104 \
  --seed 0 --steps 24415 --schedule wsd --seq-len 512 --micro-seqs 16 --accum 4 \
  --eval-every 500 --eval-tokens 20000 --log-every 200 --save-every 1500 --save-at 6104,24415 \
  --resume runs100/A-0.1-s0/ckpt_<最新>.pt > runs100/A-0.1-s0/resume.out 2>&1 &
```

## 2. 续跑 E-s0（wd=0，从最新 ckpt；无则从 A 的 ckpt_6104 重起）
```bash
nohup python train_lm_rocm.py --data pretrain.bin --val val.bin --out runs100/E-s0 \
  --layers 10 --d 768 --heads 12 --ff 3072 --wd 0 \
  --lr 6e-4 --lr-min 6e-5 --warmup-frac 0.02 --cos-frac 0.10 --lr-norm-steps 6104 \
  --seed 0 --steps 24415 --schedule wsd --seq-len 512 --micro-seqs 16 --accum 4 \
  --eval-every 500 --eval-tokens 20000 --log-every 200 --save-every 1500 --save-at 24415 \
  --resume runs100/E-s0/ckpt_<最新>.pt > runs100/E-s0/resume.out 2>&1 &
```
- 若 E 没有 ckpt：`--resume runs100/A-0.1-s0/ckpt_6104.pt`（从 T_norm 重起 E）。
- 确认 E 的 wd 被切成 0：`tail -2 runs100/E-s0/resume.out` 应出现
  `resume wd: ckpt 0.1 -> args.wd 0.0`。
- 可同时跑 A 与 E（100M 仅 ~7GB 显存，192GB 足够；并行时每个略慢）。

## 3. 看进度
```bash
tail -3 runs100/A-0.1-s0/train_log.jsonl
tail -3 runs100/E-s0/train_log.jsonl
grep -c '"eval"' runs100/A-0.1-s0/train_log.jsonl
```
- 每 500 步一行 `eval`；每 1500 步 `saved`。
- 到 24415 时会写 `{"event": "done", "steps": 24415, ...}`。

## 4. s0 两个都到 24415 之后
1. **A-0.1 seeds 1–4**：同上面 A-0.1-s0 命令，改 `--seed 1/2/3/4`、`--out runs100/A-0.1-s{n}`，**不加 `--resume`**（从零开始，wd 0.1，steps 24415）。
2. 各自完成后，起对应 **E-s1..4**：`--wd 0 --resume runs100/A-0.1-s{n}/ckpt_6104.pt`、`--seed n`、`--out runs100/E-s{n}`、`--steps 24415`。
   （可 2 个进程并行；跑完一个 batch 再下一批。）
3. **100M SFT lr* 校准**（用 `A-0.1-s0/ckpt_24415.pt`）：lr ∈ {1e-4, 3e-4, 1e-3} × 611 步，`--data sft.bin --val ood_code.bin --schedule sft --wd 0.01 --eval-every 611 --eval-tokens 331486 --init-from ...`；取 ood_code val_loss 最小者为 lr*。
4. **E1 十连**：5 个 `A-0.1-s{n}/ckpt_24415.pt` + 5 个 `E-s{n}/ckpt_24415.pt`，用同一 lr* 做 611 步 SFT（post_wd=0.01），测 ood_code loss。
5. **H7 检验**：Δ_s = E1(E_s) − E1(A-0.1_s)，5 seed 配对；单侧精确符号翻转（2^5=32，预测 E 更低）+ 配对 t + CI；SESOI 在检验前冻结。

## 5. 注意事项
- 4h 窗口到点实例会关闭，`nohup` 不防这个；断点都靠 `--save-every 1500` 存盘，下次**从最新 ckpt 续**。
- 续训：`--resume` 恢复 model/opt/scaler/step；数据位置=step×32768 tokens（固定顺序，无 shuffle）；lr 由 step 按同一公式重算；wd 由 `--wd` 重写（审计修 ENG-01）。**未恢复 RNG、未做断点 hash 校验**（缺口，已记）。
- 命令里 `--lr 6e-4` 是**暂定**（611 步/单 seed/4 点扫描；3e-4 与 6e-4 仅差 0.0055）——按 `SCALE_DESIGN_100M.md`，主跑前可在 T_norm 步数下复核。
- 变体配置勿改：L10,d768,H12,ff3072（100M, nparams=100,679,424）；`--micro-seqs 16 --accum 4`（batch 32768 tokens/步）；bf16；WSD warmup 2%/cos 10%/lr-norm-steps 6104。
