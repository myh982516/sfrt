"""SFRT 2.5 experiment matrix + run list generator.

Outputs (next to this file):
  exp_matrix.csv   analysis cells (24 rows; unchanged in 2.5)
  run_list.csv     training jobs expanded per (arm, seed), with resume/steps fields

2.5 changes vs 2.4: adds E2 new_task SFT grid (150) and G1 E1/E2 calibration
(30+30) FLOPs; matrix cells and run_list rows are unchanged.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

DEFAULTS = dict(
    n_param=10_000_000,
    batch_tokens=32_768,
    tpp_norm=20,          # tokens per parameter, "normal" horizon
    tpp_ext=80,           # 4x, "extended" horizon (operational definition only)
    peak_lr=6e-4,
    min_lr=6e-5,
    warmup_frac=0.02,
    decay_frac=0.10,
    wd_levels=(0.01, 0.03, 0.1, 0.3, 1.0),
    wd_mid=0.1,
    n_seeds=5,
    sft_tokens=20_000_000,
    sft_lr_grid="1e-4;3e-4;1e-3",
    post_wd_fixed=0.01,
    # G1 calibration block (2.5): 3 short LR-sweep runs + E1 calib (10 ckpt x 3 LR on sft)
    # + E2 calib (10 ckpt x 3 LR on new_task). seed SD uses A's 5 seeds (no extra cost).
    lr_sweep_runs=3,
    lr_sweep_tokens=20_000_000,
    sft_calib_checkpoints=10,
)


def steps_for(tokens: int, batch: int) -> int:
    return math.ceil(tokens / batch)


def lr_at(step: int, s_norm: int, peak: float, min_: float, warmup_frac: float, decay_frac: float) -> float:
    warm = max(1, round(warmup_frac * s_norm))
    dec = max(1, round(decay_frac * s_norm))
    if step < warm:
        return peak * (step + 1) / warm
    if step < s_norm - dec:
        return peak
    frac = min(1.0, (step - (s_norm - dec)) / dec)
    return min_ + (peak - min_) * 0.5 * (1.0 + math.cos(math.pi * frac))


def schedule(cfg: dict) -> dict:
    n = cfg["n_param"]
    tok_norm = n * cfg["tpp_norm"]
    tok_ext = n * cfg["tpp_ext"]
    s_norm = steps_for(tok_norm, cfg["batch_tokens"])
    s_ext = steps_for(tok_ext, cfg["batch_tokens"])
    sigma_norm = sum(
        lr_at(s, s_norm, cfg["peak_lr"], cfg["min_lr"], cfg["warmup_frac"], cfg["decay_frac"])
        for s in range(s_norm)
    )
    sigma_ext = sigma_norm + cfg["min_lr"] * (s_ext - s_norm)
    return dict(tok_norm=tok_norm, tok_ext=tok_ext, s_norm=s_norm, s_ext=s_ext,
                sigma_norm=sigma_norm, sigma_ext=sigma_ext)


def build_rows(cfg: dict, sch: dict) -> list[dict]:
    n = cfg["n_param"]
    seeds = list(range(cfg["n_seeds"]))
    seed_str = ";".join(str(s) for s in seeds)
    grid = cfg["sft_lr_grid"]
    rows: list[dict] = []

    def add(**kw):
        rows.append(dict(
            cell_id="", channel="", role="", pre_wd="", ext_wd="", progress="",
            horizon_tokens="", horizon_steps="", data_mode="", sft_tokens="", post_wd="",
            sft_lr_grid="", anchor_alpha="", n_seeds=cfg["n_seeds"], seeds=seed_str,
            resume_from="", note="",
        ) | kw)

    # A: pretraining matrix (one run yields both progress checkpoints)
    for wd in cfg["wd_levels"]:
        for prog, tok, st in (("T_norm", sch["tok_norm"], sch["s_norm"]),
                              ("T_ext", sch["tok_ext"], sch["s_ext"])):
            add(cell_id=f"A-{wd:g}-{prog}", channel="A", role="mandatory",
                pre_wd=f"{wd:g}", ext_wd=f"{wd:g}", progress=prog,
                horizon_tokens=f"{tok}", horizon_steps=f"{st}", data_mode="fresh",
                sft_tokens=cfg["sft_tokens"], post_wd=f"{cfg['post_wd_fixed']:g}",
                sft_lr_grid=grid, note="统一后训练(仪器)；E1固定lr*，E2用lr包络；同 run 双检查点")

    # E: extension-only zero WD, resumes from A-0.1-T_norm
    add(cell_id="E-ext-wd0", channel="E", role="mandatory", pre_wd=f"{cfg['wd_mid']:g}",
        ext_wd="0", progress="T_ext", horizon_tokens=f"{sch['tok_ext']}",
        horizon_steps=f"{sch['s_ext']}", data_mode="fresh",
        sft_tokens=cfg["sft_tokens"], post_wd=f"{cfg['post_wd_fixed']:g}", sft_lr_grid=grid,
        resume_from="A-0.1-T_norm",
        note="延长段 λ=0；从 A-0.1-T_norm 检查点(含优化器)续训；steps_to_run=18311；前缀轨迹须与 A-0.1 一致")

    # D: full-run dose matched (optional)
    lam_match = cfg["wd_mid"] * sch["sigma_norm"] / sch["sigma_ext"]
    add(cell_id="D-fullrun-dose-match", channel="D", role="optional",
        pre_wd=f"{lam_match:.4f}", ext_wd=f"{lam_match:.4f}", progress="T_ext",
        horizon_tokens=f"{sch['tok_ext']}", horizon_steps=f"{sch['s_ext']}", data_mode="fresh",
        sft_tokens=cfg["sft_tokens"], post_wd=f"{cfg['post_wd_fixed']:g}", sft_lr_grid=grid,
        note="全程累计剂量匹配臂(可选)：全程λ缩放，前T_norm轨迹已不同，不能隔离延长阶段剂量")

    # B: two-stage cross at T_norm; uses shared lr* only (1 LR) -> consistent with sft_B FLOPs
    for wd in (cfg["wd_levels"][0], cfg["wd_mid"], cfg["wd_levels"][-1]):
        for post in (0.0, 0.1):
            add(cell_id=f"B-{wd:g}-{post:g}", channel="B", role="mandatory",
                pre_wd=f"{wd:g}", ext_wd=f"{wd:g}", progress="T_norm",
                horizon_tokens=f"{sch['tok_norm']}", horizon_steps=f"{sch['s_norm']}",
                data_mode="fresh", sft_tokens=cfg["sft_tokens"], post_wd=f"{post:g}",
                sft_lr_grid="lr*",
                note="两阶段交叉；确认性目标 E1 用共享 lr*(1 个 LR)；post_wd=0.01 的 3 格与 Channel A 共用")

    # X: exploratory anchoring
    for alpha in ("calibrate-low", "calibrate-mid", "calibrate-high"):
        add(cell_id=f"X-anchor-{alpha}", channel="X", role="exploratory",
            pre_wd=f"{cfg['wd_mid']:g}", ext_wd=f"{cfg['wd_mid']:g}", progress="T_norm",
            horizon_tokens=f"{sch['tok_norm']}", horizon_steps=f"{sch['s_norm']}",
            data_mode="fresh", sft_tokens=cfg["sft_tokens"], post_wd="0",
            sft_lr_grid=grid, anchor_alpha=alpha,
            note="探索：L_SFT+alpha*||theta-theta0||^2；alpha由预实验校准")

    # R: repeat-data arm (optional), resume from A-T_norm, 3 extra epochs
    for wd in (cfg["wd_levels"][0], cfg["wd_mid"], cfg["wd_levels"][-1]):
        add(cell_id=f"R-repeat-{wd:g}", channel="R", role="optional", pre_wd=f"{wd:g}",
            ext_wd=f"{wd:g}", progress="T_ext", horizon_tokens=f"{sch['tok_norm'] * 4}",
            horizon_steps=f"{sch['s_norm'] * 4}", data_mode="repeat",
            sft_tokens=cfg["sft_tokens"], post_wd=f"{cfg['post_wd_fixed']:g}",
            sft_lr_grid=grid,
            resume_from=f"A-{wd:g}-T_norm",
            note="重复数据臂(可选)：从 A-T_norm 续训 18312 步(=3 epoch)；对照是 A-*-T_norm，不是 T_ext")
    return rows


def build_run_list(cfg: dict, sch: dict) -> list[dict]:
    """Training jobs to execute (pretraining/extension arms; SFT jobs are generated later)."""
    seeds = list(range(cfg["n_seeds"]))
    out: list[dict] = []

    def add(**kw):
        out.append(dict(run_id="", channel="", cell_id="", seed="", resume_from="",
                        steps_to_run="", horizon_steps="", save_at_steps="",
                        data_mode="", pre_wd="", ext_wd="", note="") | kw)

    for wd in cfg["wd_levels"]:
        for s in seeds:
            add(run_id=f"A-{wd:g}-s{s}", channel="A", cell_id=f"A-{wd:g}", seed=s,
                steps_to_run=sch["s_ext"], horizon_steps=sch["s_ext"],
                save_at_steps=";".join(str(x) for x in (
                    int(sch["s_norm"] * 0.75), sch["s_norm"],
                    (sch["s_ext"] + 1) // 2, int(sch["s_ext"] * 0.75), sch["s_ext"])),
                data_mode="fresh", pre_wd=f"{wd:g}", ext_wd=f"{wd:g}",
                note="一个 run 产出 T_norm 与 T_ext 两个检查点及 §5.3 中间态")
    for s in seeds:
        add(run_id=f"E-s{s}", channel="E", cell_id="E-ext-wd0", seed=s,
            resume_from=f"A-0.1-s{s}@step{sch['s_norm']}",
            steps_to_run=sch["s_ext"] - sch["s_norm"], horizon_steps=sch["s_ext"],
            save_at_steps=sch["s_ext"], data_mode="fresh",
            pre_wd=f"{cfg['wd_mid']:g}", ext_wd="0", note="延长段 λ=0，其余日程不变")
    for s in seeds:
        add(run_id=f"D-s{s}", channel="D", cell_id="D-fullrun-dose-match", seed=s,
            steps_to_run=sch["s_ext"], horizon_steps=sch["s_ext"],
            save_at_steps=sch["s_ext"], data_mode="fresh",
            pre_wd=f"{cfg['wd_mid'] * sch['sigma_norm'] / sch['sigma_ext']:.4f}",
            ext_wd=f"{cfg['wd_mid'] * sch['sigma_norm'] / sch['sigma_ext']:.4f}",
            note="可选臂：全程累计剂量匹配")
    for wd in (cfg["wd_levels"][0], cfg["wd_mid"], cfg["wd_levels"][-1]):
        for s in seeds:
            add(run_id=f"R-{wd:g}-s{s}", channel="R", cell_id=f"R-repeat-{wd:g}", seed=s,
                resume_from=f"A-{wd:g}-s{s}@step{sch['s_norm']}",
                steps_to_run=sch["s_norm"] * 4 - sch["s_norm"],
                horizon_steps=sch["s_norm"] * 4,
                save_at_steps=sch["s_norm"] * 4, data_mode="repeat",
                pre_wd=f"{wd:g}", ext_wd=f"{wd:g}",
                note="可选臂：同 2e8 token 再跑 3 epoch")
    return out


def flops(cfg: dict, sch: dict) -> dict:
    n = cfg["n_param"]
    per_tok = 6 * n
    seeds = cfg["n_seeds"]
    lr_grid = len(cfg["sft_lr_grid"].split(";"))
    sft = per_tok * cfg["sft_tokens"] * lr_grid
    wd = cfg["wd_levels"]
    pre = dict(
        pretrain_A=len(wd) * seeds * per_tok * sch["tok_ext"],
        arm_E=seeds * per_tok * (sch["tok_ext"] - sch["tok_norm"]),
        arm_D=seeds * per_tok * sch["tok_ext"],
        arm_R=3 * seeds * per_tok * (sch["tok_ext"] - sch["tok_norm"]),
    )
    sftc = dict(
        sft_A=len(wd) * 2 * seeds * sft,
        sft_E2=len(wd) * 2 * seeds * sft,   # 2.5: new_task grid (50 ckpt x 3 LR)
        sft_E=seeds * sft,
        sft_E2_E=seeds * sft,               # 2.6.1 (user-approved): E arm E2 (H7 secondary), 15 runs
        sft_D=seeds * sft,
        sft_B=6 * seeds * per_tok * cfg["sft_tokens"],   # B: shared lr* only, 1 LR
        sft_R=3 * seeds * sft,
    )
    calib = dict(
        g1_lr_sweep=cfg["lr_sweep_runs"] * per_tok * cfg["lr_sweep_tokens"],
        # G1 E1/E2 SFT calibration (10 checkpoint x 3 LR each) are subsets of the
        # sft_A / sft_E2 grids; they are NOT counted again here (no double counting).
    )
    g1_total = sum(calib.values())
    mandatory = (pre["pretrain_A"] + pre["arm_E"] + sftc["sft_A"] + sftc["sft_E2"]
                 + sftc["sft_E"] + sftc["sft_E2_E"] + sftc["sft_B"] + g1_total)
    return dict(pre, **sftc, **calib, g1_total=g1_total, mandatory=mandatory,
                optional_D=pre["arm_D"] + sftc["sft_D"],
                optional_R=pre["arm_R"] + sftc["sft_R"])


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    out_dir = (root / "results") if (root / "results").exists() else Path(__file__).resolve().parent
    ap.add_argument("--out", default=str(out_dir / "exp_matrix.csv"))
    ap.add_argument("--run-list-out", default=str(out_dir / "run_list.csv"))
    args = ap.parse_args()
    cfg = DEFAULTS
    sch = schedule(cfg)
    rows = build_rows(cfg, sch)
    runs = build_run_list(cfg, sch)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(args.run_list_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
        w.writeheader()
        w.writerows(runs)

    f = flops(cfg, sch)
    print(f"normal: steps={sch['s_norm']}, tokens={sch['tok_norm']:,}, sum_eta={sch['sigma_norm']:.4g}")
    print(f"ext   : steps={sch['s_ext']}, tokens={sch['tok_ext']:,}, sum_eta={sch['sigma_ext']:.4g}")
    print(f"dose ratio ext/norm = {sch['sigma_ext']/sch['sigma_norm']:.3f}")
    lam = cfg["wd_mid"] * sch["sigma_norm"] / sch["sigma_ext"]
    print(f"full-run dose-matched lambda (optional D) = {lam:.4f}")
    for k, v in f.items():
        print(f"FLOPs {k:12s} = {v:.3e}")
    print(f"rows={len(rows)} (matrix), runs={len(runs)} (run_list) -> {args.out}")


if __name__ == "__main__":
    main()
