"""SFRT 2.6 G2 scheduler (dry-run by default; --execute to run).

Sources: run_list.csv (A/E/D/R pretrain runs), sft_run_list.csv (SFT grids).
Writes runs/g2/PLAN_DRY_RUN.json in dry-run mode (no training).
Notes:
- G1 already produced: A seed0 x5 (T_ext), A wd=0.1 seeds 1-4 (T_norm), and the
  seed0 calibration subset of SFT (g1_calib=yes).
- E arm uses --wd 0 and resumes from A-0.1@6104 (ENG-01 fix in train_lm.py).
- R arm is optional and not implemented (needs 2e8-epoch wrap; ENG-11) -> blocked.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "data" / "tok"
TRAIN = Path(__file__).resolve().parent / "train_lm.py"
RESULTS = (ROOT / "results") if (ROOT / "results").exists() else ROOT
G1 = ROOT / "runs" / "g1"
G2 = ROOT / "runs" / "g2"
G3 = ROOT / "runs" / "g3"
LR_STAR = 1e-4
PEAK_LR = 6e-4
MIN_LR = 6e-5
TOK_PER_STEP = 32768
N_PARAM = 1e7


def flops(steps: int) -> float:
    return 6.0 * N_PARAM * steps * TOK_PER_STEP


def ckpt_for(source_cell: str, seed: int) -> Path | None:
    s = source_cell
    if s.startswith("A-"):
        parts = s.split("-")
        wd, prog = parts[1], parts[2]
        step = 6104 if prog == "T_norm" else 24415
        if seed == 0:
            return G1 / f"a_wd{wd}_s0" / f"ckpt_{step}.pt"
        if wd == "0.1" and prog == "T_norm":
            return G1 / f"a_wd0.1_s{seed}_tnorm" / "ckpt_6104.pt"
        return G2 / f"A-{wd}-s{seed}" / f"ckpt_{step}.pt"
    if s.startswith("E-"):
        return G2 / f"E-s{seed}" / "ckpt_24415.pt"
    if s.startswith("B-"):
        pre = s.split("-")[1]
        return ckpt_for(f"A-{pre}-T_norm", seed)
    return None


def _done(out) -> bool:
    p = Path(out) / "train_log.jsonl"
    try:
        return p.exists() and '"event": "done"' in p.read_text(encoding="utf-8")
    except Exception:
        return False


def _adjust_resume(task) -> None:
    out = Path(task["out"])
    if _done(out):
        task["status"] = "skipped_done"
        return
    if not out.exists():
        return
    cks = sorted(out.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not cks:
        return
    last = int(cks[-1].stem.split("_")[1])
    argv = task["argv"]
    if "--resume" in argv:
        argv[argv.index("--resume") + 1] = str(cks[-1])
    else:
        argv += ["--resume", str(cks[-1])]
    if "--save-at" in argv:
        i = argv.index("--save-at")
        ss = [int(x) for x in argv[i + 1].split(",") if x]
        ss = [s for s in ss if s > last]
        argv[i + 1] = ",".join(map(str, ss))
    task["resumed_from"] = str(cks[-1])


def build_run_tasks(channels, micro=64, accum=1):
    rows = list(csv.DictReader(open(RESULTS / "run_list.csv", encoding="utf-8")))
    tasks = []
    for r in rows:
        ch = r["channel"]
        if ch not in channels:
            continue
        seed = int(r["seed"])
        wd = r["pre_wd"]
        name = r["run_id"]
        task = {"kind": "pretrain", "run_id": name, "channel": ch, "out": str(G2 / name),
                "flops": flops(int(r["steps_to_run"])), "status": "ready", "argv": []}
        argv = ["--data", str(TOK / "pretrain.bin"), "--val", str(TOK / "val.bin"),
                "--out", str(G2 / name), "--micro-seqs", str(micro), "--accum", str(accum),
                "--lr-norm-steps", "6104", "--schedule", "wsd",
                "--eval-every", "50", "--eval-tokens", "50000", "--log-every", "500"]
        if ch == "A":
            if seed == 0:
                task["status"] = "skipped_done_G1"
                tasks.append(task); continue
            wd_is_mid = (wd == "0.1")
            if wd_is_mid:
                ck = G1 / f"a_wd0.1_s{seed}_tnorm" / "ckpt_6104.pt"
                if not ck.exists():
                    task["status"] = "missing_ckpt"
                task["flops"] = flops(24415 - 6104)
                argv += ["--resume", str(ck), "--steps", "24415", "--wd", wd, "--lr", str(PEAK_LR),
                         "--lr-min", str(MIN_LR), "--seed", str(seed),
                         "--save-at", "12208,18311,24415"]
            else:
                argv += ["--steps", "24415", "--wd", wd, "--lr", str(PEAK_LR),
                         "--lr-min", str(MIN_LR), "--seed", str(seed),
                         "--save-at", r["save_at_steps"].replace(";", ",")]
        elif ch == "E":
            ck = ckpt_for(f"A-0.1-T_norm", seed)
            if ck is None or not ck.exists():
                task["status"] = "missing_ckpt"
            argv += ["--resume", str(ck), "--steps", "24415", "--wd", "0",
                     "--lr", str(PEAK_LR), "--lr-min", str(MIN_LR), "--seed", str(seed),
                     "--save-at", "24415"]
        elif ch == "D":
            argv += ["--steps", "24415", "--wd", wd, "--lr", str(PEAK_LR),
                     "--lr-min", str(MIN_LR), "--seed", str(seed), "--save-at", "24415"]
        elif ch == "R":
            task["status"] = "blocked_R_wrap_not_implemented"
        task["argv"] = argv
        if ch in ("A", "E", "D"):
            _adjust_resume(task)
        tasks.append(task)
    return tasks


def build_sft_tasks(sft_channels, include_exploratory=False, extra_csv=None, micro=64, accum=1):
    rows = list(csv.DictReader(open(RESULTS / "sft_run_list.csv", encoding="utf-8")))
    if extra_csv:
        rows += list(csv.DictReader(open(extra_csv, encoding="utf-8")))
    tasks = []
    for r in rows:
        ch = r["channel"]
        if ch == "X" and not include_exploratory:
            continue
        if ch not in sft_channels and ch != "X":
            continue
        if r.get("g1_calib") == "yes":
            continue
        seed = int(r["seed"])
        lr = LR_STAR if r["lr"].strip() == "lr*" else float(r["lr"])
        ds = r["sft_dataset"]
        if ds == "sft":
            val, ev, eval_tokens = "ood_code.bin", 611, 331486
        else:
            val, ev, eval_tokens = "new_task_eval.bin", 12, 80000
        ck = ckpt_for(r["source_cell"], seed)
        task = {"kind": "sft", "run_id": r["run_id"], "channel": ch, "phase": r["phase"],
                "out": str(G3 / r["run_id"]),
                "flops": flops(int(r["steps_to_run"])), "status": "ready", "argv": [],
                "ckpt": str(ck) if ck else None}
        if ck is None or not ck.exists():
            task["status"] = "missing_ckpt"
        argv = ["--data", str(TOK / f"{ds}.bin"), "--val", str(TOK / val),
                "--out", str(G3 / r["run_id"]), "--wd", r["post_wd"], "--lr", str(lr),
                "--steps", r["steps_to_run"], "--schedule", "sft",
                "--init-from", str(ck), "--wrap", "--seed", "0", "--save-at", "",
                "--eval-every", str(ev), "--eval-tokens", str(eval_tokens),
                "--micro-seqs", str(micro), "--accum", str(accum), "--log-every", "200"]
        task["argv"] = argv
        _adjust_resume(task)
        tasks.append(task)
    return tasks


def run_pool(tasks, max_conc=2, gpus=("0", "1"), max_per_gpu=1, slots=None):
    limits = dict(slots) if slots else {g: max_per_gpu for g in gpus}
    gpu_order = list(limits)
    pending = [t for t in tasks if t["status"] == "ready"]
    running = []
    fails = []
    t0 = time.time()
    while pending or running:
        while pending:
            counts = {g: sum(1 for r in running if r["gpu"] == g) for g in gpu_order}
            free = [g for g in gpu_order if counts[g] < limits[g]]
            if not free:
                break
            t = pending.pop(0)
            out = Path(t["argv"][t["argv"].index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = str(free[0])
            lf = open(out / "stdout.log", "a", encoding="utf-8")
            proc = subprocess.Popen([sys.executable, str(TRAIN)] + t["argv"], env=env,
                                    stdout=lf, stderr=subprocess.STDOUT)
            running.append({"t": t, "proc": proc, "gpu": free[0], "log": lf})
            print(f"[start] {t['run_id']} gpu={free[0]}", flush=True)
        time.sleep(3)
        for r in running[:]:
            if r["proc"].poll() is not None:
                r["log"].close(); running.remove(r)
                if r["proc"].returncode != 0:
                    fails.append(r["t"]["run_id"])
                print(f"[done] {r['t']['run_id']} code={r['proc'].returncode}", flush=True)
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--channels", default="A,E")
    ap.add_argument("--sft-channels", default="A,B,E")
    ap.add_argument("--stages", default="runs,sft")
    ap.add_argument("--sft-extra", default="", help="optional extra sft rows CSV (e.g. E-arm E2 proposal; pending approval)")
    ap.add_argument("--include-exploratory", action="store_true")
    ap.add_argument("--gpus", default="0,1", help="comma-separated GPU ids to use")
    ap.add_argument("--max-per-gpu", type=int, default=1, help="concurrent training processes per GPU")
    ap.add_argument("--gpu-slots", default="", help='per-GPU concurrency, e.g. "0:1,1:2"')
    ap.add_argument("--micro-seqs", type=int, default=64)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--priority", default="", help="comma-separated run_ids to run first")
    ap.add_argument("--only-ids", default="", help="comma-separated run_ids to run only")
    args = ap.parse_args()
    stages = set(args.stages.split(","))
    tasks = []
    if "runs" in stages:
        tasks += build_run_tasks(set(args.channels.split(",")),
                                 micro=args.micro_seqs, accum=args.accum)
    if "sft" in stages:
        tasks += build_sft_tasks(set(args.sft_channels.split(",")), args.include_exploratory,
                                 args.sft_extra or None, micro=args.micro_seqs, accum=args.accum)
    if args.only_ids:
        ids = {x.strip() for x in args.only_ids.split(",") if x.strip()}
        tasks = [t for t in tasks if t["run_id"] in ids]
    if args.priority:
        ids = [x.strip() for x in args.priority.split(",") if x.strip()]
        rank = {rid: i for i, rid in enumerate(ids)}
        tasks.sort(key=lambda t: (0 if t["run_id"] in rank else 1, rank.get(t["run_id"], 0), t["run_id"]))
    plan = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "dry_run": not args.execute,
            "n_tasks": len(tasks),
            "by_status": {}, "flops_ready": sum(t["flops"] for t in tasks if t["status"] == "ready"),
            "tasks": tasks}
    from collections import Counter
    plan["by_status"] = dict(Counter(t["status"] for t in tasks))
    G2.mkdir(parents=True, exist_ok=True)
    if not args.execute:
        (G2 / "PLAN_DRY_RUN.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print("DRY-RUN: n_tasks", plan["n_tasks"], "by_status", plan["by_status"],
              "flops_ready %.3e" % plan["flops_ready"])
        for t in tasks[:6]:
            print(t["run_id"], t["status"], " ".join(t["argv"])[:220])
        with open(G2 / "PLAN_DRY_RUN.txt", "w", encoding="utf-8") as f:
            for t in tasks:
                f.write(f"{t['run_id']}\t{t['status']}\t{t['kind']}\t{t['flops']:.3e}\n")
    else:
        slots = None
        if args.gpu_slots:
            slots = {k: int(v) for k, v in (s.split(":") for s in args.gpu_slots.split(","))}
        fails = run_pool(tasks, gpus=tuple(args.gpus.split(",")), max_per_gpu=args.max_per_gpu,
                         slots=slots)
        print("EXECUTE done; fails:", fails)


if __name__ == "__main__":
    main()
