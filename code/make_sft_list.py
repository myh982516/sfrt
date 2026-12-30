"""SFRT 2.5 SFT job list generator.

Reads exp_matrix.csv and writes sft_run_list.csv:
  E1 grid: 50 checkpoints x 3 LR on `sft`            (150)
  E2 grid: 50 checkpoints x 3 LR on `new_task`       (150)
  E  arm : 5 seeds x 3 LR on `sft`                   ( 15)
  B (H6) : 6 new cells x 5 seeds, lr = lr*          ( 30)
  X      : 3 anchor cells x 5 seeds, lr = lr*        ( 15, exploratory, not in mandatory budget)

SFT freeze (see sfrt2.5.md 5.5): batch 32768 tokens, 611 steps, warmup 2%,
constant lr afterwards, eval every 12 steps (50 points), post_wd from cell.
G1 calibration: rows with seed == 0 in the E1/E2 grids (30 + 30 runs) are
the same runs (subset) -- flagged g1_calib=yes and not double-counted.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = (ROOT / "results") if (ROOT / "results").exists() else Path(__file__).resolve().parent
MATRIX = BASE / "exp_matrix.csv"
OUT = BASE / "sft_run_list.csv"

STEPS = 611          # 20,000,000 tokens / 32,768
EVAL_EVERY = 12      # 50 points: 12,24,...,600 + final 611
SEEDS = range(5)


def lr_list(s: str) -> list[str]:
    return [x for x in s.split(";") if x]


def main() -> None:
    rows = list(csv.DictReader(MATRIX.open(encoding="utf-8")))
    out: list[dict] = []

    def add(**kw):
        out.append(dict(run_id="", phase="", channel="", cell_id="", source_cell="",
                        seed="", lr="", post_wd="", sft_dataset="", steps_to_run=STEPS,
                        eval_every=EVAL_EVERY, g1_calib="", role="mandatory", note="")
                 | kw)

    for r in rows:
        ch = r["channel"]
        cell = r["cell_id"]
        post = r["post_wd"]
        grid = lr_list(r["sft_lr_grid"])
        if ch == "A":
            for seed in SEEDS:
                for i, lr in enumerate(grid):
                    add(run_id=f"S1-{cell}-s{seed}-lr{i}", phase="E1", channel="A",
                        cell_id=f"S1-{cell}-s{seed}-lr{i}", source_cell=cell, seed=seed,
                        lr=lr, post_wd=post, sft_dataset="sft",
                        g1_calib="yes" if seed == 0 else "")
                    add(run_id=f"S2-{cell}-s{seed}-lr{i}", phase="E2", channel="A",
                        cell_id=f"S2-{cell}-s{seed}-lr{i}", source_cell=cell, seed=seed,
                        lr=lr, post_wd=post, sft_dataset="new_task",
                        g1_calib="yes" if seed == 0 else "")
        elif ch == "E":
            for seed in SEEDS:
                for i, lr in enumerate(grid):
                    add(run_id=f"SE-{cell}-s{seed}-lr{i}", phase="E1", channel="E",
                        cell_id=f"SE-{cell}-s{seed}-lr{i}", source_cell=cell, seed=seed,
                        lr=lr, post_wd=post, sft_dataset="sft",
                        note="E arm SFT (E1 instrument)")
                    add(run_id=f"S2E-{cell}-s{seed}-lr{i}", phase="E2", channel="E",
                        cell_id=f"S2E-{cell}-s{seed}-lr{i}", source_cell=cell, seed=seed,
                        lr=lr, post_wd=post, sft_dataset="new_task",
                        note="E arm SFT (E2; H7 secondary; user-approved 2.6.1, +1.8e16)")
        elif ch == "B":
            for seed in SEEDS:
                add(run_id=f"SB-{cell}-s{seed}", phase="H6", channel="B",
                    cell_id=f"SB-{cell}-s{seed}", source_cell=cell, seed=seed,
                    lr="lr*", post_wd=post, sft_dataset="sft",
                    note="Channel B new cell (1 LR = shared lr*)")
        elif ch == "X":
            for seed in SEEDS:
                add(run_id=f"SX-{cell}-s{seed}", phase="X", channel="X",
                    cell_id=f"SX-{cell}-s{seed}", source_cell=cell, seed=seed,
                    lr="lr*", post_wd=post, sft_dataset="sft",
                    role="exploratory", note="anchor alpha; not in mandatory budget")

    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    import collections
    cnt = collections.Counter(r["phase"] for r in out)
    print("rows:", len(out), dict(cnt))
    print("roles:", dict(collections.Counter(r["role"] for r in out)))
    mandatory = [r for r in out if r["role"] == "mandatory"]
    flops = len(mandatory) * 6 * 10_000_000 * 20_000_000
    print("mandatory SFT runs:", len(mandatory), "flops:", f"{flops:.3e}")
    print("g1_calib rows:", sum(1 for r in out if r["g1_calib"] == "yes"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
