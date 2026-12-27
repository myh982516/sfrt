"""G3 SFT grid progress: count runs/g3/* done / total."""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
G3 = ROOT / "runs" / "g3"
LOG = ROOT / "run_g3_progress.md"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    ds = sorted([d for d in glob.glob(str(G3 / "*")) if os.path.isdir(d)])
    done = 0
    running = []
    for d in ds:
        p = os.path.join(d, "train_log.jsonl")
        if not os.path.exists(p):
            continue
        txt = open(p, encoding="utf-8").read()
        if '"event": "done"' in txt:
            done += 1
        elif time.time() - os.path.getmtime(p) < 600:
            running.append(os.path.basename(d))
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    line = f"{now} g3_done={done}/{len(ds)} running={len(running)} | " + ", ".join(running[:4])
    print(line)
    if args.append:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"| {now} | {done}/{len(ds)} | {', '.join(running)[:200]} |\n")
        print("appended", LOG)


if __name__ == "__main__":
    main()
