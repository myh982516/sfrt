"""G2 progress checker: summarize runs/g2/A-* and optionally append a row to run_g2_progress.md."""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
G2 = ROOT / "runs" / "g2"
LOG = ROOT / "run_g2_progress.md"


def summarize():
    runs = sorted(glob.glob(str(G2 / "A-*")) + glob.glob(str(G2 / "E-*")))
    rows = []
    for d in runs:
        p = os.path.join(d, "train_log.jsonl")
        last_step = None
        last_t = None
        done = False
        bad = False
        last_event = ""
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                last_event = r.get("event", "")
                if "step" in r:
                    last_step = r["step"]
                if r.get("event") == "done":
                    done = True
                if r.get("loss") is not None and (r["loss"] != r["loss"]):
                    bad = True
                if r.get("val_loss") is not None and (r["val_loss"] != r["val_loss"]):
                    bad = True
            last_t = os.path.getmtime(p)
        active = bool(last_t and (time.time() - last_t <= 600))
        stale = (not done) and active is False and last_event == "start" and (time.time() - last_t > 3600)
        rows.append({"run": os.path.basename(d), "step": last_step, "done": done,
                     "nan": bad, "stale": bool(stale), "active": active, "mtime": last_t})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    rows = summarize()
    adone = sum(1 for r in rows if r["done"] and r["run"].startswith("A-"))
    edone = sum(1 for r in rows if r["done"] and r["run"].startswith("E-"))
    running = [r for r in rows if not r["done"] and r.get("active")]
    bad = [r for r in rows if r["nan"]]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    desc = ", ".join(f"{r['run'].replace('A-', '').replace('E-', 'E')}={r['step']}" for r in running[:8])
    if len(running) > 8:
        desc += f", ...(+{len(running)-8})"
    print(f"{now} A={adone}/20 E={edone}/5 running={len(running)} bad={len(bad)} | {desc}")
    if args.append:
        line = f"| {now} | A {adone}/20, E {edone}/5 | {desc or '-'} | " \
               f"{'NaN:'+str([r['run'] for r in bad]) if bad else ''} |\n"
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line)
        print("appended to", LOG)


if __name__ == "__main__":
    main()
