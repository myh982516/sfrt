"""Compute final G0 stats (tokens, docs, sha256) for data/tok/** and tokenizer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "data" / "tok"
TKD = ROOT / "data" / "tokenizer"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    stats = {}
    for b in sorted(TOK.glob("*.bin")):
        name = b.stem
        ntok = b.stat().st_size // 2
        dp = TOK / (name + ".docs.npy")
        ndoc = int(len(np.load(dp))) if dp.exists() else None
        stats[name] = {"tokens": int(ntok), "docs": ndoc, "sha256": sha(b)}
        print(name, stats[name], flush=True)
    for p in [TKD / "spm.model", TKD / "spm.vocab"]:
        if p.exists():
            stats[p.name] = {"sha256": sha(p), "bytes": p.stat().st_size}
    (TOK / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("written", TOK / "stats.json")


if __name__ == "__main__":
    main()
