"""SFRT 2.5 G0: memory probe set (H1b / M4).

From pretrain documents (docs with >= 160 tokens) sample 1024 probes:
  ctx = last 128 tokens before suffix, suffix = last 32 tokens of the document.
Control probes: same construction from test docs (held-out, non-training).
Saves data/tok/mem_probe.npz with int32 arrays: train_ctx, train_suf, ctrl_ctx, ctrl_suf
and a small mem_probe.json meta.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "data" / "tok"
N_PROBES = 1024
CTX = 128
SUF = 32
SEED = 12345


def collect(name: str, n: int, rng: np.random.Generator):
    tok = np.memmap(TOK / f"{name}.bin", dtype=np.uint16, mode="r")
    bounds = np.load(TOK / f"{name}.docs.npy")
    starts = np.concatenate([[0], bounds[:-1]])
    lens = bounds - starts
    cand = np.nonzero((lens >= CTX + SUF) & (lens <= 4096))[0]
    sel = rng.choice(cand, size=min(n, len(cand)), replace=False)
    ctx = np.zeros((len(sel), CTX), dtype=np.int32)
    suf = np.zeros((len(sel), SUF), dtype=np.int32)
    for i, d in enumerate(sel):
        e = int(bounds[d])
        s = e - SUF
        c0 = s - CTX
        suf[i] = tok[s:e].astype(np.int32)
        ctx[i] = tok[c0:s].astype(np.int32)
    return ctx, suf, sel


def main():
    rng = np.random.default_rng(SEED)
    tr_ctx, tr_suf, tr_idx = collect("pretrain", N_PROBES, rng)
    rng2 = np.random.default_rng(SEED + 1)
    ct_ctx, ct_suf, ct_idx = collect("test", N_PROBES, rng2)
    np.savez(TOK / "mem_probe.npz", train_ctx=tr_ctx, train_suf=tr_suf,
             ctrl_ctx=ct_ctx, ctrl_suf=ct_suf)
    meta = {"seed": SEED, "n_train": int(len(tr_idx)), "n_ctrl": int(len(ct_idx)),
            "ctx": CTX, "suf": SUF,
            "construction": "last 32 tokens of doc as suffix, preceding 128 as ctx; docs with len in [160,4096]",
            "train_docs_idx": [int(x) for x in tr_idx[:10]],
            "note": "control from test.bin (non-training); frequency match approximate only"}
    (TOK / "mem_probe.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("mem_probe:", meta)


if __name__ == "__main__":
    main()
