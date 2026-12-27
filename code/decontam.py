"""SFRT 2.5 G0: 13-gram contamination check + doc-level removal.

- Build sorted union of 13-gram hashes of all eval sets.
- Scan pretrain (8e8 tokens) in chunks for hash matches.
- If hit: map to eval doc(s); remove those docs (doc boundaries from *.docs.npy);
  rewrite .bin and .docs.npy.
- Then pairwise 13-gram overlap among eval sets (report; remove from lexicographically later set if any).
Output: data/tok/decontam_report.json
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import numpy as np

np.seterr(over="ignore")
ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "data" / "tok"
N = 13
BASE = np.uint64(0x9E3779B185EBCA87)
SETS = ["val", "test", "retention", "ood_code", "new_task", "new_task_eval", "sft"]


def ngram_hashes(tok: np.ndarray) -> np.ndarray:
    m = len(tok) - N + 1
    if m <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(m, dtype=np.uint64)
    for j in range(N):
        h = h * BASE + tok[j:j + m].astype(np.uint64)
    return h


def load_set(name):
    tok = np.memmap(TOK / f"{name}.bin", dtype=np.uint16, mode="r")
    bounds = np.load(TOK / f"{name}.docs.npy")
    assert len(bounds) > 0 and int(bounds[-1]) == len(tok), (name, len(tok), bounds[-1])
    return tok, bounds


def remove_docs(name, tok_arr, bounds, bad_docs):
    if len(bad_docs) == 0:
        return 0
    keep = np.ones(len(bounds), dtype=bool)
    keep[bad_docs] = False
    lens = np.diff(np.concatenate([[0], bounds]))
    mask = np.repeat(keep, lens)
    new = tok_arr[mask]
    tmp = TOK / f"{name}.bin.tmp"
    with open(tmp, "wb") as f:
        f.write(new.tobytes())
    os.replace(tmp, TOK / f"{name}.bin")
    nb = np.cumsum(lens[keep])
    np.save(TOK / f"{name}.docs.npy", nb.astype(np.int64))
    return len(bad_docs)


def main():
    print("loading eval sets & hashing ...", flush=True)
    hashes = {}
    for name in SETS:
        tok, bounds = load_set(name)
        h = ngram_hashes(tok)
        hashes[name] = h
        print(f"  {name}: tokens={len(tok)} docs={len(bounds)} hashes={len(h)}", flush=True)
        del tok

    union = np.concatenate([hashes[n] for n in SETS])
    union.sort()
    print("union hashes:", len(union), flush=True)

    train = np.memmap(TOK / "pretrain.bin", dtype=np.uint16, mode="r")
    L = len(train)
    step = 20_000_000
    hit_vals = []
    hit_train_pos = []
    for start in range(0, L - N + 1, step):
        chunk = train[start: min(start + step + N - 1, L)]
        h = ngram_hashes(chunk)
        idx = np.searchsorted(union, h)
        idx_c = np.minimum(idx, len(union) - 1)
        eq = (union[idx_c] == h) & (idx < len(union))
        if eq.any():
            hit_vals.append(h[eq])
            hit_train_pos.append(np.nonzero(eq)[0] + start)
        print(f"  scanned {min(start+step, L)/1e6:.0f}M/{L/1e6:.0f}M hits_so_far="
              f"{sum(len(x) for x in hit_vals)}", flush=True)

    if hit_vals:
        hit_vals = np.unique(np.concatenate(hit_vals))
        hit_train_pos = np.concatenate(hit_train_pos)
        np.save(TOK / "decontam_hit_vals.npy", hit_vals)
        print("TOTAL train->eval 13-gram hits:", len(hit_train_pos),
              "unique hash values:", len(hit_vals), flush=True)
        # find docs in each eval set that contain a hit hash
        for name in SETS:
            h = hashes[name]
            positions = np.nonzero(np.isin(h, hit_vals))[0]
            if len(positions) == 0:
                continue
            tok, bounds = load_set(name)
            tok_arr = np.array(tok)
            del tok
            gc.collect()
            docs = np.unique(np.searchsorted(bounds, positions, side="right"))
            n_removed = remove_docs(name, tok_arr, bounds, docs)
            del tok_arr
            gc.collect()
            print(f"  {name}: positions={len(positions)} docs_removed={n_removed}", flush=True)
            # refresh hashes after removal
            tok2, b2 = load_set(name)
            hashes[name] = ngram_hashes(np.array(tok2))
            del tok2
            gc.collect()
            print(f"    new tokens={int(b2[-1])} docs={len(b2)} hashes={len(hashes[name])}", flush=True)
    else:
        print("NO train->eval 13-gram hits.", flush=True)

    # pairwise eval set overlaps (13-gram intersection)
    names = sorted(hashes)
    pairs = []
    sorted_h = {n: np.sort(hashes[n]) for n in names}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            A, B = sorted_h[a], sorted_h[b]
            if len(A) > len(B):
                A, B = B, A
            idx = np.searchsorted(B, A)
            idx_c = np.minimum(idx, len(B) - 1)
            eq = (B[idx_c] == A) & (idx < len(B))
            cnt = int(eq.sum())
            if cnt:
                print(f"  PAIR OVERLAP {a} vs {b}: {cnt} hashes", flush=True)
            pairs.append({"pair": [a, b], "overlap_hashes": cnt})

    report = {
        "n_gram": N,
        "sets": SETS,
        "train_eval_hits": int(len(hit_train_pos)) if hit_vals else 0,
        "pairwise": pairs,
    }
    (TOK / "decontam_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report written.", flush=True)


if __name__ == "__main__":
    main()
