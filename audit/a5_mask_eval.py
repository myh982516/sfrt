"""A5 mask sensitivity (E1): evaluate the 10 H7 checkpoints on ood_code with
13-gram-overlap tokens (covered_ood.npy) removed from the loss mean. CPU only, no GPU."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str((ROOT / "code") if (ROOT / "code").exists() else (ROOT / "scripts")))
from train_lm import LM  # noqa: E402

TOK = ROOT / "data" / "tok"
OUT = Path(__file__).resolve().parent
SEQ = 512
MICRO = 8  # windows per forward


def load_ckpt(path):
    ck = torch.load(path, map_location="cpu")
    m = LM()
    m.load_state_dict(ck["model"])
    m.eval()
    return m


@torch.no_grad()
def eval_masked(model, tokens, covered, limit=None):
    n = len(tokens)
    starts = list(range(0, n - 1, SEQ))
    if limit is not None:
        starts = starts[: max(1, limit // SEQ)]
    total_sum = total_cnt = m_sum = m_cnt = c_sum = c_cnt = 0
    for i in range(0, len(starts), MICRO):
        chunk = starts[i:i + MICRO]
        xs = np.zeros((len(chunk), SEQ), dtype=np.int64)
        ys = np.full((len(chunk), SEQ), -100, dtype=np.int64)
        tidx = np.zeros((len(chunk), SEQ), dtype=np.int64)
        for b, s in enumerate(chunk):
            m = min(SEQ, n - s - 1)
            xs[b, :m] = tokens[s:s + m]
            ys[b, :m] = tokens[s + 1:s + 1 + m]
            tidx[b, :m] = np.arange(s + 1, s + 1 + m)
        x = torch.from_numpy(xs); y = torch.from_numpy(ys)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").reshape(y.shape)
        valid = (y != -100).numpy()
        cov = covered[tidx] & valid
        l = loss.numpy()
        total_sum += float(l[valid].sum()); total_cnt += int(valid.sum())
        if cov.any():
            m_sum += float(l[cov].sum()); m_cnt += int(cov.sum())
        un = valid & ~cov
        c_sum += float(l[un].sum()); c_cnt += int(un.sum())
    return {"sum": total_sum, "cnt": total_cnt, "masked_sum": m_sum, "masked_cnt": m_cnt,
            "unmasked_sum": c_sum, "unmasked_cnt": c_cnt}


def main():
    tokens = np.memmap(TOK / "ood_code.bin", dtype=np.uint16, mode="r")
    covered = np.load(OUT / "covered_ood.npy")
    assert len(tokens) == len(covered), (len(tokens), len(covered))
    paths = {}
    for s in range(5):
        paths[f"E-{s}"] = ROOT / "runs" / "g2" / f"E-s{s}" / "ckpt_24415.pt"
    paths["A-0"] = ROOT / "runs" / "g1" / "a_wd0.1_s0" / "ckpt_24415.pt"
    for s in range(1, 5):
        paths[f"A-{s}"] = ROOT / "runs" / "g2" / f"A-0.1-s{s}" / "ckpt_24415.pt"
    limit = None
    if len(sys.argv) > 1:
        limit = int(sys.argv[1])
    res = {}
    for name, p in paths.items():
        t0 = time.time()
        m = load_ckpt(p)
        r = eval_masked(m, tokens, covered, limit)
        r["full_mean"] = r["sum"] / r["cnt"]
        r["covered_mean"] = r["masked_sum"] / max(1, r["masked_cnt"])
        r["masked_E1"] = r["unmasked_sum"] / max(1, r["unmasked_cnt"])
        r["masked_delta"] = r["masked_E1"] - r["full_mean"]
        r["covered_in_eval"] = r["masked_cnt"]; r["eval_tokens"] = r["cnt"]
        res[name] = r
        print(name, "full", round(r["full_mean"], 6), "maskedE1", round(r["masked_E1"], 6),
              "delta", round(r["masked_delta"], 6), "cov_tok", r["masked_cnt"], "sec", round(time.time() - t0, 1), flush=True)
        del m
    if limit is None:
        (OUT / "a5_mask_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        E = np.array([res[f"E-{s}"]["masked_E1"] for s in range(5)])
        A = np.array([res[f"A-{s}"]["masked_E1"] for s in range(5)])
        d = E - A
        import itertools
        signs = np.array(list(itertools.product([-1, 1], repeat=5)))
        perm = (signs * d).mean(axis=1)
        out = {"masked_delta": d.tolist(), "mean": float(d.mean()),
               "p_one_sided_pred": float((perm <= d.mean() + 1e-15).mean()),
               "p_two_sided": float((np.abs(perm) >= abs(d.mean()) - 1e-15).mean())}
        print("MASKED H7", json.dumps(out))
        (OUT / "a5_mask_h7.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
