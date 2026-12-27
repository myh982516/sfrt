"""H1b memory probe evaluation for one checkpoint.

For each ckpt: compute mean NLL of the 32-token suffix given the 128-token prefix,
for train probes (from pretrain docs) and control probes (from test docs).
mem_gap = ctrl_NLL - train_NLL  (positive => train suffixes more likely => memorization)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_lm import LM

TOK = Path(__file__).resolve().parent.parent / "data" / "tok"


def probe_nll(model, ctx, suf, device="cuda", bs=64):
    tot = 0.0
    cnt = 0
    with torch.no_grad():
        for i in range(0, len(ctx), bs):
            c = torch.from_numpy(ctx[i:i + bs].astype(np.int64)).to(device)
            s = torch.from_numpy(suf[i:i + bs].astype(np.int64)).to(device)
            seq = torch.cat([c, s], dim=1)  # (B,160)
            x = seq[:, :-1]  # 159
            y = seq[:, 1:]   # 159
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, _ = model(x)
            # suffix positions: y indices 127..158 (32 tokens)
            lg = logits[:, 127:159, :].float()
            tgt = y[:, 127:159]
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="sum")
            tot += float(loss.item())
            cnt += int(tgt.numel())
    return tot / max(1, cnt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()
    d = np.load(TOK / "mem_probe.npz")
    ck = torch.load(args.ckpt, map_location="cuda")
    model = LM().to("cuda")
    model.load_state_dict(ck["model"])
    model.eval()
    tr = probe_nll(model, d["train_ctx"], d["train_suf"])
    ct = probe_nll(model, d["ctrl_ctx"], d["ctrl_suf"])
    out = {"ckpt": args.ckpt, "train_nll": tr, "ctrl_nll": ct, "gap": ct - tr,
           "wd": ck.get("wd"), "step": ck.get("step")}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
