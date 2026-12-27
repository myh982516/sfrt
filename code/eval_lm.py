"""Evaluate a saved LM checkpoint on a .bin token file (mean next-token loss)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_lm import LM, eval_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokens", type=int, default=200000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--micro-seqs", type=int, default=16)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cuda")
    model = LM().to("cuda")
    model.load_state_dict(ck["model"])
    model.eval()
    v = eval_loss(model, args.data, args.seq_len, args.micro_seqs, args.tokens)
    out = {"ckpt": args.ckpt, "data": args.data, "tokens": args.tokens, "loss": v,
           "step": ck.get("step"), "wd": ck.get("wd")}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
