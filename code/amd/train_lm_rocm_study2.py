"""SFRT language-model training script (ROCm/bf16 variant, configurable 10M/100M).

Modes:
  schedule=wsd : warmup -> stable -> cosine (over --lr-norm-steps) -> constant lr-min (extended phase)
  schedule=sft : warmup -> constant lr (for SFT runs)

Single GPU, bf16 autocast (GradScaler disabled), AdamW (decoupled WD), grad clip 1.0.
Checkpoints: full state (model/opt/scaler/step/pos/rng) at --save-at / --save-every steps.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


# ----------------------------- model -----------------------------
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        return y.to(dt)


def precompute_rope(seq_len, head_dim, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(seq_len).float()
    f = torch.outer(pos, inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    # x: (B,H,T,Dh)
    dh = x.shape[-1]
    x1, x2 = x[..., : dh // 2], x[..., dh // 2:]
    c = cos[None, None, :, :].to(x.dtype)
    s = sin[None, None, :, :].to(x.dtype)
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    return torch.cat([o1, o2], dim=-1)


class Block(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.n2 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.w1 = nn.Linear(d, ff, bias=False)
        self.w2 = nn.Linear(d, ff, bias=False)
        self.w3 = nn.Linear(ff, d, bias=False)
        self.h = h
        self.dh = d // h

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.permute(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.proj(y)
        h2 = self.n2(x)
        x = x + self.w3(F.silu(self.w1(h2)) * self.w2(h2))
        return x


class LM(nn.Module):
    def __init__(self, V=8192, d=320, L=6, H=8, ff=853, T=512):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([Block(d, H, ff) for _ in range(L)])
        self.norm = RMSNorm(d)
        self.T = T
        cos, sin = precompute_rope(T, d // H)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, idx, targets=None):
        x = self.emb(idx)
        B, T = idx.shape
        cos, sin = self.cos[:T], self.sin[:T]
        for b in self.blocks:
            x = b(x, cos, sin)
        x = self.norm(x)
        logits = F.linear(x, self.emb.weight)
        loss = None
        if targets is not None:
            # audit_g1/bench_variant.py: avoid explicit logits.float() copy; under autocast
            # cross_entropy still computes in fp32 (same numerics, ~4% faster step)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=-100)
        return logits, loss


def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Embedding)):
        nn.init.normal_(m.weight, 0.0, 0.02)


# ----------------------------- schedule -----------------------------
def lr_at(step: int, a) -> float:
    if a.schedule == "sft":
        warm = max(1, int(math.ceil(a.warmup_frac * a.steps)))
        if step < warm:
            return a.lr * (step + 1) / warm
        return a.lr
    # wsd
    s = a.lr_norm_steps
    warm = max(1, int(round(a.warmup_frac * s)))
    dec_start = int((1.0 - a.cos_frac) * s)  # 90% point: 5493 for s=6104
    if step < warm:
        return a.lr * (step + 1) / warm
    if step < dec_start:
        return a.lr
    if step < s:
        frac = (step - dec_start) / max(1, s - dec_start)
        return a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * frac))
    return a.lr_min


# ----------------------------- data -----------------------------
class Batcher:
    def __init__(self, data_path: str, seq_len: int, micro_seqs: int, wrap: bool = False):
        self.data = np.memmap(data_path, dtype=np.uint16, mode="r")
        self.N = len(self.data)
        self.T = seq_len
        self.S = micro_seqs
        self.n = micro_seqs * seq_len
        self.wrap = wrap

    def get(self, pos: int):
        n = self.n
        if self.wrap:
            idx = (pos + np.arange(n)) % self.N
            x = self.data[idx].astype(np.int64)
            y = self.data[(idx + 1) % self.N].astype(np.int64)
            return (torch.from_numpy(x.reshape(self.S, self.T)),
                    torch.from_numpy(y.reshape(self.S, self.T)))
        x = np.zeros(n, dtype=np.int64)
        y = np.full(n, -100, dtype=np.int64)
        ax = min(n, self.N - pos)
        if ax > 0:
            x[:ax] = self.data[pos:pos + ax]
        ay = min(n, self.N - pos - 1)
        if ay > 0:
            y[:ay] = self.data[pos + 1:pos + 1 + ay]
        tx = torch.from_numpy(x.reshape(self.S, self.T))
        ty = torch.from_numpy(y.reshape(self.S, self.T))
        return tx, ty


@torch.no_grad()
def eval_loss(model, data_path, seq_len, micro_seqs, max_tokens, device="cuda"):
    d = np.memmap(data_path, dtype=np.uint16, mode="r")
    n = min(max_tokens, len(d))
    total_loss = 0.0
    total_cnt = 0
    step = micro_seqs * seq_len
    for pos in range(0, max(0, n - 1), step):
        m = min(step, n - pos - 1)
        if m <= 0:
            break
        x = np.zeros(step, dtype=np.int64)
        y = np.full(step, -100, dtype=np.int64)
        x[:m] = d[pos:pos + m]
        y[:m] = d[pos + 1:pos + 1 + m]
        tx = torch.from_numpy(x.reshape(micro_seqs, seq_len)).to(device)
        ty = torch.from_numpy(y.reshape(micro_seqs, seq_len)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(tx, ty)
        cnt = int((ty != -100).sum().item())
        total_loss += float(loss.item()) * cnt
        total_cnt += cnt
    return total_loss / max(1, total_cnt)


# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lr-min", type=float, default=6e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--cos-frac", type=float, default=0.10)
    ap.add_argument("--lr-norm-steps", type=int, default=6104)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--schedule", choices=["wsd", "sft"], default="wsd")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--d", type=int, default=320)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff", type=int, default=853)
    ap.add_argument("--micro-seqs", type=int, default=16)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--save-at", default="")
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--eval-tokens", type=int, default=100000)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init-from", default="", help="load model weights only (fresh optimizer/SFT)")
    ap.add_argument("--layerwise-norm-ref", default="", help="JSON of ref Frobenius norms for per-tensor LR scaling")
    ap.add_argument("--wrap", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    model = LM(V=args.vocab, d=args.d, L=args.layers, H=args.heads, ff=args.ff, T=args.seq_len)
    model.apply(init_weights)
    model = model.to("cuda")
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cuda")
        model.load_state_dict(ck0["model"])
        print("init from", args.init_from, flush=True)
    nparams = sum(p.numel() for p in model.parameters())
    decay, nodecay = [], []
    if args.layerwise_norm_ref:
        ref_norms = json.loads(Path(args.layerwise_norm_ref).read_text(encoding="utf-8"))
        groups = []
        for name, p in model.named_parameters():
            if p.ndim >= 2:
                decay.append(p)
                cur_n = float(p.detach().float().norm().item())
                scale = cur_n / ref_norms[name] if name in ref_norms and ref_norms[name] > 0 else 1.0
                groups.append({"params": [p], "weight_decay": args.wd, "lr_scale": scale})
            else:
                nodecay.append(p)
                groups.append({"params": [p], "weight_decay": 0.0, "lr_scale": 1.0})
        opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    else:
        for p in model.parameters():
            (decay if p.ndim >= 2 else nodecay).append(p)
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args.wd, "lr_scale": 1.0},
             {"params": nodecay, "weight_decay": 0.0, "lr_scale": 1.0}],
            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    batcher = Batcher(args.data, args.seq_len, args.micro_seqs, wrap=args.wrap)
    tokens_per_step = args.micro_seqs * args.accum * args.seq_len
    save_at = [int(x) for x in args.save_at.split(",") if x.strip()]
    logf = open(out / "train_log.jsonl", "a", encoding="utf-8")
    logf.write(json.dumps({"event": "start", "nparams": nparams, "wd": args.wd, "lr": args.lr,
                           "seed": args.seed, "steps": args.steps,
                           "tokens_per_step": tokens_per_step, "args": vars(args)}) + "\n")
    logf.flush()

    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cuda")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
        # ENG-01 fix (G1 audit): load_state_dict restores param-group weight_decay from
        # the checkpoint. Re-apply our rule: group0 (ndim>=2) -> args.wd, group1 -> 0.
        ck_wd = (ck.get("config") or {}).get("wd")
        for i, g in enumerate(opt.param_groups):
            g["weight_decay"] = args.wd if i == 0 else 0.0
        print("resumed from", args.resume, "step", step,
              "| resume wd: ckpt", ck_wd, "-> args.wd", args.wd, flush=True)

    def param_norm():
        return float(torch.sqrt(sum((p.detach().float() ** 2).sum() for p in decay)).item())

    t0 = time.time()
    pos = step * tokens_per_step
    for s in range(step, args.steps):
        lr = lr_at(s, args)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_scale", 1.0)
        opt.zero_grad(set_to_none=True)
        for mb in range(args.accum):
            tx, ty = batcher.get(pos + mb * args.micro_seqs * args.seq_len)
            tx = tx.to("cuda", non_blocking=True)
            ty = ty.to("cuda", non_blocking=True)
            if int((ty != -100).sum()) == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(tx, ty)
            # Disclosure: microbatch losses are summed over args.accum before
            # clip_grad_norm_(..., args.grad_clip) rather than divided by args.accum,
            # making the effective mean-gradient clip threshold grad_clip / accum
            # (0.25 at accum=4; identical micro_seqs=16, accum=4 across 100M runs).
            # Kept unchanged here to remain faithful to the archived/ongoing 100M runs.
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        pos += tokens_per_step
        if (s + 1) % args.log_every == 0 or s == 0:
            rec = {"step": s + 1, "loss": float(loss.item()), "lr": lr,
                   "grad_norm": float(gn), "elapsed": round(time.time() - t0, 1),
                   "tokens": (s + 1) * tokens_per_step}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
        if args.eval_every and ((s + 1) % args.eval_every == 0 or s + 1 == args.steps):
            v = eval_loss(model, args.val, args.seq_len, args.micro_seqs, args.eval_tokens)
            rec = {"step": s + 1, "val_loss": v, "eval": True}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print("eval", rec, flush=True)
        do_save = (s + 1) in save_at or (args.save_every and (s + 1) % args.save_every == 0)
        if do_save:
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                  "step": s + 1, "pos": pos, "wd": args.wd, "lr": args.lr, "seed": args.seed,
                  "param_norm": param_norm(),
                  "torch_rng": torch.get_rng_state(),
                  "numpy_rng": np.random.get_state()[1].tolist(),
                  "numpy_rng_pos": int(np.random.get_state()[2]),
                  "config": vars(args)}
            torch.save(ck, out / f"ckpt_{s+1}.pt")
            logf.write(json.dumps({"step": s + 1, "saved": f"ckpt_{s+1}.pt",
                                   "param_norm": ck["param_norm"]}) + "\n")
            logf.flush()
            print("saved", s + 1, "param_norm", ck["param_norm"], flush=True)

    logf.write(json.dumps({"event": "done", "steps": args.steps, "elapsed": round(time.time() - t0, 1)}) + "\n")
    logf.close()
    print("done", args.steps, "steps in", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
