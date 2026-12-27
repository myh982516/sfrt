"""Self-contained throughput benchmark for the AMD MI300X (ROCm + bf16).

Paste into the notebook (or run: python amd_bench_mi300x.py).
Measures tokens/s and FLOPs/s for two configs:
  10M  : L=6, d=320, H=8,  ff=853
  100M : L=10, d=768, H=12, ff=3072
"""
import math, time
import torch
import torch.nn.functional as F

V, T = 8192, 512


class RMSNorm(torch.nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(d)); self.d, self.eps = d, eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class Block(torch.nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.d = d
        self.h, self.dh = h, d // h
        self.qkv = torch.nn.Linear(d, 3 * d, bias=False)
        self.proj = torch.nn.Linear(d, d, bias=False)
        self.w1 = torch.nn.Linear(d, ff, bias=False)
        self.w2 = torch.nn.Linear(ff, d, bias=False)
        self.g = torch.nn.Linear(d, ff, bias=False)
        self.n1 = RMSNorm(d); self.n2 = RMSNorm(d)
    def forward(self, x):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).split(self.d, -1)
        q = q.view(B, L, self.h, self.dh).transpose(1, 2)
        k = k.view(B, L, self.h, self.dh).transpose(1, 2)
        v = v.view(B, L, self.h, self.dh).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(a)
        x = x + self.w2(F.silu(self.g(self.n2(x))) * self.w1(self.n2(x)))
        return x


class LM(torch.nn.Module):
    def __init__(self, L, d, H, ff):
        super().__init__()
        self.emb = torch.nn.Embedding(V, d)
        self.blocks = torch.nn.ModuleList([Block(d, H, ff) for _ in range(L)])
        self.norm = RMSNorm(d)
    def forward(self, idx, tgt):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        logits = F.linear(self.norm(x), self.emb.weight)
        return F.cross_entropy(logits.view(-1, V), tgt.view(-1), ignore_index=-100)


def bench(L, d, H, ff, micro, steps=6):
    torch.manual_seed(0)
    m = LM(L, d, H, ff).cuda()
    nparams = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, betas=(0.9, 0.95), eps=1e-8)
    x = torch.randint(0, V, (micro, T), device="cuda")
    y = torch.randint(0, V, (micro, T), device="cuda")
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = m(x, y)
        loss.backward(); opt.step()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = m(x, y)
        loss.backward(); opt.step()
    torch.cuda.synchronize(); dt = time.time() - t0
    toks = micro * T * steps / dt
    flops = 6 * nparams * micro * T * steps
    print(f"L={L} d={d} H={H} ff={ff} micro={micro} params={nparams/1e6:.1f}M  "
          f"tok/s={toks:,.0f}  step_s={dt/steps:.4f}  TFLOPs={flops/dt/1e12:.1f}  loss={loss.item():.3f}")
    del m, opt, x, y
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print("cuda_available:", torch.cuda.is_available(), "| device_count:", torch.cuda.device_count())
    try:
        print("device:", torch.cuda.get_device_name(0))
    except Exception as e:
        print("device_name err:", e)
    print("torch:", torch.__version__, "| ROCm:", getattr(torch.version, "hip", None))
    try:
        for args in [(6, 320, 8, 853, 16), (6, 320, 8, 853, 64),
                     (10, 768, 12, 3072, 8), (10, 768, 12, 3072, 16)]:
            try:
                bench(*args)
            except Exception as e:
                print("bench failed", args, repr(e), flush=True)
    finally:
        try:
            print("peak_alloc_GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2))
        except Exception:
            pass
