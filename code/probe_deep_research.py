"""Helper subprocess to compute 1-batch fp32 probes without holding CUDA in parent."""
import json
import sys
from pathlib import Path
import torch

SFRT = Path("<workspace>/sfrt")
LOCAL = Path("<workspace>/sfrt_local")
TOK = SFRT / "data" / "tok"
G1, G2 = SFRT / "runs" / "g1", SFRT / "runs" / "g2"
OUT = LOCAL / "deep_research_runs"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SFRT / "scripts"))
from train_lm import LM, Batcher
sys.path.insert(0, str(LOCAL))
from self_cal_sft import probe_grad_norm

WDS = [0.01, 0.03, 0.1, 0.3, 1.0]

def ckpt_path(wd: float, s: int, prog: str) -> Path:
    step = 6104 if prog == "T_norm" else 24415
    if s == 0:
        return G1 / f"a_wd{wd:g}_s0" / f"ckpt_{step}.pt"
    if prog == "T_norm" and wd == 0.1:
        return G1 / f"a_wd0.1_s{s}_tnorm" / "ckpt_6104.pt"
    return G2 / f"A-{wd:g}-s{s}" / f"ckpt_{step}.pt"

b_nt = Batcher(str(TOK / "new_task.bin"), 512, 16, wrap=True)
tx_nt, ty_nt = [x.cuda() for x in b_nt.get(0)]
probes_nt = {}
for wd in WDS:
    for s in range(5):
        ck = torch.load(ckpt_path(wd, s, "T_ext"), map_location="cuda", weights_only=False)
        m = LM().cuda(); m.load_state_dict(ck["model"])
        probes_nt[f"{wd:g}_{s}"] = probe_grad_norm(m, tx_nt, ty_nt)
        del m, ck

b_code = Batcher(str(TOK / "sft.bin"), 512, 16, wrap=True)
tx_c, ty_c = [x.cuda() for x in b_code.get(0)]
probes_c = {}
for prog in ("T_norm", "T_ext"):
    for wd in WDS:
        for s in range(1, 5):
            ck = torch.load(ckpt_path(wd, s, prog), map_location="cuda", weights_only=False)
            m = LM().cuda(); m.load_state_dict(ck["model"])
            probes_c[f"{prog}_{wd:g}_{s}"] = probe_grad_norm(m, tx_c, ty_c)
            del m, ck

(OUT / "deep_research_probes.json").write_text(
    json.dumps({"new_task": probes_nt, "ood_code": probes_c}, indent=2), encoding="utf-8"
)
print("PROBES_DONE", len(probes_nt), len(probes_c))
