"""SFRT 2.5 G0: tokenize all datasets into uint16 .bin files with SentencePiece BPE-8192.

Outputs in data/tok:
  pretrain.bin   800,000,000 tokens   (FineWeb shard 000, docs 0..k, doc-truncated at exact budget)
  val.bin          5,000,000
  test.bin         5,000,000
  retention.bin    5,000,000          (continues after test in FineWeb shard 000)
  ood_code.bin     2,000,000          (codeparrot-clean-valid, python code)
  new_task.bin    20,000,000          (wikitext-103 train)
  new_task_eval.bin  (wikitext-103 validation, all tokens)
  sft.bin          up to 20,000,000   (alpaca + dolly + oasst1)
Docs are separated by the spm EOS id. Token ids are uint16 (vocab 8192).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
TOK = ROOT / "data" / "tok"
TOK.mkdir(parents=True, exist_ok=True)
SP_MODEL = str(ROOT / "data" / "tokenizer" / "spm.model")
EOS = 2
NPROC = min(16, os.cpu_count() or 8)
_sp = None


def _init_worker():
    global _sp
    _sp = spm.SentencePieceProcessor(model_file=SP_MODEL)


def encode_batch(texts):
    out = []
    sp = _sp
    for t in texts:
        ids = sp.encode(t, out_type=int, add_bos=False, add_eos=False)
        if ids:
            out.append(ids + [EOS])
    return out


def write_sinks(pool, batches, specs, outdir, label):
    written = {specs[0][0]: 0}
    doc_counts = {specs[0][0]: 0}
    bounds = {specs[0][0]: []}
    idx = 0
    fh = open(outdir / (specs[0][0] + ".bin"), "wb")
    remaining = specs[0][1]
    total = 0
    t0 = time.time()
    for enc_list in pool.imap(encode_batch, batches, chunksize=1):
        for ids in enc_list:
            arr = np.asarray(ids, dtype=np.uint16)
            pos = 0
            while pos < len(arr) and idx < len(specs):
                cur_name = specs[idx][0]
                take = min(len(arr) - pos, remaining)
                fh.write(arr[pos:pos + take].tobytes())
                written[cur_name] += int(take)
                doc_counts[cur_name] += 1
                remaining -= take
                pos += take
                total += take
                if remaining == 0:
                    bounds[cur_name].append(written[cur_name])
                    fh.close()
                    idx += 1
                    if idx < len(specs):
                        name = specs[idx][0]
                        written[name] = 0
                        doc_counts[name] = 0
                        bounds[name] = []
                        fh = open(outdir / (name + ".bin"), "wb")
                        remaining = specs[idx][1]
                    continue
                # remaining > 0 here => take consumed the rest of the doc
                if pos == len(arr):
                    bounds[cur_name].append(written[cur_name])
        if idx >= len(specs):
            break
        if total and total % 50_000_000 < 300000:
            print(f"  [{label}] wrote {total/1e6:.1f}M tokens, {time.time()-t0:.0f}s", flush=True)
    fh.close()
    pool.terminate()
    if idx < len(specs):
        raise RuntimeError(f"data exhausted: written={written} next={specs[idx]}")
    for name, _ in specs:
        np.save(outdir / (name + ".docs.npy"), np.asarray(bounds[name], dtype=np.int64))
    print(f"  [{label}] DONE {written} docs={doc_counts} time={time.time()-t0:.0f}s", flush=True)
    return written, doc_counts


def _batches_parquet(path, col, bs=512):
    pf = pq.ParquetFile(path)
    for b in pf.iter_batches(batch_size=bs, columns=[col]):
        lst = [t for t in b.column(0).to_pylist() if t]
        if lst:
            yield lst


def fineweb_batches():
    yield from _batches_parquet(RAW / "fineweb" / "000_00000.parquet", "text")


def code_batches():
    with gzip.open(RAW / "code_ood" / "codeparrot-clean-valid.json.gz", "rt", encoding="utf-8") as f:
        buf = []
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            c = o.get("content")
            if c:
                buf.append(c)
            if len(buf) >= 256:
                yield buf
                buf = []
        if buf:
            yield buf


def wikitext_batches(fname):
    yield from _batches_parquet(RAW / "wikitext" / fname, "text")


def sft_batches():
    # alpaca
    for b in _batches_parquet(RAW / "instruct" / "alpaca.parquet", "text", 256):
        yield b
    # dolly
    buf = []
    with open(RAW / "instruct" / "dolly-15k.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            inst, ctx, resp = o.get("instruction", ""), o.get("context", ""), o.get("response", "")
            s = f"### Instruction:\n{inst}\n\n"
            if ctx:
                s += f"### Context:\n{ctx}\n\n"
            s += f"### Response:\n{resp}"
            buf.append(s)
            if len(buf) >= 256:
                yield buf
                buf = []
    if buf:
        yield buf
        buf = []
    # oasst1 ready messages
    with gzip.open(RAW / "instruct" / "oasst1_ready.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            t = o.get("text")
            if t:
                buf.append(f"<|{o.get('role','user')}|>\n{t}")
            if len(buf) >= 256:
                yield buf
                buf = []
    if buf:
        yield buf


def main():
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    pool = Pool(NPROC, initializer=_init_worker)
    try:
        if which in ("all", "pretrain"):
            specs = [("pretrain", 800_000_000), ("val", 5_000_000), ("test", 5_000_000), ("retention", 5_000_000)]
            print("== fineweb ->", specs, flush=True)
            write_sinks(pool, fineweb_batches(), specs, TOK, "fineweb")
            pool = Pool(NPROC, initializer=_init_worker)
        if which in ("all", "ood"):
            print("== ood code", flush=True)
            write_sinks(pool, code_batches(), [("ood_code", 2_000_000)], TOK, "code")
            pool = Pool(NPROC, initializer=_init_worker)
        if which in ("all", "newtask"):
            print("== wikitext train -> new_task", flush=True)
            write_sinks(pool, wikitext_batches("train-00000-of-00002.parquet") if False else (b for i in range(2) for b in wikitext_batches(f"train-0000{i}-of-00002.parquet")),
                        [("new_task", 20_000_000)], TOK, "wikitext_train")
            pool = Pool(NPROC, initializer=_init_worker)
            print("== wikitext validation -> new_task_eval", flush=True)
            cnt = 0
            nbounds = []
            with open(TOK / "new_task_eval.bin", "wb") as fh:
                for enc_list in pool.imap(encode_batch, wikitext_batches("validation-00000-of-00001.parquet"), chunksize=1):
                    for ids in enc_list:
                        a = np.asarray(ids, dtype=np.uint16)
                        fh.write(a.tobytes())
                        cnt += len(a)
                        nbounds.append(cnt)
            np.save(TOK / "new_task_eval.docs.npy", np.asarray(nbounds, dtype=np.int64))
            print("  new_task_eval tokens:", cnt, "docs:", len(nbounds), flush=True)
            pool = Pool(NPROC, initializer=_init_worker)
        if which in ("all", "sft"):
            print("== sft", flush=True)
            write_sinks(pool, sft_batches(), [("sft", 20_000_000)], TOK, "sft")
            pool = Pool(NPROC, initializer=_init_worker)
    finally:
        try:
            pool.terminate()
        except Exception:
            pass

    counts = {}
    for p in sorted(TOK.glob("*.bin")):
        counts[p.name] = {"tokens": p.stat().st_size // 2,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (TOK / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    main()
