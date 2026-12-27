"""SFRT 2.5 G0: train SentencePiece BPE tokenizer, vocab=8192 (byte_fallback).
NOTE: tokenizers 1.0.1 in this env has no training API; we use sentencepiece 0.2.3.
Sample: first ~200M chars of FineWeb shard 000 (streaming).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "tokenizer"
OUT.mkdir(parents=True, exist_ok=True)

SAMPLE = OUT / "sample.txt"
BUDGET_CHARS = 200_000_000


def build_sample():
    pf = pq.ParquetFile(RAW / "fineweb" / "000_00000.parquet")
    n = 0
    with open(SAMPLE, "w", encoding="utf-8") as f:
        for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
            for t in batch.column(0).to_pylist():
                if not t:
                    continue
                f.write(t.replace("\n", " ") + "\n")
                n += len(t)
            if n >= BUDGET_CHARS:
                break
            if n % 20_000_000 < 100_000:
                print(f"  sample chars={n/1e6:.0f}M", flush=True)
    print("sample written chars=%d size=%.1fMB" % (n, SAMPLE.stat().st_size / 1e6), flush=True)


def main():
    if not SAMPLE.exists() or SAMPLE.stat().st_size < 50_000_000:
        build_sample()
    t0 = time.time()
    print("training sentencepiece BPE 8192 ...", flush=True)
    spm.SentencePieceTrainer.train(
        input=str(SAMPLE),
        model_prefix=str(OUT / "spm"),
        vocab_size=8192,
        model_type="bpe",
        character_coverage=1.0,
        byte_fallback=True,
        num_threads=16,
        shuffle_input_sentence=False,
        minloglevel=2,
    )
    sp = spm.SentencePieceProcessor(model_file=str(OUT / "spm.model"))
    meta = {
        "vocab_size": sp.get_piece_size(),
        "unk_id": sp.unk_id(), "bos_id": sp.bos_id(), "eos_id": sp.eos_id(), "pad_id": sp.pad_id(),
        "model_type": "bpe", "byte_fallback": True,
        "train_chars_budget": BUDGET_CHARS,
        "time_s": round(time.time() - t0, 1),
    }
    (OUT / "spm_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("done:", meta, flush=True)


if __name__ == "__main__":
    main()
