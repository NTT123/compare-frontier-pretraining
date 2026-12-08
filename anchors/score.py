"""Score anchor models on the pilot data, one gzipped CSV of per-file scores per model.

    python -m anchors.score gpt2-124m gemma3-270m   # named models
    python -m anchors.score --engine hf              # every transformers model (one GPU)
    python -m anchors.score --engine llamacpp        # every 4-bit model (one GPU; scripts/build_llamacpp.sh first)
    python -m anchors.score --engine vllm            # models too large for one GPU (8 x H200 GPUs)

Scores are written to runs/ (--out), leaving the committed scores/ untouched, and each is compared with the pilot's.
"""
import argparse
import importlib
import math
import time
from pathlib import Path

from . import scores
from .data import DATA, load_docs
from .models import ENGINES, Model, select
from .protocol import load_tokenizer, start_token, token_ids

MAX_BITS_PER_BYTE = 1.5   # the weakest model, GPT-2 124M, scores 1.27; a broken model or engine scores far higher


def score_model(model: Model, docs: list[dict], out: Path, options: dict) -> None:
    tok = load_tokenizer(model)
    start = start_token(model, tok)
    ids = token_ids(tok, [d["text"] for d in docs])
    engine = importlib.import_module(f".engines.{model.engine}", __package__)
    t0 = time.time()
    nll = engine.score(model, [[start] + i for i in ids], **options)
    bpb = sum(nll) / sum(len(d["text"].encode()) for d in docs) / math.log(2)
    if bpb > MAX_BITS_PER_BYTE:
        raise SystemExit(f"{model.name}: {bpb:.3f} bits per byte is implausible; scores not written")
    path = scores.path_for(out, model.name)
    scores.write(path, docs, [len(i) for i in ids], nll)

    new = scores.read(path)
    line = (f"{model.name}: {model.engine} {model.precision}, start token {start} "
            f"{tok.convert_ids_to_tokens(start)!r}, {time.time() - t0:.0f}s; bits per byte "
            f"A {new.bits_per_byte('A'):.4f} B {new.bits_per_byte('B'):.4f}")
    pilot = scores.path_for(scores.SCORES, model.name)
    if pilot.exists() and pilot.resolve() != path.resolve():
        old = scores.read(pilot)
        diff = [100 * (new.bits_per_byte(k) / old.bits_per_byte(k) - 1) for k in "AB"]
        line += f"; vs pilot A {diff[0]:+.3f}% B {diff[1]:+.3f}%"
    print(line, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="model names from models.csv (default: all, or all of --engine)")
    ap.add_argument("--engine", choices=ENGINES, help="score every model of this engine")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=scores.RUNS)
    ap.add_argument("--force", action="store_true", help="rescore models that already have a score in --out")
    ap.add_argument("--gpu-memory-gib", type=float, help="hf: GPU memory for weights; the rest go to CPU memory")
    ap.add_argument("--tensor-parallel", type=int, help="vllm: GPUs per model (default: all)")
    a = ap.parse_args()

    docs = load_docs(a.data)
    options = {"gpu_memory_gib": a.gpu_memory_gib, "tensor_parallel": a.tensor_parallel}
    for model in select(a.names, a.engine):
        if scores.path_for(a.out, model.name).exists() and not a.force:
            print(f"{model.name}: already scored in {a.out}, skipped (--force to rescore)")
            continue
        score_model(model, docs, a.out, options)


if __name__ == "__main__":
    main()
