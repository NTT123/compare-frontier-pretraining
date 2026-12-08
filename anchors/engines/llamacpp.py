"""llama.cpp on one GPU, for the 13 models of 9-49B run as 4-bit (Q4_K_M) GGUF files on a 32 GB GPU.

Only the forward pass runs in llama.cpp: build/llama_score (csrc/llama_score.cpp, built by scripts/build_llamacpp.sh)
reads the token ids made by anchors.protocol and prints each file's total negative log-likelihood. Because short files
are packed into one batch as separate sequences, the first 32 files are also scored one per batch as a check.
"""
import os
import subprocess
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from ..models import ROOT, Model

BINARY = Path(os.environ.get("LLAMA_SCORE", ROOT / "build" / "llama_score"))
PACKING_CHECK_FILES = 32
PACKING_TOLERANCE_PCT = 0.5   # 4-bit batch-shape noise is ~0.1% on this total; a packing bug is orders larger


def run(gguf: str, sequences: list[list[int]], n_batch: int, n_ctx: int, one_per_batch: bool = False) -> list[float]:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.writelines(" ".join(map(str, seq)) + "\n" for seq in sequences)
    env = dict(os.environ, **({"LLAMA_SCORE_SINGLE": "1"} if one_per_batch else {}))
    try:
        r = subprocess.run([str(BINARY), gguf, f.name, str(n_batch), str(n_ctx)], env=env, capture_output=True,
                           text=True, errors="replace")
    finally:
        os.unlink(f.name)
    if r.returncode != 0:
        raise SystemExit(f"llama_score failed (exit code {r.returncode}):\n{r.stderr[-3000:]}")
    nll = [float(v) for v in r.stdout.split()]
    assert len(nll) == len(sequences), (len(nll), len(sequences))
    return nll


def score(model: Model, sequences: list[list[int]], n_batch: int = 2048, **_) -> list[float]:
    if not BINARY.exists():
        raise SystemExit(f"{BINARY} not found: run scripts/build_llamacpp.sh first")
    gguf = hf_hub_download(model.gguf_repo, model.gguf_file, revision=model.gguf_revision)
    n_ctx = max(4096, max(len(s) for s in sequences))
    nll = run(gguf, sequences, n_batch, n_ctx)
    single = run(gguf, sequences[:PACKING_CHECK_FILES], n_batch, n_ctx, one_per_batch=True)
    deviation = abs(sum(nll[:PACKING_CHECK_FILES]) / sum(single) - 1) * 100
    if deviation > PACKING_TOLERANCE_PCT:
        raise SystemExit(f"packed and one-file-per-batch scores differ by {deviation:.2f}% on the first files")
    return nll
