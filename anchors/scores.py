"""Per-file scores: one gzipped CSV per model, one row per file (id, domain, n_bytes, n_tokens, nll in nats)."""
import csv
import gzip
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .models import ROOT

SCORES = ROOT / "scores"   # the pilot's scores, committed
RUNS = ROOT / "runs"       # new scores, kept apart so that the committed ones are never overwritten
FIELDS = ("id", "domain", "n_bytes", "n_tokens", "nll")


def path_for(folder: Path, name: str) -> Path:
    return folder / f"{name}.csv.gz"


def write(path: Path, docs: list[dict], n_tokens: list[int], nll: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        for d, n, v in zip(docs, n_tokens, nll):
            w.writerow([d["id"], d["domain"], len(d["text"].encode()), n, f"{v:.6f}"])


@dataclass
class Scores:
    ids: list[str]
    domain: np.ndarray     # "A" or "B" per file
    n_bytes: np.ndarray
    n_tokens: np.ndarray
    nll: np.ndarray        # nats per file

    def bits_per_byte(self, domain: str) -> float:
        m = self.domain == domain
        return self.nll[m].sum() / self.n_bytes[m].sum() / math.log(2)


def read(path: Path) -> Scores:
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    return Scores(ids=[r["id"] for r in rows], domain=np.array([r["domain"] for r in rows]),
                  n_bytes=np.array([int(r["n_bytes"]) for r in rows]),
                  n_tokens=np.array([int(r["n_tokens"]) for r in rows]),
                  nll=np.array([float(r["nll"]) for r in rows]))
