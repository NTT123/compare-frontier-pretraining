"""Reproduce every number in the article from the per-file scores; no GPU needed.

    python -m ruler.analysis                        # the committed pilot scores (scores/)
    python -m ruler.analysis --scores runs scores   # your own scores where you have them, the pilot's elsewhere

Prints each claim of the article next to the value computed here, and writes results/summary.json, results/models.csv
and docs/data.js (the article's chart).
"""
import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from . import scores
from .data import DATA
from .panel import ROOT, Model, load_panel

RESULTS = ROOT / "results"
CHART_DATA = ROOT / "docs" / "data.js"
NEAR_VERBATIM_BPB = 0.05      # a file compressed this well is close to memorized
MAX_NEAR_VERBATIM_PCT = 1.0   # the panel's rule: no model has more than 1% such files on either side
BOOTSTRAP_ROUNDS = 400


@dataclass
class Line:
    """Ordinary least squares y = a + b x, with a 90% prediction interval."""
    a: float
    b: float
    n: int
    sd: float      # residual standard deviation, n - 2 degrees of freedom
    xbar: float
    sxx: float
    t90: float     # two-sided 90% quantile of Student's t with n - 2 degrees of freedom

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray) -> "Line":
        n, xbar = len(x), x.mean()
        sxx = ((x - xbar) ** 2).sum()
        b = ((x - xbar) * (y - y.mean())).sum() / sxx
        a = y.mean() - b * xbar
        sd = math.sqrt(((y - a - b * x) ** 2).sum() / (n - 2))
        return cls(a, b, n, sd, xbar, sxx, student_t.ppf(0.95, n - 2))

    def __call__(self, x):
        return self.a + self.b * x

    def half_width(self, x):
        return self.t90 * self.sd * np.sqrt(1 + 1 / self.n + (x - self.xbar) ** 2 / self.sxx)


def leave_one_out(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each model's error (%) when predicted by the line fit on all the others, and whether it is inside the band."""
    err, inside = [], []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        line = Line.fit(x[keep], y[keep])
        err.append(100 * (math.exp(y[i] - line(x[i])) - 1))
        inside.append(abs(y[i] - line(x[i])) <= line.half_width(x[i]))
    return np.array(err), np.array(inside)


def sampling_noise(nll: np.ndarray, n_bytes: np.ndarray, domain: np.ndarray, seed: int = 0) -> float:
    """How much each model's distance from the line moves when the files are resampled (bootstrap), as a fraction."""
    def log_ratios(idx):
        return np.log(8 * math.log(2) * n_bytes[idx].sum() / nll[:, idx].sum(1))

    def residuals(ia, ib):
        x, y = log_ratios(ia), log_ratios(ib)
        line = Line.fit(x, y)
        return y - line(x)

    rng = np.random.default_rng(seed)
    ia, ib = np.flatnonzero(domain == "A"), np.flatnonzero(domain == "B")
    draws = np.array([residuals(rng.choice(ia, len(ia)), rng.choice(ib, len(ib))) for _ in range(BOOTSTRAP_ROUNDS)])
    return math.sqrt(np.mean(draws.var(0, ddof=1)))


def find_scores(folders: list[Path], name: str) -> Path:
    for folder in folders:
        if scores.path_for(folder, name).exists():
            return scores.path_for(folder, name)
    raise SystemExit(f"no scores for {name} in {', '.join(map(str, folders))}")


def license_header_pct(path: Path) -> dict | None:
    """Share of files with a copyright notice in their first 500 bytes, per side (needs the data file)."""
    if not path.exists():
        return None
    docs = [json.loads(line) for line in open(path)]
    return {k: 100 * np.mean([bool(re.search("copyright", d["text"][:500], re.I)) for d in docs if d["domain"] == k])
            for k in "AB"}


def compute(panel: list[Model], folders: list[Path], data: Path) -> dict:
    """Every number the article reports, plus the per-model values behind the chart."""
    runs = {m.name: scores.read(find_scores(folders, m.name)) for m in panel}
    first = runs[panel[0].name]
    assert all(s.ids == first.ids for s in runs.values()), "score files cover different files"
    domain, n_bytes = first.domain, first.n_bytes
    nll = np.array([runs[m.name].nll for m in panel])

    bpb = {k: nll[:, domain == k].sum(1) / n_bytes[domain == k].sum() / math.log(2) for k in "AB"}
    ratio = {k: 8 / v for k, v in bpb.items()}
    per_file = nll / n_bytes / math.log(2)
    near_verbatim = {k: 100 * (per_file[:, domain == k] < NEAR_VERBATIM_BPB).mean(1) for k in "AB"}
    worst = max(near_verbatim["A"].max(), near_verbatim["B"].max())
    assert worst <= MAX_NEAR_VERBATIM_PCT, "a panel model shows signs of memorizing the test code"
    x, y = np.log(ratio["A"]), np.log(ratio["B"])
    err, inside = leave_one_out(x, y)
    return {
        "files": {k: int((domain == k).sum()) for k in "AB"},
        "megabytes": {k: n_bytes[domain == k].sum() / 1e6 for k in "AB"},
        "license_header_pct": license_header_pct(data),
        "organizations": sorted({m.org for m in panel}),
        "params_b": [min(m.params_b for m in panel), max(m.params_b for m in panel)],
        "released": [min(m.released for m in panel), max(m.released for m in panel)],
        "max_near_verbatim_pct": worst,
        "line": Line.fit(x, y),
        "loo_rms_pct": math.sqrt(np.mean(err ** 2)),
        "inside_90": int(inside.sum()),
        "file_sampling_noise": sampling_noise(nll, n_bytes, domain),
        "per_model": {"bpb": bpb, "ratio": ratio, "near_verbatim": near_verbatim, "err": err, "inside": inside},
    }


def report(r: dict) -> None:
    line, n = r["line"], r["line"].n
    print("The pilot")
    print(f"  files: {r['files']['A']:,} PyTorch (A), {r['files']['B']:,} TensorFlow (B); "
          f"{r['megabytes']['A']:.2f} MB and {r['megabytes']['B']:.2f} MB of text")
    if r["license_header_pct"]:
        h = r["license_header_pct"]
        print(f"  license header (copyright notice in the first 500 bytes): B {h['B']:.0f}%, A {h['A']:.0f}%")
    else:
        print("  license header shares: need the data (python -m ruler.data); the values in results/ are kept")
    print(f"  {n} open base models from {len(r['organizations'])} organizations, {r['params_b'][0]:.2f}B to "
          f"{r['params_b'][1]:.0f}B parameters, released {r['released'][0][:4]} to {r['released'][1]}")
    print(f"  most near-verbatim files of any model: {r['max_near_verbatim_pct']:.2f}% "
          f"(rule: at most {MAX_NEAR_VERBATIM_PCT:g}%)")
    print("Results")
    print(f"  line: log B = {line.a:.3f} + {line.b:.3f} log A; models scatter {100 * line.sd:.1f}% around it")
    print(f"  leave-one-out: typical (RMS) miss {r['loo_rms_pct']:.1f}%; {r['inside_90']} of {n} "
          f"({100 * r['inside_90'] / n:.0f}%) inside their 90% prediction interval")
    noise = r["file_sampling_noise"]
    print(f"  file-sampling noise in the scatter: {100 * noise:.2f}% of {100 * line.sd:.2f}% "
          f"({noise ** 2 / line.sd ** 2:.0%} of its variance); the rest is real model-by-codebase difference")


def write_outputs(panel: list[Model], r: dict) -> list[Path]:
    line, pm = r["line"], r["per_model"]
    RESULTS.mkdir(exist_ok=True)
    summary = {k: v for k, v in r.items() if k not in ("line", "per_model")}
    summary["line"] = {"a": line.a, "b": line.b, "n": line.n, "scatter_pct": 100 * line.sd}
    summary["file_sampling_noise"] = 100 * summary.pop("file_sampling_noise")
    if summary["license_header_pct"] is None and (RESULTS / "summary.json").exists():
        # the shares need the text itself (python -m ruler.data); without it, keep the values already written
        summary["license_header_pct"] = json.load(open(RESULTS / "summary.json")).get("license_header_pct")
    json.dump(summary, open(RESULTS / "summary.json", "w"), indent=1)

    with open(RESULTS / "models.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "org", "params_b", "engine", "precision", "bpb_A", "bpb_B", "ratio_A", "ratio_B",
                    "near_verbatim_pct_A", "near_verbatim_pct_B", "loo_error_pct", "inside_90"])
        for i, m in enumerate(panel):
            w.writerow([m.name, m.org, m.params_b, m.engine, m.precision,
                        *(f"{pm['bpb'][k][i]:.4f}" for k in "AB"), *(f"{pm['ratio'][k][i]:.3f}" for k in "AB"),
                        *(f"{pm['near_verbatim'][k][i]:.2f}" for k in "AB"), f"{pm['err'][i]:+.2f}",
                        int(pm["inside"][i])])

    chart = {"line": {k: float(v) for k, v in vars(line).items()}, "loo_rms_pct": r["loo_rms_pct"],
             "models": [{"m": m.name, "a": round(pm["ratio"]["A"][i], 3), "b": round(pm["ratio"]["B"][i], 3),
                         "err": round(pm["err"][i], 3), "inside": bool(pm["inside"][i])}
                        for i, m in enumerate(panel)]}
    CHART_DATA.write_text("// Written by python -m ruler.analysis; read by docs/chart.js.\n"
                          f"window.PILOT = {json.dumps(chart, indent=1)};\n")
    return [RESULTS / "summary.json", RESULTS / "models.csv", CHART_DATA]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, nargs="+", default=[scores.SCORES],
                    help="folders of score files; for each model the first folder that has it is used")
    ap.add_argument("--data", type=Path, default=DATA, help="for the license-header shares only")
    a = ap.parse_args()

    panel = load_panel()
    results = compute(panel, a.scores, a.data)
    report(results)
    written = write_outputs(panel, results)
    print("wrote " + ", ".join(str(p.relative_to(ROOT)) for p in written))


if __name__ == "__main__":
    main()
