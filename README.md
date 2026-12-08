# Comparing frontier pretraining without sharing held-out data or model weights

Code and data for the article: **https://ntt123.github.io/compare-frontier-pretraining/**

Frontier labs score their pretrained models on their own private held-out data, in different units, so the scores
cannot be compared directly. The article proposes two fixes: report compression ratio (8 divided by bits per byte) as
the shared metric, and have each lab also publish the scores of a common set of open-weight models on its held-out
data. These open-weight models act as anchors: their scores on the two datasets fall on a straight line on log scales,
and that line translates a score on one lab's data into a score on the other's.

In the pilot, PyTorch v1.13 and TensorFlow v2.11 source code stand in for the two labs' held-out data. Across 52 open
base models used as anchors, a line fitted without a given model predicts that model's score with a typical error of
3.4%.

## Reproduce the results (no GPU)

```bash
pip install numpy scipy
python -m anchors.analysis
```

This recomputes every number in the article, and the data for its chart, from the per-file scores in `scores/`.
The license-header shares are the one exception: they need the data itself (below), and without it the values in
`results/` are kept.

## Rebuild the data

```bash
python -m anchors.data
```

This clones PyTorch v1.13.0 and TensorFlow v2.11.0, rebuilds the 3,464 file excerpts and checks them byte for byte
against the pilot's.

## Rescore the models (GPU)

```bash
pip install -r requirements.txt
python -m anchors.score gpt2-124m        # one model
python -m anchors.score --engine hf      # the 37 models that run with transformers on one GPU
```

New scores go to `runs/` and are compared with the pilot's. The larger models use other engines:

- `--engine llamacpp`: 13 models of 9–49B parameters, as 4-bit files on one 32 GB GPU. Run
  `scripts/build_llamacpp.sh` first.
- `--engine vllm`: the two largest models, 120B and 300B, on 8 × H200 GPUs. Install `requirements-vllm.txt` in a
  separate environment.

## Contents

- [`models.csv`](models.csv), [`MODELS.md`](MODELS.md): the 52 anchor models and their attributes
- `anchors/`: data builder, scoring protocol (`protocol.py`), engines, analysis
- `scores/`: per-file scores of every model
- `article.md`: the article's text
- `docs/`: the article as served by GitHub Pages; `python scripts/render_docs.py` renders it from `article.md`
  (needs `markdown-it-py`)
