# Comparing frontier pretraining without sharing held-out data or model weights

Code and data for the article: **https://ntt123.github.io/compare-frontier-pretraining/**

Two labs score the same panel of open base models on their own private holdouts. The panel's scores on the two
holdouts fall on a line, which converts a score on one lab's holdout into a predicted score on the other's. In the
pilot, PyTorch and TensorFlow source code stand in for the two holdouts. Across 52 open base models, a line fitted
without a given model predicts that model's score with a typical error of 3.4%.

## Reproduce the results (no GPU)

```bash
pip install numpy scipy
python -m ruler.analysis
```

This recomputes every number in the article, and the data for its chart, from the per-file scores in `scores/`.
The license-header shares are the one exception: they need the data itself (below), and without it the values in
`results/` are kept.

## Rebuild the data

```bash
python -m ruler.data
```

This clones PyTorch v1.13.0 and TensorFlow v2.11.0, rebuilds the 3,464 file excerpts and checks them byte for byte
against the pilot's.

## Rescore the models (GPU)

```bash
pip install -r requirements.txt
python -m ruler.score gpt2-124m        # one model
python -m ruler.score --engine hf      # the 37 models that run with transformers on one GPU
```

New scores go to `runs/` and are compared with the pilot's. The larger models use other engines:

- `--engine llamacpp`: 13 models of 9–49B parameters, as 4-bit files on one 32 GB GPU. Run
  `scripts/build_llamacpp.sh` first.
- `--engine vllm`: the two largest models, 120B and 300B, on 8 × H200 GPUs. Install `requirements-vllm.txt` in a
  separate environment.

## Contents

- [`models.csv`](models.csv), [`MODELS.md`](MODELS.md): the 52 models and their attributes
- `ruler/`: data builder, scoring protocol (`protocol.py`), engines, analysis
- `scores/`: per-file scores of every model
- `docs/`: the article, served by GitHub Pages
