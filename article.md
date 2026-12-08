# Comparing frontier pretraining without sharing held-out data or model weights

Summary: Frontier labs can compare the capabilities of their pretrained models by publishing compression ratio scores, measured on their own private held-out data, for both their internal models and a common set of open-weight models. The open-weight models act as anchors that let us translate scores from one private held-out dataset to another, with a typical error of 3.4% in our pilot experiment.

## Introduction

Frontier AI labs are locked in a race to develop ever more powerful AI models. They are investing heavily in recursive self-improvement (RSI) to improve their models faster. This can quickly get out of control: with full RSI, there is no human in the loop to monitor and understand what is going on with the model.

Labs are proposing ways to pace the AI frontier and prevent a deadly race. For this to work, each lab needs to know where the others stand in model capabilities, so it can see that the gaps between labs are small and that there is no need to speed up even further.

Recently, OpenAI chief scientist Jakub Pachocki argued that improvements in pretraining can unlock new capabilities and thus increase risk, and that frontier labs should therefore pace pretraining development. Alongside this argument, OpenAI released its models' pretraining eval losses on its private codebase. Anthropic followed by releasing the pretraining eval losses of its own models on its own private codebase.

[[Insert the graph here from Anthropic's post, which includes OpenAI's graph too]]

Two problems arise. First, the two companies measure their models in different units: OpenAI reports the log of per-token perplexity, while Anthropic's post says only that its unit differs. Second, each company scores its models on its own private held-out data. As a result, the scores cannot be compared directly.

In this article, we propose a two-part solution to these problems:

**Compression ratio as a shared metric.** Labs should agree on a shared metric and unit for model performance. We propose compression ratio, which measures how well a model can compress data and is a good proxy for intelligence. It is defined as the size of the data in bits divided by the negative log-likelihood of the data in bits, which is simply 8 divided by the bits-per-byte score. We prefer compression ratio because it has a natural interpretation.

**Open-weight models as anchors.** To make scores translatable from one private held-out dataset to another, each lab should also release the scores of open-weight models on its private held-out dataset. These open-weight models act as anchors that let us align the scores of private models on the same graph. In the pilot experiment below, we show that fitting a straight line on log scales lets us convert scores from one held-out dataset to another with a typical error of 3.4%.

A side benefit of using open-weight models as anchors is that they also let us measure the gap between frontier labs' private models and public open-weight models.

## Pilot experiment

*Hypothesis.* We hypothesize that a simple function can map compression ratio scores from one held-out dataset to another.

*Data.* We use two public codebase releases: PyTorch v1.13 as Lab A's held-out dataset and TensorFlow v2.11 as Lab B's. We picked these two repositories because both are ML libraries with a similar purpose, which mimics the internal private held-out datasets at OpenAI and Anthropic. Both releases predate ChatGPT, which limits contamination by AI-generated code. From each repository, we randomly sample files and keep the first 4 KB of each, 5 MB in total per lab (1,845 files from PyTorch and 1,619 from TensorFlow).

*Open-weight models.* We use 52 open base models ranging from 0.1 to 300 billion parameters. To avoid issues caused by memorization, we exclude models that have memorized more than 1% of the files in our data. To avoid issues caused by post-training, we use only base models, meaning checkpoints released before any instruction tuning (SFT) or reinforcement learning.

*Measurements.* For each model, we measure the compression ratio score on both datasets.

[[Insert the result plot here]]

*Results.* The scores line up closely. On log scales, the relationship is log CR(B) = −0.115 + 1.130 × log CR(A), where CR(A) and CR(B) are the compression ratios on holdout sets A and B, and log is the natural logarithm. The typical (root-mean-square) leave-one-out error is 3.4%; 44 of 52 models (85%) fall inside their 90% prediction interval, a little under the 90% promised.

*Limitations.* Because the two held-out datasets are different, no function can map compression ratio scores from one to the other perfectly; some error is irreducible. Our method therefore cannot distinguish models whose scores differ by less than this error, which is about 3.4% in our pilot.

## Proposal

Based on the pilot results, we propose a simple set of actions that OpenAI and Anthropic can take to align their pretraining scores without sharing their private held-out datasets:

1. *Agree on the anchors.* The two labs agree on the set of open-weight models to use as anchors. To be reliable, the anchors should be as diverse in organization and architecture as possible, and as close to the frontier as possible.

2. *Score and publish.* Each lab scores the anchor models and its own private models on its private held-out dataset, and publishes the scores. A line can then be fitted to the two labs' anchor scores.

3. *Repeat over time.* The labs repeat steps 1 and 2 for new pretrained models.

These actions cost the labs very little, and all they give away is a list of evaluation scores. In return, each lab can compare its pretraining performance against the other's.

