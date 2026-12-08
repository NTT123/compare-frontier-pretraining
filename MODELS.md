# Models

The ruler consists of 52 open base models from 14 organizations, ranging from GPT-2 (2019) to models released in late 2026 and from 0.12B to 299B parameters. A base model here is a released checkpoint with no instruction tuning or reinforcement learning. All 52 models are in the fit and in the article's chart. [models.csv](models.csv) lists them in machine-readable form, with the exact Hugging Face commits, and `python -m ruler.analysis` recomputes the scores below into [results/models.csv](results/models.csv).

The 37 models of up to 15B parameters ran in their released precision (bf16; fp32 for GPT-2) with Hugging Face transformers on a single 32 GB GPU. The other 13 models, of 9B to 49B parameters, ran as 4-bit (Q4_K_M) GGUF files with llama.cpp on the same GPU; all of these files come from one quantizer, [mradermacher](https://huggingface.co/mradermacher). The two largest models ran in bf16 with vLLM on eight H200 GPUs. Whatever the engine, the token ids come from the original model's own tokenizer, and every file is scored under the same protocol ([ruler/protocol.py](ruler/protocol.py)).

## Attributes

Models are sorted by total parameters.

- *Params* is the total parameter count from the checkpoint's safetensors metadata, except for GPT-2, whose files also store attention masks; its published counts are given instead. For checkpoints that include a vision encoder (Gemma 3 4B and larger, Gemma 4, Qwen3.5, Ministral 3, Mistral Small 3.1), the count includes the encoder. For mixture-of-experts models, the active parameter count per token is the one given in the model's name.
- *Released* is the creation date of the model's Hugging Face repository. GPT-2 predates the Hub, so its original 2019 release dates are given instead.
- *Start token* is the single unscored token placed before every file: the model's own beginning-of-text token if it differs from its end-of-text token, otherwise a newline.
- *Revision* is the first eight characters of the scored commit of the original repository. For 4-bit models, the commit of the GGUF repository is in models.csv.

| Model | Organization | Params (B) | Released | License | Weights, engine | Start token | Revision |
|---|---|---|---|---|---|---|---|
| [gpt2-124m](https://huggingface.co/openai-community/gpt2) | OpenAI | 0.12 | 2019-02-14 | MIT | fp32, transformers | newline | `607a30d7` |
| [smollm2-135m](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | Hugging Face | 0.13 | 2024-10-31 | Apache-2.0 | bf16, transformers | newline | `93efa2f0` |
| [gemma3-270m](https://huggingface.co/google/gemma-3-270m) | Google | 0.27 | 2025-08-05 | Gemma | bf16, transformers | `<bos>` | `9b0cfec8` |
| [gpt2-355m](https://huggingface.co/openai-community/gpt2-medium) | OpenAI | 0.35 | 2019-05-03 | MIT | fp32, transformers | newline | `6dcaa7a9` |
| [smollm2-360m](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | Hugging Face | 0.36 | 2024-10-31 | Apache-2.0 | bf16, transformers | newline | `f8027fd0` |
| [ernie4.5-0.3b](https://huggingface.co/baidu/ERNIE-4.5-0.3B-Base-PT) | Baidu | 0.36 | 2025-06-28 | Apache-2.0 | bf16, transformers | `<s>` | `2d64320b` |
| [qwen2.5-0.5b](https://huggingface.co/Qwen/Qwen2.5-0.5B) | Alibaba Qwen | 0.49 | 2024-09-15 | Apache-2.0 | bf16, transformers | newline | `060db649` |
| [qwen3-0.6b](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | Alibaba Qwen | 0.60 | 2025-04-28 | Apache-2.0 | bf16, transformers | newline | `da87bfb6` |
| [gpt2-774m](https://huggingface.co/openai-community/gpt2-large) | OpenAI | 0.77 | 2019-08-20 | MIT | fp32, transformers | newline | `32b71b12` |
| [gemma3-1b](https://huggingface.co/google/gemma-3-1b-pt) | Google | 1.00 | 2025-02-20 | Gemma | bf16, transformers | `<bos>` | `fcf18a2a` |
| [lfm2.5-1.2b](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Base) | Liquid AI | 1.17 | 2026-01-05 | LFM Open License 1.0 | bf16, transformers | `<|startoftext|>` | `7453bca9` |
| [llama3.2-1b](https://huggingface.co/meta-llama/Llama-3.2-1B) | Meta | 1.24 | 2024-09-18 | Llama 3.2 | bf16, transformers | `<|begin_of_text|>` | `4e20de36` |
| [olmo2-1b](https://huggingface.co/allenai/OLMo-2-0425-1B) | Ai2 | 1.48 | 2025-04-17 | Apache-2.0 | bf16, transformers | newline | `a1847dff` |
| [qwen2.5-1.5b](https://huggingface.co/Qwen/Qwen2.5-1.5B) | Alibaba Qwen | 1.54 | 2024-09-15 | Apache-2.0 | bf16, transformers | newline | `8faed761` |
| [gpt2-1.5b](https://huggingface.co/openai-community/gpt2-xl) | OpenAI | 1.56 | 2019-11-05 | MIT | fp32, transformers | newline | `15ea56de` |
| [smollm2-1.7b](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B) | Hugging Face | 1.71 | 2024-10-30 | Apache-2.0 | bf16, transformers | newline | `effd688a` |
| [qwen3-1.7b](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | Alibaba Qwen | 1.72 | 2025-04-28 | Apache-2.0 | bf16, transformers | newline | `ea980cb0` |
| [lfm3-1.7b](https://huggingface.co/LiquidAI/LFM3-1.7B-Base) | Liquid AI | 1.73 | 2026-10-26 | LFM Open License 1.0 | bf16, transformers | `<|startoftext|>` | `52affabf` |
| [minicpm5-2b](https://huggingface.co/openbmb/MiniCPM5-2B-Base) | OpenBMB | 2.52 | 2026-08-27 | Apache-2.0 | bf16, transformers | `<s>` | `e0986109` |
| [smollm3-3b](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) | Hugging Face | 3.08 | 2025-06-19 | Apache-2.0 | bf16, transformers | `<|begin_of_text|>` | `d78a42f7` |
| [qwen2.5-3b](https://huggingface.co/Qwen/Qwen2.5-3B) | Alibaba Qwen | 3.09 | 2024-09-15 | Qwen Research | bf16, transformers | newline | `3aab1f19` |
| [llama3.2-3b](https://huggingface.co/meta-llama/Llama-3.2-3B) | Meta | 3.21 | 2024-09-18 | Llama 3.2 | bf16, transformers | `<|begin_of_text|>` | `13afe512` |
| [granite4.1-3b](https://huggingface.co/ibm-granite/granite-4.1-3b-base) | IBM | 3.40 | 2026-04-06 | Apache-2.0 | bf16, transformers | newline | `dacb9cb9` |
| [qwen3-4b](https://huggingface.co/Qwen/Qwen3-4B-Base) | Alibaba Qwen | 4.02 | 2025-04-28 | Apache-2.0 | bf16, transformers | newline | `906bfd4b` |
| [gemma3-4b](https://huggingface.co/google/gemma-3-4b-pt) | Google | 4.30 | 2025-02-20 | Gemma | bf16, transformers | `<bos>` | `cc012e0a` |
| [mistral-7b](https://huggingface.co/mistralai/Mistral-7B-v0.3) | Mistral AI | 7.25 | 2024-05-22 | Apache-2.0 | bf16, transformers | `<s>` | `caa1feb0` |
| [olmo2-7b](https://huggingface.co/allenai/OLMo-2-1124-7B) | Ai2 | 7.30 | 2024-10-29 | Apache-2.0 | bf16, transformers | newline | `7df9a825` |
| [olmo3-7b](https://huggingface.co/allenai/Olmo-3-1025-7B) | Ai2 | 7.30 | 2025-09-12 | Apache-2.0 | bf16, transformers | newline | `a81bae42` |
| [qwen2.5-7b](https://huggingface.co/Qwen/Qwen2.5-7B) | Alibaba Qwen | 7.62 | 2024-09-15 | Apache-2.0 | bf16, transformers | newline | `d1497293` |
| [llama3.1-8b](https://huggingface.co/meta-llama/Llama-3.1-8B) | Meta | 8.03 | 2024-07-14 | Llama 3.1 | bf16, transformers | `<|begin_of_text|>` | `d04e592b` |
| [qwen3-8b](https://huggingface.co/Qwen/Qwen3-8B-Base) | Alibaba Qwen | 8.19 | 2025-04-28 | Apache-2.0 | bf16, transformers | newline | `49e3418f` |
| [granite4.1-8b](https://huggingface.co/ibm-granite/granite-4.1-8b-base) | IBM | 8.38 | 2026-04-06 | Apache-2.0 | bf16, transformers | newline | `cbc32f94` |
| [qwen3.5-9b](https://huggingface.co/Qwen/Qwen3.5-9B-Base) | Alibaba Qwen | 9.65 | 2026-02-26 | Apache-2.0 | [Q4_K_M GGUF](https://huggingface.co/mradermacher/Qwen3.5-9B-Base-GGUF), llama.cpp | newline | `68c46c4b` |
| [gemma3-12b](https://huggingface.co/google/gemma-3-12b-pt) | Google | 12.2 | 2025-03-01 | Gemma | bf16, transformers | `<bos>` | `295efb63` |
| [mistral-nemo-12b](https://huggingface.co/mistralai/Mistral-Nemo-Base-2407) | Mistral AI | 12.2 | 2024-07-18 | Apache-2.0 | bf16, transformers | `<s>` | `a4477a2f` |
| [olmo2-13b](https://huggingface.co/allenai/OLMo-2-1124-13B) | Ai2 | 13.7 | 2024-11-19 | Apache-2.0 | bf16, transformers | newline | `3fefddc1` |
| [ministral3-14b](https://huggingface.co/mistralai/Ministral-3-14B-Base-2512) | Mistral AI | 13.9 | 2025-10-31 | Apache-2.0 | [Q4_K_M GGUF](https://huggingface.co/mradermacher/Ministral-3-14B-Base-2512-GGUF), llama.cpp | `<s>` | `5b0ceedb` |
| [qwen3-14b](https://huggingface.co/Qwen/Qwen3-14B-Base) | Alibaba Qwen | 14.8 | 2025-04-28 | Apache-2.0 | bf16, transformers | newline | `0b0bd373` |
| [qwen2.5-14b](https://huggingface.co/Qwen/Qwen2.5-14B) | Alibaba Qwen | 14.8 | 2024-09-15 | Apache-2.0 | bf16, transformers | newline | `97e1e763` |
| [mistral-small3.1-24b](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Base-2503) | Mistral AI | 24.0 | 2025-03-16 | Apache-2.0 | [Q4_K_M GGUF](https://huggingface.co/mradermacher/Mistral-Small-3.1-24B-Base-2503-GGUF), llama.cpp | `<s>` | `ba6496e3` |
| [gemma4-26b-a4b](https://huggingface.co/google/gemma-4-26B-A4B) | Google | 25.8 (4 active) | 2026-03-12 | Apache-2.0 | [Q4_K_M GGUF](https://huggingface.co/mradermacher/gemma-4-26B-A4B-GGUF), llama.cpp | `<bos>` | `24548b62` |
| [gemma3-27b](https://huggingface.co/google/gemma-3-27b-pt) | Google | 27.4 | 2025-03-01 | Gemma | [Q4_K_M GGUF](https://huggingface.co/mradermacher/gemma-3-27b-pt-GGUF), llama.cpp | `<bos>` | `9fe3c4eb` |
| [qwen3-30b-a3b](https://huggingface.co/Qwen/Qwen3-30B-A3B-Base) | Alibaba Qwen | 30.5 (3 active) | 2025-04-28 | Apache-2.0 | [Q4_K_M GGUF](https://huggingface.co/mradermacher/Qwen3-30B-A3B-Base-GGUF), llama.cpp | newline | `1b75feb7` |
| [gemma4-31b](https://huggingface.co/google/gemma-4-31B) | Google | 31.3 | 2026-03-12 | Apache-2.0 | [Q4_K_M GGUF](https://huggingface.co/mradermacher/gemma-4-31B-GGUF), llama.cpp | `<bos>` | `5bbc2fb1` |
| [nemotron3.5-lightning-30b-a3b](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16) | NVIDIA | 31.6 (3 active) | 2026-08-05 | OpenMDW 1.1 | [Q4_K_M GGUF](https://huggingface.co/mradermacher/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16-GGUF), llama.cpp | `<s>` | `434456c9` |
| [olmo3-32b](https://huggingface.co/allenai/Olmo-3-1125-32B) | Ai2 | 32.2 | 2025-11-04 | Apache-2.0 | [Q4_K_M GGUF](https://huggingface.co/mradermacher/Olmo-3-1125-32B-GGUF), llama.cpp | newline | `c2b61dae` |
| [qwen2.5-32b](https://huggingface.co/Qwen/Qwen2.5-32B) | Alibaba Qwen | 32.8 | 2024-09-15 | Apache-2.0 | [Q4_K_M GGUF](https://huggingface.co/mradermacher/Qwen2.5-32B-GGUF), llama.cpp | newline | `1818d358` |
| [qwen3.5-35b-a3b](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) | Alibaba Qwen | 36.0 (3 active) | 2026-02-24 | Apache-2.0 | [Q4_K_M GGUF](https://huggingface.co/mradermacher/Qwen3.5-35B-A3B-Base-GGUF), llama.cpp | newline | `0f081307` |
| [seed-oss-36b-wosyn](https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Base-woSyn) | ByteDance Seed | 36.1 | 2025-08-20 | Apache-2.0 | [Q4_K_M GGUF](https://huggingface.co/mradermacher/Seed-OSS-36B-Base-woSyn-GGUF), llama.cpp | `<seed:bos>` | `0788e425` |
| [kimi-linear-48b-a3b](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base) | Moonshot AI | 49.1 (3 active) | 2025-10-30 | MIT | [Q4_K_M GGUF](https://huggingface.co/mradermacher/Kimi-Linear-48B-A3B-Base-GGUF), llama.cpp | `[BOS]` | `3b171c17` |
| [nemotron3-super-120b-a12b](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16) | NVIDIA | 124 (12 active) | 2026-03-10 | NVIDIA Nemotron Open Model License | bf16, vLLM, 8 × H200 | `<s>` | `b4cc2020` |
| [ernie4.5-300b-a47b](https://huggingface.co/baidu/ERNIE-4.5-300B-A47B-Base-PT) | Baidu | 299 (47 active) | 2025-06-28 | Apache-2.0 | bf16, vLLM, 8 × H200 | `<s>` | `d6691a8e` |

## Scores

- *Bits/byte* is the total negative log-likelihood in bits per UTF-8 byte on set A (PyTorch v1.13) or set B (TensorFlow v2.11); lower is better.
- *Compression* is the compression ratio, 8 divided by bits per byte; higher is better.
- *Leave-one-out error* is the model's compression ratio on set B divided by the prediction of the line fitted on the other 51 models, minus 1. A positive error means the model does better on TensorFlow than its PyTorch score predicts.
- *Inside 90% band* says whether the model falls inside that line's 90% prediction interval.
- *Near-verbatim files* is the share of files the model compresses below 0.05 bits per byte, a sign of memorization. The panel admits no model above 1% on either set.

| Model | Bits/byte A | Bits/byte B | Compression A | Compression B | Leave-one-out error | Inside 90% band | Near-verbatim files A / B |
|---|---|---|---|---|---|---|---|
| gpt2-124m | 1.2704 | 1.0666 | 6.30× | 7.50× | +6.6% | **no** | 0.0% / 0.0% |
| smollm2-135m | 0.6446 | 0.5326 | 12.41× | 15.02× | −2.1% | yes | 0.0% / 0.0% |
| gemma3-270m | 0.7252 | 0.5929 | 11.03× | 13.49× | +0.6% | yes | 0.0% / 0.0% |
| gpt2-355m | 1.0372 | 0.8873 | 7.71× | 9.02× | +0.7% | yes | 0.0% / 0.0% |
| smollm2-360m | 0.5583 | 0.4601 | 14.33× | 17.39× | −3.7% | yes | 0.0% / 0.0% |
| ernie4.5-0.3b | 0.5827 | 0.4695 | 13.73× | 17.04× | −0.9% | yes | 0.0% / 0.0% |
| qwen2.5-0.5b | 0.4882 | 0.3770 | 16.39× | 21.22× | +1.1% | yes | 0.0% / 0.0% |
| qwen3-0.6b | 0.4693 | 0.3603 | 17.05× | 22.20× | +1.2% | yes | 0.0% / 0.0% |
| gpt2-774m | 1.0694 | 0.8967 | 7.48× | 8.92× | +3.6% | yes | 0.0% / 0.0% |
| gemma3-1b | 0.5964 | 0.4777 | 13.41× | 16.75× | +0.0% | yes | 0.0% / 0.0% |
| lfm2.5-1.2b | 0.6519 | 0.5596 | 12.27× | 14.29× | −5.8% | **no** | 0.0% / 0.0% |
| llama3.2-1b | 0.4728 | 0.3705 | 16.92× | 21.59× | −0.8% | yes | 0.0% / 0.0% |
| olmo2-1b | 0.5721 | 0.4410 | 13.98× | 18.14× | +3.5% | yes | 0.0% / 0.0% |
| qwen2.5-1.5b | 0.4118 | 0.3116 | 19.43× | 25.68× | +0.9% | yes | 0.1% / 0.0% |
| gpt2-1.5b | 1.0467 | 0.8842 | 7.64× | 9.05× | +2.4% | yes | 0.0% / 0.0% |
| smollm2-1.7b | 0.4580 | 0.3702 | 17.47× | 21.61× | −4.3% | yes | 0.0% / 0.0% |
| qwen3-1.7b | 0.4042 | 0.3047 | 19.79× | 26.25× | +1.1% | yes | 0.1% / 0.0% |
| lfm3-1.7b | 0.5635 | 0.4760 | 14.20× | 16.81× | −6.0% | **no** | 0.0% / 0.0% |
| minicpm5-2b | 0.3753 | 0.2655 | 21.31× | 30.13× | +6.8% | **no** | 0.1% / 0.3% |
| smollm3-3b | 0.4240 | 0.3466 | 18.87× | 23.08× | −6.3% | **no** | 0.0% / 0.0% |
| qwen2.5-3b | 0.3804 | 0.2860 | 21.03× | 27.98× | +0.6% | yes | 0.1% / 0.0% |
| llama3.2-3b | 0.4146 | 0.3225 | 19.30× | 24.80× | −1.8% | yes | 0.1% / 0.0% |
| granite4.1-3b | 0.4009 | 0.3110 | 19.96× | 25.72× | −1.9% | yes | 0.0% / 0.0% |
| qwen3-4b | 0.3602 | 0.2675 | 22.21× | 29.91× | +1.1% | yes | 0.1% / 0.0% |
| gemma3-4b | 0.4119 | 0.3021 | 19.42× | 26.48× | +4.2% | yes | 0.0% / 0.1% |
| mistral-7b | 0.3950 | 0.3050 | 20.25× | 26.23× | −1.7% | yes | 0.0% / 0.0% |
| olmo2-7b | 0.4675 | 0.3527 | 17.11× | 22.68× | +3.0% | yes | 0.0% / 0.0% |
| olmo3-7b | 0.4551 | 0.3779 | 17.58× | 21.17× | −7.0% | **no** | 0.0% / 0.0% |
| qwen2.5-7b | 0.3419 | 0.2531 | 23.40× | 31.61× | +0.8% | yes | 0.2% / 0.0% |
| llama3.1-8b | 0.3572 | 0.2756 | 22.39× | 29.03× | −2.9% | yes | 0.1% / 0.0% |
| qwen3-8b | 0.3318 | 0.2440 | 24.11× | 32.79× | +1.0% | yes | 0.2% / 0.1% |
| granite4.1-8b | 0.3633 | 0.2788 | 22.02× | 28.70× | −2.1% | yes | 0.1% / 0.0% |
| qwen3.5-9b | 0.3707 | 0.2819 | 21.58× | 28.38× | −1.0% | yes | 0.1% / 0.1% |
| gemma3-12b | 0.3533 | 0.2531 | 22.65× | 31.61× | +4.6% | yes | 0.2% / 0.2% |
| mistral-nemo-12b | 0.3590 | 0.2797 | 22.28× | 28.61× | −3.8% | yes | 0.0% / 0.0% |
| olmo2-13b | 0.4407 | 0.3304 | 18.15× | 24.21× | +2.8% | yes | 0.0% / 0.0% |
| ministral3-14b | 0.3620 | 0.2761 | 22.10× | 28.98× | −1.6% | yes | 0.0% / 0.0% |
| qwen3-14b | 0.3078 | 0.2244 | 25.99× | 35.65× | +0.9% | yes | 0.3% / 0.2% |
| qwen2.5-14b | 0.3102 | 0.2261 | 25.79× | 35.38× | +1.0% | yes | 0.3% / 0.2% |
| mistral-small3.1-24b | 0.3363 | 0.2580 | 23.79× | 31.01× | −3.1% | yes | 0.1% / 0.0% |
| gemma4-26b-a4b | 0.3215 | 0.2307 | 24.88× | 34.67× | +3.2% | yes | 0.1% / 0.1% |
| gemma3-27b | 0.3337 | 0.2374 | 23.98× | 33.69× | +4.6% | yes | 0.1% / 0.2% |
| qwen3-30b-a3b | 0.3049 | 0.2241 | 26.24× | 35.70× | −0.1% | yes | 0.2% / 0.2% |
| gemma4-31b | 0.3112 | 0.2216 | 25.71× | 36.11× | +3.6% | yes | 0.1% / 0.1% |
| nemotron3.5-lightning-30b-a3b | 0.3766 | 0.2794 | 21.24× | 28.63× | +1.8% | yes | 0.0% / 0.0% |
| olmo3-32b | 0.4007 | 0.3279 | 19.97× | 24.40× | −7.1% | **no** | 0.0% / 0.0% |
| qwen2.5-32b | 0.2934 | 0.2129 | 27.27× | 37.58× | +0.7% | yes | 0.5% / 0.8% |
| qwen3.5-35b-a3b | 0.3305 | 0.2497 | 24.21× | 32.04× | −1.8% | yes | 0.4% / 0.2% |
| seed-oss-36b-wosyn | 0.2935 | 0.1985 | 27.26× | 40.30× | +8.4% | **no** | 0.5% / 0.7% |
| kimi-linear-48b-a3b | 0.3008 | 0.2249 | 26.59× | 35.58× | −2.0% | yes | 0.2% / 0.1% |
| nemotron3-super-120b-a12b | 0.2913 | 0.2118 | 27.46× | 37.77× | +0.4% | yes | 0.2% / 0.4% |
| ernie4.5-300b-a47b | 0.3102 | 0.2248 | 25.79× | 35.59× | +1.7% | yes | 0.0% / 0.1% |

## Training data

No model in the panel was instruction-tuned or trained with reinforcement learning, but not every base checkpoint is the product of plain pretraining. The table summarizes what the technical reports and model cards say about the 37 models run with transformers, one row per family, ordered roughly from plain pretraining to the furthest from it. In short:

- 6 are plain pretraining (the four GPT-2 models, SmolLM2-135M and SmolLM2-360M);
- 18 saw instruction-style data, or data generated by instruction-tuned models, during pre- or mid-training;
- 7 were trained by logit distillation from a larger teacher (for Gemma 3 270M this is likely but not stated);
- the other 6 add annealing or decay stages to pretraining, or do not disclose their training data.

The 15 larger models have not been reviewed in this way, with one exception: for Seed-OSS-36B, the panel uses [Seed-OSS-36B-Base-woSyn](https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Base-woSyn), the variant trained without synthetic instruction data.

| Checkpoints | Training | Evidence (quoted or summarized from the source) |
|---|---|---|
| GPT-2 124M, 355M, 774M, 1.5B | Plain pretraining | WebText only; "pretrained on the raw texts only, with no humans labelling them in any way" ([card](https://huggingface.co/openai-community/gpt2)) |
| SmolLM2-135M, 360M | Plain pretraining, one stage; includes synthetic textbooks (Cosmopedia) | "these smaller models benefited from a single-stage training approach" ([paper](https://arxiv.org/abs/2502.02737) §6) |
| SmolLM2-1.7B | Pretraining plus a decay stage with synthetic textbooks; no instruction dataset named in the stages | Decay-stage mix: web 58%, Cosmopedia v2 4%; SmolTalk is used only for SFT ([paper](https://arxiv.org/abs/2502.02737) §4.5, §5) |
| MiniCPM5-2B-Base | Pretraining plus decay; mid-training is a separate checkpoint | "base checkpoint (pre-training only)"; decay data not described ([card](https://huggingface.co/openbmb/MiniCPM5-2B-Base)) |
| Llama-3.1-8B | Pretraining plus annealing on upsampled high-quality data; final weights are a checkpoint average | "We do not include any training sets from commonly used benchmarks in our annealing data"; Polyak averaging during annealing ([paper](https://arxiv.org/abs/2407.21783) §3.1.3, §3.4.3) |
| Mistral-7B-v0.3, Mistral-Nemo-Base-2407 | Not disclosed | The cards give no training data or stages ([7B](https://huggingface.co/mistralai/Mistral-7B-v0.3), [Nemo](https://huggingface.co/mistralai/Mistral-Nemo-Base-2407)) |
| ERNIE-4.5-0.3B-Base-PT | Pretraining including synthetic data; details not disclosed | The report lists "synthetic data" and marks the 0.3B Base as not post-trained ([ERNIE 4.5 report](https://ernie.baidu.com/blog/publication/ERNIE_Technical_Report.pdf) §3.1, Table 1) |
| Qwen2.5 0.5B, 1.5B, 3B, 7B, 14B | Includes synthetic data written by instruct models | Synthetic math, code and knowledge data from Qwen2-72B-Instruct and Qwen2-Math-72B-Instruct ([report](https://arxiv.org/abs/2412.15115) §3.1); the Qwen2 report says multi-task instruction data was mixed into pretraining ([§3.1](https://arxiv.org/abs/2407.10671)) |
| Qwen3 0.6B, 1.7B, 4B, 8B, 14B Base | Includes synthetic instruction and Q&A data; not distilled | Qwen2.5 models "synthesize trillions of text tokens in different formats, including textbooks, question-answering, instructions, and code snippets"; distillation is post-training only ([report](https://arxiv.org/abs/2505.09388) §3.1, §4) |
| OLMo 2 1B, 7B, 13B | Mid-training includes FLAN instruction data and synthetic math rewritten by Qwen2.5-7B-Instruct; 7B and 13B are averages of 3–4 checkpoints | Dolmino-mix-1124 ([dataset card](https://huggingface.co/datasets/allenai/dolmino-mix-1124), [paper](https://arxiv.org/abs/2501.00656) §4) |
| Olmo 3 7B | Mid-training mix is 14% Q&A, 8% thinking traces, 6% instruction data (Tulu 3 SFT) | Thinking traces generated with GPT-4.1 and o4-mini ([card](https://huggingface.co/allenai/Olmo-3-1025-7B), [report](https://arxiv.org/abs/2512.13961) §3.5.2) |
| SmolLM3-3B-Base | The decay stage adds instruction and reasoning data; the 140B-token reasoning mid-training is not in the Base | "introducing instruction and reasoning datasets such as OpenMathReasoning" ([blog](https://huggingface.co/blog/smollm3), [card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base)) |
| Granite 4.1 3B, 8B | Mid-training phases 3–4 include instruction-tuning data (about 12%) and long chain-of-thought; merged after long-context stages | "This is where we start blending in chain-of-thought and synthetic instruction data" ([blog](https://huggingface.co/blog/ibm-granite/granite-4-1)) |
| LFM3-1.7B-Base | The last 3.5T tokens include chat data in the instruct model's chat template and agentic traces | "Mid-training included chat data with and without thinking traces, formatted with the same chat template as LFM3-1.7B" ([card](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)) |
| Gemma 3 1B, 4B, 12B (pt) | Logit distillation from a larger teacher throughout pretraining | "We follow a similar recipe as in Gemma 2 for pre-training with knowledge distillation" ([report](https://arxiv.org/abs/2503.19786) §2.2) |
| Gemma 3 270M | Probably distilled like the rest of Gemma 3; not stated for this size | ([blog](https://developers.googleblog.com/en/introducing-gemma-3-270m/)) |
| Llama 3.2 1B, 3B | Pruned from Llama 3.1 8B, then distilled from 8B and 70B logits during pretraining | "Knowledge distillation was used after pruning to recover performance" ([card](https://huggingface.co/meta-llama/Llama-3.2-1B)) |
| LFM2.5-1.2B-Base | Distilled: LFM2 pretraining used top-K logit distillation from LFM1-7B; LFM2.5 extends it from 10T to 28T tokens | ([LFM2 report](https://arxiv.org/abs/2511.23404) §3, [LFM2.5 blog](https://www.liquid.ai/blog/introducing-lfm2-5-the-next-generation-of-on-device-ai)) |
