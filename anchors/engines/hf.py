"""Hugging Face transformers on one GPU, for models scored in their released precision (fp32, bf16 or fp16).

Files are batched by length, with at most `batch_elements` logits per batch (at least one full window). GPU memory
is reserved for those logits, and weights beyond the rest are offloaded to CPU memory by accelerate, so models of
12B or more also run on a single 32 GB GPU, though more slowly.
"""
import gc

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

from ..models import Model
from ..protocol import MAX_CONTEXT, windows

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
BYTES_PER_LOGIT = 10      # 16-bit logits, plus a float32 copy and its log-softmax for the file being scored
OTHER_GPU_GIB = 2.0       # activations and the CUDA context


def load(model: Model, gpu_memory_gib: float, attention: str = "sdpa"):
    try:
        return AutoModelForCausalLM.from_pretrained(
            model.hf_id, revision=model.revision, dtype=DTYPES[model.precision], attn_implementation=attention,
            use_kernels=False,   # transformers' own layers, as in the pilot, not kernels downloaded from the Hub
            device_map="auto", max_memory={0: f"{gpu_memory_gib:.1f}GiB", "cpu": "1000GiB"}).eval()
    except ValueError as e:   # architectures without an SDPA implementation (Gemma 2's softcapping, older models)
        if attention != "sdpa" or "scaled_dot_product_attention" not in str(e):
            raise
        return load(model, gpu_memory_gib, "eager")


@torch.no_grad()
def score(model: Model, sequences: list[list[int]], gpu_memory_gib: float | None = None,
          batch_elements: float = 4e8, **_) -> list[float]:
    """Total negative log-likelihood (nats) of tokens 1..n-1 of each sequence."""
    config = AutoConfig.from_pretrained(model.hf_id, revision=model.revision).get_text_config()
    # models without learned or rotary positions (BLOOM's ALiBi, Mamba) state no limit
    context = min(MAX_CONTEXT, getattr(config, "max_position_embeddings", None) or getattr(config, "n_positions", None)
                  or MAX_CONTEXT)
    max_tokens = max(context, int(batch_elements / config.vocab_size))
    if gpu_memory_gib is None:
        logits_gib = BYTES_PER_LOGIT * max_tokens * config.vocab_size / 2**30
        gpu_memory_gib = torch.cuda.get_device_properties(0).total_memory / 2**30 - logits_gib - OTHER_GPU_GIB
    lm = load(model, gpu_memory_gib)
    pad = sequences[0][0]

    # (sequence index, window tokens, first scored position in the window), longest first
    items = [(i, seq[s:e], first - s) for i, seq in enumerate(sequences) for s, e, first in windows(len(seq), context)]
    items.sort(key=lambda item: -len(item[1]))

    nll = [0.0] * len(sequences)
    b = 0
    while b < len(items):
        width = len(items[b][1])
        batch = items[b:b + max(1, max_tokens // width)]
        b += len(batch)
        x = torch.full((len(batch), width), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for j, (_, w, _) in enumerate(batch):
            x[j, :len(w)] = torch.tensor(w)
            mask[j, :len(w)] = 1
        logits = lm(input_ids=x.cuda(), attention_mask=mask.cuda(), use_cache=False).logits
        x = x.to(logits.device)
        for j, (i, w, first) in enumerate(batch):
            nll[i] += F.cross_entropy(logits[j, first - 1:len(w) - 1].float(), x[j, first:len(w)],
                                      reduction="sum").item()
        del logits
    del lm
    gc.collect()                # accelerate's offload hooks hold the model in reference cycles
    torch.cuda.empty_cache()    # leave the GPU free for the next model
    return nll
