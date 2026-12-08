"""vLLM with tensor parallelism, for the two models too large for one GPU (ERNIE-4.5-300B, Nemotron-3-Super-120B).

The pilot ran them in bf16 on 8 x H200 (141 GB) GPUs with vLLM 0.34. The token ids come from anchors.protocol and
vLLM's own tokenizer is never loaded; vLLM's built-in implementation of each architecture is used (no repository code).
"""
import torch
from vllm import LLM, SamplingParams, TokensPrompt

from ..models import Model

MAX_MODEL_LEN = 4608   # the longest file is 3,668 tokens under any model's tokenizer


def score(model: Model, sequences: list[list[int]], tensor_parallel: int | None = None, **_) -> list[float]:
    llm = LLM(model.hf_id, revision=model.revision, tensor_parallel_size=tensor_parallel or torch.cuda.device_count(),
              dtype="auto", max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.90, enable_prefix_caching=False,
              trust_remote_code=False, skip_tokenizer_init=True, enforce_eager=True, seed=0)
    prompts = [TokensPrompt(prompt_token_ids=seq) for seq in sequences]
    params = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0, detokenize=False)
    nll = []
    for seq, out in zip(sequences, llm.generate(prompts, params, use_tqdm=False)):
        assert list(out.prompt_token_ids) == seq
        nll.append(-sum(out.prompt_logprobs[j][seq[j]].logprob for j in range(1, len(seq))))
    return nll
