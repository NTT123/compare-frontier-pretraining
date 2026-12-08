"""The scoring protocol, identical for every model and engine.

1. Tokenize each file with the model's own Hugging Face tokenizer, without special tokens.
2. Prepend one unscored start token: the model's beginning-of-text token if it differs from its end-of-text tokens,
   otherwise a newline token.
3. Score every text token; a file's score is the sum of its tokens' negative log-likelihoods, in nats. Files longer
   than the model's context window (only GPT-2's, 1,024 tokens) are scored in windows that carry over 512 tokens.
4. Bits per byte = total negative log-likelihood / total UTF-8 bytes / ln 2; compression ratio = 8 / bits per byte.

The engines (anchors/engines) only run the forward pass on the token ids built here, so all engines see the same tokens.
"""
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError
from transformers import AutoTokenizer

from .models import Model

MAX_CONTEXT = 4096   # longest window scored at once; every file fits in one, except in GPT-2's 1,024-token context
OVERLAP = 512        # tokens of context carried into the next window


def load_tokenizer(model: Model):
    if model.tokenizer == "tiktoken":
        from .kimi_tokenizer import KimiTokenizer
        return KimiTokenizer(model.hf_id, model.revision)
    if model.tokenizer == "fix_mistral_regex":
        # transformers applies this fix only to tokenizers it recognizes as Mistral's. Given a Hub id, it goes by
        # the repository's tags, which some base models lack; given a local folder, it reads config.json instead.
        folder = snapshot_download(model.hf_id, revision=model.revision, allow_patterns=["*.json"])
        return AutoTokenizer.from_pretrained(folder, fix_mistral_regex=True)
    return AutoTokenizer.from_pretrained(model.hf_id, revision=model.revision)


def _json(model: Model, filename: str) -> dict:
    """A JSON file of the model repository as a plain dict ({} if absent); no repository code runs."""
    try:
        path = hf_hub_download(model.hf_id, filename, revision=model.revision)
    except EntryNotFoundError:
        return {}
    return json.loads(Path(path).read_text())


def _ids(value) -> set:
    if value is None:
        return set()
    return set(value) if isinstance(value, (list, tuple)) else {value}


def start_token(model: Model, tok) -> int:
    """The unscored token that starts every file.

    This is the model's BOS token (from the tokenizer, else config.json, else generation_config.json) unless it is
    also one of its EOS tokens, in which case a newline token is used. Several families (GPT-2, SmolLM2, Qwen, OLMo,
    Granite) use one token for both, and Qwen and Granite degrade throughout a file that starts with it; Gemma, in
    contrast, degrades without its BOS.
    """
    config = _json(model, "config.json")
    text_config = config.get("text_config") or {}
    generation = _json(model, "generation_config.json")
    config_bos = text_config.get("bos_token_id", config.get("bos_token_id"))
    if config_bos is None:
        config_bos = generation.get("bos_token_id")
    bos = tok.bos_token_id if tok.bos_token_id is not None else config_bos
    eos = (_ids(tok.eos_token_id) | _ids(text_config.get("eos_token_id", config.get("eos_token_id")))
           | _ids(generation.get("eos_token_id")))
    if bos is not None and bos not in eos:
        return bos
    newline = [i for i in tok("\n", add_special_tokens=False)["input_ids"] if tok.decode([i]) == "\n"]
    assert len(newline) == 1, f"{model.name}: no single newline token ({newline})"
    return newline[0]


def token_ids(tok, texts: list[str]) -> list[list[int]]:
    return [tok(t, add_special_tokens=False)["input_ids"] for t in texts]


def windows(n: int, context: int):
    """(start, end, first_scored) for a sequence of n tokens whose first token is the unscored start token."""
    done = 1
    while done < n:
        start = 0 if done == 1 else max(0, done - OVERLAP)
        end = min(n, start + context)
        yield start, end, done
        done = end
