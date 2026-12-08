"""Kimi's tokenizer, built from its data files alone so that no repository code runs.

Kimi repositories ship a tiktoken BPE file together with Python code (tokenization_kimi.py). This class reproduces
that code's behavior: the same pre-tokenizer pattern, 256 reserved special tokens after the BPE ranks, and
special-token text encoded as ordinary text. It implements only the part of the Hugging Face tokenizer interface
that the scorer uses.
"""
import json
from pathlib import Path

import tiktoken
from huggingface_hub import snapshot_download
from tiktoken.load import load_tiktoken_bpe

PATTERN = "|".join([
    r"""[\p{Han}]+""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])
NUM_RESERVED = 256


class KimiTokenizer:
    def __init__(self, repo: str, revision: str):
        folder = Path(snapshot_download(repo, revision=revision,
                                        allow_patterns=["tiktoken.model", "tokenizer_config.json"]))
        ranks = load_tiktoken_bpe(str(folder / "tiktoken.model"))
        config = json.loads((folder / "tokenizer_config.json").read_text())
        named = {int(i): v["content"] for i, v in config.get("added_tokens_decoder", {}).items()}
        first = len(ranks)
        special = {named.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + NUM_RESERVED + 2)}
        self._enc = tiktoken.Encoding(name=repo, pat_str=PATTERN, mergeable_ranks=ranks, special_tokens=special)
        self._special_names = {i: s for s, i in special.items()}
        self.bos_token_id = special[config.get("bos_token", "[BOS]")]
        self.eos_token_id = special[config.get("eos_token", "[EOS]")]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": self._enc.encode(text, disallowed_special=())}

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)

    def convert_ids_to_tokens(self, i: int) -> str:
        return self._special_names.get(i) or self._enc.decode_single_token_bytes(i).decode("utf-8", "replace")
