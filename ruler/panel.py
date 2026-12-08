"""The ruler: the panel of 52 open base models, one row each in models.csv."""
import csv
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PANEL_CSV = ROOT / "models.csv"
ENGINES = ("hf", "llamacpp", "vllm")


@dataclass(frozen=True)
class Model:
    name: str           # short name, used for score files and chart labels
    org: str            # organization that trained and released the model
    params_b: float     # total parameters, billions
    active_b: float     # parameters used per token, billions (lower than the total only for mixture-of-experts)
    released: str       # creation date of hf_id on the Hub (YYYY-MM-DD); for GPT-2, its 2019 release date
    hf_id: str          # original base-model repository: tokenizer, config, and weights for the hf and vllm engines
    revision: str       # commit of hf_id
    engine: str         # hf (transformers, one GPU), llamacpp (4-bit GGUF, one GPU), vllm (multi-GPU)
    precision: str      # fp32, bf16 or Q4_K_M
    tokenizer: str      # "" (AutoTokenizer), fix_mistral_regex (Mistral 3.x) or tiktoken (Kimi, no repository code)
    gguf_repo: str      # llamacpp only: repository, file and commit of the quantized weights
    gguf_file: str
    gguf_revision: str


def load_panel(path: Path = PANEL_CSV) -> list[Model]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [Model(**{**r, "params_b": float(r["params_b"]), "active_b": float(r["active_b"])}) for r in rows]


def select(names: list[str] = (), engine: str | None = None) -> list[Model]:
    """Models by name, or every model of one engine, or the whole panel when neither is given."""
    panel = load_panel()
    if names:
        by_name = {m.name: m for m in panel}
        unknown = [n for n in names if n not in by_name]
        if unknown:
            raise SystemExit(f"not in models.csv: {', '.join(unknown)}")
        return [by_name[n] for n in names]
    return [m for m in panel if engine is None or m.engine == engine]
