"""Build the pilot data: two public codebases stand in for two labs' private held-out sets.

Lab A is PyTorch v1.13.0 and lab B is TensorFlow v2.11.0, both released shortly before ChatGPT (2022-11-30). Every
source or documentation file (one of EXTENSIONS, under 1 MB, valid UTF-8, not a symlink) gives one excerpt: its first
4096 bytes, cut back to a UTF-8 character boundary. Each repository's excerpts are shuffled once (seed 0) and the
first 5 MB are kept, giving 1,845 PyTorch and 1,619 TensorFlow files.

    python -m anchors.data          # clones both repositories into data/src, writes data/pt_tf.jsonl
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

from .models import ROOT

DATA = ROOT / "data" / "pt_tf.jsonl"
SOURCES = ROOT / "data" / "src"
SHA256 = "737c01536a9821c40e36b491753902f098e3f477b4d196926979f7f9ac19a804"   # of data/pt_tf.jsonl

# domain -> (repository, url, tag, commit)
REPOS = {
    "A": ("pytorch", "https://github.com/pytorch/pytorch", "v1.13.0", "7c98e70d44abc7a1aead68b6ea6c8adc8c554db5"),
    "B": ("tensorflow", "https://github.com/tensorflow/tensorflow", "v2.11.0",
          "d5b57ca93e506df258271ea00fc29cf98383a374"),
}
EXTENSIONS = {".py", ".pyi", ".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".java", ".go", ".swift", ".proto",
              ".mlir", ".td", ".bzl", ".cmake", ".sh", ".yaml", ".yml", ".md", ".rst", ".txt"}
EXCERPT_BYTES = 4096
MAX_FILE_BYTES = 1_000_000
BYTES_PER_SIDE = 5_000_000


def clone(url: str, tag: str, commit: str, dest: Path) -> None:
    """Shallow clone of one tag (no submodules), checked against the expected commit."""
    if not dest.exists():
        subprocess.run(["git", "-c", "advice.detachedHead=false", "clone", "--quiet", "--depth", "1",
                        "--branch", tag, url, str(dest)], check=True)
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    if head != commit:
        raise SystemExit(f"{dest} is at {head}, expected {commit}")


def excerpt(data: bytes) -> bytes:
    """The first EXCERPT_BYTES bytes, cut back so that no multi-byte UTF-8 character is split."""
    end = min(EXCERPT_BYTES, len(data))
    while end < len(data) and (data[end] & 0xC0) == 0x80:
        end -= 1
    return data[:end]


def excerpts(root: Path, repo: str, domain: str) -> list[dict]:
    """One excerpt per eligible file, walked in sorted order, then shuffled with seed 0."""
    rows = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for name in sorted(files):
            path = Path(folder) / name
            if path.suffix not in EXTENSIONS or path.is_symlink() or path.stat().st_size > MAX_FILE_BYTES:
                continue
            data = path.read_bytes()
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            text = excerpt(data)
            if text.strip():
                rel = path.relative_to(root).as_posix()
                rows.append({"id": f"{repo}:{rel}", "domain": domain, "repo": repo, "text": text.decode("utf-8")})
    random.Random(0).shuffle(rows)
    return rows


def first_bytes(rows: list[dict], limit: int) -> list[dict]:
    """The shortest prefix of rows that reaches `limit` bytes of text."""
    kept, size = [], 0
    for row in rows:
        if size >= limit:
            break
        kept.append(row)
        size += len(row["text"].encode())
    return kept


def build(out: Path = DATA) -> None:
    SOURCES.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for domain, (repo, url, tag, commit) in REPOS.items():
            clone(url, tag, commit, SOURCES / repo)
            rows = first_bytes(excerpts(SOURCES / repo, repo, domain), BYTES_PER_SIDE)
            f.writelines(json.dumps(r) + "\n" for r in rows)
            print(f"{domain} {repo} {tag}: {len(rows)} files, {sum(len(r['text'].encode()) for r in rows):,} bytes")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"{out.relative_to(ROOT)} sha256 {digest} " + ("(matches the pilot)" if digest == SHA256 else "(DIFFERS)"))
    if digest != SHA256:
        raise SystemExit(1)


def load_docs(path: Path = DATA) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found: run python -m anchors.data first")
    with open(path) as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    build()
