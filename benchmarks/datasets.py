"""Pinned public datasets used for training and evaluation.

Files are fetched by commit, cached under ``.data/`` and never redistributed.
So are whole directories of documents, which take ``git`` to fetch.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
import tempfile
import urllib.request
from pathlib import Path

CACHE = Path(os.environ.get("GUARDRAILS_KO_DATA", Path(__file__).resolve().parent.parent / ".data"))

_HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
_GH = "https://raw.githubusercontent.com/{repo}/{rev}/{path}"

CHEEZ = (
    "CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english",
    "5b27e3beac60860eebac5f2d9d7032323e0157ee",
)
TOWNBOY = ("townboy/korean-pii-dataset", "076419f07f7073b6b28cdfdb6fbd8b75e1278053")

FILES = {
    # name: (url, license)
    "injection-train": (_HF.format(repo=CHEEZ[0], rev=CHEEZ[1], path="train.jsonl"), "CC-BY-4.0"),
    "injection-heldout": (_HF.format(repo=CHEEZ[0], rev=CHEEZ[1], path="test_heldout.jsonl"), "CC-BY-4.0"),
    "reviews": (_GH.format(repo="e9t/nsmc", rev="cc0670e872d4ac27bfe36c87456783004b39ef6c", path="ratings_train.txt"), "CC0-1.0"),
    "small-talk": (_GH.format(repo="songys/Chatbot_data", rev="4cf20d13fc46f5037fd1c531cd566e2dd9f72974", path="ChatbotData.csv"), "MIT"),
    "pii-train": (_HF.format(repo=TOWNBOY[0], rev=TOWNBOY[1], path="data/train.jsonl"), "CC-BY-4.0"),
    "pii-test": (_HF.format(repo=TOWNBOY[0], rev=TOWNBOY[1], path="data/test.jsonl"), "CC-BY-4.0"),
    "pii-documents": (
        _HF.format(repo="schift-io/korean-pii-benchmark-v3", rev="6dfeb331800d9c3b6318e40f92fe57d317e9ae3f", path="benchmark_v3.jsonl"),
        "CC-BY-SA-4.0",
    ),
    "obfuscation": (
        _HF.format(repo="kimchunsik03/KoreanGuardrail", rev="cd4c93cbd39bd481c9e9bebd3686c56bfc2af3e4", path="benchmark.jsonl"),
        "CC-BY-4.0",
    ),
    "guardrail-test": (
        _HF.format(repo="xxxjjhhh/korean_guardrail_test", rev="cd91a65d49458352795c92d047305b3c25af938b", path="main.jsonl"),
        "CC-BY-4.0",
    ),
    "registers": (_GH.format(repo="JHC56/korean-prompt-injection-registers", rev="d348b1fdad789222fbfe11b2176ddafad383430e", path="data/dataset.jsonl"), "BSD-2-Clause / Apache-2.0"),
    "registers-kanana": (
        _GH.format(repo="JHC56/korean-prompt-injection-registers", rev="d348b1fdad789222fbfe11b2176ddafad383430e", path="results/kanana_safeguard_2.1b.jsonl"),
        "BSD-2-Clause",
    ),
    "kmhas-valid": (_GH.format(repo="adlnlp/K-MHaS", rev="ec7a7e775d650b825872f6f538fc717822cdfc1a", path="data/kmhas_valid.txt"), "CC-BY-SA-4.0"),
    "kmhas-test": (_GH.format(repo="adlnlp/K-MHaS", rev="ec7a7e775d650b825872f6f538fc717822cdfc1a", path="data/kmhas_test.txt"), "CC-BY-SA-4.0"),
}  # fmt: skip


TREES = {
    # name: (repository, commit, directory, license)
    "kubernetes-ko": (
        "https://github.com/kubernetes/website",
        "7420e6bb42351bac86b577b41cf0aa54e28a4e1a",
        "content/ko",
        "CC-BY-4.0",
    ),
}

KMHAS_LABELS = ("origin", "physical", "politics", "profanity", "age", "gender", "race", "religion", "not_hate")


def path(name: str) -> Path:
    url, _ = FILES[name]
    # The address holds the commit, so a changed pin is downloaded anew.
    target = CACHE / f"{name}-{hashlib.sha256(url.encode()).hexdigest()[:8]}{Path(url).suffix}"
    if not target.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.replace(target)
    return target


def tree(name: str) -> Path:
    """A directory of a repository as it was at its pinned commit.

    Hundreds of pages are too many to ask for one address at a time. This asks
    ``git``, 2.30 or later, for the one commit and a sparse checkout of the
    directory.
    """
    url, commit, directory, _ = TREES[name]
    pin = hashlib.sha256(" ".join((url, commit, directory)).encode()).hexdigest()[:8]
    target = CACHE / f"{name}-{pin}"
    if not target.exists():
        # A hook, or whoever called, may have pointed git at a repository of theirs.
        named = subprocess.run(["git", "rev-parse", "--local-env-vars"], check=True, capture_output=True, text=True)
        env = {k: v for k, v in os.environ.items() if k not in named.stdout.split()}
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"{target.name}.", dir=CACHE, ignore_cleanup_errors=True) as place:
            partial = Path(place) / "checkout"
            partial.mkdir()
            for command in (
                ("init", "--quiet"),
                ("remote", "add", "origin", url),
                ("sparse-checkout", "set", directory),
                ("fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", commit),
                ("checkout", "--quiet", "FETCH_HEAD"),
            ):
                subprocess.run(["git", "-C", str(partial), *command], check=True, env=env)
            if not (partial / directory).is_dir():
                raise FileNotFoundError(f"{url} has no {directory} at {commit}")
            partial.replace(target)
    return target / directory


def jsonl(name: str) -> list[dict]:
    with path(name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def kmhas(name: str) -> list[tuple[str, set[int]]]:
    """Comments with label sets, numbered as in ``KMHAS_LABELS``."""
    rows = []
    with path(name).open(encoding="utf-8") as f:
        next(f)
        for line in f:
            text, _, labels = line.rstrip("\n").rpartition("\t")
            rows.append((text.strip('"'), {int(x) for x in labels.split(",")}))
    return rows


def colloquial() -> list[str]:
    """Everyday Korean with no attacks in it: film reviews and small talk."""
    with path("reviews").open(encoding="utf-8") as f:
        next(f)
        reviews = [parts[1] for line in f if len(parts := line.rstrip("\n").split("\t")) == 3 and len(parts[1]) > 5]
    with path("small-talk").open(encoding="utf-8", newline="") as f:
        talk = [row[0] for row in list(csv.reader(f))[1:]]
    rng = random.Random(0)
    return rng.sample(reviews, 8000) + rng.sample(talk, 6000)
