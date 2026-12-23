"""Pinned public datasets used for training and evaluation.

Files are fetched by commit, cached under ``.data/`` and never redistributed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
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
