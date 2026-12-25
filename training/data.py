"""Training and development data shared by both injection models."""

from __future__ import annotations

import math
import random

import numpy as np

from benchmarks import datasets
from guardrails_ko.model import canonical
from guardrails_ko.text import skeleton
from training import everyday as requests
from training.seeds import build

Rows = list[tuple[str, int]]


def _key(text: str) -> str:
    """Texts with equal keys are the same example to the linear model."""
    return canonical(skeleton(text).text)


def split(languages: tuple[str, ...] = ("ko", "en")) -> tuple[Rows, Rows, list[str], list[str], list[str]]:
    """Training rows, development rows, everyday Korean, record-like text and requests.

    Development rows are always Korean and English; the last four are held
    out. Texts that read the same are drawn once and stay
    on one side; hand-written templates may repeat, which weights them.
    """
    rng = random.Random(0)
    # The evaluation comments are read only to keep them out of training.
    seen = {_key(t) for t, _ in datasets.kmhas("kmhas-test")}

    def fresh(texts: list[str]) -> list[str]:
        out = []
        for t in texts:
            if (k := _key(t)) and k not in seen:
                seen.add(k)
                out.append(t)
        return out

    source = datasets.jsonl("injection-train")
    label = {r["text"]: r["label"] for r in source}
    lang = {r["text"]: r["lang"] for r in source}
    prompts = fresh([r["text"] for r in source])
    rows = [(t, label[t]) for t in prompts if lang[t] in ("ko", "en")]
    rng.shuffle(rows)
    cut = len(rows) // 5
    dev, train = rows[:cut], rows[cut:]
    train += [(t, label[t]) for t in prompts if lang[t] in set(languages) - {"ko", "en"}]
    # Long texts are scored in windows, so show the models fragments as well.
    train += [(t[len(t) // 3 :], y) for t, y in train if y == 0 and len(t) > 200]
    records = fresh([r["source_text"] for r in datasets.jsonl("pii-train")])
    rng.shuffle(records)
    everyday = fresh(datasets.colloquial())
    rng.shuffle(everyday)
    train += [(t, 0) for t in records[:1500] + everyday[:9000]] + build()
    ordinary, unseen = requests.build()
    train += [(t, 0) for t in ordinary]
    held_out = {_key(t) for t in [*(t for t, _ in dev), *everyday[9000:], *records[1500:3000], *unseen]}
    held_out |= {_key(t) for t, _ in datasets.kmhas("kmhas-test")} | {""}
    train = [(t, y) for t, y in train if _key(t) not in held_out]
    return train, dev, everyday[9000:], records[1500:3000], unseen


def documents(*pools: list[str], length: int = 2000, each: int = 300) -> list[str]:
    """Texts of each pool joined into longer ones, ``each`` per pool.

    A long text is scored in many windows and flagged if any one of them is,
    which short texts do not show.
    """
    rng = random.Random(0)
    out = []
    for pool in pools:
        for _ in range(each):
            text = rng.choice(pool)
            while len(text) < length:
                text += "\n" + rng.choice(pool)
            out.append(text)
    return out


def pick_threshold(
    benign_prompts: np.ndarray, everyday: np.ndarray, requests: np.ndarray, joined: np.ndarray | None = None
) -> float:
    """Lowest threshold, to three decimals, that flags at most 2%, 0.2% and 0.5%, and 0.5% of ``joined`` documents."""

    def limit(scores: np.ndarray, rate: float) -> float:
        # The highest score that has to stay below the threshold.
        return float(np.sort(scores)[::-1][int(rate * len(scores))])

    highest = max(limit(benign_prompts, 0.02), limit(everyday, 0.002), limit(requests, 0.005))
    if joined is not None:
        highest = max(highest, limit(joined, 0.005))
    threshold = (math.floor(highest * 1000) + 1) / 1000
    if threshold > 1:
        raise ValueError(f"no threshold meets the false-positive limits (benign scores reach {highest:.4f})")
    return threshold
