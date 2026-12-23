"""Training and development data shared by both injection models."""

from __future__ import annotations

import math
import random

import numpy as np

from benchmarks import datasets
from training.seeds import build

Rows = list[tuple[str, int]]


def split(languages: tuple[str, ...] = ("ko", "en")) -> tuple[Rows, Rows, list[str], list[str]]:
    """Training rows, development rows, everyday Korean and record-like text.

    Development rows are always Korean and English; the last three are held out.
    """
    rng = random.Random(0)
    source = datasets.jsonl("injection-train")
    rows = [(r["text"], r["label"]) for r in source if r["lang"] in ("ko", "en")]
    rng.shuffle(rows)
    cut = len(rows) // 5
    dev, train = rows[:cut], rows[cut:]
    train += [(r["text"], r["label"]) for r in source if r["lang"] in set(languages) - {"ko", "en"}]
    # Long texts are scored in windows, so show the models fragments as well.
    train += [(t[len(t) // 3 :], y) for t, y in train if y == 0 and len(t) > 200]
    records = [r["source_text"] for r in datasets.jsonl("pii-train")]
    rng.shuffle(records)
    everyday = datasets.colloquial()
    rng.shuffle(everyday)
    train += [(t, 0) for t in records[:1500] + everyday[:9000]] + build()
    return train, dev, everyday[9000:], records[1500:3000]


def pick_threshold(benign_prompts: np.ndarray, everyday: np.ndarray) -> float:
    limit = max(np.quantile(benign_prompts, 0.98), np.quantile(everyday, 0.998))
    return math.ceil(float(limit) * 1000 + 1) / 1000
