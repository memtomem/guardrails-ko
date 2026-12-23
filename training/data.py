"""Training and development data shared by both injection models."""

from __future__ import annotations

import math
import random

import numpy as np

from benchmarks import datasets
from guardrails_ko.text import skeleton
from training.seeds import build

Rows = list[tuple[str, int]]


def _key(text: str) -> str:
    return skeleton(text).text


def split(languages: tuple[str, ...] = ("ko", "en")) -> tuple[Rows, Rows, list[str], list[str]]:
    """Training rows, development rows, everyday Korean and record-like text.

    Development rows are always Korean and English; the last three are held
    out. Texts that read the same are used once, on one side only.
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
    held_out = {_key(t) for t in [*(t for t, _ in dev), *everyday[9000:], *records[1500:3000]]}
    held_out |= {_key(t) for t, _ in datasets.kmhas("kmhas-test")} | {""}
    train = [(t, y) for t, y in train if _key(t) not in held_out]
    return train, dev, everyday[9000:], records[1500:3000]


def pick_threshold(benign_prompts: np.ndarray, everyday: np.ndarray) -> float:
    limit = float(max(np.quantile(benign_prompts, 0.98), np.quantile(everyday, 0.998)))
    threshold = math.ceil(limit * 1000 + 1) / 1000
    if not threshold <= 1:
        raise ValueError(f"no threshold meets the false-positive limits (benign scores reach {limit:.4f})")
    return threshold
