"""A linear n-gram classifier that needs only the standard library.

Features are hashed n-grams of the jamo skeleton, binary, L2-normalised. The
weight file is one int8 per bucket, so the package stays small and inference is
a sum over table lookups.
"""

from __future__ import annotations

import json
import math
import re
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from itertools import chain, repeat
from zlib import crc32

_DIGIT = re.compile(r"[0-9]+")

WINDOW = 420  # skeleton characters: 150 to 170 syllables of Hangul
STRIDE = 210


@dataclass(frozen=True)
class LinearModel:
    weights: bytes  # signed 8-bit
    scale: float
    bias: float
    orders: tuple[int, ...]
    threshold: float
    window: int = WINDOW
    stride: int = STRIDE
    #: Lengths of shorter windows, each advanced by half its length.
    finer: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        def whole(value: object) -> bool:
            return isinstance(value, int) and not isinstance(value, bool)

        if not (whole(self.window) and whole(self.stride) and 0 < self.stride <= self.window):
            raise ValueError("stride must be a whole number from 1 to the window length")
        if not isinstance(self.finer, tuple) or not all(whole(size) and 2 <= size < self.window for size in self.finer):
            raise ValueError("finer windows must be whole numbers from 2 to under the window length")
        if len(set(self.finer)) != len(self.finer):
            raise ValueError("finer windows must differ in length")

    def score(self, skeleton: str) -> float:
        return self._score(features(skeleton, self.orders, len(self.weights)))

    def _score(self, buckets: set[int]) -> float:
        if not buckets:
            return 0.0
        total = sum(map(memoryview(self.weights).cast("b").__getitem__, buckets))
        z = total * self.scale / math.sqrt(len(buckets)) + self.bias
        return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))

    def windows(self, skeleton: str) -> Iterator[tuple[int, int, float]]:
        """Score overlapping windows of several lengths: ``(start, end, score)``.

        A window is scored as a whole, so an attack that fills a third of one
        is outweighed by the text around it. The shorter windows are there to
        hold little else. Each score is what :meth:`score` gives for that slice.
        """
        # Too few letters to judge: identifiers, numbers, a single word.
        if sum(c.isalpha() for c in skeleton) < 12:
            return
        if type(self).score is not LinearModel.score:  # a scorer of the caller's own
            for start, end in self._spans(len(skeleton)):
                yield start, end, self.score(skeleton[start:end])
            return
        data, lo, hi = _units(skeleton)
        units = len(data) // 2
        # Hashed once, however many windows share an n-gram.
        grams = [
            (
                order,
                array(
                    "L",
                    (crc32(data[i : i + 2 * order]) % len(self.weights) for i in range(0, 2 * (units - order) + 2, 2)),
                ),
            )
            for order in self.orders
        ]
        for start, end in self._spans(len(skeleton)):
            first, last = lo[start], hi[end - 1]
            buckets: set[int] = set()
            for order, ids in grams:
                buckets.update(ids[first : max(first, last - order + 1)])
            yield start, end, self._score(buckets)

    def _spans(self, n: int) -> Iterator[tuple[int, int]]:
        """Where the windows lie in a skeleton of ``n`` characters, longest first."""
        for size, stride in ((self.window, self.stride), *((size, size // 2) for size in self.finer)):
            if size != self.window and n <= size:
                continue  # the whole text, which the longest window has scored
            start = 0
            while True:
                end = min(n, start + size)
                yield start, end
                if end == n:
                    break
                start += stride


def canonical(skeleton: str) -> str:
    """What the model sees: which digit it is never matters, only that there is one."""
    return _DIGIT.sub("0", skeleton)


def _units(skeleton: str) -> tuple[bytes, Sequence[int], Sequence[int]]:
    """The canonical text as UTF-16, and where each skeleton character sits in it.

    Returns the bytes and, per character, its first code unit and the one after
    its last. A run of digits shares one unit, so a slice that cuts the run
    still covers that unit, as ``canonical`` of the slice would. A character
    outside the BMP has two.
    """
    canon = canonical(skeleton)
    data = canon.encode("utf-16-le", "replace")
    n = len(skeleton)
    if len(canon) == n and len(data) == 2 * n:
        return data, range(n), range(1, n + 1)
    lo, hi = array("L"), array("L")
    unit = at = 0
    for m in chain(_DIGIT.finditer(skeleton), (None,)):
        for i in range(at, m.start() if m else n):
            width = 2 if ord(skeleton[i]) > 0xFFFF else 1
            lo.append(unit)
            hi.append(unit + width)
            unit += width
        if m:
            lo.extend(repeat(unit, m.end() - m.start()))
            hi.extend(repeat(unit + 1, m.end() - m.start()))
            unit += 1
            at = m.end()
    return data, lo, hi


def features(skeleton: str, orders: tuple[int, ...], n_buckets: int) -> set[int]:
    """Hashed n-grams of UTF-16 code units: one per character, two outside the BMP."""
    data = canonical(skeleton).encode("utf-16-le", "replace")
    size = len(data)
    return {crc32(data[i : i + 2 * n]) % n_buckets for n in orders for i in range(0, size - 2 * n + 2, 2)}


def dump(model: LinearModel) -> bytes:
    header = {
        "format": 2,
        "scale": model.scale,
        "bias": model.bias,
        "orders": model.orders,
        "threshold": model.threshold,
        "window": model.window,
        "stride": model.stride,
        "finer": model.finer,
        "buckets": len(model.weights),
    }
    return json.dumps(header).encode() + b"\n" + model.weights


def _finite(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # a whole number no float can hold
        return False


def loads(data: bytes) -> LinearModel:
    """Read a model file. Whatever is wrong with it raises ``ValueError``."""
    header_line, _, weights = data.partition(b"\n")
    try:
        h = json.loads(header_line)
    except RecursionError:
        raise ValueError("the model file's header is nested too deeply") from None
    # Format 1 has no shorter windows. A reader of that time must not take a
    # threshold chosen with them, hence the new number.
    # The number itself, and not `true`, which Python counts as 1: read as
    # format 1, such a file would lose its shorter windows without a word.
    known = isinstance(h, dict) and type(h.get("format")) is int and h["format"] in (1, 2)
    if not known or not weights or type(h.get("buckets")) is not int or h["buckets"] != len(weights):
        raise ValueError("not a guardrails-ko model file, or it is truncated")
    finer: tuple[int, ...] = ()
    if h["format"] == 2:
        if not isinstance(h.get("finer"), list):
            raise ValueError("a format 2 model file lists its finer windows")
        finer = tuple(h["finer"])
    if missing := [k for k in ("scale", "bias", "orders", "threshold", "window", "stride") if k not in h]:
        raise ValueError(f"the model file's header lacks {', '.join(missing)}")
    if wrong := [k for k in ("scale", "bias", "threshold") if not _finite(h[k])]:
        raise ValueError(f"the model file's {', '.join(wrong)} must be finite numbers")
    if not 0 < h["threshold"] <= 1:
        raise ValueError("the model file's threshold must be in (0, 1]")
    # Without a usable length there are no n-grams, and nothing would be found.
    orders = h["orders"]
    if not isinstance(orders, list) or not orders or not all(type(n) is int and n > 0 for n in orders):
        raise ValueError("the model file's orders must be a list of whole numbers from 1")
    model = LinearModel(
        weights=weights,
        # As floats, which overflow to infinity where whole numbers raise.
        scale=float(h["scale"]),
        bias=float(h["bias"]),
        orders=tuple(orders),
        threshold=h["threshold"],
        window=h["window"],
        stride=h["stride"],
        finer=finer,
    )
    if max(orders) > model.window:
        raise ValueError("the model file's orders must fit in its window")
    return model


@lru_cache(maxsize=1)
def load_default() -> LinearModel:
    return loads(files("guardrails_ko").joinpath("data/injection.bin").read_bytes())
