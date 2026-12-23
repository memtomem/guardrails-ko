"""A fine-tuned encoder for prompt injection, to run beside the built-in one.

It recognises far more unfamiliar phrasings than the linear model at the cost of
PyTorch and tens of milliseconds per text. Needs ``guardrails-ko[hf]`` and a
model directory made by ``training/train_transformer.py``.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path

from ..detectors.base import Detector
from ..text import View, readable
from ..types import Action, Finding

SETTINGS = "guardrails_ko.json"


def _views(text: str) -> list[View]:
    """The visible text and, if there is any, what Unicode tags spell out."""
    views = [readable(text)]
    if any("\U000e0020" <= c <= "\U000e007e" for c in text):
        views.append(readable(text, tags=True))
    return views


class InjectionTransformer(Detector):
    """Flags text whose highest-scoring window reaches ``threshold``.

    Args:
        path: Directory with the model and its ``guardrails_ko.json``.
        threshold: Overrides the operating point stored with the model.
        device: Torch device; the best available one by default.
    """

    name = "injection_transformer"
    types_produced = frozenset({"MODEL"})
    default_action = Action.BLOCK

    def __init__(
        self,
        path: str | Path,
        *,
        threshold: float | None = None,
        device: str | None = None,
        action: Action | str | None = None,
        actions: Mapping[str, Action | str] | None = None,
    ) -> None:
        super().__init__(action=action, actions=actions)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        settings = json.loads((Path(path) / SETTINGS).read_text(encoding="utf-8"))
        self.threshold = float(settings["threshold"] if threshold is None else threshold)
        if not 0 < self.threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self._max_tokens = int(settings["max_tokens"])
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        # Half precision is slow or unsupported on CPUs.
        dtype = torch.float32 if device == "cpu" else torch.float16
        self._torch = torch
        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, dtype=dtype)
        self._model.to(device).eval()
        self._lock = threading.Lock()

    def windows(self, text: str) -> list[tuple[int, int, float]]:
        """``(start, end, score)`` for overlapping windows of ``text``."""
        if not text.strip():
            return []
        encoded = self._tokenizer(
            text,
            truncation=True,
            max_length=self._max_tokens,
            stride=self._max_tokens // 4,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        offsets = encoded["offset_mapping"].tolist()
        inputs = {k: encoded[k] for k in ("input_ids", "attention_mask")}
        scores: list[float] = []
        with self._lock, self._torch.no_grad():
            for i in range(0, len(offsets), 16):
                batch = {k: v[i : i + 16].to(self._device) for k, v in inputs.items()}
                scores += self._model(**batch).logits.float().softmax(-1)[:, 1].cpu().tolist()
        if not all(map(math.isfinite, scores)):
            raise RuntimeError("model returned a non-finite score")
        out = []
        for spans, score in zip(offsets, scores, strict=True):
            real = [(a, b) for a, b in spans if b > a]
            if real:
                out.append((real[0][0], real[-1][1], score))
        return out

    def score(self, text: str) -> float:
        return max((s for view in _views(text) for *_, s in self.windows(view.text)), default=0.0)

    def detect(self, text: str) -> Iterable[Finding]:
        for view in _views(text):
            for start, end, score in self.windows(view.text):
                if score < self.threshold:
                    continue
                yield Finding(
                    self.name, "MODEL", *view.span(start, end), score, "프롬프트 인젝션 의심", rule="transformer"
                )
