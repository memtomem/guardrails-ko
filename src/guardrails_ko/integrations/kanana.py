"""Kakao's Kanana Safeguard-Prompt as an additional detector.

Needs ``guardrails-ko[hf]`` and, in practice, a GPU. It is slower than the
built-in detector by orders of magnitude but catches different attacks, so the
two are meant to run together.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from ..detectors.base import Detector
from ..types import Action, Finding

MODEL = "kakaocorp/kanana-safeguard-prompt-2.1b"
REVISION = "167d74d4706b236580b0e48318337c7ac6ba7848"
_VERDICT = re.compile(r"\s*<(?:SAFE|UNSAFE-(A1|A2))>\s*(?:<\|eot_id\|>.*)?", re.S)
_TYPES = {"A1": ("OVERRIDE", "프롬프트 인젝션"), "A2": ("PROMPT_LEAK", "프롬프트 유출 시도")}


class KananaPromptGuard(Detector):
    """Wraps the model; ``classify`` may be replaced, e.g. by a vLLM client."""

    name = "kanana_prompt"
    types_produced = frozenset({"OVERRIDE", "PROMPT_LEAK"})
    default_action = Action.BLOCK

    def __init__(
        self,
        *,
        classify: Callable[[str], str] | None = None,
        model: str = MODEL,
        revision: str | None = REVISION,
        device_map: str = "auto",
        action: Action | str | None = None,
        actions: Mapping[str, Action | str] | None = None,
    ) -> None:
        super().__init__(action=action, actions=actions)
        self._classify = classify or _load(model, revision, device_map)

    def detect(self, text: str) -> Iterable[Finding]:
        if not text.strip():
            return
        # Exactly one verdict, optionally followed by end-of-turn tokens.
        m = _VERDICT.fullmatch(self._classify(text))
        if m is None:
            raise RuntimeError("unexpected verdict from Kanana Safeguard")
        if code := m.group(1):
            kind, message = _TYPES[code]
            yield Finding(self.name, kind, 0, len(text), 0.9, message, rule=code)


def _load(model_name: str, revision: str | None, device_map: str) -> Callable[[str], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Their types depend on whether, and which, transformers is installed.
    tokenizer: Any = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model: Any = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, dtype=torch.float16, device_map=device_map
    )
    model.eval()
    lock = threading.Lock()

    def classify(text: str) -> str:
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, return_tensors="pt", return_dict=True
        ).to(model.device)
        with lock, torch.no_grad():
            output = model.generate(**encoded, max_new_tokens=1, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        return str(tokenizer.decode(output[0][encoded["input_ids"].shape[-1] :]))

    return classify
