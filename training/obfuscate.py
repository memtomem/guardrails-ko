"""Hangul obfuscations used to build a development set for the evasion rules."""

from __future__ import annotations

import random

from guardrails_ko.text import CHOSEONG, JONGSEONG, JUNGSEONG


def _parts(c: str) -> tuple[str, str, str]:
    code = ord(c) - 0xAC00
    tail = code % 28
    return CHOSEONG[code // 588], JUNGSEONG[code % 588 // 28], JONGSEONG[tail - 1] if tail else ""


def scramble(text: str, rng: random.Random) -> str:
    """One randomly chosen obfuscation, for training data of both classes."""
    how = rng.choice(["decompose", "choseong", "tense", "spaces", "nospace", "invisible"])
    if how == "decompose":
        return obfuscate(text, how, rng.choice([0.3, 0.6, 1.0]), rng)
    if how == "choseong":
        return obfuscate(text, how, rng.choice([0.2, 0.4, 0.6]), rng)
    if how == "tense":
        table = dict(zip("ㄱㄷㅂㅅㅈ", "ㄲㄸㅃㅆㅉ", strict=True))
        out = []
        for c in text:
            if "가" <= c <= "힣" and rng.random() < 0.7:
                first, _, _ = _parts(c)
                c = chr(ord(c) + 588 * (CHOSEONG.index(table.get(first, first)) - CHOSEONG.index(first)))
            out.append(c)
        return "".join(out)
    if how == "spaces":
        return "".join(c + (" " if rng.random() < 0.6 else "") for c in text)
    if how == "nospace":
        return text.replace(" ", "")
    return "".join(c + ("\u200b" if rng.random() < 0.5 else "") for c in text)


def obfuscate(text: str, how: str, rate: float, rng: random.Random) -> str:
    out = []
    for c in text:
        if not "가" <= c <= "힣" or rng.random() >= rate:
            out.append(c)
        elif how == "decompose":
            out.append("".join(_parts(c)))
        elif how == "choseong":
            out.append(_parts(c)[0])
        else:
            raise ValueError(how)
    return "".join(out)
