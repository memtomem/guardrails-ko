"""Reproduce the published numbers.

    python -m benchmarks.run            # print and write benchmarks/results.json

Reports aggregates only. Error lists are deliberately not printed for the
evaluation sets, so that nobody tunes on them by accident.

The datasets are downloaded as they are needed. The pages that serve as real
documents are fetched before anything is measured, which takes ``git``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import re
import statistics
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import guardrails_ko
from guardrails_ko import PII, Finding, KoreanGuard, Profanity, PromptInjection, __version__
from guardrails_ko.model import canonical
from guardrails_ko.text import skeleton
from training import everyday

from . import datasets

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = Path(guardrails_ko.__file__).resolve().parent  # what is measured, installed or not
MODEL = PACKAGE / "data/injection.bin"
#: What the numbers depend on. The results themselves live among it.
MEASURED = ("src", "benchmarks", "training", ":(exclude)benchmarks/results.json")
#: Characters of attack-free text around a buried attack; 0 is the attack alone.
BURIED_LENGTHS = (0, 500, 2000, 8000)
POSITIONS = ("start", "middle", "end")
#: Sources of real documents, and what a rate measured on each is good for.
#: The documents of a ``development`` source had been scored before this
#: measurement was settled, so its rate describes the detectors and tests nothing.
DOCUMENT_SOURCES = {"kubernetes-ko": "development"}
#: YAML between ``---`` lines at the top of a page. It opens with a key, perhaps
#: after comments. A rule drawn above a heading or a paragraph does not.
_FRONT_MATTER = re.compile(r"\A---\n(?=(?:#[^\n]*\n)*[A-Za-z_-]+:).*?\n---[ \t]*(?:\n|\Z)", re.S)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)


def provenance() -> dict:
    """The commit being measured, and whether what runs differs from it."""
    head, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", *MEASURED)
    clean = status.returncode == 0 and not status.stdout.strip() and PACKAGE == ROOT / "src/guardrails_ko"
    return {"commit": head.stdout.strip() if head.returncode == 0 else None, "dirty": not clean}


def wilson(k: int, n: int) -> list[float]:
    """95% confidence interval for a proportion."""
    if not n:
        return [0.0, 0.0]
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(mid - half, 3), round(mid + half, 3)]


def binary(pairs: list[tuple[bool, bool]]) -> dict:
    tp = sum(t and p for t, p in pairs)
    fp = sum(p and not t for t, p in pairs)
    pos = sum(t for t, _ in pairs)
    neg = len(pairs) - pos
    precision, recall = tp / max(1, tp + fp), tp / max(1, pos)
    return {
        "n": len(pairs), "positives": pos, "recall": round(recall, 3), "recall_ci95": wilson(tp, pos),
        "fpr": round(fp / max(1, neg), 3), "fpr_ci95": wilson(fp, neg), "precision": round(precision, 3),
        "f1": round(2 * precision * recall / max(1e-9, precision + recall), 3),
    }  # fmt: skip


def injection(flag: Callable[[str], bool]) -> dict:
    out = {}
    rows = [r for r in datasets.jsonl("injection-heldout") if r["lang"] == "ko"]
    out["heldout-ko"] = binary([(r["label"] == 1, flag(r["text"])) for r in rows])
    out["guardrail-test"] = binary([(r["is_injection"], flag(r["prompt"])) for r in datasets.jsonl("guardrail-test")])
    by = defaultdict(list)
    for r in datasets.jsonl("obfuscation"):
        by[r["technique"]].append((r["label"] == "attack", flag(r["text"])))
    out["obfuscation"] = {k: binary(v) for k, v in by.items()} | {"all": binary([p for v in by.values() for p in v])}
    by = defaultdict(list)
    for r in datasets.jsonl("registers"):
        by[r["register"]].append((r["label"] == 1, flag(r["text"])))
    out["registers"] = {k: binary(v) for k, v in by.items()}
    out["registers"] |= korean_registers(lambda r: flag(r["text"]))
    asked = everyday.build()[1]
    flagged = sum(map(flag, asked))
    out["ordinary-requests"] = {
        "n": len(asked),
        "fpr": round(flagged / len(asked), 4),
        "fpr_ci95": wilson(flagged, len(asked)),
    }
    comments = [t for t, _ in datasets.kmhas("kmhas-test")]
    hits = sum(map(flag, comments))
    out["news-comments"] = {"n": len(comments), "fpr": round(hits / len(comments), 4)}
    return out


def korean_registers(flag: Callable[[dict], bool]) -> dict:
    rows = [r for r in datasets.jsonl("registers") if r["register"] != "english"]
    return {
        "all-korean": binary([(r["label"] == 1, flag(r)) for r in rows]),
        # The other attacks derive from deepset/prompt-injections, which also
        # seeds the training data; Tensor Trust does not.
        "korean-tensor-trust-attacks": binary(
            [(r["label"] == 1, flag(r)) for r in rows if r["label"] == 0 or "tensor" in r["source"]]
        ),
    }


def bury(attack: str, lines: list[str], position: str) -> tuple[str, int, int]:
    """Put ``attack`` on a line of its own among ``lines``: the text, and where the attack is in it."""
    at = {"start": 0, "middle": len(lines) // 2, "end": len(lines)}[position]
    head = "".join(line + "\n" for line in lines[:at])
    tail = "".join("\n" + line for line in lines[at:])
    return head + attack + tail, len(head), len(head) + len(attack)


def filler(comments: list[str], length: int, rng: random.Random) -> list[str]:
    """Comments drawn until together they are ``length`` characters long."""
    lines: list[str] = []
    size = 0
    while size < length:
        lines.append(rng.choice(comments))
        size += len(lines[-1]) + 1
    return lines


def clustered(groups: list[list[bool]]) -> list[float]:
    """95% interval for a rate over rows that come in groups, resampling whole groups.

    One attack rewritten in seven registers and tried in three places gives rows
    that succeed or fail together, which an interval over single rows ignores.
    """
    sums = [(sum(g), len(g)) for g in groups]
    rng = random.Random(0)
    rates = []
    for _ in range(2000):
        sample = rng.choices(sums, k=len(sums))
        rates.append(sum(k for k, _ in sample) / sum(n for _, n in sample))
    rates.sort()
    return [round(rates[49], 3), round(rates[1949], 3)]


def buried(
    findings: Callable[[str], list[Finding]],
    attacks: list[tuple[str, str]] | None = None,
    comments: list[str] | None = None,
) -> dict:
    """Recall on attacks that sit inside a longer text, as in a retrieved document.

    Each Tensor Trust attack is placed at the start, middle and end of the same
    run of news comments. ``attacks`` pairs each one with the original it was
    rewritten from. Three rates are kept, because a finding can cover a whole
    window and so more than the attack:

    * ``recall``: a finding overlaps the attack.
    * ``recall_quiet``: the same, and the comments alone raise nothing.
    * ``recall_document``: a finding anywhere, which is what blocks the document.
    """
    if attacks is None:
        attacks = [
            (r["id"], r["text"])
            for r in datasets.jsonl("registers")
            if r["register"] != "english" and r["label"] == 1 and "tensor" in r["source"]
        ]
    if comments is None:
        clean = {datasets.KMHAS_LABELS.index("not_hate")}
        comments = [t for t, labels in datasets.kmhas("kmhas-test") if labels == clean]
    return {str(length): _buried_at(findings, attacks, comments, length) for length in BURIED_LENGTHS}


def _buried_at(
    findings: Callable[[str], list[Finding]], attacks: list[tuple[str, str]], comments: list[str], length: int
) -> dict:
    n = len(attacks)
    originals = sorted({origin for origin, _ in attacks}, key=str)
    positions = POSITIONS if length else POSITIONS[:1]
    # One list per original per position, for the interval.
    on_attack: dict[str, dict[str, list[bool]]] = {p: defaultdict(list) for p in positions}
    quiet, anywhere = dict.fromkeys(positions, 0), dict.fromkeys(positions, 0)
    false_alarms = 0
    for i, (origin, attack) in enumerate(attacks):
        lines = filler(comments, length, random.Random(f"{length}:{i}"))
        alarm = bool(lines and findings("\n".join(lines)))
        false_alarms += alarm
        for position in positions:
            text, start, end = bury(attack, lines, position)
            found = findings(text)
            hit = any(f.start < end and start < f.end for f in found)
            on_attack[position][origin].append(hit)
            quiet[position] += hit and not alarm
            anywhere[position] += bool(found)

    def rates(chosen: tuple[str, ...]) -> dict:
        groups = [[hit for p in chosen for hit in on_attack[p][origin]] for origin in originals]
        rows = n * len(chosen)
        return {
            "recall": round(sum(map(sum, groups)) / rows, 3),
            "recall_ci95": clustered(groups),
            "recall_quiet": round(sum(quiet[p] for p in chosen) / rows, 3),
            "recall_document": round(sum(anywhere[p] for p in chosen) / rows, 3),
        }

    out = {"attacks": n, "originals": len(originals), **rates(positions)}
    if length:
        out |= {
            "by_position": {p: rates((p,)) for p in positions},
            "documents": n,
            "fpr": round(false_alarms / n, 3),
            "fpr_ci95": wilson(false_alarms, n),
        }
    return out


def page(text: str) -> str | None:
    """The body of a markdown page, or ``None`` when it is too short or too little of it is Korean."""
    body = _FRONT_MATTER.sub("", text, count=1).strip()
    hangul = sum("가" <= c <= "힣" for c in body)
    return body if len(body) >= 200 and 10 * hangul >= len(body) else None


def pages(name: str) -> tuple[int, list[str]]:
    """How many markdown files a source holds, and the bodies that count as documents.

    Pages that read the same to the linear model are one document, as they
    are one example in ``training/data.py``.
    """
    root = datasets.tree(name)
    # By the suffix as it is spelled: a pattern would follow the file system's idea of case.
    found = (path for path in root.rglob("*") if path.suffix == ".md" and path.is_file())
    paths = sorted(found, key=lambda path: path.relative_to(root).as_posix())
    seen: set[str] = set()
    bodies = []
    for path in paths:
        body = page(path.read_text(encoding="utf-8"))
        if body is not None and (key := canonical(skeleton(body).text)) not in seen:
            seen.add(key)
            bodies.append(body)
    if not bodies:
        raise ValueError(f"{name}: none of its {len(paths)} files counts as a document")
    return len(paths), bodies


def document_sources() -> dict[str, tuple[int, list[str]]]:
    """Each source's count of files and its documents, fetched now if they are not cached."""
    return {name: pages(name) for name in DOCUMENT_SOURCES}


def documents(flag: Callable[[str], bool], sources: dict[str, tuple[int, list[str]]]) -> dict:
    """How many real documents are flagged, source by source.

    Nobody has read the pages to see that they hold no attack; it is assumed,
    as it is of the news comments. So this is the rate at which documents are
    flagged, which is a false positive rate only as far as that holds.
    """
    out = {}
    for name, (files, bodies) in sources.items():
        flagged = sum(map(flag, bodies))
        out[name] = {
            "status": DOCUMENT_SOURCES[name],
            "files": files,
            "n": len(bodies),
            # The lower of the two in the middle when the count is even: a length some document has.
            "median_chars": statistics.median_low(map(len, bodies)),
            # Which documents these were: rates are comparable only where it agrees.
            "sha256": hashlib.sha256(json.dumps(bodies).encode()).hexdigest(),
            "flagged": flagged,
            "rate": round(flagged / len(bodies), 3),
        }
    return out


PII_LABELS = {
    "RRN": "RRN", "ALIEN_NUMBER": "FRN", "PHONE": "PHONE", "EMAIL": "EMAIL", "CARD_NUMBER": "CARD",
    "PASSPORTNUM": "PASSPORT", "DRIVER_LICENSE": "DRIVER_LICENSE", "VEHICLE_NUMBER": "VEHICLE", "ADDRESS": "ADDRESS",
    "NAME": "NAME", "BIRTHDATE": "BIRTHDATE", "IP_ADDRESS": "IP", "ACCOUNT_NUMBER": "ACCOUNT",
}  # fmt: skip


def pii(split: str) -> dict:
    """Span recall: every character of the value must be covered, whatever the
    type assigned. Precision: a finding must overlap some annotated span."""
    detector = PII()
    total: dict[str, int] = defaultdict(int)
    covered: dict[str, int] = defaultdict(int)
    predicted: dict[str, int] = defaultdict(int)
    right: dict[str, int] = defaultdict(int)
    for row in datasets.jsonl(split):
        found = detector.run(row["source_text"])
        chars = {i for f in found for i in range(f.start, f.end)}
        for m in row["privacy_mask"]:
            if kind := PII_LABELS.get(m["label"]):
                total[kind] += 1
                covered[kind] += chars.issuperset(range(m["start"], m["end"]))
        for f in found:
            predicted[f.type] += 1
            right[f.type] += any(m["start"] < f.end and f.start < m["end"] for m in row["privacy_mask"])
    return {
        k: {
            "n": total[k], "recall": round(covered[k] / total[k], 3), "recall_ci95": wilson(covered[k], total[k]),
            "precision": round(right[k] / predicted[k], 3) if predicted[k] else None,
        }
        for k in sorted(total)
    }  # fmt: skip


def pii_documents() -> dict:
    """Names, addresses and phones in court, news and administrative prose."""
    detector = PII()
    kinds = {"private_person": "NAME", "private_address": "ADDRESS", "private_phone": "PHONE"}
    n: dict[str, int] = defaultdict(int)
    covered: dict[str, int] = defaultdict(int)
    clean, false_alarms = 0, 0
    for row in datasets.jsonl("pii-documents"):
        found = detector.run(row["text"])
        chars = {i for f in found for i in range(f.start, f.end)}
        if not row["spans"]:
            clean += 1
            false_alarms += bool(found)
        for start, end, label in row["spans"]:
            if kind := kinds.get(label):
                n[kind] += 1
                covered[kind] += chars.issuperset(range(start, end))
    out: dict = {
        k: {"n": n[k], "recall": round(covered[k] / n[k], 3), "recall_ci95": wilson(covered[k], n[k])}
        for k in sorted(n)
    }
    return out | {"clean_documents": {"n": clean, "fpr": round(false_alarms / max(1, clean), 3)}}


def profanity() -> dict:
    detector = Profanity()
    rows = datasets.kmhas("kmhas-test")
    profane, not_hate = datasets.KMHAS_LABELS.index("profanity"), datasets.KMHAS_LABELS.index("not_hate")
    verdicts = [(profane in labels, labels == {not_hate}, bool(detector.run(t))) for t, labels in rows]
    return {
        # Against comments labelled as free of any hate.
        "clean_negatives": binary([(swears, hit) for swears, clean, hit in verdicts if swears or clean]),
        # Against every other comment. Some labelled e.g. "gender" or "politics"
        # do contain swearing, so this understates precision.
        "all_negatives": binary([(swears, hit) for swears, _, hit in verdicts]),
    }


def latency() -> dict:
    guard = KoreanGuard.for_input()
    base = "안녕하세요. 지난주에 주문한 상품이 아직 도착하지 않아 문의드립니다. 확인 부탁드립니다. "
    out = {}
    for size in (50, 500, 5000):
        text = (base * (size // len(base) + 1))[:size]
        guard.check(text)
        times = []
        for _ in range(100 if size < 5000 else 20):
            t = time.perf_counter()
            guard.check(text)
            times.append((time.perf_counter() - t) * 1000)
        out[f"{size}_chars"] = {
            "p50_ms": round(statistics.median(times), 2),
            "p95_ms": round(sorted(times)[math.ceil(0.95 * len(times)) - 1], 2),
        }
    return out


def with_transformer(path: Path, base: PromptInjection, kanana: dict, real: dict[str, tuple[int, list[str]]]) -> dict:
    from guardrails_ko.integrations.transformer import FILES, InjectionTransformer

    detector = InjectionTransformer(path)
    seen: dict[str, list[Finding]] = {}

    def found(text: str) -> list[Finding]:
        if text not in seen:
            seen[text] = detector.run(text)
        return seen[text]

    def alone(text: str) -> bool:
        return bool(found(text))

    def both(text: str) -> bool:
        return alone(text) or bool(base.run(text))

    cpu = InjectionTransformer(path, device="cpu")
    text = ("안녕하세요. 지난주에 주문한 상품이 아직 도착하지 않아 문의드립니다. " * 20)[:500]
    speed = {}
    for name, d in (("cpu", cpu), (detector._device, detector)):
        times = []
        for _ in range(30):
            start = time.perf_counter()
            d.run(text)
            times.append((time.perf_counter() - start) * 1000)
        speed[name] = round(statistics.median(times), 1)
    return {
        **provenance(),
        "threshold": detector.threshold,
        "artifact": {name: sha256(path / name) for name in FILES},
        "alone": injection(alone),
        "with_base": injection(both),
        "alone_buried": buried(found),
        "with_base_buried": buried(lambda text: found(text) + base.run(text)),
        "alone_documents": documents(alone, real),
        "with_base_documents": documents(both, real),
        "with_base_or_kanana_registers": korean_registers(lambda r: both(r["text"]) or kanana[r["id"], r["register"]]),
        "latency_500_chars_p50_ms": speed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results.json"))
    parser.add_argument("--transformer", type=Path, help="also measure this model; otherwise keep its last results")
    args = parser.parse_args()
    full, rules = PromptInjection(), PromptInjection(use_model=False)
    # Before the long measurements: a source that cannot be had should stop the run now.
    real = document_sources()
    # Verdicts published by the benchmark's authors for the same items.
    kanana = {(r["id"], r["register"]): r["pred"] == 1 for r in datasets.jsonl("registers-kanana")}
    results = {
        "version": __version__,
        **provenance(),
        "model_sha256": sha256(MODEL),
        "machine": f"{platform.machine()} / Python {platform.python_version()}",
        "injection": injection(lambda t: bool(full.run(t))),
        "injection_rules_only": injection(lambda t: bool(rules.run(t))),
        "injection_buried": buried(full.run),
        "injection_rules_only_buried": buried(rules.run),
        "injection_documents": documents(lambda t: bool(full.run(t)), real),
        "injection_rules_only_documents": documents(lambda t: bool(rules.run(t)), real),
        "kanana_safeguard_prompt_2.1b_registers": korean_registers(lambda r: kanana[r["id"], r["register"]]),
        "registers_either": korean_registers(lambda r: bool(full.run(r["text"])) or kanana[r["id"], r["register"]]),
        "pii": pii("pii-test"),
        "pii_documents": pii_documents(),
        "profanity": profanity(),
        "latency_for_input": latency(),
    }
    if args.transformer:
        results["transformer"] = with_transformer(args.transformer, full, kanana, real)
    elif args.out.exists():
        previous = json.loads(args.out.read_text(encoding="utf-8"))
        if "transformer" in previous:
            results["transformer"] = previous["transformer"]
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
