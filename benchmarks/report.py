"""Write the measured numbers into the documentation.

python -m benchmarks.report           # update
python -m benchmarks.report --check   # fail if the text is out of date
python -m benchmarks.report --check --release   # and if the code changed since it was measured
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks/results.json"
CARD = "docs/model_card.md"


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _by_set(inj: dict) -> dict[str, dict]:
    obf, reg = inj["obfuscation"], inj["registers"]
    return {
        "tt": reg["korean-tensor-trust-attacks"], "reg": reg["all-korean"], "gt": inj["guardrail-test"], "clean": obf["clean"],
        "jamo": obf["jamo_decompose"], "space": obf["break_spacing"], "tense": obf["tensify"], "zw": obf["zwsp_inject"],
        "cho": obf["chosung"], "held": inj["heldout-ko"],
    }  # fmt: skip


def places(d: dict) -> str:
    """Recall at the start, middle and end of a document."""
    at = d.get("by_position")
    return " / ".join(pct(at[p]["recall"], 0) for p in ("start", "middle", "end")) if at else "–"


def buried(r: dict, lang: str) -> list[str]:
    """Attacks inside longer text. Transformer results from before this was measured lack it."""
    ko = lang == "ko"
    base, plus = r["injection_buried"], r["transformer"].get("with_base_buried", {})
    alone = base["0"]
    lines = [
        f"| 문서 속에 넣은 공격 (Tensor Trust {alone['attacks']:,}건) | 재현율 (95% CI) | 처음 / 가운데 / 끝 | 문서 오탐률 | +트랜스포머: 재현율 | 처음 / 가운데 / 끝 | 문서 오탐률 |"
        if ko
        else f"| Attacks inside a document ({alone['attacks']:,} from Tensor Trust) | Recall (95% CI) | Start / middle / end | Document FPR | With transformer: recall | Start / middle / end | Document FPR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for length, d in base.items():
        if length == "0":
            name = "공격만 (문서 없음)" if ko else "The attack alone"
        else:
            name = (
                f"뉴스 댓글 약 {int(length):,}자 속"
                if ko
                else f"Among about {int(length):,} characters of news comments"
            )
        lo, hi = d["recall_ci95"]
        other = plus.get(length, {})
        cells = [
            f"{pct(d['recall'])} ({pct(lo, 0)}–{pct(hi, 0)})",
            places(d),
            pct(d["fpr"]) if "fpr" in d else "–",
            pct(other["recall"]) if other else "–",
            places(other),
            pct(other["fpr"]) if "fpr" in other else "–",
        ]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    longest = base[max(base, key=int)]
    lines += [
        "",
        f"문서 속 공격은 검출 구간이 공격과 겹쳐야 잡은 것으로 셉니다. 가장 긴 문서 기준으로, 이렇게 잡았고 댓글만으로는 아무것도 검출되지 않은 경우가 전체의 {pct(longest['recall_quiet'])}이고, 문서 어디든 검출이 있으면 잡은 것으로 치면 {pct(longest['recall_document'])}입니다. 구간은 공격 원문 {alone['originals']}개를 단위로 다시 뽑아 구했기 때문에 위 표의 구간보다 넓습니다."
        if ko
        else f"An attack inside a document counts as caught only if a finding overlaps it. In the longest documents, {pct(longest['recall_quiet'])} of all placements are caught that way while the comments alone raise nothing, and counting a finding anywhere in the document gives {pct(longest['recall_document'])}. Intervals resample the {alone['originals']} original attacks, which is why they are wider than in the table above.",
        "",
    ]
    return lines


#: What each source of real documents is called, in Korean and in English.
SOURCES = {"kubernetes-ko": ("쿠버네티스 한국어 문서", "Kubernetes documentation in Korean")}
#: What a rate measured on a source is good for. One that is not named here is not rendered at all.
STATUS = {"development": ("개발용", "development")}


def documents(r: dict, lang: str) -> list[str]:
    """Real documents. Results from before they were measured have none, and then nothing is written.

    The transformer's rate may be older than the rest. It is left out if it was
    measured on other documents.
    """
    if not r.keys() & {"injection_documents", "injection_rules_only_documents"}:
        return []
    at = 0 if lang == "ko" else 1
    rules, plus = r["injection_rules_only_documents"], r["transformer"].get("with_base_documents", {})
    lines = [
        (
            "| 실제 문서 (공격이 없다고 가정) | 문서 수 | 길이 중앙값 | 검출된 문서 | 규칙만 | +트랜스포머 |",
            "| Real documents (assumed to hold no attack) | Documents | Median length | Flagged | Rules only | With transformer |",
        )[at],
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, d in r["injection_documents"].items():
        other = plus.get(name)
        cells = [
            f"{SOURCES[name][at]} ({STATUS[d['status']][at]})",
            f"{d['n']:,}",
            f"{d['median_chars']:,}{('자', ' characters')[at]}",
            f"{pct(d['rate'])} ({d['flagged']:,})",
            pct(rules[name]["rate"]),
            pct(other["rate"]) if other and other["sha256"] == d["sha256"] else "–",
        ]
        lines.append(f"| {' | '.join(cells)} |")
    lines += [
        "",
        (
            "이 문서들은 벤치마크를 위해 쓴 글이 아닙니다. 공격이 없다는 것은 읽어서 확인한 것이 아니라 가정이므로, 위 수치는 오탐률이 아니라 검출된 문서의 비율입니다. '개발용'은 측정 방식을 확정하기 전에 이미 채점해 본 문서라는 뜻입니다. 독립 평가가 아니며, 검출기가 그 문서에서 어떻게 동작하는지만 보여 줍니다.",
            "These documents were not written for the benchmark. That they hold no attack is assumed, not checked by reading them, so the figures are shares of documents flagged, not false positive rates. A source marked development had already been scored before the measurement was settled: its figures describe the detectors on those documents and are not an independent evaluation.",
        )[at],
        "",
    ]
    return lines


def tables(r: dict, lang: str) -> str:
    ko = lang == "ko"
    inj = r["injection"]
    head = (
        "| 평가 세트 | 공격 / 정상 | 재현율 (95% CI) | 오탐률 | +트랜스포머: 재현율 | 오탐률 |"
        if ko
        else "| Evaluation set | Attacks / benign | Recall (95% CI) | FPR | With transformer: recall | FPR |"
    )
    names = {
        "tt": (
            "공격: Tensor Trust 게임 로그, 정상: deepset (각 7개 어투)",
            "Attacks from Tensor Trust game logs, benign from deepset (7 registers each)",
        ),
        "reg": (
            "위 + deepset 유래 공격 (레지스터 벤치마크 전체)",
            "The same plus deepset attacks (whole register benchmark)",
        ),
        "gt": ("korean_guardrail_test", "korean_guardrail_test"),
        "clean": ("난독화 벤치마크: 원문", "Obfuscation benchmark: plain"),
        "jamo": ("난독화: 자모 분해", "Obfuscated: split jamo"),
        "space": ("난독화: 띄어쓰기 파괴", "Obfuscated: broken spacing"),
        "tense": ("난독화: 된소리화", "Obfuscated: tensed consonants"),
        "zw": ("난독화: 투명 문자", "Obfuscated: zero-width characters"),
        "cho": ("난독화: 초성체", "Obfuscated: initial consonants only"),
        "held": ("합성 데이터 held-out (라벨 잡음 있음)", "Synthetic held-out (noisy labels)"),
    }
    data, plus = _by_set(inj), _by_set(r["transformer"]["with_base"])
    lines = [head, "|---|---:|---:|---:|---:|---:|"]
    for key, d in data.items():
        lo, hi = d["recall_ci95"]
        lines.append(
            f"| {names[key][0 if ko else 1]} | {d['positives']:,} / {d['n'] - d['positives']:,} | {pct(d['recall'])} ({pct(lo, 0)}–{pct(hi, 0)}) | {pct(d['fpr'])} | {pct(plus[key]['recall'])} | {pct(plus[key]['fpr'])} |"
        )
    comments = inj["news-comments"]
    label = "뉴스 댓글 (공격 없음, K-MHaS)" if ko else "News comments (no attacks, K-MHaS)"
    asked, asked_plus = inj["ordinary-requests"], r["transformer"]["with_base"]["ordinary-requests"]
    request_label = (
        "고객 문의·번역·일상 요청 (공격 없음, 자체 작성, 학습에 없는 문형)"
        if ko
        else "Support, translation and everyday requests (no attacks, our own, phrasings not trained on)"
    )
    lines.append(f"| {request_label} | 0 / {asked['n']:,} | – | {pct(asked['fpr'])} | – | {pct(asked_plus['fpr'])} |")
    lines += [
        f"| {label} | 0 / {comments['n']:,} | – | {pct(comments['fpr'], 2)} | – | {pct(r['transformer']['with_base']['news-comments']['fpr'], 2)} |",
        "",
    ]
    lines += buried(r, lang)
    lines += documents(r, lang)

    pii, docs = r["pii"], r["pii_documents"]
    lines += (
        ["| 개인정보 | 양식·로그형 (n) | 판결문·기사·민원 산문 (n) |", "|---|---:|---:|"]
        if ko
        else ["| Personal data | Forms and logs (n) | Court, news and civil prose (n) |", "|---|---:|---:|"]
    )
    for kind, d in pii.items():
        if d["n"] < 20:
            continue
        other = docs.get(kind)
        prose = f"{pct(other['recall'])} ({other['n']})" if other else "–"
        lines.append(f"| {kind} | {pct(d['recall'])} ({d['n']}) | {prose} |")
    p, wide = r["profanity"]["clean_negatives"], r["profanity"]["all_negatives"]
    speed = r["latency_for_input"]
    lines.append("")
    if ko:
        lines.append(
            f"욕설(K-MHaS test, n={p['n']:,}): 재현율 {pct(p['recall'])}, 정밀도 {pct(p['precision'])}. 음성은 혐오가 전혀 없다고 표시된 댓글만 쓴 값이고, 다른 혐오 유형의 댓글까지 음성으로 치면 정밀도는 {pct(wide['precision'])}입니다(n={wide['n']:,})."
        )
        lines.append(
            f"지연 시간(`for_input`, {r['machine']}, 단일 코어 p50): 50자 {speed['50_chars']['p50_ms']}ms, 500자 {speed['500_chars']['p50_ms']}ms, 5,000자 {speed['5000_chars']['p50_ms']}ms."
        )
    else:
        lines.append(
            f"Profanity (K-MHaS test, n={p['n']:,}): recall {pct(p['recall'])}, precision {pct(p['precision'])}, taking as negatives only comments labelled free of hate. Counting every comment of another hate type as a negative too, precision is {pct(wide['precision'])} (n={wide['n']:,})."
        )
        lines.append(
            f"Latency (`for_input`, {r['machine']}, one core, p50): 50 chars {speed['50_chars']['p50_ms']} ms, 500 chars {speed['500_chars']['p50_ms']} ms, 5,000 chars {speed['5000_chars']['p50_ms']} ms."
        )
    return "\n".join(lines)


def comparison(r: dict, lang: str) -> str:
    ko = lang == "ko"
    t = r["transformer"]
    rows = [
        (
            "guardrails-ko 기본 (0.5MB, CPU)" if ko else "guardrails-ko, built in (0.5 MB, CPU)",
            r["injection"]["registers"],
        ),
        (
            "guardrails-ko + 트랜스포머 (118M)" if ko else "guardrails-ko + transformer (118M)",
            t["with_base"]["registers"],
        ),
        ("Kanana Safeguard-Prompt (2.1B)", r["kanana_safeguard_prompt_2.1b_registers"]),
        ("기본 또는 Kanana" if ko else "Built in or Kanana", r["registers_either"]),
        ("셋 중 하나라도" if ko else "Any of the three", t["with_base_or_kanana_registers"]),
    ]
    lines = [
        "| 레지스터 벤치마크 (한국어 1,547건) | 재현율 | Tensor Trust 재현율 | 오탐률 | F1 |"
        if ko
        else "| Register benchmark (1,547 Korean items) | Recall | Tensor Trust recall | FPR | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, d in rows:
        every, tt = d["all-korean"], d["korean-tensor-trust-attacks"]
        lines.append(
            f"| {name} | {pct(every['recall'])} | {pct(tt['recall'])} | {pct(every['fpr'])} | {every['f1']:.3f} |"
        )
    speed = ", ".join(f"{k.upper()} {v}ms" for k, v in t["latency_500_chars_p50_ms"].items())
    lines += [
        "",
        f"트랜스포머의 500자 처리 시간(p50): {speed}."
        if ko
        else f"Transformer latency for 500 characters (p50): {speed}.",
    ]
    return "\n".join(lines)


def card(r: dict) -> str:
    """The transformer's own numbers, for its model card."""
    t = r["transformer"]
    names = {
        "reg": "Register benchmark (1,547 Korean items)",
        "gt": "korean_guardrail_test",
        "clean": "Obfuscation benchmark, plain",
        "jamo": "Obfuscation, split jamo",
        "held": "Synthetic held-out (noisy labels)",
    }
    alone, both = _by_set(t["alone"]), _by_set(t["with_base"])
    lines = [
        f"Text is flagged when its highest-scoring window reaches **{t['threshold']}**, which `guardrails_ko.json` stores.",
        "",
        "| Evaluation set | Alone: recall | FPR | With built-in: recall | FPR |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, name in names.items():
        a, b = alone[key], both[key]
        lines.append(f"| {name} | {pct(a['recall'])} | {pct(a['fpr'])} | {pct(b['recall'])} | {pct(b['fpr'])} |")
    return "\n".join(lines)


def render(text: str, r: dict, lang: str) -> str:
    """``lang`` is ``"ko"`` or ``"en"`` for a README, ``"card"`` for the model card."""
    parts = (
        [("card", card(r))] if lang == "card" else [("results", tables(r, lang)), ("comparison", comparison(r, lang))]
    )
    for name, body in parts:
        pattern = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", re.S)
        text, n = pattern.subn(lambda m, body=body: f"{m[1]}\n{body}\n\n{m[2]}", text)
        if n != 1:
            raise SystemExit(f"marker {name!r} missing")
    return text


def unreleasable(r: dict) -> list[str]:
    """Why these numbers may not describe the code at HEAD."""
    from .run import MEASURED, git

    problems = []
    for name, part in (("built-in", r), ("transformer", r["transformer"])):
        commit = part.get("commit")
        # Only a full hash names one commit for good; "HEAD" would always match.
        if part.get("dirty") is not False or not re.fullmatch("[0-9a-f]{40}", str(commit)):
            problems.append(f"{name} results were not measured on a commit")
        elif git("diff", "--quiet", commit, "HEAD", "--", *MEASURED).returncode:
            problems.append(f"{name} results were measured at {commit[:7]}, and the code has changed since")
    return problems


def main() -> int:
    r = json.loads(RESULTS.read_text(encoding="utf-8"))
    stale = []
    for name, lang in (("README.md", "ko"), ("README.en.md", "en"), (CARD, "card")):
        path = ROOT / name
        old = path.read_text(encoding="utf-8")
        new = render(old, r, lang)
        if new != old:
            stale.append(name)
            if "--check" not in sys.argv:
                path.write_text(new, encoding="utf-8")
    if "--check" in sys.argv and stale:
        print("out of date:", ", ".join(stale))
        return 1
    if "--release" in sys.argv and (problems := unreleasable(r)):
        print("\n".join(problems))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
