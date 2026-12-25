# Changelog

## 1.1.0 (unreleased)

Verdicts change: the built-in injection detector catches more, and flags a few
more benign prompts. If yours must not move, pin the version and measure on your
own data before upgrading. Options and output fields stay the same.

### Changed

- The built-in injection model also scores a shorter window, so an attack inside
  a longer text is outweighed less by what surrounds it. Among about 8,000
  characters of news comments it catches 70.5% of attacks, up from 53.8%; with
  the transformer 85.6%, up from 80.5%. Weights and threshold are the same.
- The price is more false positives on benign prompts: 5.0% of the synthetic
  held-out set, up from 3.9%, and 4.4% of `korean_guardrail_test`, up from 4.1%.
  News comments are flagged as often as before.
- The model file is now format 2, which lists the shorter windows. Format 1 files
  still load.

### Known issues

- Harmless documents can be flagged as injection, and so blocked by default, far
  more often than the news comments in the benchmark: 397 of 521 pages (76.2%) of
  the Korean Kubernetes documentation, assumed to hold no attack. 1.0.0 flags 394.
  Measure on your own documents before filtering them.

### Fixed

- A model file with a malformed header is refused with a `ValueError` when it is
  loaded. Before, some raised other errors, some failed only when a text was
  checked, and one without usable n-gram lengths loaded and found nothing.

## 1.0.0 (2026-12-25)

A rewrite. The 0.3 code could not be used as published: validators failed to
construct with current Kiwi releases, the command line failed on import, and the
HTTP server answered with mock results.

### Changed

- The core has no dependencies; Kiwi, Redis, LangChain and pytest are no longer
  installed with it. Python 3.10 or later is required.
- Detection runs on offset-preserving jamo views, so obfuscated Korean is
  matched like plain Korean.
- Failures block by default. Previously they surfaced as an `ERROR` status that
  callers had to notice.
- Documented numbers are generated from a benchmark on public data.

### Added

- A stream reports one result to `on_result` when it ends, also available as
  `StreamGuard.result`.
- The HTTP server checks the key and a 64 MiB limit before it reads a body.
- Command line input and output are UTF-8 when redirected, also on Windows.
- Invalid settings are rejected when a guard is built.
- Streaming, reversible masking, credential detection, script-leak detection, an
  injection model, LangChain agent middleware (experimental), a transformer
  detector that can be trained or loaded from a pinned Hugging Face commit, and a
  Kanana Safeguard adapter.

### Removed

- Sentiment, bias and "cultural context" validators: keyword lists whose claimed
  accuracy had never been measured.
- The Langfuse integration, Redis cache and Grafana stack. Use `on_result` to
  send results anywhere, and `/metrics` for Prometheus.

### Migrating from 0.3

| 0.3 | 1.0 |
|---|---|
| `KoreanGuard().use_many(A(), B())` | `KoreanGuard([A(), B()])` |
| `guard.validate(text).success` | `guard.check(text).allowed` |
| `result.validated_value` | `result.text` |
| `result.all_errors` | `result.findings` |
| `AsyncKoreanGuard` | `await guard.acheck(text)` |
| `KoreanJailbreakDetector` | `PromptInjection` |
| `PersonalInfoDetector` | `PII` |
| `ProfanityDetector` | `Profanity` |
| `FormalityChecker(required_formality="formal")` | `Tone("polite")` |
| `KoreanLanguageDetector(min_korean_ratio=0.8)` | `Language(min_ratio=0.8)` |
| `TextLengthValidator` | `Length` |
