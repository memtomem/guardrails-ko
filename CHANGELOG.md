# Changelog

## 1.0.0 (unreleased)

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

- Streaming, reversible masking, credential detection, script-leak detection, an
  injection model, LangChain agent middleware (experimental), a trainable transformer detector and a Kanana
  Safeguard adapter.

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
