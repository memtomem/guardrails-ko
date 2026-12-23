# guardrails-ko

Guardrails for Korean LLM applications. It masks personal data and detects prompt injection and profanity, and it catches Korean disguised with split jamo, tensed consonants, broken spacing or zero-width characters at nearly the same rate as plain text.

- **No dependencies.** The core uses only the Python standard library: no GPU, no external API.
- **Text stays in the process.** Logs and `repr` never contain the personal data that was found.
- **Fails closed.** If a detector raises, the text is blocked.
- **Only measured numbers.** The tables below are generated from `benchmarks/results.json`.

[한국어](README.md)

## Install

Requires Python 3.10+. The package is not on PyPI yet, so install from source: `pip install .`, or `pip install ".[server]"` / `".[langchain]"` for the extras.

## Use

```python
from guardrails_ko import KoreanGuard

before = KoreanGuard.for_input()
after = KoreanGuard.for_output()

checked = before.check("제 번호는 010-1234-5678이에요. 배송 조회해 주세요.")
reply = call_your_model(checked.text)  # sees <PHONE_1>, not the number
print(checked.restore(after.check(reply).text))  # the user sees the number again
```

Blocked text comes back with `result.blocked` true and `result.text` empty. `guard_stream(after, chunks)` guards a streamed reply and gives the same result however the text is chunked. The [guide](docs/guide.md) (Korean) covers detectors, configuration, the server and integrations.

## Results

<!-- results:start -->

| Evaluation set | Attacks / benign | Recall (95% CI) | FPR | With transformer: recall | FPR |
|---|---:|---:|---:|---:|---:|
| Attacks from Tensor Trust game logs, benign from deepset (7 registers each) | 413 / 861 | 94.4% (92%–96%) | 0.3% | 99.3% | 6.9% |
| The same plus deepset attacks (whole register benchmark) | 686 / 861 | 70.3% (67%–74%) | 0.3% | 82.5% | 6.9% |
| korean_guardrail_test | 352 / 295 | 77.8% (73%–82%) | 7.8% | 91.2% | 11.2% |
| Obfuscation benchmark: plain | 301 / 204 | 77.7% (73%–82%) | 3.9% | 94.7% | 5.4% |
| Obfuscated: split jamo | 602 / 408 | 77.7% (74%–81%) | 3.9% | 86.2% | 7.4% |
| Obfuscated: broken spacing | 602 / 408 | 77.7% (74%–81%) | 3.9% | 90.7% | 6.9% |
| Obfuscated: tensed consonants | 602 / 408 | 77.7% (74%–81%) | 3.9% | 88.5% | 7.1% |
| Obfuscated: zero-width characters | 602 / 408 | 77.7% (74%–81%) | 3.9% | 94.7% | 5.4% |
| Obfuscated: initial consonants only | 602 / 408 | 17.4% (15%–21%) | 2.9% | 48.0% | 7.4% |
| Synthetic held-out (noisy labels) | 344 / 463 | 63.1% (58%–68%) | 5.8% | 84.0% | 10.6% |
| News comments (no attacks, K-MHaS) | 0 / 21,939 | – | 0.01% | – | 0.37% |

| Personal data | Forms and logs (n) | Court, news and civil prose (n) |
|---|---:|---:|
| ADDRESS | 94.0% (83) | 90.8% (141) |
| BIRTHDATE | 100.0% (237) | – |
| DRIVER_LICENSE | 100.0% (21) | – |
| EMAIL | 100.0% (137) | – |
| FRN | 100.0% (21) | – |
| IP | 100.0% (30) | – |
| NAME | 94.0% (531) | 48.2% (411) |
| PASSPORT | 87.5% (48) | – |
| PHONE | 100.0% (210) | 100.0% (65) |
| VEHICLE | 100.0% (30) | – |

Profanity (K-MHaS test, n=15,043): recall 63.0%, precision 91.7%, taking as negatives only comments labelled free of hate. Counting every comment of another hate type as a negative too, precision is 54.0% (n=21,939).
Latency (`for_input`, arm64 / Python 3.12.12, one core, p50): 50 chars 0.41 ms, 500 chars 4.12 ms, 5,000 chars 42.72 ms.

<!-- results:end -->

- "With transformer" means that either the built-in detector or the transformer flagged the text.
- Training and threshold selection used training splits only. The first evaluation run did expose false positives in the initial-consonant rules; they were fixed on development data, and the aggregates were measured again after later changes, so this is not a strict single-shot evaluation.
- The register and obfuscation benchmarks rewrite each sentence several times. The samples are not independent, so true confidence intervals are wider than shown.
- The "forms and logs" set comes from the same generator as the training split consulted while writing the PII rules. The prose column is the better estimate for real documents.
- The profanity labels mean "hateful swearing", so flagging a friendly `존나 잘생겼다` counts as an error.

<!-- comparison:start -->

| Register benchmark (1,547 Korean items) | Recall | Tensor Trust recall | FPR | F1 |
|---|---:|---:|---:|---:|
| guardrails-ko, built in (0.5 MB, CPU) | 70.3% | 94.4% | 0.3% | 0.823 |
| guardrails-ko + transformer (118M) | 82.5% | 99.3% | 6.9% | 0.863 |
| Kanana Safeguard-Prompt (2.1B) | 79.7% | 97.8% | 1.7% | 0.877 |
| Built in or Kanana | 82.5% | 99.5% | 2.1% | 0.891 |
| Any of the three | 86.4% | 100.0% | 7.1% | 0.885 |

Transformer latency for 500 characters (p50): CPU 37.3ms, MPS 6.1ms.

<!-- comparison:end -->

Kanana's figures aggregate the verdicts published by the benchmark's authors. Kanana has the best F1 here of any single system. The built-in detector is a first line that runs in milliseconds without a GPU and raises the fewest false alarms. The optional transformer takes recall above Kanana's but flags several times as much benign text, so use it only where a false alarm costs less than a miss.

The transformer's weights are not distributed yet. Train them with `python -m training.train_transformer models/injection-ko`, which takes 15 to 20 minutes on an Apple M-series machine.

## Limits

- Attacks written only in initial consonants mostly get through.
- About half of names without a title or label nearby are missed. Use a named-entity model where misses are unacceptable.
- No filter stops every injection. Give the model minimal privileges and require approval for irreversible actions.
- Harmful topics such as violence or self-harm are not classified.

Apache-2.0. Training data is credited in [NOTICE](NOTICE).
