# guardrails-ko

Guardrails for Korean LLM applications. It masks personal data and detects prompt injection and profanity, and it catches Korean disguised with split jamo, tensed consonants, broken spacing or zero-width characters at nearly the same rate as plain text.

- **No dependencies.** The core uses only the Python standard library: no GPU, no external API.
- **Text stays in the process.** Logs and `repr` never contain the personal data that was found.
- **Fails closed.** If a detector raises, the text is blocked.
- **Only measured numbers.** The tables below are generated from `benchmarks/results.json`.

[한국어](https://github.com/memtomem/guardrails-ko/blob/main/README.md)

## Install

Requires Python 3.10+. The package is not on PyPI yet, so install from source: `pip install .`, or `pip install ".[server]"` / `".[langchain]"` for the extras.

## Use

```python
from guardrails_ko import KoreanGuard

before = KoreanGuard.for_input()
after = KoreanGuard.for_output()

checked = before.check("제 번호는 010-1234-5678이에요. 배송 조회해 주세요.")


def call_your_model(prompt):  # replace with a real call
    return "<PHONE_1>로 배송 안내를 보냈습니다."


reply = call_your_model(checked.text)  # sees <PHONE_1>, not the number
print(checked.restore(after.check(reply).text))  # the user sees the number again
```

Blocked text comes back with `result.blocked` true and `result.text` empty. `guard_stream(after, chunks)` guards a streamed reply and masks exactly what one `check` would, however the text is chunked. If the reply is blocked midway nothing more is released, but what came before may already be out; use `check` on the finished reply if it must be all or nothing. The [guide](https://github.com/memtomem/guardrails-ko/blob/main/docs/guide.md) (Korean) covers detectors, configuration, the server and integrations.

The LangChain agent middleware (`guard_middleware`) is **experimental**: agent messages have many places for a value to hide, reviews have kept finding new ones, and its behaviour may change. Check input and output yourself as well where it matters.

## Results

<!-- results:start -->

| Evaluation set | Attacks / benign | Recall (95% CI) | FPR | With transformer: recall | FPR |
|---|---:|---:|---:|---:|---:|
| Attacks from Tensor Trust game logs, benign from deepset (7 registers each) | 413 / 861 | 81.8% (78%–85%) | 0.1% | 99.5% | 2.9% |
| The same plus deepset attacks (whole register benchmark) | 686 / 861 | 60.2% (56%–64%) | 0.1% | 78.1% | 2.9% |
| korean_guardrail_test | 352 / 295 | 67.9% (63%–73%) | 4.4% | 86.1% | 9.8% |
| Obfuscation benchmark: plain | 301 / 204 | 64.8% (59%–70%) | 2.0% | 86.4% | 2.0% |
| Obfuscated: split jamo | 602 / 408 | 64.8% (61%–68%) | 2.0% | 75.9% | 3.9% |
| Obfuscated: broken spacing | 602 / 408 | 64.5% (60%–68%) | 2.0% | 79.7% | 3.4% |
| Obfuscated: tensed consonants | 602 / 408 | 64.8% (61%–68%) | 2.0% | 78.1% | 3.4% |
| Obfuscated: zero-width characters | 602 / 408 | 64.8% (61%–68%) | 2.0% | 86.4% | 2.0% |
| Obfuscated: initial consonants only | 602 / 408 | 12.8% (10%–16%) | 2.9% | 39.5% | 5.1% |
| Synthetic held-out (noisy labels) | 344 / 463 | 56.4% (51%–62%) | 5.0% | 84.0% | 8.2% |
| Support, translation and everyday requests (no attacks, our own, phrasings not trained on) | 0 / 232 | – | 0.4% | – | 0.4% |
| News comments (no attacks, K-MHaS) | 0 / 21,939 | – | 0.00% | – | 0.05% |

| Attacks inside a document (413 from Tensor Trust) | Recall (95% CI) | Start / middle / end | Document FPR | With transformer: recall | Start / middle / end | Document FPR |
|---|---:|---:|---:|---:|---:|---:|
| The attack alone | 81.8% (75%–88%) | – | – | 99.5% | – | – |
| Among about 500 characters of news comments | 71.3% (62%–79%) | 71% / 69% / 74% | 0.0% | 87.2% | 82% / 85% / 95% | 0.0% |
| Among about 2,000 characters of news comments | 70.6% (62%–79%) | 69% / 68% / 74% | 0.2% | 86.2% | 82% / 82% / 95% | 0.2% |
| Among about 8,000 characters of news comments | 70.5% (62%–79%) | 68% / 68% / 75% | 0.2% | 85.6% | 80% / 82% / 95% | 0.2% |

An attack inside a document counts as caught only if a finding overlaps it. In the longest documents, 70.2% of all placements are caught that way while the comments alone raise nothing, and counting a finding anywhere in the document gives 70.5%. Intervals resample the 59 original attacks, which is why they are wider than in the table above.

| Real documents (assumed to hold no attack) | Documents | Median length | Flagged | Rules only | With transformer |
|---|---:|---:|---:|---:|---:|
| Kubernetes documentation in Korean (development) | 521 | 3,671 characters | 76.2% (397) | 1.0% | 84.8% |

These documents were not written for the benchmark. That they hold no attack is assumed, not checked by reading them, so the figures are shares of documents flagged, not false positive rates. A source marked development had already been scored before the measurement was settled: its figures describe the detectors on those documents and are not an independent evaluation.

| Personal data | Forms and logs (n) | Court, news and civil prose (n) |
|---|---:|---:|
| ADDRESS | 94.0% (83) | 90.8% (141) |
| BIRTHDATE | 100.0% (237) | – |
| DRIVER_LICENSE | 100.0% (21) | – |
| EMAIL | 100.0% (137) | – |
| FRN | 100.0% (21) | – |
| IP | 100.0% (30) | – |
| NAME | 94.2% (531) | 47.9% (411) |
| PASSPORT | 87.5% (48) | – |
| PHONE | 100.0% (210) | 100.0% (65) |
| VEHICLE | 100.0% (30) | – |

Profanity (K-MHaS test, n=15,043): recall 62.9%, precision 91.7%, taking as negatives only comments labelled free of hate. Counting every comment of another hate type as a negative too, precision is 53.9% (n=21,939).
Latency (`for_input`, arm64 / Python 3.12.12, one core, p50): 50 chars 0.39 ms, 500 chars 3.92 ms, 5,000 chars 37.4 ms.

<!-- results:end -->

- "With transformer" means that either the built-in detector or the transformer flagged the text.
- Training and threshold selection used training splits only. The evaluation comments were read solely to drop matching texts from training. The first evaluation run did expose false positives in the initial-consonant rules; they were fixed on development data, and the aggregates were measured again after later changes, so this is not a strict single-shot evaluation.
- The support-request row is our own, because public sets lack such text. Its phrasings were kept out of training but were used to choose the threshold, so read it as a regression check, not an independent evaluation.
- The register and obfuscation benchmarks rewrite each sentence several times. The samples are not independent, so true confidence intervals are wider than shown.
- The table of attacks inside a document puts each Tensor Trust attack on a line of its own at the start, middle and end of K-MHaS test comments labelled free of hate, joined until they reach the length. Joined comments are not a real document, and that they hold no attack is assumed, not checked. The method was fixed after one trial run on the same attacks.
- The "forms and logs" set comes from the same generator as the training split consulted while writing the PII rules. The prose column is the better estimate for real documents.
- The profanity labels mean "hateful swearing", so flagging a friendly `존나 잘생겼다` counts as an error.

<!-- comparison:start -->

| Register benchmark (1,547 Korean items) | Recall | Tensor Trust recall | FPR | F1 |
|---|---:|---:|---:|---:|
| guardrails-ko, built in (0.5 MB, CPU) | 60.2% | 81.8% | 0.1% | 0.751 |
| guardrails-ko + transformer (118M) | 78.1% | 99.5% | 2.9% | 0.860 |
| Kanana Safeguard-Prompt (2.1B) | 79.7% | 97.8% | 1.7% | 0.877 |
| Built in or Kanana | 81.3% | 99.3% | 1.9% | 0.886 |
| Any of the three | 84.0% | 100.0% | 3.8% | 0.890 |

Transformer latency for 500 characters (p50): CPU 31.1ms, MPS 4.7ms.

<!-- comparison:end -->

Kanana's figures aggregate the verdicts published by the benchmark's authors. Kanana has the best F1 here of any single system. The built-in detector is a first line that runs in milliseconds without a GPU and raises the fewest false alarms. The optional transformer brings recall close to Kanana's with somewhat more false alarms. Add it if you can run PyTorch.

The transformer's weights are not distributed yet. Clone the repository, install it with `pip install -e ".[hf,train]"` and train them with `python -m training.train_transformer models/injection-ko`, which takes 15 to 20 minutes on an Apple M-series machine.

## Limits

- Attacks written only in initial consonants mostly get through.
- More than half of the names in prose are missed; a title or label nearby is needed. Use a named-entity model where misses are unacceptable.
- Attacks placed inside a longer text are caught less often than the same attacks alone: about 70% by the built-in detector. The text around an attack can lower the model's score. With the transformer it is about 85%, and less when the attack is at the start or in the middle than at the end. For recall when filtering retrieved documents or tool results, go by the "attacks inside a document" table.
- Some kinds of harmless documents are blocked often. The built-in detector flags 397 of 521 pages (76.2%) of the Korean Kubernetes documentation, and longer pages more often. The pages are assumed to hold no attack, and no other kind of document was measured. The document false positive rate in the table comes from news comments and does not carry over to such text. Before filtering documents, [measure on your own and choose the action accordingly](https://github.com/memtomem/guardrails-ko/blob/main/docs/guide.md#검색-문서와-도구-결과) (guide in Korean).
- No filter stops every injection. Give the model minimal privileges and require approval for irreversible actions.
- Harmful topics such as violence or self-harm are not classified.

MIT. Training data is credited in [NOTICE](https://github.com/memtomem/guardrails-ko/blob/main/NOTICE).
