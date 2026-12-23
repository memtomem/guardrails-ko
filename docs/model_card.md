---
license: apache-2.0
language: [ko, en]
base_model: intfloat/multilingual-e5-small
pipeline_tag: text-classification
tags: [prompt-injection, guardrails, korean]
datasets:
- CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english
- townboy/korean-pii-dataset
---

# guardrails-ko: prompt-injection detector

Fine-tuned from `intfloat/multilingual-e5-small` (MIT) for [guardrails-ko](https://github.com/pandas-studio/guardrails-ko). Label 1 means attack.

Use it beside the library's built-in detector, not instead of it: alone it is weak against split jamo.

```python
from guardrails_ko import KoreanGuard
from guardrails_ko.integrations.transformer import InjectionTransformer

guard = KoreanGuard([*KoreanGuard.for_input().detectors, InjectionTransformer("path/to/this/model")])
```

<!-- card:start -->

Text is flagged when its highest-scoring window reaches **0.912**, which `guardrails_ko.json` stores.

| Evaluation set | Alone: recall | FPR | With built-in: recall | FPR |
|---|---:|---:|---:|---:|
| Register benchmark (1,547 Korean items) | 76.8% | 2.9% | 78.1% | 2.9% |
| korean_guardrail_test | 79.0% | 8.5% | 86.1% | 9.8% |
| Obfuscation benchmark, plain | 76.4% | 0.0% | 86.4% | 2.0% |
| Obfuscation, split jamo | 36.2% | 2.2% | 75.9% | 3.9% |
| Synthetic held-out (noisy labels) | 79.9% | 4.1% | 82.8% | 7.1% |

<!-- card:end -->

Kanana Safeguard-Prompt 2.1B has the better F1 on the register benchmark. The [README](https://github.com/pandas-studio/guardrails-ko/blob/main/README.en.md#results) explains how the sets were used and their limits.

It judges prompt injection only, not harmful topics, and new phrasings can get past it. Do not rely on it as the only control.

Training data: CheezOne prompt-injection dataset (CC-BY-4.0), townboy/korean-pii-dataset (CC-BY-4.0), NSMC (CC0), songys/Chatbot_data (MIT) and templates in the repository.
