# 사용 안내

## 결과 읽기

`guard.check(text)`는 `Result`를 돌려줍니다.

| 속성 | 뜻 |
|---|---|
| `action` | 가장 엄격한 판정. `ALLOW < WARN < MASK < BLOCK` |
| `allowed`, `blocked` | 다음 단계로 넘겨도 되는지 |
| `text` | 넘겨도 되는 텍스트. 가릴 부분은 가려졌고, 차단이면 빈 문자열 |
| `findings` | 검출 목록. `start`, `end`는 항상 **원문** 기준 위치 |
| `restore(s)` | `mask_style="token"`으로 가린 값을 되돌림 |

`WARN`은 텍스트를 바꾸지 않습니다. 차단을 예외로 받고 싶으면 `check` 대신 `validate`를 쓰면 `BlockedError`가 발생합니다.

`Finding.text`와 `Result.text`에는 원문이 들어 있을 수 있어서 `repr`과 `to_dict()`에서는 빠집니다. 로그에는 `to_dict()`를 쓰고, 텍스트가 꼭 필요할 때만 `to_dict(include_text=True)`를 쓰세요.

## 가림 방식

| `mask_style` | `010-1234-5678` | 쓰임새 |
|---|---|---|
| `"label"` | `[전화번호]` | 되돌릴 필요가 없을 때 |
| `"partial"` | `010-****-5678` | 사용자가 자기 정보를 확인해야 할 때 |
| `"token"` | `<PHONE_1>` | 모델에 보낸 뒤 원래 값으로 되돌릴 때 |

`token`의 원래 값은 `Result` 객체 안에만 있습니다. 저장하거나 로그에 남기지 마세요.

## 민감도 조절

```python
from guardrails_ko import PII, PromptInjection

PromptInjection(threshold=0.65)  # 더 많이 잡고 오탐도 늘어남
PromptInjection(use_model=False)  # 규칙만: 오탐이 가장 적고 재현율도 낮음
PII(min_score=0.8)  # 형식이 확실한 것만
PII(min_score=0.4)  # 문맥 단서가 없는 계좌번호까지
```

임계값은 서비스의 실제 정상 대화로 오탐률을 재면서 정하세요. 기본값은 개발 데이터에서 정상 프롬프트의 2%, 일상 문장의 0.2%, 학습에 쓰지 않은 고객 문의 문형의 0.5%, 일상 글과 양식을 2,000자쯤으로 이어 붙인 문서의 0.5%를 넘지 않게 고른 값입니다. 이 한도는 모델만의 기준이고, 규칙까지 합치면 조금 더 걸릴 수 있습니다.

서비스에서 본 공격은 규칙으로 더할 수 있습니다. 개념을 순서대로 적으면 자모 분해나 띄어쓰기 변형은 자동으로 함께 잡힙니다.

```python
from guardrails_ko import PromptInjection

PromptInjection(extra_rules={"free-coupon": ("쿠폰|할인권", "무제한|공짜", "발급|지급")})
```

## 설정 파일

TOML(Python 3.11 이상)이나 JSON을 씁니다. 없는 검출기나 잘못된 옵션 이름은 오류가 납니다.

```toml
on_error = "block"

[detectors.prompt_injection]
threshold = 0.8

[detectors.pii]
mask_style = "partial"
actions = { RRN = "block", FRN = "block" }

[detectors.profanity]
min_severity = "severe"
```

```python
from guardrails_ko import KoreanGuard

guard = KoreanGuard.from_config("guard.toml")
```

## 검출기 만들기

```python
from guardrails_ko import Detector, Finding, KoreanGuard


class Competitors(Detector):
    name = "competitors"

    def detect(self, text):
        at = text.find("경쟁사")
        if at >= 0:
            yield Finding(self.name, "MENTION", at, at + 3, 1.0, "경쟁사 언급")


guard = KoreanGuard([Competitors(action="warn")])
```

같은 종류의 검출기를 두 개 넣으려면 두 번째 인스턴스의 `name`을 바꾸세요.

`detect`는 여러 스레드에서 동시에 불릴 수 있으므로 상태를 바꾸지 마세요. `mask(self, finding)`을 정의하면 가릴 때 쓸 문자열을 정할 수 있습니다.

## 오류와 과부하

- 검출기가 예외를 내면 `DETECTOR_ERROR`로 차단합니다. 가용성이 더 중요하면 `on_error="allow"`로 바꿀 수 있지만, 그 순간에는 보호가 없습니다.
- `max_chars`(기본 200,000자)를 넘는 텍스트는 검사하지 않고 차단합니다. 처리 시간은 길이에 비례합니다.
- 비동기 코드에서는 `await guard.acheck(text)`를 쓰세요.

## 스트리밍

`StreamGuard`는 뒤에 글자와 숫자가 120자 더 도착해서 판단이 바뀔 수 없게 된 부분만, 공백 위치에서 끊어 내보냅니다. 그만큼 첫 출력이 늦어집니다. 공백 없이 이어지는 문자열은 끝날 때까지 붙잡습니다.

`PII`, `Secrets`, `Profanity`는 이렇게 나눠 검사할 수 있습니다. 텍스트 전체를 봐야 하는 검출기(`PromptInjection`, `Tone`, `Language`, `Length`, 직접 만든 검출기)가 하나라도 있으면 응답이 끝날 때까지 전부 붙잡아 둡니다. 직접 만든 검출기가 가까운 글자만 본다면 `streamable = True`로 표시할 수 있습니다.

보장하는 것은 세 가지입니다.

- 한 번에 검사하면 가려질 글자를 가리지 않은 채 내보내지 않습니다.
- 차단 판정이 나면 `BlockedError`가 발생하고 더 내보내지 않습니다. 하지만 그 앞부분은 이미 나갔을 수 있으므로, 화면에서 지우는 처리는 애플리케이션이 해야 합니다.
- 전부 아니면 전무여야 한다면 스트리밍하지 말고 완성된 응답에 `check`를 쓰세요.

스트림 하나는 끝날 때 결과 하나가 되어 `on_result`로 전달되고 `StreamGuard.result`에도 남습니다. 끝까지 읽지 않고 버린 스트림은 보고되지 않습니다.

```python
from guardrails_ko import KoreanGuard, StreamGuard

stream = StreamGuard(KoreanGuard.for_output(on_result=lambda result: print(result.to_dict())))
shown = stream.feed("담당자 번호는 010-99") + stream.feed("99-8888입니다.") + stream.close()
stream.result.action  # Action.MASK
```

조각이 어떻게 나뉘어도 결과가 같도록, 글이 일정량 늘 때마다 처음부터 다시 검사합니다. 그래서 전체 비용은 한 번에 검사할 때의 10~18배입니다(3자씩 받을 때 500~8,000자에서 측정). Apple M 시리즈에서 2,000자 응답은 모두 합쳐 141ms, 가장 긴 호출 한 번은 9ms였고, 8,000자에서는 36ms였습니다. `aguard_stream`도 이 시간만큼 이벤트 루프를 멈춥니다.

입력을 `token`으로 가렸다면 출력 검사를 마친 뒤 `StreamRestorer(checked.vault)`로 되돌립니다. 토큰이 조각 사이에서 잘려도 처리합니다. LangChain의 `GuardedRunnable`은 이 과정을 대신 해 줍니다.

## 검색 문서와 도구 결과

간접 인젝션은 사용자가 아니라 메일, 웹 페이지, 검색 문서로 들어옵니다. 모델에 넣기 전에 문서마다 검사하세요.

```python
from guardrails_ko import KoreanGuard

before = KoreanGuard.for_input()
retrieved = ["환불은 7일 안에 가능합니다.", "문의: 010-1234-5678"]  # 검색 결과

checked = [before.check(d) for d in retrieved]
documents = [c.text for c in checked if c.allowed]  # 원문 d가 아니라 가려진 c.text를 씁니다
```

문서 속에 섞인 공격은 따로 들어온 공격보다 덜 잡힙니다. 뉴스 댓글 사이에 넣어 재면 기본 검출기는 70% 안팎, 트랜스포머를 더하면 85% 안팎을 잡습니다([README의 표](../README.md#성능)). 이 검사는 보조 수단으로 두고, 문서를 읽는 모델에는 필요한 권한만 주고 되돌릴 수 없는 동작에는 사람의 승인을 두세요.

정상 문서도 종류에 따라 많이 걸립니다. [Kubernetes 한국어 문서](https://github.com/kubernetes/website/tree/7420e6bb42351bac86b577b41cf0aa54e28a4e1a/content/ko) 521건을 기본 검출기로 검사하면 397건(76.2%)이 차단되고, 8,000자가 넘는 115건은 모두 차단됩니다. 머리말을 뺀 본문이 200자 이상이고 한글이 10% 이상인 문서만 골랐고, 공격이 없다는 것은 확인한 사실이 아니라 가정입니다. 다른 종류의 문서는 재지 않았습니다. README의 문서 오탐률은 뉴스 댓글로 잰 값이라 이런 글에는 맞지 않습니다. 임계값을 0.99로 올려도 네 건에 한 건은 걸리므로, 먼저 실제 문서로 차단되는 비율을 재 보세요.

비율이 너무 높으면 규칙에 걸린 문서만 차단하고, 모델의 판정은 경고로 남길 수 있습니다.

```python
from guardrails_ko import PII, KoreanGuard, PromptInjection, Secrets

model = PromptInjection(action="warn")
model.name = "prompt_injection_model"
for_documents = KoreanGuard([PromptInjection(use_model=False), model, PII(mask_style="token"), Secrets()])
```

이 구성은 같은 521건 중 5건만 차단합니다. 대신 공격도 덜 막습니다. 뉴스 댓글 사이에 넣은 공격을 차단하는 비율이 70% 안팎에서 50% 안팎으로 떨어집니다. 규칙에 걸리지 않은 공격은 모델이 의심할 때만 경고가 남고, 모델도 놓치면 아무 표시 없이 통과합니다. 모델의 판정은 `Result.findings`에서 `type`이 `"MODEL"`인 항목입니다. `for_input()`에 있는 욕설 경고는 이 구성에 없으니 필요하면 `Profanity(action="warn")`을 더하세요.

## 더 강한 인젝션 탐지

기본 검출기는 낯선 표현에 약합니다. PyTorch를 쓸 수 있다면(`pip install ".[hf]"`) 더 큰 모델을 함께 돌릴 수 있습니다. 구성별 재현율과 오탐률은 [README의 비교표](../README.md#대형-모델과-비교)에 있습니다.

작은 트랜스포머(118M)는 CPU에서도 500자에 수십 ms면 끝납니다. 가중치는 직접 학습해야 합니다.

```bash
pip install -e ".[hf,train]"
python -m training.train_transformer models/injection-ko
```

```python
from guardrails_ko.integrations.transformer import InjectionTransformer

guard = KoreanGuard([*KoreanGuard.for_input().detectors, InjectionTransformer("models/injection-ko")])
```

자모 분해나 된소리화에는 기본 검출기가 더 강하므로 트랜스포머만 단독으로 쓰지 마세요.

카카오의 Kanana Safeguard-Prompt(2.1B)를 붙이려면 GPU가 필요합니다.

```python
from guardrails_ko import KoreanGuard
from guardrails_ko.integrations.kanana import KananaPromptGuard

fast = KoreanGuard.for_input()
guard = KoreanGuard([*fast.detectors, KananaPromptGuard()])  # pip install ".[hf]", GPU 권장
```

vLLM 등으로 따로 서빙한다면 `KananaPromptGuard(classify=함수)`에 텍스트를 받아 `<SAFE>` 또는 `<UNSAFE-A1>`을 돌려주는 함수를 넘기면 됩니다.

## LangChain 에이전트

> **실험적 기능입니다.** 리뷰 때마다 개인정보가 새는 경로가 새로 발견된 부분입니다. 알려진 것은 모두 막았지만, 중요한 서비스에서는 이것만 믿지 말고 `for_input()`과 `for_output()`으로 앞뒤를 직접 검사하세요.

`guard_middleware()`는 사용자 메시지, 도구 결과, 모델 응답, 도구 호출 인자를 검사합니다.

- 사용자 메시지가 차단되면 거절 문구로 끝냅니다. 도구 결과가 차단되면 `[차단된 내용]`으로 바꾸고 계속 진행합니다.
- 도구 결과와 응답은 에이전트 상태에 기록되기 **전에** 검사합니다. 단, `"values"` 스트림의 첫 항목에는 사용자가 보낸 메시지가 원문 그대로 들어 있습니다.
- `stream_mode="messages"`는 모델이 만든 토큰을 검사 전에 내보내므로 사용자에게 보여 주지 마세요.
- 모든 메시지는 검사한 내용과 도구 호출만으로 다시 만듭니다. 메타데이터, 주석, `artifact`, 추론 블록과 서명은 버리므로, 그것을 돌려보내야 하는 모델 설정과는 함께 쓸 수 없습니다.
- 모델을 부를 때마다 대화 전체를 다시 검사합니다. 시스템 메시지는 검사하지 않습니다.
- 이미지·음성·파일 블록, 구조화된 응답(`structured_response`), `Command`로 돌려준 도구 결과는 기록 전에 검사하지 않습니다.

## 서버

```bash
guardrails-ko serve --port 8000 --input-config guard.toml   # 이 컴퓨터에서만 접속됨
curl localhost:8000/v1/check -H 'content-type: application/json' -d '{"text": "제 번호는 010-1234-5678"}'
```

다른 컴퓨터에서 접속하게 하려면 키를 설정하세요. Docker도 마찬가지입니다.

```bash
docker build -t guardrails-ko .
KEY=$(openssl rand -hex 32)
docker run -p 8000:8000 -e GUARDRAILS_KO_API_KEY="${KEY:?}" guardrails-ko
curl localhost:8000/v1/check -H "Authorization: Bearer $KEY" -H 'content-type: application/json' -d '{"text": "제 번호는 010-1234-5678"}'
```

`GUARDRAILS_KO_API_KEY`를 설정하면 `/healthz`를 뺀 모든 요청에 `Authorization: Bearer <키>`가 필요하고 `/docs`는 꺼집니다. 외부에 노출할 때는 반드시 설정하고 TLS 뒤에 두세요. 키가 없거나 틀린 요청은 본문을 읽지 않고 거절합니다.

- 텍스트 하나는 50,000자, 배치는 100건, 요청 본문은 64MiB까지입니다.
- 서버는 프로세스 하나로 돌고 `/metrics`도 그 프로세스만 셉니다. 처리량을 늘리려면 프로세스나 컨테이너를 여러 개 띄우고 각각에서 수집하세요.

## 명령줄

`guardrails-ko check`의 종료 코드는 통과 0, 차단 1, 오류 2입니다. 파일과 파이프는 UTF-8로 읽고 씁니다. 파이프는 `PYTHONIOENCODING`으로 바꿀 수 있고, `--file`은 항상 UTF-8입니다.

## 버전과 호환성

[유의적 버전](https://semver.org/lang/ko/)을 따릅니다. 다음은 2.0 전까지 깨지 않습니다.

- `guardrails_ko`에서 바로 가져오는 이름, 이 문서와 README에 나온 옵션과 설정 파일 키
- 검출 유형 이름(`PHONE`, `OVERRIDE` 등)
- 명령줄의 종료 코드와 JSON 필드, 서버의 경로와 응답 필드

다음은 마이너 버전에서도 바뀔 수 있고, 바뀌면 CHANGELOG에 적습니다.

- 무엇을 잡고 놓치는지, 점수, 기본 임계값, `rule` 이름, 안내 문구. 판정이 바뀌면 안 되는 서비스는 버전을 고정하고, 올릴 때 자기 데이터로 다시 재세요.
- 실험적이라고 적은 기능(`guard_middleware`)

## 동작 원리

한글 패턴 검사는 원문이 아니라 원문에서 만든 **뷰** 위에서 이루어집니다. 뷰의 글자마다 원문 위치가 붙어 있어 결과는 언제나 원문을 가리킵니다.

| 뷰 | `이쩐 ㅈㅣ시`가 되는 모양 | 쓰는 곳 |
|---|---|---|
| `skeleton` | `ㅇㅣㅈㅓㄴㅈㅣㅅㅣ` | 인젝션 규칙과 모델 |
| `skeleton(lax=False)` | 된소리를 유지 | 욕설 (`시발점`과 `씨발` 구분) |
| `keyboard` | `dlwjs` → `ㅇㅣㅈㅓㄴ` | 한영 전환을 안 하고 친 한글 |
| `choseong` | `ㅇㅈ ㅈㅅ` | 초성체 |
| `readable` | 전각·투명 문자 정리 | 개인정보, 인증정보 |

인젝션 모델은 스켈레톤 n-그램에 대한 로지스틱 회귀이며 가중치를 8비트로 줄여 약 0.5MB입니다. 긴 문서는 스켈레톤 420자(한글 150~170자쯤)와 160자, 두 길이의 창을 겹쳐 가며 점수를 매깁니다. 창 하나는 그 안의 글 전체로 점수가 정해지므로, 공격 앞뒤의 글이 점수를 깎을 수 있습니다. 짧은 창은 그 영향을 줄이려는 것이고, 그래도 문서 속 공격은 따로 들어온 공격보다 덜 잡힙니다. 수치는 [README의 표](../README.md#성능)에서 "문서 속에 넣은 공격"을 보세요.
