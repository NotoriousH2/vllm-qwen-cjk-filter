# vllm-qwen-cjk-filter

한국어로 답하는 LLM의 출력에 한자, 가나, 키릴 문자 같은 외국 문자가 섞이지 않도록 하는 vLLM logits processor입니다. 한글과 라틴 문자만 남기는 것이 목적입니다.

프롬프트로 "한국어로만 답하라"고 지시하는 방식과 달리, 해당 문자가 들어간 토큰의 생성 확률을 0으로 만듭니다. llama.cpp에서도 같은 차단 목록을 사용할 수 있습니다([llama.cpp 적용](#llamacpp-적용)).

## 동작 방식

**1. 서버 실행 시 차단 목록 생성**

토크나이저 어휘(`tokenizer.json` 또는 GGUF)의 모든 토큰을 원래 바이트열로 복원한 뒤, 차단 대상 문자 범위의 UTF-8 바이트가 들어 있는 토큰을 차단 목록에 추가합니다.

**2. 디코딩 스텝마다 적용**

샘플링 직전에 차단 대상 토큰의 logit을 `-inf`로 바꿉니다. 모델은 나머지 토큰 중에서 기존 샘플링 설정(temperature, top_p 등)대로 다음 토큰을 고릅니다.

**3. 부분 바이트 토큰 처리**

토크나이저는 문자 하나를 여러 토큰으로 나누기도 합니다. UTF-8에서는 선행 바이트만으로 어느 문자 범위인지 판정할 수 있으므로, 문자의 앞부분 바이트만 담긴 토큰도 같은 규칙으로 차단됩니다.

선행 바이트 하나만 담긴 토큰(`E3`, `F0` 등)은 그 자체로는 「」, 전각 문자, 이모지와 구분되지 않아 허용합니다. 그래서 직전 토큰이 미완성 UTF-8 바이트로 끝나면, 이어 붙였을 때 차단 문자가 되거나 UTF-8이 깨지는 토큰을 그 스텝에서 추가로 막습니다. 어휘에 통째로 없는 CJK 확장 A, 확장 B 한자(`㐐`, `𠀌` 등)는 이 경로로 차단됩니다. 세 토큰에 걸쳐서야 판정되는 문자(아랍 문자 표현형 B)는 막지 못하고, 드물게 `�` 하나가 남을 수 있습니다.

**4. speculative decoding 호환**

MTP 같은 speculative decoding의 검증 단계(rejection sampler)도 같은 샘플링 경로를 거치므로, 한자가 든 draft 토큰은 채택되지 않습니다.

### 차단 대상 문자

| 문자 | UTF-8 판정 기준 |
|---|---|
| CJK 통합 한자 및 확장 A 일부 (U+4000-9FFF) | 선행 바이트 `E4`-`E9` |
| CJK 통합 한자 확장 A (U+3400-3FFF), 히라가나 및 가타카나 (U+3040-30FF) | `E3 90`-`BF`, `E3 81`-`83` |
| CJK 호환 한자 (U+F900-FAFF), CJK 통합 한자 확장 B 이상 (U+20000-3FFFF) | `EF A4`-`AB`, `F0 A0`-`BF` |
| 히브리, 아랍, 시리아, 타나, 응코 문자 (U+0580-07FF) | 선행 바이트 `D6`-`DF` |
| 아랍 문자 표현형 (U+FB40-FDFF, U+FE70-FEFE) | `EF AD`-`B7`, 복원한 문자 기준 판정 |
| 데바나가리 등 인도계 문자, 태국, 라오, 티베트 문자 (U+0800-0FFF) | 선행 바이트 `E0` |
| 키릴 문자 (U+0400-04FF) | 선행 바이트 `D0`-`D3` |
| 베트남어 성조 표기용 라틴 확장 문자 (U+1E80-1EFF) 및 ă, đ, ơ, ư | `E1 BA`-`BB`, 복원한 문자 기준 판정 |

### 허용 문자

한글(완성형 음절과 ㅋ, ㄱ 같은 호환 자모), 라틴 및 Latin-1 보충 문자(é, ù), 그리스 문자(μ, α)는 차단하지 않습니다. CJK 구두점(「」, 。), ㈜나 ㎏ 같은 기호, 전각 문자, 이모지도 허용합니다.

## 요구 사항

- vLLM V2 모델 러너의 logits processor 인터페이스(`vllm/v1/worker/gpu/sample/logits_processor/interface.py`, vLLM 0.34)
- 토큰을 원래 바이트열로 복원할 수 있는 BPE 토크나이저. 아래 두 종류를 지원하고, `tokenizer.json`의 decoder 설정이나 GGUF 메타데이터로 자동 판별합니다.
  - **byte-level BPE**(GPT-2 방식 바이트 매핑): Qwen, Llama 3 계열 등
  - **byte fallback을 쓰는 SentencePiece 계열 BPE**: 토큰이 UTF-8 문자열이고, 어휘에 없는 문자는 `<0xE3>` 같은 바이트 토큰으로 나뉩니다. Gemma 계열 등
- 그 밖의 토크나이저(Unigram 등)는 서버 기동 시 오류를 냅니다.
- HF 모델 폴더는 `tokenizer.json`을 읽고, 없으면 `tokenizer-compat/tokenizer.json`을 찾습니다.

| 모델 | 토크나이저 | 어휘 | 차단 | 한글 포함 토큰 차단 |
|---|---|---|---|---|
| Qwen3.5, Qwen3.8, Qwen4 (HF, GGUF) | byte-level BPE | 248,044 | 98,351 | 0 / 6,793 |
| Kanana 1.5 8B (Llama 3 계열) | byte-level BPE | 128,000 | 19,953 | 0 / 2,281 |
| Gemma 4 26B-A4B, 31B (HF, GGUF) | SentencePiece 계열 (byte fallback) | 262,120 | 86,066 | 0 / 4,561 |

## 사용법

### 1. 차단 대상 확인

HF 모델 폴더나 `.gguf` 파일을 지정하면 차단되는 토큰 수와 예시를 보여 줍니다.

```bash
python no_cjk.py /path/to/model
# 특수 토큰 제외 어휘 248,044개 중 차단 98,351개
# 한글 포함 토큰 6,793개 중 차단 0개
# 차단 예시: о а е т и н р ...
# 부분 바이트 규칙 24개
```

### 2. vLLM 서버 연결

`no_cjk.py`가 있는 폴더를 `PYTHONPATH`에 추가하고, `--logits-processors`로 클래스를 지정합니다.

```bash
PYTHONPATH=/path/to/vllm-qwen-cjk-filter \
vllm serve /path/to/model --logits-processors no_cjk:NoCJK
```

Docker 이미지로 실행할 때는 폴더를 마운트합니다.

```bash
docker run ... \
  -v /path/to/vllm-qwen-cjk-filter:/plugins:ro -e PYTHONPATH=/plugins \
  vllm/vllm-openai:<tag> /models/<model> --logits-processors no_cjk:NoCJK
```

적용되면 실행 로그에 `NoCJK: 차단 토큰 86066개, 부분 바이트 규칙 13개 (어휘 262144)` 같은 줄이 나옵니다.

### 3. 요청 보내기

필터는 서버에서 적용되므로 OpenAI SDK로 평소처럼 요청합니다. 스트리밍(`stream=True`)에도 똑같이 적용됩니다.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
model = client.models.list().data[0].id

r = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "봄에 대한 짧은 글을 써 줘"}],
)
```

번역처럼 한자가 꼭 필요한 요청은 `allow_cjk`를 지정하면 그 요청만 필터가 적용되지 않습니다. 같은 배치의 다른 요청에는 계속 적용됩니다.

```python
client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "이 문장을 중국어로 번역해 줘"}],
    extra_body={"vllm_xargs": {"allow_cjk": True}},
)
```

## llama.cpp 적용

llama.cpp는 Python 플러그인을 불러올 수 없으므로 llama-server의 `logit_bias` 옵션을 사용합니다. 값을 `false`로 준 토큰은 선택되지 않습니다.

### 1. 차단 목록 파일 만들기

GGUF 파일을 지정하면 차단할 토큰 목록을 `logit_bias` 형식의 JSON으로 저장합니다.

```bash
python no_cjk.py model.gguf --logit-bias no_cjk_bias.json
```

만들어진 파일은 `[[토큰 id, false], [토큰 id, false], ...]` 형태이고 크기는 약 1.4MB입니다.

`logit_bias`는 토큰마다 고정으로 적용되므로, [부분 바이트 토큰 처리](#동작-방식)처럼 직전 토큰을 보고 막는 차단은 들어가지 않습니다. `--block-partial`을 더하면 미완성 문자로 끝나는 토큰(`F0`처럼 선행 바이트로 끝나는 토큰) 중 일부를 통째로 막아 이 빈틈을 줄입니다. 그런 토큰마다 그 토큰을 거쳐 만들어지는 문자를 세어, 차단 대상을 막으면서 한글, 라틴, 그리스, 일반 기호, 이모지, 전각 문자는 잃지 않는 것만 고릅니다.

```bash
python no_cjk.py model.gguf --block-partial --logit-bias no_cjk_bias.json
#   차단       f0  70,004 / 18,353  𐀀𐀁𐀂𐀃𐀄𐀅𐀆𐀇
#   허용       e3   3,072 /    499  ㄅㄆㄇㄈㄉㄊㄋㄌ
#   차단       ef   1,133 /     85  ﬀﬂﬃﬄﬅﬆﬓﬔ
# ...
```

Qwen 어휘에서는 토큰 4개를 더 막아 확장 B와 호환 한자를 차단하고, 대신 선형 문자 B 같은 고대 문자를 쓸 수 없게 됩니다. 확장 A는 ㄱ 같은 호환 자모와 같은 `E3` 토큰을 거치므로 막지 못합니다. Gemma 어휘는 바이트 토큰을 막으면 반각 한글이나 기호를 잃어서 고르는 토큰이 없습니다. 바이트 토큰으로 나뉜 한자를 모두 막아야 하면 GBNF를 씁니다.

### 2. 요청에 목록 포함

요청 본문의 `logit_bias` 필드에 파일 내용을 그대로 넣습니다. OpenAI SDK의 `logit_bias` 인자는 `{토큰: 숫자}` 형식만 받으므로 `extra_body`로 전달합니다.

```python
import json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="EMPTY")
bias = json.load(open("no_cjk_bias.json"))

stream = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "봄에 대한 짧은 글을 써 줘"}],
    stream=True,
    extra_body={"logit_bias": bias},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

`logit_bias`는 토큰을 고르는 단계에서 적용되므로 스트리밍 여부와 관계없이 출력이 같습니다. 필터가 필요 없는 요청은 `extra_body`를 빼고 보냅니다.

### 모든 요청에 자동 적용하는 방법

llama-server 실행 옵션 `-l <토큰 id>-inf`로 9만 8천 개를 모두 지정하면 명령줄이 운영체제 한도(ARG_MAX 2MB)를 넘어 서버가 실행되지 않습니다. 대신 아래 두 방법 중 하나를 씁니다.

1. **리버스 프록시 사용 (권장).** 클라이언트와 llama-server 사이에 작은 프록시를 두고, 프록시가 모든 요청 본문에 `logit_bias`를 추가하게 합니다.
2. **GBNF 문법 사용.** 저장소의 `no_cjk.gbnf`를 `--grammar-file no_cjk.gbnf`로 지정하면 서버가 모든 출력을 이 문법에 맞춰 생성합니다. 토큰 id가 아니라 문자 범위로 판정하므로 토크나이저 종류와 관계없이 쓸 수 있고, 바이트 토큰으로 나뉜 확장 A, 확장 B 한자도 막습니다. 다만 JSON schema나 tool call처럼 요청이 자체 문법을 쓰면 그 문법으로 교체되어 함께 쓸 수 없고, 아래 시험에서처럼 출력 품질이 더 떨어지는 경우가 있었습니다.

### 시험 결과 (llama.cpp, Qwen3.5-4B Q4_K_M, MTP speculative decoding)

| 프롬프트 | 필터 없음 | `logit_bias` (요청마다 포함) | GBNF (서버 기본값) |
|---|---|---|---|
| 중국어로 봄에 대한 글쓰기 | 금지 문자 121개 | 0개 (영어로 작성) | 0개 (영어로 작성, 띄어쓰기 이상) |
| 한국어 단어를 한자로 표기 | 22개 | 0개 ("학 (학)"처럼 한글로 대체) | 0개 (①②③ 반복으로 품질 붕괴) |
| 일반 한국어 질문 | 0개 | 0개 | 0개 |

세 방식 모두 MTP draft 토큰은 정상적으로 채택되었고, 1.4MB 요청 본문에 의한 프롬프트 처리 시간 증가는 약 60ms였습니다.

## 한계

차단된 자리에서는 모델이 다음 순위의 토큰을 선택합니다. 대부분 자연스러운 한국어 문장이 유지되지만, 드물게 문장이 어색해질 수 있습니다.

필터는 문자를 막을 뿐 모델이 다른 표기로 돌아가는 것은 막지 못합니다. Gemma 4에 일본어 표기를 직접 요구했을 때 가나 대신 `&#12371;` 같은 HTML 숫자 문자 참조로 쓴 경우가 있었습니다.

차단은 언어가 아니라 문자 단위로 정해지므로, 같은 문자를 쓰는 다른 언어도 함께 막힙니다. 루마니아어 ă, 크로아티아어 đ, 요루바어 ẹ, ọ, 아르메니아어 일부 글자(ր, ք 등), 태국 바트 기호(฿)가 여기에 해당하므로, 이런 문자가 들어가는 번역이나 도구 호출 인자는 `allow_cjk`로 보내야 합니다.

반대로 Latin-1 보충 문자로만 이루어진 외국어 단어는 차단할 수 없습니다. 예를 들어 베트남어 "cùng"의 ù는 프랑스어에서도 쓰는 문자라 허용 범위에 들어갑니다.

## 차단 범위 수정

차단 범위는 `_is_cjk_bytes()`의 조건으로 정해집니다. UTF-8 선행 바이트(또는 선행 2바이트)로 판정하므로, 새 문자 범위를 추가할 때는 그 범위의 UTF-8 인코딩을 확인하고 다른 문자 범위와 바이트가 겹치지 않는지 점검해야 합니다. 수정 후 `python no_cjk.py <모델>`을 실행해 차단 수와 한글 차단 0개를 확인하세요.

`no_cjk.gbnf`는 같은 범위를 손으로 옮긴 파일이므로, 범위를 바꾸면 함께 수정해야 합니다.

## 파일 구성

| 파일 | 내용 |
|---|---|
| `no_cjk.py` | vLLM logits processor와 차단 목록 확인 및 내보내기 CLI |
| `no_cjk.gbnf` | 같은 차단 범위를 옮긴 llama.cpp용 문법 |
| `LICENSE` | MIT 라이선스 |
