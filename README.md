# vllm-qwen-cjk-filter

한국어로 답하는 LLM의 출력에 한자, 가나, 키릴 문자 같은 외국 문자가 섞이지 않도록 하는 vLLM logits processor입니다.

프롬프트로 "한국어로만 답하라"고 지시하는 방식과 달리, 해당 문자가 들어간 토큰의 생성 확률을 0으로 만듭니다. 모델이 한자를 선택하려 해도 선택할 수 없으므로 다음 순위의 토큰으로 문장을 계속 생성합니다.

파일은 `no_cjk.py` 하나이고 vLLM 외에는 의존성이 없습니다. 차단 목록을 확인하거나 내보내는 기능은 Python 표준 라이브러리만으로 실행됩니다. llama.cpp에서도 같은 차단 목록을 사용할 수 있습니다([llama.cpp 적용](#llamacpp-적용)).

## 동작 방식

**1. 서버 실행 시 차단 목록 생성**

토크나이저 어휘(`tokenizer.json`)의 모든 토큰을 원래 바이트열로 복원한 뒤, 차단 대상 문자 범위의 UTF-8 바이트가 들어 있는 토큰을 차단 목록에 추가합니다. 이 목록은 어휘 크기의 bool 마스크로 변환해 GPU에 한 번만 올려 둡니다.

**2. 디코딩 스텝마다 적용**

샘플링 직전에 마스크 대상 토큰의 logit을 `-inf`로 바꿉니다. softmax를 거치면 해당 토큰의 확률은 정확히 0이 되고, 나머지 토큰 중에서 기존 샘플링 설정(temperature, top_p 등)대로 다음 토큰을 고릅니다.

**3. 부분 바이트 토큰 처리**

byte-level BPE는 문자 하나를 여러 토큰으로 나누기도 합니다. UTF-8에서는 선행 바이트만으로 어느 문자 범위인지 판정할 수 있으므로, 문자의 앞부분 바이트만 담긴 토큰도 같은 규칙으로 차단됩니다.

**4. speculative decoding 호환**

MTP 같은 speculative decoding의 검증 단계(rejection sampler)도 같은 샘플링 경로를 거칩니다. 따라서 draft 토큰에 한자가 포함되어 있어도 채택되지 않습니다.

logit 단계에서 처리하므로 모델의 **양자화 방식(BF16, FP8, NVFP4 등)과 관계없이** 적용할 수 있습니다.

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

한글(완성형 음절과 ㅋ, ㄱ 같은 호환 자모), 라틴 및 Latin-1 보충 문자(é, ù), 그리스 문자(μ, α)는 차단하지 않습니다. 그리스 문자는 수식에 자주 쓰이기 때문에 허용했습니다. CJK 구두점(「」, 。), ㈜나 ㎏ 같은 기호, 전각 문자, 이모지도 허용합니다.

Qwen3.8과 Qwen4 계열 어휘(248,044개)에서는 98,351개 토큰이 차단되고, 한글이 들어간 토큰은 하나도 차단되지 않습니다.

## 요구 사항

- vLLM V2 모델 러너의 logits processor 인터페이스가 필요합니다(`vllm/v1/worker/gpu/sample/logits_processor/interface.py`). vLLM 0.34에서 동작을 확인했습니다.
- 토크나이저는 byte-level BPE(GPT-2 방식 바이트 매핑)여야 합니다. Qwen, Llama 3, GPT 계열이 여기에 해당합니다.
  - HF 모델 폴더는 `tokenizer.json`을 읽고, 없으면 `tokenizer-compat/tokenizer.json`을 찾습니다.
  - GGUF는 `tokenizer.ggml.model`이 `gpt2`인 파일만 지원합니다.

## 사용법

### 1. 차단 대상 확인

HF 모델 폴더나 `.gguf` 파일을 지정하면 차단되는 토큰 수와 예시를 보여 줍니다. vLLM이 설치되어 있지 않아도 됩니다.

```bash
python no_cjk.py /path/to/model
# 특수 토큰 제외 어휘 248,044개 중 차단 98,351개
# 한글 포함 토큰 6,793개 중 차단 0개
# 차단 예시: о а е т и н р ...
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

적용 여부는 실행 로그의 `non-default args`에 `'logits_processors': ['no_cjk:NoCJK']`가 있는지 보면 됩니다. "다음 문장을 한자로 써 줘" 같은 요청을 보내 한자가 나오지 않는지 확인해도 됩니다.

### 3. 요청 단위 비활성화

번역처럼 한자가 꼭 필요한 요청은 `allow_cjk`를 지정하면 그 요청만 필터가 적용되지 않습니다. 같은 배치의 다른 요청에는 계속 적용됩니다.

```python
client.chat.completions.create(
    model="...",
    messages=[{"role": "user", "content": "이 문장을 중국어로 번역해 줘"}],
    extra_body={"vllm_xargs": {"allow_cjk": True}},
)
```

`allow_cjk`에 bool이 아닌 값을 넣으면 요청이 거부됩니다.

## llama.cpp 적용

llama.cpp는 Python 코드를 플러그인으로 불러오는 기능이 없어서 `no_cjk.py`를 서버에 직접 연결할 수는 없습니다. 대신 llama-server가 원래 지원하는 `logit_bias` 옵션을 사용합니다. `logit_bias`는 요청마다 "이 토큰들의 확률을 조정하라"고 지정하는 옵션이고, 값을 `false`로 주면 그 토큰은 절대 선택되지 않습니다. vLLM에서 logit을 `-inf`로 바꾸는 것과 같은 효과입니다.

사용 방법은 두 단계입니다. 먼저 `no_cjk.py`로 차단할 토큰 목록을 파일로 만들고, 요청을 보낼 때마다 그 목록을 함께 보냅니다.

### 1. 차단 목록 파일 만들기

사용하는 GGUF 파일을 지정하면 차단할 토큰 목록을 `logit_bias` 형식의 JSON으로 저장합니다. 목록은 모델마다 한 번만 만들면 됩니다.

```bash
python no_cjk.py model.gguf --logit-bias no_cjk_bias.json
```

만들어진 파일은 `[[토큰 id, false], [토큰 id, false], ...]` 형태이고 크기는 약 1.4MB입니다. 토큰 id를 GGUF 파일에서 직접 읽으므로 실제 서버가 쓰는 id와 어긋날 일이 없습니다. 참고로 Qwen 어휘에서는 HF `tokenizer.json`에서 뽑은 id와 GGUF에서 뽑은 id가 완전히 같았습니다.

### 2. 요청에 목록 포함

요청 본문의 `logit_bias` 필드에 파일 내용을 그대로 넣습니다.

```python
import json, requests

bias = json.load(open("no_cjk_bias.json"))
r = requests.post("http://127.0.0.1:8080/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "봄에 대한 짧은 글을 써 줘"}],
    "logit_bias": bias,
})
```

필터가 필요 없는 요청은 `logit_bias`를 빼고 보내면 됩니다.

### 모든 요청에 자동 적용하는 방법

매번 목록을 넣기 번거롭다면 서버가 알아서 적용하게 만들고 싶을 수 있습니다. 그런데 llama-server 실행 옵션 `-l <토큰 id>-inf`로 9만 8천 개를 모두 지정하면 명령줄이 운영체제 한도(ARG_MAX 2MB)를 넘어 서버가 실행되지 않습니다("Argument list too long"). 그래서 아래 두 방법 중 하나를 씁니다.

1. **리버스 프록시 사용 (권장).** 클라이언트와 llama-server 사이에 작은 프록시를 두고, 프록시가 모든 요청 본문에 `logit_bias`를 추가하게 합니다. 차단 로직이 vLLM 쪽과 완전히 같습니다.
2. **GBNF 문법 사용.** 저장소의 `no_cjk.gbnf`를 `--grammar-file no_cjk.gbnf`로 지정하면 서버가 모든 출력을 이 문법에 맞춰 생성합니다. 토큰 id가 아니라 문자 범위로 판정하므로 토크나이저 종류와 관계없이 쓸 수 있습니다. 다만 JSON schema나 tool call처럼 요청이 자체 문법을 쓰면 그 문법으로 교체되어 함께 쓸 수 없고, 아래 시험에서처럼 출력 품질이 더 떨어지는 경우가 있었습니다.

### 시험 결과 (llama.cpp, Qwen3.5-4B Q4_K_M, MTP speculative decoding)

| 프롬프트 | 필터 없음 | `logit_bias` (요청마다 포함) | GBNF (서버 기본값) |
|---|---|---|---|
| 중국어로 봄에 대한 글쓰기 | 금지 문자 121개 | 0개 (영어로 작성) | 0개 (영어로 작성, 띄어쓰기 이상) |
| 한국어 단어를 한자로 표기 | 22개 | 0개 ("학 (학)"처럼 한글로 대체) | 0개 (①②③ 반복으로 품질 붕괴) |
| 일반 한국어 질문 | 0개 | 0개 | 0개 |

세 방식 모두 MTP draft 토큰은 정상적으로 채택되었습니다(예: 332개 중 188개 채택). 1.4MB 요청 본문에 의한 프롬프트 처리 시간 증가는 약 60ms로 측정 오차 수준이었습니다.

한자 출력을 직접 요구하는 요청은 어느 방식을 쓰든 원하는 답을 만들 수 없으므로, 그런 요청은 필터 없이 보내야 합니다.

## 효과와 한계

Qwen3.8 계열 모델로 한국어 장문 보고서 두 종류를 생성했을 때, 필터 적용 전에는 매번 한자가 1-4곳 섞였고 적용 후에는 외국 문자가 하나도 나오지 않았습니다. 처리 속도 차이도 측정되지 않았습니다.

차단된 자리에서는 모델이 다음 순위의 토큰을 선택합니다. 대부분 자연스러운 한국어 문장이 유지되지만, 드물게 문장이 어색해질 수 있습니다.

Latin-1 보충 문자로만 이루어진 외국어 단어는 차단할 수 없습니다. 예를 들어 베트남어 "cùng"의 ù는 프랑스어에서도 쓰는 문자라 허용 범위에 들어갑니다. 영어 등 라틴 문자 출력도 차단하지 않습니다. 이 필터의 목적은 한글과 라틴 문자만 남기는 것입니다.

## 차단 범위 수정

차단 범위는 `_is_cjk_bytes()`의 조건으로 정해집니다. UTF-8 선행 바이트(또는 선행 2바이트)로 판정하므로, 새 문자 범위를 추가할 때는 그 범위의 UTF-8 인코딩을 확인하고 다른 문자 범위와 바이트가 겹치지 않는지 점검해야 합니다. 수정 후 `python no_cjk.py <모델>`을 실행해 차단 수와 한글 차단 0개를 확인하세요.

`no_cjk.gbnf`는 같은 범위를 손으로 옮긴 파일이므로, 범위를 바꾸면 함께 수정해야 합니다.

## 파일 구성

| 파일 | 내용 |
|---|---|
| `no_cjk.py` | vLLM logits processor와 차단 목록 확인 및 내보내기 CLI |
| `no_cjk.gbnf` | 같은 차단 범위를 옮긴 llama.cpp용 문법 (대안) |
| `LICENSE` | MIT 라이선스 |

## 라이선스

MIT
