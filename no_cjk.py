# 한국어 출력용 vLLM V2 logits processor.
# 생성 단계에서 한자, 가나, 아랍, 인도계, 태국, 키릴, 베트남어 전용 문자가 들어간 토큰을 차단한다.
# 한글, 라틴, 그리스 문자와 이모지는 허용한다.
#
# 차단 판정은 토크나이저 어휘를 원래 바이트열로 복원한 뒤 UTF-8 바이트를 보고 한다.
# 바이트 복원은 byte-level BPE(Qwen, Llama 3 등)와 byte fallback을 쓰는 SentencePiece 계열 BPE(Gemma 등)를
# 지원하고, 그 밖의 토크나이저는 기동할 때 오류를 낸다.
#   - 선행 바이트 0xE4~0xE9: U+4000~9FFF(CJK 통합 한자 및 확장 A 일부). 선행 바이트 전용 값이라 다른 문자와
#     겹치지 않는다. 문자의 앞부분 바이트만 담긴 토큰도 같은 기준으로 차단된다.
#   - E3 90~BF: U+3400~3FFF(CJK 통합 한자 확장 A), E3 81~83: U+3040~30FF(히라가나, 가타카나)
#   - EF A4~AB: U+F900~FAFF(CJK 호환 한자), F0 A0~BF: U+20000~3FFFF(CJK 통합 한자 확장 B 이상)
#   - 선행 바이트 0xD6~0xDF: U+0580~07FF(히브리, 아랍, 시리아, 타나, 응코)
#   - 선행 바이트 0xE0: U+0800~0FFF(데바나가리 등 인도계 문자, 태국, 라오, 티베트)
#   - EF AD~B7: U+FB40~FDFF(아랍 및 히브리 문자 표현형), U+FE70~FEFE(아랍 문자 표현형 B)는 복원한 문자로 판정한다.
#   - 선행 바이트 0xD0~0xD3: U+0400~04FF(키릴)
#   - E1 BA~BB: U+1E80~1EFF(베트남어 성조 표기용 라틴 확장). ă, đ, ơ, ư는 복원한 문자로 판정한다.
# 그리스(μ, α), Latin-1 보충(é, ù), E3 80(「」 등 CJK 구두점), E3 84~86(ㄱ, ㅋ 등 호환 자모),
# E3 88~8F(㈜, ㎏ 등 기호), EF BC~BF(전각 문자), F0 9F(이모지)는 허용한다.
# 선행 바이트만 담긴 토큰 뒤에서는 이어 붙여 차단 문자가 되거나 UTF-8이 깨지는 토큰을 막는다(tail_rules).
# 요청 하나만 필터를 끄려면 extra_args(vllm_xargs)에 {"allow_cjk": true}를 넣는다.
#
# 인터페이스: vllm/v1/worker/gpu/sample/logits_processor/interface.py (V2 모델 러너, vLLM 0.34에서 확인).
# speculative decoding(MTP)의 검증 단계도 같은 apply_sampling_params 경로를 거치므로 draft 토큰에도 적용된다.
#
# 단독 실행(vLLM 불필요): python no_cjk.py <모델 폴더 또는 .gguf> [--ids F] [--logit-bias F]
#   차단 토큰 수와 예시를 보여 주고, llama.cpp에서 쓸 차단 목록을 파일로 저장한다.

from __future__ import annotations

import json
import os
import re

try:
    from vllm.v1.worker.gpu.sample.logits_processor.interface import (
        LogitsContext,
        LogitsProcessor,
        LogitsProcRequestState,
    )
except ImportError:  # vLLM 없이 어휘만 검사할 때
    LogitsProcessor = object


def _byte_decoder() -> dict[str, int]:
    # GPT-2 byte-level BPE에서 쓰는 문자와 바이트의 대응표
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _is_cjk_bytes(b: bytes) -> bool:
    for i, x in enumerate(b):
        if 0xE4 <= x <= 0xE9 or 0xD6 <= x <= 0xDF or x == 0xE0 or 0xD0 <= x <= 0xD3:
            return True
        nx = b[i + 1] if i + 1 < len(b) else None
        if nx is None:
            continue
        if x == 0xE3 and (0x81 <= nx <= 0x83 or 0x90 <= nx <= 0xBF):
            return True
        if x == 0xEF and (0xA4 <= nx <= 0xAB or 0xAD <= nx <= 0xB7):
            return True
        if x == 0xF0 and 0xA0 <= nx <= 0xBF:
            return True
        if x == 0xE1 and 0xBA <= nx <= 0xBB:
            return True
    return any(("\ufe70" <= ch <= "\ufeff" and ch != "\ufeff") or ch in "ăĂđĐơƠưƯ" for ch in b.decode("utf-8", "ignore"))


def _read_gguf_vocab(path: str) -> tuple[str, list[str], list[int]]:
    """GGUF 메타데이터에서 tokenizer.ggml.model, tokens, token_type만 읽는다. 외부 의존성은 없다."""
    import struct

    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def rstr():
            return f.read(rd("Q")).decode("utf-8", "surrogateescape")

        sizes = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                et, n = rd("I"), rd("Q")
                return [rval(et) for _ in range(n)]
            return rd(sizes[t])

        if f.read(4) != b"GGUF":
            raise ValueError(f"GGUF 파일이 아닙니다: {path}")
        rd("I")  # version
        rd("Q")  # tensor count
        kind, tokens, types = None, None, None
        for _ in range(rd("Q")):
            key, t = rstr(), rd("I")
            v = rval(t)
            if key == "tokenizer.ggml.model":
                kind = v
            elif key == "tokenizer.ggml.tokens":
                tokens = v
            elif key == "tokenizer.ggml.token_type":
                types = v
            if kind is not None and tokens is not None and types is not None:
                break
    if tokens is None:
        raise ValueError(f"tokenizer.ggml.tokens가 없습니다: {path}")
    return kind or "", tokens, types or [1] * len(tokens)


_BYTE_TOKEN = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def _spm_bytes(t: str) -> bytes:
    # SentencePiece 계열(byte fallback): <0xNN>은 바이트 하나, 나머지는 ▁를 공백으로 바꾼 UTF-8
    m = _BYTE_TOKEN.match(t)
    return bytes([int(m[1], 16)]) if m else t.replace("\u2581", " ").encode("utf-8")


def _types_in(node) -> set[str]:
    # tokenizer.json의 decoder, pre_tokenizer 등에 들어 있는 type 이름을 모두 모은다(Sequence 포함)
    if isinstance(node, dict):
        out = {node["type"]} if isinstance(node.get("type"), str) else set()
        for v in node.values():
            out |= _types_in(v)
        return out
    if isinstance(node, list):
        return set().union(*map(_types_in, node)) if node else set()
    return set()


def vocab_bytes(model: str) -> dict[int, bytes]:
    """특수 토큰을 제외한 어휘의 토큰 id와 원래 바이트열.

    model: HF 모델 폴더(tokenizer.json) 또는 .gguf 파일
    지원하는 토크나이저는 두 가지다.
      - byte-level BPE(Qwen, Llama 3 등): 토큰 문자열이 GPT-2 문자표로 바이트를 나타낸다.
      - byte fallback을 쓰는 SentencePiece 계열 BPE(Gemma 등): 토큰은 UTF-8 문자열이고,
        어휘에 없는 문자는 <0xNN> 바이트 토큰으로 나뉜다.
    그 밖의 토크나이저는 바이트를 복원할 수 없어 오류를 낸다. 잘못 복원하면 엉뚱한 토큰을 차단한다.
    """
    out = {}
    if model.endswith(".gguf"):
        kind, tokens, types = _read_gguf_vocab(model)
        if kind == "gpt2":
            dec = _byte_decoder()
            conv = lambda t: bytes(dec[ch] for ch in t)  # noqa: E731
        elif 6 in types:  # BYTE 토큰이 있으면 SentencePiece byte fallback
            conv = _spm_bytes
        else:
            raise ValueError(f"지원하지 않는 토크나이저입니다(tokenizer.ggml.model={kind!r}): {model}")
        for i, (t, ty) in enumerate(zip(tokens, types)):
            if ty in (2, 3, 4, 5):  # UNKNOWN, CONTROL, USER_DEFINED, UNUSED
                continue
            try:
                out[i] = conv(t)
            except KeyError:
                continue
        return out

    path = os.path.join(model, "tokenizer.json")
    if not os.path.isfile(path):  # Qwen4는 기본 토크나이저가 tiktoken이고 HF 호환 파일은 tokenizer-compat/에 있다
        path = os.path.join(model, "tokenizer-compat", "tokenizer.json")
    with open(path, encoding="utf-8") as f:
        tok = json.load(f)
    vocab = tok["model"].get("vocab")
    types = _types_in(tok.get("decoder")) | _types_in(tok.get("pre_tokenizer"))
    if tok["model"].get("type") != "BPE" or not isinstance(vocab, dict):
        raise ValueError(f"BPE 토크나이저만 지원합니다(model.type={tok['model'].get('type')!r}): {path}")
    if "ByteLevel" in types:
        dec = _byte_decoder()
        conv = lambda t: bytes(dec[ch] for ch in t)  # noqa: E731
    elif "ByteFallback" in types or tok["model"].get("byte_fallback"):
        conv = _spm_bytes
    else:
        raise ValueError(f"byte-level BPE나 byte fallback이 아닌 토크나이저는 지원하지 않습니다: {path}")
    special = {t["id"] for t in tok.get("added_tokens", [])}
    for t, i in vocab.items():
        if i in special:
            continue
        try:
            out[i] = conv(t)
        except KeyError:
            continue
    return out


def blocked_token_ids(model: str) -> list[int]:
    return sorted(i for i, b in vocab_bytes(model).items() if _is_cjk_bytes(b))


def _open_tail(b: bytes) -> bytes:
    # 토큰 끝에 남은 미완성 UTF-8 문자(선행 바이트와 연속 바이트 0~2개). 없으면 b"".
    for k in (1, 2, 3):
        if len(b) < k:
            break
        x = b[-k]
        need = 2 if 0xC0 <= x <= 0xDF else 3 if 0xE0 <= x <= 0xEF else 4 if 0xF0 <= x <= 0xF7 else 0
        if need:
            return b[-k:] if k < need else b""
        if not 0x80 <= x <= 0xBF:
            return b""
    return b""


def _valid_join(p: bytes, b: bytes) -> bool:
    # 미완성 꼬리 p 뒤에 b를 붙였을 때 첫 문자가 올바른 UTF-8인가. b가 짧으면 0x80으로 채워 본다.
    lead = p[0]
    need = 2 if lead <= 0xDF else 3 if lead <= 0xEF else 4
    rest = need - len(p)
    head = b[:rest] + b"\x80" * max(0, rest - len(b))
    try:
        (p + head).decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def tail_rules(model: str) -> list[tuple[list[int], list[int]]]:
    """이어붙임 차단 규칙 [(꼬리 토큰 id들, 그 뒤에 오면 차단할 토큰 id들)].

    선행 바이트 하나만 담긴 토큰(E3, EF, F0 등)은 그 자체로는 「」, 전각 문자, 이모지와 구분되지 않아
    허용한다. 그런데 어휘에 통째로 없는 확장 A, 확장 B 한자는 [E3][90][87], [F0][A0 80][8C]처럼
    바이트 토큰으로 나뉘어 생성되므로, 토큰 하나씩만 보면 필터를 켜도 그대로 출력된다.
    직전 토큰의 미완성 꼬리와 이어 붙였을 때 차단 문자가 되는 토큰을 막는다.
    이어 붙여 UTF-8이 깨지는 토큰도 막는다. 한자만 막으면 모델이 잘못된 연속 바이트를 골라 '�'가 출력된다.
    세 토큰에 걸친 경우([EF][B9~BB][xx], 아랍 문자 표현형 B)는 다루지 않는다.
    """
    vb = vocab_bytes(model)
    tails: dict[bytes, list[int]] = {}
    for i, b in vb.items():
        p = _open_tail(b)
        if p and not _is_cjk_bytes(b):
            tails.setdefault(p, []).append(i)
    conts = [(i, b) for i, b in vb.items() if b and 0x80 <= b[0] <= 0xBF]
    rules = []
    for p, ids in tails.items():
        nxt = [i for i, b in conts if _is_cjk_bytes(p + b) or not _valid_join(p, b)]
        if nxt:
            rules.append((ids, nxt))
    return rules


def _allow(sampling_params) -> bool:
    # OpenAI 호환 서버의 vllm_xargs 는 값 타입이 str | int | float 라서 JSON true 가 1 로 바뀌어 들어온다.
    # 그래서 bool 뿐 아니라 1/0 과 "true"/"false" 도 받는다.
    v = (sampling_params.extra_args or {}).get("allow_cjk")
    if v is None:
        return False
    if isinstance(v, (bool, int)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.lower() in ("true", "false", "1", "0"):
        return v.lower() in ("true", "1")
    raise ValueError("allow_cjk 값은 true 또는 false여야 합니다")


class NoCJK(LogitsProcessor):
    def __init__(self, vllm_config, req_states: LogitsProcRequestState):
        import numpy as np
        import torch

        from vllm.logger import init_logger
        from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

        mc = vllm_config.model_config
        model_dir = mc.tokenizer or mc.model
        ids = blocked_token_ids(model_dir)
        vocab = req_states.vocab_size
        ids = [i for i in ids if i < vocab]
        mask = torch.zeros(vocab, dtype=torch.bool)
        mask[torch.tensor(ids, dtype=torch.long)] = True
        self.mask = mask.to(req_states.device)
        # tail_cls[직전 토큰] = 규칙 번호(0은 규칙 없음), next_mask[규칙 번호] = 그 뒤에 차단할 토큰
        rules = tail_rules(model_dir)
        tail_cls = torch.zeros(vocab, dtype=torch.long)
        next_mask = torch.zeros(len(rules) + 1, vocab, dtype=torch.bool)
        for k, (tids, nids) in enumerate(rules, 1):
            tail_cls[torch.tensor([i for i in tids if i < vocab], dtype=torch.long)] = k
            next_mask[k, torch.tensor([i for i in nids if i < vocab], dtype=torch.long)] = True
        self.tail_cls = tail_cls.to(req_states.device)
        self.next_mask = next_mask.to(req_states.device)
        self.enabled = UvaBackedTensor(req_states.max_num_reqs, dtype=torch.int32)
        self.np = np
        # 이름이 vllm.으로 시작해야 vLLM 로그 설정(INFO 출력)을 따른다. __name__(no_cjk)이면 기동 로그에 안 나온다.
        init_logger("vllm.no_cjk").info(
            "NoCJK: 차단 토큰 %d개, 이어붙임 규칙 %d개 (어휘 %d)", len(ids), len(rules), vocab
        )

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        _allow(sampling_params)

    def add_request(self, req_idx: int, sampling_params) -> bool:
        on = not _allow(sampling_params)
        self.enabled.np[req_idx] = int(on)
        return on

    def apply_staged_writes(self) -> None:
        self.enabled.copy_to_uva()

    def apply(self, logits, ctx: LogitsContext):
        on = self.enabled.np[ctx.idx_mapping_np]
        if not self.np.any(on):
            return logits
        v = logits.shape[1]
        # 각 행의 직전 토큰은 그 행에 입력된 토큰이다(MTP 검증 행이면 draft 토큰).
        prev = ctx.input_ids.long().clamp_(0, self.tail_cls.shape[0] - 1)
        mask = self.mask[None, :v] | self.next_mask[self.tail_cls[prev], :v]
        if self.np.all(on):
            logits.masked_fill_(mask, float("-inf"))
        else:
            rows = self.enabled.gpu[ctx.expanded_idx_mapping].bool()
            logits.masked_fill_(rows[:, None] & mask, float("-inf"))
        return logits


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="차단 토큰 확인 및 내보내기 (vLLM 불필요)")
    ap.add_argument("model", help="HF 모델 폴더(tokenizer.json) 또는 .gguf 파일")
    ap.add_argument("--ids", metavar="FILE", help="차단 토큰 id를 JSON 배열로 저장합니다")
    ap.add_argument("--logit-bias", metavar="FILE",
                    help='llama.cpp 요청에 넣을 [[id, false], ...] 형식 JSON을 저장합니다')
    a = ap.parse_args(argv)

    ids = blocked_token_ids(a.model)
    blocked = set(ids)
    total = hangul = blocked_hangul = 0
    samples = []
    for i, b in vocab_bytes(a.model).items():
        total += 1
        text = b.decode("utf-8", "ignore")
        if any("\uac00" <= ch <= "\ud7a3" for ch in text):
            hangul += 1
            blocked_hangul += i in blocked
        if i in blocked and text.strip() and len(samples) < 20:
            samples.append(text.strip())
    print(f"특수 토큰 제외 어휘 {total:,}개 중 차단 {len(ids):,}개")
    print(f"한글 포함 토큰 {hangul:,}개 중 차단 {blocked_hangul}개")
    print("차단 예시:", " ".join(samples))
    print(f"이어붙임 규칙 {len(tail_rules(a.model))}개")

    if a.ids:
        with open(a.ids, "w") as f:
            json.dump(ids, f)
    if a.logit_bias:
        with open(a.logit_bias, "w") as f:
            json.dump([[i, False] for i in ids], f, separators=(",", ":"))


if __name__ == "__main__":
    main()
