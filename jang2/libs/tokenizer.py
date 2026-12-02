"""HuggingFace 사전학습 LLM 토크나이저 어댑터, 레거시 `.model` 변환 로더 및 AI-Hub JSON 텍스트 정규화 모듈."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, List, Mapping, Optional, Protocol, Sequence, Tuple, Union

EDARCH_HF_TOKENIZER_FORMAT = "edarch_hf_tokenizer"
EDARCH_HF_TOKENIZER_FILENAME = "edarch_tokenizer.json"

_HF_PAD_CANDIDATE_TOKENS: Tuple[str, ...] = (
    "<|fim_pad|>",
    "<|finetune_right_pad_id|>",
    "<|pad|>",
    "<pad>",
    "<|reserved_special_token_0|>",
    "<|extra_0|>",
)

_EMPTY_TEXT_MARKERS = {"", "-", "n/a", "na", "null", "none", "x"}
_LEADING_TRANSCRIPT_NOISE_RE = re.compile(r"^(?:##+|\*\*+|//+)\s*")


class TokenizerProtocol(Protocol):
    """EDarch 파이프라인에서 사용하는 통합 토크나이저 인터페이스 프로토콜입니다."""

    def EncodeAsIds(self, text: str) -> List[int]:
        """문자열을 서브워드 토큰 ID 리스트로 인코딩합니다."""
        ...

    def EncodeAsPieces(self, text: str) -> List[str]:
        """문자열을 정렬 가중치 산출용 서브워드 조각 리스트로 인코딩합니다."""
        ...

    def DecodeIds(self, ids: Sequence[int]) -> str:
        """토큰 ID 시퀀스를 원본 문자열로 디코딩합니다."""
        ...

    def GetPieceSize(self) -> int:
        """전체 어휘 사전 크기를 반환합니다."""
        ...

    def IdToPiece(self, idx: int) -> str:
        """토큰 ID에 대응하는 문자열 조각을 반환합니다."""
        ...

    def PieceToId(self, piece: str) -> int:
        """문자열 조각에 대응하는 토큰 ID를 반환합니다."""
        ...

    def unk_id(self) -> int:
        """미등록(UNK) 특수 토큰 ID를 반환합니다."""
        ...

    def bos_id(self) -> int:
        """문장 시작(BOS) 특수 토큰 ID를 반환합니다."""
        ...

    def eos_id(self) -> int:
        """문장 종료(EOS) 특수 토큰 ID를 반환합니다."""
        ...

    def pad_id(self) -> int:
        """침묵·대기 프레임용 패딩(PAD) 특수 토큰 ID를 반환합니다."""
        ...


def normalize_korean_text(text: str) -> str:
    """입력 텍스트를 한글 완성형(NFC)으로 정규화하고 연속 공백을 단일 공백으로 정리합니다."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFC", str(text))
    return " ".join(norm.strip().split())


def resolve_hf_special_token_ids(
    hf_tok: Any,
    model_vocab_size: Optional[int] = None,
    explicit_eos_id: Optional[int] = None,
    explicit_pad_id: Optional[int] = None,
) -> Tuple[int, int, int, int, int]:
    """HuggingFace 토크나이저와 모델 어휘 크기에서 충돌 없는 `(vocab_size, unk_id, bos_id, eos_id, pad_id)`를 결정합니다."""
    tok_len = int(len(hf_tok))
    vocab_size = max(tok_len, int(model_vocab_size)) if model_vocab_size is not None else tok_len

    raw_eos = explicit_eos_id if explicit_eos_id is not None else getattr(hf_tok, "eos_token_id", None)
    if isinstance(raw_eos, (list, tuple)) and raw_eos:
        raw_eos = raw_eos[0]
    if raw_eos is None or not (0 <= int(raw_eos) < vocab_size):
        raise ValueError(
            f"HuggingFace 토크나이저에서 유효한 eos_token_id를 결정할 수 없습니다: {raw_eos} (vocab_size={vocab_size})"
        )
    eos_id = int(raw_eos)

    pad_id: Optional[int] = None
    if explicit_pad_id is not None:
        pad_id = int(explicit_pad_id)
    else:
        raw_pad = getattr(hf_tok, "pad_token_id", None)
        if raw_pad is not None and int(raw_pad) != eos_id and 0 <= int(raw_pad) < vocab_size:
            pad_id = int(raw_pad)
        else:
            vocab_map = hf_tok.get_vocab() if hasattr(hf_tok, "get_vocab") else {}
            for cand_tok in _HF_PAD_CANDIDATE_TOKENS:
                cand_id = vocab_map.get(cand_tok)
                if cand_id is not None and int(cand_id) != eos_id and 0 <= int(cand_id) < vocab_size:
                    pad_id = int(cand_id)
                    break
        if pad_id is None and vocab_size > tok_len:
            cand_id = vocab_size - 1
            if cand_id != eos_id:
                pad_id = cand_id
        if pad_id is None:
            for cand_id in range(vocab_size - 1, -1, -1):
                if cand_id != eos_id:
                    pad_id = cand_id
                    break

    if pad_id is None or pad_id == eos_id or not (0 <= pad_id < vocab_size):
        raise ValueError(
            f"EOS({eos_id})와 구분되는 유효한 PAD 토큰 ID를 할당하지 못했습니다 (vocab_size={vocab_size})."
        )

    raw_unk = getattr(hf_tok, "unk_token_id", None)
    unk_id = int(raw_unk) if (raw_unk is not None and 0 <= int(raw_unk) < vocab_size) else 0
    raw_bos = getattr(hf_tok, "bos_token_id", None)
    bos_id = int(raw_bos) if (raw_bos is not None and 0 <= int(raw_bos) < vocab_size) else eos_id
    return vocab_size, unk_id, bos_id, eos_id, pad_id


class HFTokenizerAdapter:
    """HuggingFace AutoTokenizer를 EDarch `TokenizerProtocol` 인터페이스에 맞추어 감싸는 어댑터입니다."""

    def __init__(
        self,
        hf_tok: Any,
        model_id: str,
        vocab_size: Optional[int] = None,
        eos_id: Optional[int] = None,
        pad_id: Optional[int] = None,
    ):
        """HuggingFace 토크나이저와 특수 토큰 규격(EOS/PAD 분리 보장)을 초기화합니다."""
        self.hf_tok = hf_tok
        self.model_id = str(model_id)
        (
            self._vocab_size,
            self._unk_id,
            self._bos_id,
            self._eos_id,
            self._pad_id,
        ) = resolve_hf_special_token_ids(
            hf_tok,
            model_vocab_size=vocab_size,
            explicit_eos_id=eos_id,
            explicit_pad_id=pad_id,
        )

    def EncodeAsIds(self, text: str) -> List[int]:
        """정규화된 문자열을 특수 토큰 없이 서브워드 ID 리스트로 인코딩합니다."""
        norm = normalize_korean_text(text)
        if not norm:
            return []
        ids = self.hf_tok.encode(norm, add_special_tokens=False)
        return [int(i) for i in ids if int(i) not in (self._eos_id, self._pad_id)]

    def EncodeAsPieces(self, text: str) -> List[str]:
        """정렬 가중치 산출을 위해 각 인코딩 토큰에 대응하는 문자 조각 리스트를 반환합니다."""
        ids = self.EncodeAsIds(text)
        pieces: List[str] = []
        for tid in ids:
            decoded = self.hf_tok.decode([tid], skip_special_tokens=False)
            cleaned = decoded.replace("\ufffd", "").strip()
            pieces.append(cleaned if cleaned else "a")
        return pieces

    def DecodeIds(self, ids: Sequence[int]) -> str:
        """토큰 ID 시퀀스를 원본 한국어 문자열로 복원합니다."""
        clean_ids = [
            int(i)
            for i in ids
            if 0 <= int(i) < self._vocab_size and int(i) not in (self._eos_id, self._pad_id)
        ]
        if not clean_ids:
            return ""
        return str(self.hf_tok.decode(clean_ids, skip_special_tokens=True)).strip()

    def GetPieceSize(self) -> int:
        """모델 임베딩 테이블과 일치하는 전체 어휘 사전 크기를 반환합니다."""
        return self._vocab_size

    def IdToPiece(self, idx: int) -> str:
        """토큰 ID에 대응하는 문자열 조각을 반환합니다."""
        if int(idx) == self._pad_id:
            return "<pad>"
        if int(idx) == self._eos_id:
            return "</s>"
        tok = self.hf_tok.convert_ids_to_tokens(int(idx))
        return str(tok) if tok is not None else ""

    def PieceToId(self, piece: str) -> int:
        """문자열 조각에 대응하는 토큰 ID를 반환합니다."""
        if piece == "<pad>":
            return self._pad_id
        if piece == "</s>":
            return self._eos_id
        tid = self.hf_tok.convert_tokens_to_ids(piece)
        return int(tid) if tid is not None else self._unk_id

    def unk_id(self) -> int:
        """미등록(UNK) 토큰 ID를 반환합니다."""
        return self._unk_id

    def bos_id(self) -> int:
        """시작(BOS) 토큰 ID를 반환합니다."""
        return self._bos_id

    def eos_id(self) -> int:
        """종료(EOS) 토큰 ID를 반환합니다."""
        return self._eos_id

    def pad_id(self) -> int:
        """침묵/대기 프레임용 패딩(PAD) 토큰 ID를 반환합니다."""
        return self._pad_id


def save_hf_tokenizer_meta(
    output_path: Path | str,
    adapter: HFTokenizerAdapter,
) -> Path:
    """HuggingFace LLM 토크나이저 연결 메타데이터(`edarch_tokenizer.json`)를 저장합니다."""
    out = Path(output_path)
    if out.is_dir() or out.suffix.lower() != ".json":
        out.mkdir(parents=True, exist_ok=True)
        meta_path = out / EDARCH_HF_TOKENIZER_FILENAME
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        meta_path = out

    payload = {
        "format": EDARCH_HF_TOKENIZER_FORMAT,
        "model_id": adapter.model_id,
        "vocab_size": adapter.GetPieceSize(),
        "unk_id": adapter.unk_id(),
        "bos_id": adapter.bos_id(),
        "eos_id": adapter.eos_id(),
        "pad_id": adapter.pad_id(),
    }
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta_path


def load_hf_tokenizer(
    model_id_or_dir: Path | str,
    vocab_size: Optional[int] = None,
    eos_id: Optional[int] = None,
    pad_id: Optional[int] = None,
) -> HFTokenizerAdapter:
    """HuggingFace 모델 ID 또는 로컬 디렉터리에서 `HFTokenizerAdapter`를 로드합니다."""
    try:
        from transformers import AutoConfig, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace LLM 토크나이저를 로드하려면 `transformers` 패키지가 필요합니다: "
            "pip install transformers>=4.46.0"
        ) from exc

    src_str = str(model_id_or_dir)
    hf_tok = AutoTokenizer.from_pretrained(src_str, use_fast=True)
    resolved_vocab = vocab_size
    if resolved_vocab is None:
        try:
            hf_cfg = AutoConfig.from_pretrained(src_str)
            cfg_vocab = getattr(hf_cfg, "vocab_size", None)
            if cfg_vocab is not None:
                resolved_vocab = int(cfg_vocab)
        except Exception:
            pass
    return HFTokenizerAdapter(
        hf_tok=hf_tok,
        model_id=src_str,
        vocab_size=resolved_vocab,
        eos_id=eos_id,
        pad_id=pad_id,
    )


def _try_load_edarch_hf_meta(meta_path: Path) -> Optional[dict[str, Any]]:
    """파일이 `edarch_hf_tokenizer` JSON 메타데이터인지 검사하고 파싱 딕셔너리를 반환합니다."""
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict) and data.get("format") == EDARCH_HF_TOKENIZER_FORMAT:
        return data
    return None


def load_korean_tokenizer(
    path: Path | str,
    vocab_size: Optional[int] = None,
    eos_id: Optional[int] = None,
    pad_id: Optional[int] = None,
) -> TokenizerProtocol:
    """`edarch_tokenizer.json`, HuggingFace 모델 ID/디렉터리 또는 레거시 `.model`(변환용)을 로드합니다."""
    raw_str = str(path)
    tok_path = Path(path)

    if tok_path.is_dir():
        meta_file = tok_path / EDARCH_HF_TOKENIZER_FILENAME
        if meta_file.exists():
            meta = _try_load_edarch_hf_meta(meta_file)
            if meta is not None:
                return load_hf_tokenizer(
                    meta["model_id"],
                    vocab_size=vocab_size if vocab_size is not None else meta.get("vocab_size"),
                    eos_id=eos_id if eos_id is not None else meta.get("eos_id"),
                    pad_id=pad_id if pad_id is not None else meta.get("pad_id"),
                )
        if (tok_path / "tokenizer.json").exists() or (tok_path / "tokenizer_config.json").exists():
            return load_hf_tokenizer(
                tok_path, vocab_size=vocab_size, eos_id=eos_id, pad_id=pad_id
            )
        raise FileNotFoundError(
            f"디렉터리({tok_path})에서 edarch_tokenizer.json 또는 HuggingFace 토크나이저 파일을 찾지 못했습니다."
        )

    if tok_path.exists():
        if tok_path.suffix.lower() == ".json":
            meta = _try_load_edarch_hf_meta(tok_path)
            if meta is not None:
                return load_hf_tokenizer(
                    meta["model_id"],
                    vocab_size=vocab_size if vocab_size is not None else meta.get("vocab_size"),
                    eos_id=eos_id if eos_id is not None else meta.get("eos_id"),
                    pad_id=pad_id if pad_id is not None else meta.get("pad_id"),
                )
            raise ValueError(
                f"{tok_path} 파일은 지원되지 않는 JSON 토크나이저입니다. edarch_tokenizer.json을 지정하세요."
            )
        # 기존 ko_spm.model 기반 .pt 마이그레이션(reencode_pt_tokenizer.py) 호환용 지연 로드
        import sentencepiece as spm

        proc = spm.SentencePieceProcessor()
        proc.Load(str(tok_path))
        return proc

    hf_candidate = raw_str.replace("\\", "/")
    if (
        hf_candidate.count("/") == 1
        and ":" not in hf_candidate
        and not hf_candidate.startswith((".", "/"))
        and not hf_candidate.lower().endswith((".model", ".json"))
    ):
        return load_hf_tokenizer(
            hf_candidate, vocab_size=vocab_size, eos_id=eos_id, pad_id=pad_id
        )

    raise FileNotFoundError(f"토크나이저 파일 또는 HuggingFace 모델 ID를 찾을 수 없습니다: {path}")


def parse_hhmmss(ts: Union[str, int, float]) -> float:
    """시:분:초 문자열 또는 숫자 타임스탬프를 초 단위 부동소수점 값으로 변환합니다."""
    if isinstance(ts, (int, float)) and not isinstance(ts, bool):
        return float(ts)
    if not isinstance(ts, str):
        raise ValueError(f"타임스탬프 문자열이 아닙니다: {ts!r}")
    cleaned = ts.strip().replace(",", ".")
    if not cleaned:
        raise ValueError("빈 타임스탬프입니다.")
    parts = cleaned.split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    if len(parts) == 1:
        return float(parts[0])
    raise ValueError(f"지원하지 않는 타임스탬프 형식입니다: {ts!r}")


def clean_transcript_text(val: Any) -> str:
    """전사·번역 문자열 필드에서 노이즈 접두어를 제거하고 비어 있는 마커를 필터링합니다."""
    if val is None or isinstance(val, bool):
        return ""
    text = str(val).strip()
    text = _LEADING_TRANSCRIPT_NOISE_RE.sub("", text).strip()
    if text.lower() in _EMPTY_TEXT_MARKERS:
        return ""
    return text


def normalize_record_keys(raw: Mapping[Any, Any]) -> Tuple[dict[str, Any], dict[str, Any]]:
    """JSON 레코드 키에서 BOM과 공백을 제거한 원본 키 사전 및 소문자 키 사전을 반환합니다."""
    norm: dict[str, Any] = {}
    lower_norm: dict[str, Any] = {}
    for k, v in raw.items():
        ck = str(k).lstrip("\ufeff").strip()
        norm[ck] = v
        lower_norm[ck.lower()] = v
    return norm, lower_norm


def extract_json_records(payload: Any) -> List[dict[str, Any]]:
    """리스트 또는 딕셔너리 형태의 AI-Hub JSON 최상위 구조에서 레코드 목록을 추출합니다."""
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        norm, lower_norm = normalize_record_keys(payload)
        for list_key in ("data", "utterances", "dialogue", "dialogs", "sentences"):
            cand = lower_norm.get(list_key)
            if isinstance(cand, list):
                return [x for x in cand if isinstance(x, dict)]
        return [norm]
    return []


def is_71693_record(lower_item: Mapping[str, Any]) -> bool:
    """소문자 정규화된 JSON 레코드가 AI-Hub 71693(국제학술대회) 스키마인지 판별합니다."""
    return (
        "source_language" in lower_item
        and "target_language" in lower_item
        and ("audio_start" in lower_item or "mtpe" in lower_item or "mt" in lower_item)
    )


def classify_71379_accent(t_code_raw: str, en_wav_name: str, json_name: str) -> Optional[str]:
    """AI-Hub 71379 레코드의 언어 코드·파일명에서 미국식('us') 또는 영국식('uk') 여부를 판별합니다."""
    tc = t_code_raw.strip().lower()
    if tc in ("es", "es-es", "ru", "ru-ru"):
        return None
    if tc in ("en-gb", "uk", "en_gb"):
        return "uk"
    if tc in ("en-us", "en", "en_us", "eng"):
        return "us"

    lower_en = en_wav_name.lower()
    lower_jp = json_name.lower()
    for sfx in ("_es.wav", "_ru.wav", "_es.json", "_ru.json"):
        if lower_en.endswith(sfx) or lower_jp.endswith(sfx):
            return None
    if lower_en.endswith("_uk.wav") or lower_jp.endswith("_uk.json"):
        return "uk"
    if lower_en.endswith("_en.wav") or lower_jp.endswith("_en.json"):
        return "us"
    return None
