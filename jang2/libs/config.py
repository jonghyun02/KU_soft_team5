"""EDarch 영-한 실시간 동시통역 모델(Whisper + Qwen2.5 LLM + Depformer/Mimi) 설정 데이터클래스 모듈."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Mapping, Optional

DEFAULT_PRETRAINED_LLM = "Qwen/Qwen2.5-1.5B"
DEFAULT_SRC_AUDIO_ENCODER = "openai/whisper-small"
DEFAULT_MIMI_MODEL = "kyutai/mimi"


@dataclass
class EDarchConfig:
    """사전학습 Block-Causal Whisper, 영·한 LLM(Temporal), Depformer 및 Mimi 코덱 규격을 정의합니다."""

    source_lang: str = "en"
    target_lang: str = "ko"

    sample_rate: int = 24000
    frame_rate: float = 12.5
    audio_card: int = 2048
    num_codebooks_per_stream: int = 8

    # 사전학습 영·한 LLM (기본값: Qwen/Qwen2.5-1.5B 규격)
    pretrained_llm_name: str = DEFAULT_PRETRAINED_LLM
    text_card: int = 151936
    text_eos_id: int = 151643
    text_pad_id: int = 151662
    zero_token_id: int = -1
    ungenerated_token_id: int = -2

    dim: int = 1536
    num_heads: int = 12
    num_kv_heads: Optional[int] = 2
    head_dim: Optional[int] = 128
    num_layers: int = 28
    dim_feedforward: int = 8960
    context_frames: int = 1000
    rope_max_period: float = 1000000.0
    qkv_bias: bool = True
    qk_norm: bool = False
    norm_eps: float = 1e-6

    # 타깃 한국어 오디오 생성용 Depformer
    depformer_dim: int = 1024
    depformer_num_heads: int = 16
    depformer_num_layers: int = 4
    depformer_dim_feedforward: int = 2048
    depformer_low_rank_emb: Optional[int] = 128
    depformer_weights_schedule: list[int] = field(default_factory=lambda: list(range(8)))

    num_speaker_sim_bins: int = 5

    # 사전학습 소스 영어 오디오 인코더 (기본값: openai/whisper-small, 320ms 청크)
    src_audio_encoder_name: str = DEFAULT_SRC_AUDIO_ENCODER
    src_audio_num_mels: int = 80
    src_audio_encoder_dim: int = 768
    src_audio_encoder_layers: int = 12
    src_audio_encoder_heads: int = 12
    src_audio_encoder_ffn_dim: int = 3072
    src_audio_max_source_positions: int = 1500
    src_audio_chunk_frames: int = 4

    def __post_init__(self) -> None:
        """지원 언어 방향(영어 -> 한국어) 및 어텐션·코드북 설정의 유효성을 검증합니다."""
        if self.source_lang != "en" or self.target_lang != "ko":
            raise ValueError(
                f"EDarch는 영어(en) -> 한국어(ko) 번역만 지원합니다: "
                f"{self.source_lang} -> {self.target_lang}"
            )
        kv_heads = self.effective_num_kv_heads
        if kv_heads < 1 or self.num_heads % kv_heads != 0:
            raise ValueError(
                f"num_heads({self.num_heads})는 num_kv_heads({kv_heads})로 나누어떨어져야 합니다."
            )
        h_dim = self.effective_head_dim
        if h_dim < 2 or h_dim % 2 != 0:
            raise ValueError(f"head_dim({h_dim})은 2 이상의 짝수여야 합니다.")
        if len(self.depformer_weights_schedule) != self.num_codebooks_per_stream:
            raise ValueError(
                f"depformer_weights_schedule 길이({len(self.depformer_weights_schedule)})가 "
                f"num_codebooks_per_stream({self.num_codebooks_per_stream})과 다릅니다."
            )

    @property
    def effective_num_kv_heads(self) -> int:
        """GQA용 Key/Value 헤드 수를 반환합니다(미지정 시 `num_heads`와 동일한 MHA)."""
        return self.num_heads if self.num_kv_heads is None else int(self.num_kv_heads)

    @property
    def effective_head_dim(self) -> int:
        """어텐션 헤드당 차원을 반환합니다(미지정 시 `dim // num_heads`)."""
        if self.head_dim is not None:
            return int(self.head_dim)
        if self.dim % self.num_heads != 0:
            raise ValueError(
                f"head_dim 미지정 시 dim({self.dim})은 num_heads({self.num_heads})로 나누어떨어져야 합니다."
            )
        return self.dim // self.num_heads

    @property
    def n_q(self) -> int:
        """타깃 한국어 오디오 스트림의 Mimi RVQ 코드북 개수를 반환합니다."""
        return self.num_codebooks_per_stream

    @property
    def dep_q(self) -> int:
        """추론 및 학습 시 Depformer가 생성할 타깃 한국어 오디오 코드북 개수를 반환합니다."""
        return self.num_codebooks_per_stream

    @property
    def total_streams(self) -> int:
        """타깃 텍스트 스트림(1개)과 타깃 한국어 오디오 코드북(`Q`개)을 합친 총 스트림 개수(`1 + Q`)입니다."""
        return 1 + self.num_codebooks_per_stream

    @property
    def audio_bos_id(self) -> int:
        """오디오 스트림의 시작(BOS) 토큰 ID를 반환합니다."""
        return self.audio_card

    @property
    def text_bos_id(self) -> int:
        """텍스트 스트림의 시작(BOS) 토큰 ID를 반환합니다."""
        return self.text_card

    @property
    def delays(self) -> list[int]:
        """텍스트(0) 및 타깃 한국어 오디오 코드북(Semantic=0, Acoustic=1)에 적용할 프레임 지연 리스트입니다."""
        q = self.num_codebooks_per_stream
        return [0] + [0] + [1] * (q - 1)

    @classmethod
    def from_dict(cls, raw_cfg: Mapping[str, Any]) -> "EDarchConfig":
        """직렬화된 딕셔너리로부터 유효한 필드만 선별·복원하여 `EDarchConfig` 인스턴스를 생성합니다."""
        valid_names = {f.name for f in fields(cls)}
        cfg_dict = {k: v for k, v in raw_cfg.items() if k in valid_names}
        if "depformer_weights_schedule" in cfg_dict and isinstance(
            cfg_dict["depformer_weights_schedule"], tuple
        ):
            cfg_dict["depformer_weights_schedule"] = list(
                cfg_dict["depformer_weights_schedule"]
            )
        return cls(**cfg_dict)
