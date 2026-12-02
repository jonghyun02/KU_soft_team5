"""사전학습 3종 모델(Block-Causal Whisper + 영·한 LLM + Mimi 코드북)을 EDarchModel로 통합 이식하는 모듈."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

from libs.audio_encoder import (
    AudioFrameProjector,
    BlockCausalWhisperEncoder,
    init_target_audio_embs_from_mimi,
    load_block_causal_whisper_encoder,
)
from libs.config import (
    DEFAULT_MIMI_MODEL,
    DEFAULT_PRETRAINED_LLM,
    DEFAULT_SRC_AUDIO_ENCODER,
    EDarchConfig,
)
from libs.model import EDarchModel
from libs.tokenizer import HFTokenizerAdapter, load_hf_tokenizer

SUPPORTED_HF_MODEL_TYPES = ("qwen2", "qwen3", "llama", "mistral")


def _extract_rope_theta(hf_cfg: Any) -> float:
    """transformers 버전별 설정 포맷에서 RoPE base 주파수(`rope_theta`)를 안전하게 추출합니다."""
    theta = getattr(hf_cfg, "rope_theta", None)
    if theta is not None:
        return float(theta)
    rope_params = getattr(hf_cfg, "rope_parameters", None)
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:
        return float(rope_params["rope_theta"])
    return 10000.0


def build_config_from_hf_config(
    hf_cfg: Any,
    model_id: str,
    tokenizer_adapter: HFTokenizerAdapter,
    num_codebooks_per_stream: int = 8,
    depformer_dim: int = 1024,
    depformer_num_layers: int = 4,
    depformer_num_heads: int = 16,
    depformer_dim_feedforward: int = 2048,
    context_frames: int = 1000,
    qkv_bias_override: Optional[bool] = None,
    qk_norm_override: Optional[bool] = None,
    src_audio_encoder_name: str = DEFAULT_SRC_AUDIO_ENCODER,
    src_audio_chunk_frames: int = 4,
    whisper_encoder: Optional[BlockCausalWhisperEncoder] = None,
) -> EDarchConfig:
    """HuggingFace CausalLM 설정과 Whisper 인코더 규격으로부터 정합된 `EDarchConfig`를 생성합니다."""
    model_type = str(getattr(hf_cfg, "model_type", "")).lower()
    if model_type and model_type not in SUPPORTED_HF_MODEL_TYPES:
        raise ValueError(
            f"지원하지 않는 HuggingFace LLM model_type입니다: {model_type} "
            f"(지원: {SUPPORTED_HF_MODEL_TYPES})"
        )

    hidden_size = int(getattr(hf_cfg, "hidden_size"))
    num_layers = int(getattr(hf_cfg, "num_hidden_layers"))
    num_heads = int(getattr(hf_cfg, "num_attention_heads"))
    num_kv_heads = int(getattr(hf_cfg, "num_key_value_heads", num_heads))
    intermediate_size = int(getattr(hf_cfg, "intermediate_size"))
    head_dim = getattr(hf_cfg, "head_dim", None)
    resolved_head_dim = int(head_dim) if head_dim is not None else (hidden_size // num_heads)
    rope_theta = _extract_rope_theta(hf_cfg)
    norm_eps = float(getattr(hf_cfg, "rms_norm_eps", 1e-6))

    if qkv_bias_override is not None:
        qkv_bias = bool(qkv_bias_override)
    else:
        default_bias = model_type == "qwen2"
        qkv_bias = bool(getattr(hf_cfg, "attention_bias", default_bias))

    if qk_norm_override is not None:
        qk_norm = bool(qk_norm_override)
    else:
        qk_norm = model_type == "qwen3"

    vocab_size = max(int(getattr(hf_cfg, "vocab_size", 0)), tokenizer_adapter.GetPieceSize())

    if num_codebooks_per_stream == 8:
        dep_schedule = list(range(8))
    elif num_codebooks_per_stream == 16:
        dep_schedule = [0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8]
    else:
        dep_schedule = list(range(num_codebooks_per_stream))

    w_kwargs: dict[str, Any] = {
        "src_audio_encoder_name": str(src_audio_encoder_name),
        "src_audio_chunk_frames": int(src_audio_chunk_frames),
    }
    if whisper_encoder is not None:
        w_kwargs.update(
            {
                "src_audio_num_mels": int(whisper_encoder.num_mel_bins),
                "src_audio_encoder_dim": int(whisper_encoder.d_model),
                "src_audio_encoder_layers": int(whisper_encoder.encoder_layers),
                "src_audio_encoder_heads": int(whisper_encoder.encoder_attention_heads),
                "src_audio_encoder_ffn_dim": int(whisper_encoder.encoder_ffn_dim),
                "src_audio_max_source_positions": int(whisper_encoder.max_source_positions),
            }
        )

    return EDarchConfig(
        pretrained_llm_name=str(model_id),
        num_codebooks_per_stream=num_codebooks_per_stream,
        text_card=vocab_size,
        text_eos_id=tokenizer_adapter.eos_id(),
        text_pad_id=tokenizer_adapter.pad_id(),
        dim=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=resolved_head_dim,
        num_layers=num_layers,
        dim_feedforward=intermediate_size,
        context_frames=context_frames,
        rope_max_period=rope_theta,
        qkv_bias=qkv_bias,
        qk_norm=qk_norm,
        norm_eps=norm_eps,
        depformer_dim=depformer_dim,
        depformer_num_heads=depformer_num_heads,
        depformer_num_layers=depformer_num_layers,
        depformer_dim_feedforward=depformer_dim_feedforward,
        depformer_weights_schedule=dep_schedule,
        **w_kwargs,
    )


def build_edarch_from_hf_models(
    hf_llm: nn.Module,
    tokenizer_adapter: HFTokenizerAdapter,
    whisper_encoder: BlockCausalWhisperEncoder,
    llm_model_id: str = DEFAULT_PRETRAINED_LLM,
    whisper_model_id: str = DEFAULT_SRC_AUDIO_ENCODER,
    num_codebooks_per_stream: int = 8,
    depformer_dim: int = 1024,
    depformer_num_layers: int = 4,
    context_frames: int = 1000,
    src_audio_chunk_frames: int = 4,
) -> EDarchModel:
    """이미 메모리에 로드된 HuggingFace CausalLM과 Block-Causal Whisper 인코더를 `EDarchModel`로 수치 오차 없이 이식합니다."""
    hf_cfg = getattr(hf_llm, "config")
    base_model = getattr(hf_llm, "model", None)
    if base_model is None:
        raise ValueError(
            f"HuggingFace 모델({type(hf_llm).__name__})에서 `.model` 백본 속성을 찾을 수 없습니다."
        )
    hf_layers = getattr(base_model, "layers", None)
    if hf_layers is None or len(hf_layers) == 0:
        raise ValueError("HuggingFace 모델의 `.model.layers`가 비어 있습니다.")

    sample_attn = hf_layers[0].self_attn
    has_qkv_bias = getattr(sample_attn.q_proj, "bias", None) is not None
    has_qk_norm = (
        hasattr(sample_attn, "q_norm")
        and sample_attn.q_norm is not None
        and hasattr(sample_attn, "k_norm")
        and sample_attn.k_norm is not None
    )

    cfg = build_config_from_hf_config(
        hf_cfg=hf_cfg,
        model_id=llm_model_id,
        tokenizer_adapter=tokenizer_adapter,
        num_codebooks_per_stream=num_codebooks_per_stream,
        depformer_dim=depformer_dim,
        depformer_num_layers=depformer_num_layers,
        context_frames=context_frames,
        qkv_bias_override=has_qkv_bias,
        qk_norm_override=has_qk_norm,
        src_audio_encoder_name=whisper_model_id,
        src_audio_chunk_frames=src_audio_chunk_frames,
        whisper_encoder=whisper_encoder,
    )

    edarch = EDarchModel(cfg)
    edarch.src_audio_encoder = whisper_encoder
    edarch.src_audio_projector = AudioFrameProjector(
        in_dim=whisper_encoder.d_model,
        out_dim=cfg.dim,
        norm_eps=cfg.norm_eps,
    )

    with torch.no_grad():
        embed_w = base_model.embed_tokens.weight.detach()
        src_vocab = int(embed_w.shape[0])
        copy_vocab = min(src_vocab, cfg.text_card)

        edarch.text_emb.emb.weight[:copy_vocab].copy_(embed_w[:copy_vocab])

        bos_src_id = tokenizer_adapter.bos_id()
        if not (0 <= bos_src_id < copy_vocab):
            bos_src_id = tokenizer_adapter.eos_id()
        edarch.text_emb.emb.weight[cfg.text_bos_id].copy_(embed_w[bos_src_id])

        lm_head = getattr(hf_llm, "lm_head", None)
        lm_w = (
            lm_head.weight.detach()
            if (lm_head is not None and hasattr(lm_head, "weight"))
            else embed_w
        )
        copy_head = min(int(lm_w.shape[0]), cfg.text_card)
        edarch.text_linear.weight[:copy_head].copy_(lm_w[:copy_head])

        pad_id = cfg.text_pad_id
        if 0 <= pad_id < cfg.text_card:
            valid_emb_std = max(1e-3, float(embed_w[:copy_vocab].float().std().item()))
            if float(edarch.text_emb.emb.weight[pad_id].float().norm().item()) < 1e-4:
                nn.init.normal_(edarch.text_emb.emb.weight[pad_id], mean=0.0, std=valid_emb_std)
            if float(edarch.text_linear.weight[pad_id].float().norm().item()) < 1e-4:
                valid_head_std = max(1e-3, float(lm_w[:copy_head].float().std().item()))
                nn.init.normal_(edarch.text_linear.weight[pad_id], mean=0.0, std=valid_head_std)

        edarch.out_norm.weight.copy_(base_model.norm.weight.detach())

        for idx, (hf_layer, ed_layer) in enumerate(
            zip(hf_layers, edarch.temporal_transformer.layers)
        ):
            ed_layer.norm1.weight.copy_(hf_layer.input_layernorm.weight.detach())
            ed_layer.norm2.weight.copy_(hf_layer.post_attention_layernorm.weight.detach())

            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                hf_proj = getattr(hf_layer.self_attn, proj_name)
                ed_proj = getattr(ed_layer, proj_name).linears[0]
                ed_proj.weight.copy_(hf_proj.weight.detach())
                if ed_proj.bias is not None:
                    if hf_proj.bias is None:
                        raise ValueError(
                            f"Layer {idx} {proj_name}에 bias가 필요하지만 HF 모델에 bias가 없습니다."
                        )
                    ed_proj.bias.copy_(hf_proj.bias.detach())

            if cfg.qk_norm:
                assert ed_layer.q_norm is not None and ed_layer.k_norm is not None
                ed_layer.q_norm.weight.copy_(hf_layer.self_attn.q_norm.weight.detach())
                ed_layer.k_norm.weight.copy_(hf_layer.self_attn.k_norm.weight.detach())

            ed_layer.ffn.ffns[0].w_gate.weight.copy_(hf_layer.mlp.gate_proj.weight.detach())
            ed_layer.ffn.ffns[0].w_up.weight.copy_(hf_layer.mlp.up_proj.weight.detach())
            ed_layer.ffn.ffns[0].w_down.weight.copy_(hf_layer.mlp.down_proj.weight.detach())

        # 타깃 한국어 오디오 임베딩과 화자 조건 임베딩이 초기 사전학습 LLM 표현을 교란하지 않도록 작은 스케일 적용
        audio_init_std = 0.01 / math.sqrt(max(1, cfg.dep_q))
        for a_emb in edarch.audio_embs:
            nn.init.normal_(a_emb.emb.weight, mean=0.0, std=audio_init_std)
        nn.init.normal_(edarch.speaker_cond.lut.weight, mean=0.0, std=0.01)

    return edarch


def load_edarch_pretrained(
    llm_model_id: str = DEFAULT_PRETRAINED_LLM,
    whisper_model_id: str = DEFAULT_SRC_AUDIO_ENCODER,
    mimi_model_id: str = DEFAULT_MIMI_MODEL,
    num_codebooks_per_stream: int = 8,
    depformer_dim: int = 1024,
    depformer_num_layers: int = 4,
    context_frames: int = 1000,
    src_audio_chunk_frames: int = 4,
    torch_dtype: Optional[torch.dtype] = None,
) -> Tuple[EDarchModel, HFTokenizerAdapter]:
    """풀 사전학습 하이브리드(LLM + Block-Causal Whisper + Mimi 코드북 초기화) `EDarchModel`을 로드합니다."""
    llm_id = str(llm_model_id or "").strip()
    whisper_id = str(whisper_model_id or "").strip()
    mimi_id = str(mimi_model_id or "").strip()
    if not llm_id or not whisper_id or not mimi_id:
        raise ValueError(
            "풀 사전학습 하이브리드 모드에서는 llm_model_id, whisper_model_id, mimi_model_id가 모두 필수입니다: "
            f"(llm={llm_id!r}, whisper={whisper_id!r}, mimi={mimi_id!r})"
        )
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "사전학습 모델을 로드하려면 `transformers` 패키지가 필요합니다: pip install transformers>=4.46.0"
        ) from exc

    print(f"[Pretrained] 1/3 영·한 LLM 로드 중: {llm_id}")
    load_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    if torch_dtype is not None:
        load_kwargs["dtype"] = torch_dtype

    try:
        hf_llm = AutoModelForCausalLM.from_pretrained(llm_id, **load_kwargs)
    except TypeError:
        if "dtype" in load_kwargs:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        hf_llm = AutoModelForCausalLM.from_pretrained(llm_id, **load_kwargs)

    hf_vocab = int(getattr(hf_llm.config, "vocab_size", 0)) or None
    tok_adapter = load_hf_tokenizer(llm_id, vocab_size=hf_vocab)

    print(f"[Pretrained] 2/3 Block-Causal Whisper 인코더 로드 중: {whisper_id}")
    whisper_enc = load_block_causal_whisper_encoder(
        model_id=whisper_id,
        chunk_frames_12_5hz=src_audio_chunk_frames,
        torch_dtype=torch_dtype,
    )

    edarch = build_edarch_from_hf_models(
        hf_llm=hf_llm,
        tokenizer_adapter=tok_adapter,
        whisper_encoder=whisper_enc,
        llm_model_id=llm_id,
        whisper_model_id=whisper_id,
        num_codebooks_per_stream=num_codebooks_per_stream,
        depformer_dim=depformer_dim,
        depformer_num_layers=depformer_num_layers,
        context_frames=context_frames,
        src_audio_chunk_frames=src_audio_chunk_frames,
    )
    del hf_llm

    print(f"[Pretrained] 3/3 Mimi 코드북 벡터로 타깃 한국어 임베딩 초기화 중: {mimi_id}")
    init_target_audio_embs_from_mimi(edarch, mimi_model_id=mimi_id)

    total_p = sum(p.numel() for p in edarch.parameters())
    llm_ids = edarch.get_llm_backbone_param_ids(include_text_io=True)
    ae_ids = edarch.get_audio_encoder_param_ids()
    llm_p = sum(p.numel() for p in edarch.parameters() if id(p) in llm_ids)
    ae_p = sum(p.numel() for p in edarch.parameters() if id(p) in ae_ids)
    head_p = total_p - llm_p - ae_p
    print(
        f"[Pretrained] 통합 이식 완료 | "
        f"Whisper({ae_p / 1e6:.1f}M, chunk={src_audio_chunk_frames * 80}ms) + "
        f"LLM({llm_p / 1e6:.1f}M, dim={edarch.cfg.dim}, L={edarch.cfg.num_layers}, "
        f"GQA={edarch.cfg.num_heads}/{edarch.cfg.effective_num_kv_heads}) + "
        f"Projector/Depformer({head_p / 1e6:.1f}M, Q={edarch.cfg.dep_q}) = 총 {total_p / 1e6:.1f}M"
    )
    return edarch, tok_adapter
