# coding=utf-8
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
"""
Qwen3VL Custom Model Implementation

这是一个完整的 Qwen3VL 模型实现，可以直接修改而不需要使用猴子补丁。
适合科研和模型开发使用。
"""

from .configuration_qwen3vl import (
    Qwen3VLConfig,
    Qwen3VLVisionConfig,
    Qwen3VLTextConfig,
)

from .modeling_qwen3vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLModel,
    Qwen3VLModelOutputWithPast,
    Qwen3VLCausalLMOutputWithPast,
)

from .model.language_model.qwen3vl_text import (
    Qwen3VLTextModel,
    Qwen3VLTextDecoderLayer,
    Qwen3VLTextAttention,
    Qwen3VLTextMLP,
    Qwen3VLTextRotaryEmbedding,
    Qwen3VLTextRMSNorm,
)

from .model.multimodal_encoder.qwen3vl_visual import (
    Qwen3VLVisionModel,
    Qwen3VLVisionBlock,
    Qwen3VLVisionAttention,
    Qwen3VLVisionMLP,
    Qwen3VLVisionPatchEmbed,
    Qwen3VLVisionPatchMerger,
    Qwen3VLVisionRotaryEmbedding,
)

__all__ = [
    # Configuration
    "Qwen3VLConfig",
    "Qwen3VLVisionConfig",
    "Qwen3VLTextConfig",
    # Main Models
    "Qwen3VLForConditionalGeneration",
    "Qwen3VLModel",
    "Qwen3VLModelOutputWithPast",
    "Qwen3VLCausalLMOutputWithPast",
    # Text Model Components
    "Qwen3VLTextModel",
    "Qwen3VLTextDecoderLayer",
    "Qwen3VLTextAttention",
    "Qwen3VLTextMLP",
    "Qwen3VLTextRotaryEmbedding",
    "Qwen3VLTextRMSNorm",
    # Vision Model Components
    "Qwen3VLVisionModel",
    "Qwen3VLVisionBlock",
    "Qwen3VLVisionAttention",
    "Qwen3VLVisionMLP",
    "Qwen3VLVisionPatchEmbed",
    "Qwen3VLVisionPatchMerger",
    "Qwen3VLVisionRotaryEmbedding",
]

