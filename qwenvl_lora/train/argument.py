import transformers
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="Qwen/Qwen2.5-VL-3B-Instruct")
    tune_mm_llm: bool = field(default=False)
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)

    # ==================== 🔥 新增 LISA 参数 🔥 ====================
    use_lisa: bool = field(
        default=False,
        metadata={"help": "Enable LISA (Layerwise Importance Sampling) for memory-efficient training"}
    )
    lisa_n_layers: int = field(
        default=2,
        metadata={"help": "Number of layers to train per step in LISA (recommended: 2-4)"}
    )
    lisa_target_modules: str = field(
        default="q_proj,k_proj,v_proj,o_proj",
        metadata={"help": "Comma-separated list of target modules for LISA (e.g., 'q_proj,k_proj,v_proj,o_proj')"}
    )

    # ==================== 🔥 新增自定义模块参数 🔥 ====================
    tune_vggt: bool = field(
        default=False,
        metadata={"help": "Whether to train the VGGT module"}
    )
    tune_cross_net: bool = field(
        default=True,
        metadata={"help": "Whether to train the Cross Attention module"}
    )
    
    # ==================== 🔥 LoRA Parameters 🔥 ====================
    lora_r: int = field(
        default=16,
        metadata={"help": "LoRA rank (attention dimension). Higher values closer to full fine-tuning. Typical: 8-64"}
    )
    lora_alpha: int = field(
        default=32,
        metadata={"help": "LoRA alpha (scaling factor). Typically 2x of lora_r. Controls adaptation strength"}
    )
    lora_dropout: float = field(
        default=0.05,
        metadata={"help": "LoRA dropout rate. Helps prevent overfitting. Typical: 0.05-0.1"}
    )
    lora_target_modules: str = field(
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        metadata={"help": "Comma-separated list of modules to apply LoRA. Default includes attention and FFN layers"}
    )


@dataclass
class DataArguments:
    dataset_use: str = field(default="")
    data_flatten: bool = field(default=False)
    data_packing: bool = field(default=False)
    base_interval: int = field(default=2)
    max_pixels: int = field(default=28 * 28 * 576)
    min_pixels: int = field(default=28 * 28 * 16)
    video_max_frames: Optional[int] = field(default=8)
    video_min_frames: Optional[int] = field(default=4)
    video_max_pixels: int = field(default=1024 * 28 * 28)
    video_min_pixels: int = field(default=256 * 28 * 28)
    video_fps: float = 2


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    mm_projector_lr: Optional[float] = None
    vision_tower_lr: Optional[float] = None
    remove_unused_columns: bool = field(default=False)  # 禁用参数过滤，保留 video_path
