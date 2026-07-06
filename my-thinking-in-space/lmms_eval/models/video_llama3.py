import logging
from typing import List, Tuple, Optional
import numpy as np
import torch
from tqdm import tqdm

from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

eval_logger = logging.getLogger("eval_logger")

import sys
import os

# 添加 VideoLLaMA3 路径
sys.path.append('./')
sys.path.append('TinyLLaVA-Video-main/')

from videollama3 import disable_torch_init, mm_infer
from transformers import AutoModelForCausalLM, AutoProcessor
from peft import PeftModel


@register_model("video_llama3")
class VideoLLaMA3(lmms):
    """
    VideoLLaMA3 模型评测类 - 支持LoRA权重加载
    专门用于空间推理等视频理解任务
    """

    def __init__(
            self,
            pretrained: str = "videollama3_weights/videollama3_2b_local",
            lora_pretrained: Optional[str] = None,
            num_frame: int = 32,
            max_frame: int = 32,
            merge_size: int = 1,
            temperature: float = 0,
            top_p: Optional[float] = None,
            num_beams: int = 1,
            max_new_tokens: int = 512,
            device: str = "cuda",
            batch_size: int = 1,
            **kwargs,
    ):
        """
        初始化 VideoLLaMA3 模型

        Args:
            pretrained: 基础模型路径
            lora_pretrained: LoRA权重路径（可选）
            num_frame: 视频采样帧数
            max_frame: 最大帧数
            merge_size: 视频合并大小（1 or 2）
            temperature: 生成温度
            top_p: nucleus sampling参数
            num_beams: beam search数量
            max_new_tokens: 最大生成token数
            device: 设备
            batch_size: 批次大小
        """
        super().__init__()

        # 禁用torch初始化警告
        disable_torch_init()

        eval_logger.info(f"正在从 {pretrained} 加载 VideoLLaMA3 基础模型...")

        # 使用transformers标准API加载完整模型（参考 infer_lora.py）
        self._model = AutoModelForCausalLM.from_pretrained(
            pretrained,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map={"": device},
            attn_implementation="flash_attention_2",
        )

        # 加载LoRA权重（如果提供）
        if lora_pretrained is not None:
            eval_logger.info(f"正在从 {lora_pretrained} 加载 LoRA 权重...")
            self._model = PeftModel.from_pretrained(
                self._model,
                lora_pretrained,
                torch_dtype=torch.bfloat16,
            ).merge_and_unload()
            eval_logger.info("LoRA 权重加载完成！")

        self._model.eval()

        # 加载processor（参考 infer_lora.py）
        self._processor = AutoProcessor.from_pretrained(pretrained, trust_remote_code=True)

        # 参数设置（确保batch_size是整数）
        batch_size = int(batch_size)
        assert batch_size == 1, f"Batch size should be 1 for VideoLLaMA3, but got {batch_size}."
        self.batch_size_per_gpu = batch_size

        self.num_frame = num_frame
        self.max_frame = max_frame
        self.merge_size = merge_size
        self.temperature = temperature
        self.top_p = top_p
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens

        self._device = device
        self._rank = 0
        self._world_size = 1

        eval_logger.info("VideoLLaMA3 模型初始化完成！")

    @property
    def config(self):
        return self._model.config

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def processor(self):
        return self._processor

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def flatten(self, input):
        """展平嵌套列表"""
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def generate_until(self, requests) -> List[str]:
        """
        生成回答

        Args:
            requests: 评测请求列表

        Returns:
            生成的回答列表
        """
        res = []
        pbar = tqdm(
            total=len(requests),
            disable=(self.rank != 0),
            desc="VideoLLaMA3 推理中"
        )

        for contexts, gen_kwargs, doc_to_visual, doc_id, task, split in [reg.args for reg in requests]:
            # 获取问题文本
            question = contexts

            # 获取视频路径
            visuals = [doc_to_visual(self.task_dict[task][split][doc_id])]
            visuals = self.flatten(visuals)
            video_path = visuals[0]

            # 构建对话（参考 infer_lora.py 的方式）
            conversation = [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": {"video_path": video_path, "fps": 24, "max_frames": self.max_frame}},
                        {"type": "text", "text": question},
                    ]
                }
            ]
            print(question)
            # print('question',question)
            # 处理输入（让processor自己处理视频加载，参考 infer_lora.py）
            inputs = self._processor(
                conversation=conversation,
                add_system_prompt=True,
                add_generation_prompt=True,
                return_tensors="pt"
            )

            # 将输入移到设备
            inputs = {
                k: v.to(self._device) if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

            # 推理
            with torch.no_grad():
                output = mm_infer(
                    inputs,
                    model=self._model,
                    tokenizer=self._processor.tokenizer,
                    do_sample=True if self.temperature > 0 else False,
                    temperature=self.temperature if self.temperature > 0 else 1.0,
                    top_p=self.top_p,
                    num_beams=self.num_beams,
                    max_new_tokens=self.max_new_tokens,
                    modal="video"
                )

            # 清理输出
            output = output.strip()
            res.append(output)
            # print(output)

            pbar.update(1)

        pbar.close()
        return res

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        """
        计算对数似然（暂不实现）
        """
        raise NotImplementedError("VideoLLaMA3 暂不支持 loglikelihood 评测")


