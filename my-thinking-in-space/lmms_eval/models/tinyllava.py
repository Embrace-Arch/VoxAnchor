import logging
from typing import List, Tuple
import argparse
import re
import requests
from PIL import Image
from io import BytesIO

import torch
from transformers import PreTrainedModel
from pytorchvideo.data.encoded_video import EncodedVideo
from torchvision.transforms import functional as F
from torchvision.io import read_video



def image_parser(args):
    out = args.image_file.split(args.sep)
    return out

def video_parser(args):
    out = args.video_file.split(args.sep)
    return out


def load_image(image_file):
    if image_file.startswith("http") or image_file.startswith("https"):
        response = requests.get(image_file)
        image = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        image = Image.open(image_file).convert("RGB")
    return image


def load_images(image_files):
    out = []
    for image_file in image_files:
        image = load_image(image_file)
        out.append(image)
    return out

def save_frames(frames, save_dir="**/**/demo"):
    os.makedirs(save_dir, exist_ok=True)
    for i, frame in enumerate(frames):
        img = Image.fromarray((frame.cpu().numpy().transpose(1, 2, 0)).astype('uint8'))
        img.save(os.path.join(save_dir, f"frame_{i}.png"))

from tqdm import tqdm

from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

eval_logger = logging.getLogger("eval_logger")

from datetime import timedelta

from accelerate.state import AcceleratorState
from accelerate.utils import InitProcessGroupKwargs


import os
import sys
sys.path.append('tinyllavaL/')



from tinyllava.utils import *
from tinyllava.data import *
from tinyllava.model import *



@register_model("tinyllava")
class TinyLlava(lmms):
    def __init__(
        self,
        pretrained: str = "outputs/TinyLLaVA-Video-Qwen2.5-3B-Group-16-512-finetune",
        lora_pretrained: str = None,
        num_frame: int=32,
        max_frame: int=32,
        query: str= "",
        conv_mode: str="qwen2_base",
        temperature: int=0,
        top_p: Optional[float] = None,
        num_beams: int=1,
        max_new_tokens: int=512,
        device: str = "cuda",
        device_map: str = "cuda",
        batch_size: str = "1",
        **kwargs,
    ):
        super().__init__()

        disable_torch_init()

        self._model, self._tokenizer, self.image_processor, context_len = load_pretrained_model(pretrained)
        if lora_pretrained is not None:
            from peft import PeftModel
            print(lora_pretrained)
            self._model.language_model = PeftModel.from_pretrained(self._model.language_model, lora_pretrained)
        self._model.cuda()

        self.qs = query
        self.qs = DEFAULT_IMAGE_TOKEN + "\n" + self.qs

        self.text_processor = TextPreprocess(self._tokenizer, conv_mode)
        self.data_args = self.model.config
        self.image_preprocess = ImagePreprocess(self.image_processor, self.data_args)
        self.video_preprocess = VideoPreprocess(self.image_processor, self.data_args)


        batch_size = int(batch_size)
        assert batch_size == 1, f"Batch size should be 1 for InternVL2, but got {batch_size}."
        self.batch_size_per_gpu = batch_size

        self.num_frame = num_frame
        self.max_frame = max_frame
        self.temperature = temperature
        self.top_p = top_p
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens

        self._config = None

        self._device = "cuda"
        self._rank = 0
        self._world_size = 1

    @property
    def config(self):
        # return the associated transformers.AutoConfig for the given pretrained model.
        return self._config

    @property
    def model(self):
        # returns the model, unwrapping it if using Accelerate
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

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
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def generate_until(self, requests) -> List[str]:


        res = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")

        for contexts, gen_kwargs, doc_to_visual, doc_id, task, split in [reg.args for reg in requests]:
            msg = Message()
            self.qs = contexts
            msg.add_message(self.qs)

            result = self.text_processor(msg.messages, mode='eval')
            input_ids = result['input_ids']
            prompt = result['prompt']
            input_ids = input_ids.unsqueeze(0).cuda()

            images_tensor = None
            video_tensor = None

            visuals = [doc_to_visual(self.task_dict[task][split][doc_id])]
            visuals = self.flatten(visuals)

            video_path = visuals[0]

            video = EncodedVideo.from_path(video_path, decoder="decord", decode_audio=False)
            duration = video.duration
            video_data = video.get_clip(start_sec=0.0, end_sec=duration)
            video_data = video_data['video'].permute(1, 0, 2, 3)  # torch.Size([l, 3, W, H])

            total_frames = video_data.shape[0]
            if self.num_frame > 0:
                frame_indices = np.linspace(0, total_frames - 1, self.max_frame, dtype=int)
            else:
                num_frames_to_extract = min(self.max_frame, max(1, int(duration)))
                frame_indices = np.linspace(0, total_frames - 1, num_frames_to_extract, dtype=int)
            video_data = video_data[frame_indices]

            # save_frames(video_data)

            videos = []
            for video in video_data:
                video = self.video_preprocess(video)
                videos.append(video)
            video_tensor = torch.stack(videos)
            video_tensor = video_tensor.unsqueeze(dim=0).cuda()

            stop_str = self.text_processor.template.separator.apply()[1]
            keywords = [stop_str]
            stopping_criteria = KeywordsStoppingCriteria(keywords, self._tokenizer, input_ids)

            with torch.inference_mode():
                output_ids = self._model.generate(
                    input_ids,
                    images=images_tensor,
                    video=video_tensor,
                    # ano=anos_tensor,
                    do_sample=True if self.temperature > 0 else False,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    num_beams=self.num_beams,
                    pad_token_id=self._tokenizer.pad_token_id,
                    max_new_tokens=self.max_new_tokens,
                    use_cache=True,
                    stopping_criteria=[stopping_criteria],
                )

            outputs = self._tokenizer.batch_decode(
                output_ids, skip_special_tokens=True
            )[0]
            outputs = outputs.strip()
            if outputs.endswith(stop_str):
                outputs = outputs[: -len(stop_str)]
            outputs = outputs.strip()

            res.append(outputs)
            pbar.update(1)
        pbar.close()
        return res

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        assert False, "Not implemented yet."
