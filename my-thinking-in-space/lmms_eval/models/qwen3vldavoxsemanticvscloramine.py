import logging
from typing import List, Tuple
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoProcessor

from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

from peft import PeftModel
from qwen_vl_utils import process_vision_info

# Add the project root so local VoxAnchor modules can be imported.
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root))


from qwenvl_lora.qwenvl_semantic_v.modeling_qwen3vl import Qwen3VLForConditionalGeneration
from qwenvl_lora.train.cross_attention_davoxsemantic_v_sc_attention import DualStreamCameraImageVideoFusion
extern_root = project_root / "extern"
sys.path.append(str(extern_root))
from depth_anything_3.api import DepthAnything3
from semantic_seg_head.semantic_head import FusionSegHead
import types

eval_logger = logging.getLogger("eval_logger")


def _restore_patch_to_image(pixel_values, image_grid_thw):
    """Restore Qwen3-VL patchified video pixels into image frames."""
    patch_size = 16
    temporal_patch_size = 2
    merge_size = 2
    channel = 3

    pv = pixel_values.cpu().float()
    thw = image_grid_thw.cpu()

    # Compute the number of patches for each video.
    split_sizes = (thw[:, 0] * thw[:, 1] * thw[:, 2]).tolist()
    patches_list = torch.split(pv, split_sizes)
    video = []
    for batch_idx, (flatten_patches, grid) in enumerate(zip(patches_list, thw)):
        grid_t, grid_h, grid_w = grid.tolist()

        # Reverse the Qwen3-VL patch flattening layout.
        # -> patches after permute
        patches = flatten_patches.view(
            grid_t,
            grid_h // merge_size,
            grid_w // merge_size,
            merge_size,
            merge_size,
            channel,
            temporal_patch_size,
            patch_size,
            patch_size
        )

        patches = patches.permute(0, 6, 5, 1, 3, 7, 2, 4, 8)
        patches = patches.reshape(
            grid_t * temporal_patch_size,
            channel,
            (grid_h // merge_size) * merge_size * patch_size,
            (grid_w // merge_size) * merge_size * patch_size
        )
        video.append(patches.unsqueeze(0))
        # print(batch_idx, grid, flatten_patches.shape)
    video = torch.cat(video, dim=0)
    # Denormalize from [-1, 1] to [0, 1].
    video = torch.clamp(video * 0.5 + 0.5, 0.0, 1.0)

    return video


@register_model("qwen3vldavoxsemanticvscloramine")
class Qwen3VLDaVoxSemanticVSCLoraMine(lmms):
    def __init__(
            self,
            pretrained: str = "Qwen/Qwen3-VL-4B-Instruct",
            lora_path: str = None,
            device: str = "cuda",
            device_map: str = "cuda",
            batch_size: str = "1",
            max_frames_num: int = None,
            dtype: str = "bfloat16",
            da_path: str = "./extern/DA3NESTED-GIANT-LARGE",
            use_da: bool = True,
            **kwargs,
    ):
        super().__init__()

        self.lora_path  = lora_path
        self.path = pretrained
        self.use_da = use_da

        # Configure the evaluation dtype.
        if dtype == "bfloat16":
            self.dtype = torch.bfloat16
        elif dtype == "float16":
            self.dtype = torch.float16
        else:
            self.dtype = torch.float32

        # Load the base Qwen3-VL model.
        eval_logger.info(f"Loading Qwen3VL model from {pretrained}...")

        # Build the model first, then load LoRA and fusion weights.
        eval_logger.info(f"Step 1: Creating model structure (no weights)...")
        # Load the config explicitly so the attention implementation is fixed.
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained("Qwen3-VL-4B-Instruct")
        config._attn_implementation = "flash_attention_2"

        # Create the model structure and load the base checkpoint.

        base_model = Qwen3VLForConditionalGeneration.from_pretrained(
            pretrained,
            device_map=device_map,
            torch_dtype=self.dtype,
            attn_implementation="flash_attention_2"
        )


        eval_logger.info("Step 2: Initializing DA3, voxel-aware attention, and semantic fusion modules...")
        # Attach DA3, voxel-aware cross_net, and the semantic fusion head.
        self._init_da_and_cross_net(base_model, da_path, device_map, load_pretrained=False)

        # Step 3: Load the LoRA checkpoint on top of the augmented model.
        self._model = PeftModel.from_pretrained(
                        base_model, 
                        self.lora_path,
                        device_map=device_map,
                        torch_dtype=self.dtype
                    )

        self._model.eval()
        self._model.config.use_cache = True

        self._processor = AutoProcessor.from_pretrained(self.path)

        # Set pad_token to avoid generation warnings.
        if self._processor.tokenizer.pad_token is None:
            self._processor.tokenizer.pad_token = self._processor.tokenizer.eos_token
            self._processor.tokenizer.pad_token_id = self._processor.tokenizer.eos_token_id

        # Keep the model config in sync with the tokenizer.
        if self._model.config.pad_token_id is None:
            self._model.config.pad_token_id = self._processor.tokenizer.eos_token_id

        # Generation uses generation_config, so set it as well.
        if hasattr(self._model, 'generation_config'):
            if self._model.generation_config.pad_token_id is None:
                self._model.generation_config.pad_token_id = self._processor.tokenizer.eos_token_id

        batch_size = int(batch_size)
        assert batch_size == 1, f"Batch size should be 1 for Qwen3VL, but got {batch_size}."
        self.batch_size_per_gpu = batch_size

        self._config = self._model.config
        self._device = device
        self._rank = 0
        self._world_size = 1

        eval_logger.info(f"Qwen3VL model loaded from {pretrained}")
        eval_logger.info(f"Using dtype: {self.dtype}, device_map: {device_map}")
        if self.use_da:
            eval_logger.info("DA3 and voxel-aware semantic fusion enabled")
        if max_frames_num:
            eval_logger.info(f"Max frames: {max_frames_num}")
        else:
            eval_logger.info("Using default max_frames: 32")

    def _init_da_and_cross_net(self, model, da_path, device_map, load_pretrained=True):
        """
        Initialize DA3, voxel-aware cross_net, and semantic fusion modules.

        Args:
            model: Qwen3VL model to augment.
            da_path: DA3 checkpoint path.
            device_map: Device mapping used by the evaluator.
            load_pretrained: Reserved for compatibility with older configs.
        """
        device = torch.device(device_map if isinstance(device_map, str) else "cuda")

        # 1. Initialize DA3.
        da_model = DepthAnything3.from_pretrained(da_path)
        da_model = da_model.to(device=device,dtype=torch.bfloat16)
        for param in da_model.parameters():
            param.requires_grad = False

        # 2. Initialize the voxel-aware cross_net used by the LoRA checkpoint.
        cross_net = DualStreamCameraImageVideoFusion(
        video_embed_dim=2560, camera_dim=3072, image_dim=3072, semantic_dim=32,
        num_heads=8, dropout=0.1, voxel_size=0.5, pos_embed_dim=128,).to(device=device,dtype=torch.bfloat16)
        cross_net.eval()
        for param in cross_net.parameters():
            param.requires_grad = False
        fusion_head = FusionSegHead(
                da3_channels=[1536],  
                embedding_dim=32,
                features=128
            ).to(device=device,dtype=torch.bfloat16)
        fusion_head.load_state_dict(torch.load('./extern/semantic_seg_head/model_epoch.pth', map_location=device))
        # 3. Attach auxiliary modules to the inner Qwen3-VL model.
        model.model.da = da_model
        model.model.cross_net = cross_net  
        model.model.fusion_head = fusion_head
        model.model.restore_patch_to_image = _restore_patch_to_image

        # 4. Monkey patching get_video_features
        self._patch_get_video_features(model)

        eval_logger.info("DA3, cross_net, and semantic fusion head initialized successfully")


    def _patch_get_video_features(self, model):
        """Patch get_video_features to inject DA3-guided voxel-aware fusion."""
        original_get_video_features = model.model.get_video_features

        def get_video_features_with_da(self, pixel_values_videos, video_grid_thw):
            """Qwen3-VL video features enhanced with VoxAnchor fusion."""
            # Run the original Qwen3-VL video encoder first.
            video_embeds, deepstack_video_embeds = original_get_video_features(
                pixel_values_videos, video_grid_thw
            )

            # Fall back to vanilla Qwen3-VL features if auxiliary modules are absent.
            if not hasattr(self, 'da') or self.da is None:
                return video_embeds, deepstack_video_embeds
            if not hasattr(self, 'cross_net') or self.cross_net is None:
                return video_embeds, deepstack_video_embeds

            video = _restore_patch_to_image(pixel_values_videos, video_grid_thw)
   

            # Resize restored frames to the DA3 input resolution used in training.
            B, S, C, H, W = video.shape
            # patch_size = 14
            target_H = 378
            target_W = 504

            if H != target_H or W != target_W:
                video = video.view(B * S, C, H, W)
                video = torch.nn.functional.interpolate(
                    video, size=(target_H, target_W),
                    mode='bilinear', align_corners=False
                )
                video = video.view(B, S, C, target_H, target_W)

            da_device = next(self.da.parameters()).device
            da_dtype = next(self.da.parameters()).dtype
            video = video.to(device=da_device, dtype=da_dtype)

            output = self.da(image=video,export_feat_layers=[9,25,39])
            last_layer_tokens = output.tokens['anyview'][-1]
            image_token = last_layer_tokens[0].to(device=pixel_values_videos.device, dtype=torch.bfloat16) 
            camera_token = last_layer_tokens[1].to(device=pixel_values_videos.device, dtype=torch.bfloat16)  
            extrinsic = output["extrinsics"]  # [B, S, 4, 4]
            intrinsic = output["intrinsics"]   # [B, S, 3, 3]
            depth_map = output["depth"]        # [B, S, 1, H, W]
            feat_layer_9,feat_layer_25,feat_layer_39 = output.aux['feat_layer_9'].to(device=pixel_values_videos.device, dtype=torch.bfloat16) ,output.aux['feat_layer_25'].to(device=pixel_values_videos.device, dtype=torch.bfloat16) ,output.aux['feat_layer_39'].to(device=pixel_values_videos.device, dtype=torch.bfloat16) 
            da_feats = {'layer_9': feat_layer_9[0].permute(0, 3, 1, 2),
            'layer_25': feat_layer_25[0].permute(0, 3, 1, 2),
            'layer_39': feat_layer_39[0].permute(0, 3, 1, 2)}
            semantic_feats = self.fusion_head(da_feats, depth_map.view(B*S, 1, target_H, target_W ).to(device=da_device, dtype=da_dtype), target_H, target_W , video.view(B*S, 3, target_H, target_W ))
            semantic_feats = F.interpolate(semantic_feats, size=(target_H // 14, target_W // 14), mode='bilinear', align_corners=False)
            batch_video_tokens = []
            split_sizes = []
            for i, (embeds, grid) in enumerate(zip(video_embeds, video_grid_thw)):
                # print(embeds.shape,'embeds')
                grid_t, grid_h, grid_w = grid.tolist()
                grid_h, grid_w = grid_h // 2, grid_w // 2
                # Reshape: [total_patches, C] -> [grid_t, h*w, C]
                video_token_single = embeds.reshape(grid_t, grid_h * grid_w, -1)
                batch_video_tokens.append(video_token_single)
                split_sizes.append(grid_t)

            # Stack to [B, grid_t, h*w, C].
            merged_video = torch.stack(batch_video_tokens, dim=0)
            # print(merged_video.shape,'merged_video')

            # Voxel-aware cross-attention fusion.
            fused_video = self.cross_net(merged_video, image_token, camera_token, depth_map, intrinsic, extrinsic, H = H, W = W, semantic_feats=semantic_feats)

            # Residual connection.
            fused_video = fused_video + merged_video

            # Flatten back to [total_patches, C] to match Qwen3-VL.
            enhanced_embeds = []
            for i, grid in enumerate(video_grid_thw):
                grid_t, grid_h, grid_w = grid.tolist()
                # Sample i: [grid_t, h*w, C] -> [total_patches, C].
                fused_flat = fused_video[i].reshape(-1, fused_video.shape[-1])
                enhanced_embeds.append(fused_flat)

            video_embeds = tuple(enhanced_embeds)

            return video_embeds, deepstack_video_embeds

        # Bind the patched method to the inner model.
        model.model.get_video_features = types.MethodType(
            get_video_features_with_da, model.model
        )

    @property
    def config(self):
        return self._config

    @property
    def model(self):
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

            visuals = [doc_to_visual(self.task_dict[task][split][doc_id])]
            visuals = self.flatten(visuals)

            # Only one video input is supported by this evaluator.
            assert len(visuals) == 1, f"Only one video is supported, but got {len(visuals)} videos."
            video_path = visuals[0]

            # Build the Qwen3-VL chat message.
            messages = [{"role": "user", "content": [
                {"video": video_path, "total_pixels": 10436608, "min_pixels": 64 * 32 * 32,
                 "max_frames": 32, "min_frames": 32, "sample_fps": 24},
                {"type": "text", "text": contexts}
            ]}]

            # Apply the chat template.
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            # Process visual inputs. process_vision_info expects a list of messages.
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                [messages],
                return_video_kwargs=True,
                image_patch_size=16,
                return_video_metadata=True
            )

            if video_inputs:
                video_inputs, video_metadatas = zip(*video_inputs)
                video_inputs, video_metadatas = list(video_inputs), list(video_metadatas)
            else:
                video_metadatas = None

            # Prepare batched model inputs.
            inputs = self._processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                video_metadata=video_metadatas,
                **video_kwargs,
                do_resize=False,
                return_tensors="pt"
            )
            inputs = inputs.to(self._device)

            # Generate the answer.
            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=gen_kwargs.get("max_new_tokens", 512),
                    temperature=gen_kwargs.get("temperature", 0.0),
                    do_sample=gen_kwargs.get("do_sample", False),
                )

            # Decode newly generated tokens only.
            generated_ids = [
                output_ids[len(input_ids):]
                for input_ids, output_ids in zip(inputs.input_ids, output_ids)
            ]
            output_text = self._processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0]

            res.append(output_text)
            pbar.update(1)

        pbar.close()
        return res

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        # Qwen3-VL generation-only evaluation does not use loglikelihood.
        raise NotImplementedError("Loglikelihood calculation is not supported for Qwen3VL")
