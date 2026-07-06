# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import logging
import pathlib
import torch
from functools import partial
torch.load = partial(torch.load, weights_only=False)
import torch.nn as nn
import torch.nn.functional as F
import transformers
import sys
import types
from pathlib import Path

# LoRA / PEFT imports
from peft import LoraConfig, get_peft_model, TaskType

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from qwenvl_lora.train.argument import ModelArguments, DataArguments, TrainingArguments
from qwenvl_lora.train.trainer import replace_qwen2_vl_attention_class
from qwenvl_lora.data.data_processor import make_supervised_data_module

# Import custom Qwen3VL model from qwenvl_semantic instead of transformers
from qwenvl_lora.qwenvl_semantic_v.modeling_qwen3vl import Qwen3VLForConditionalGeneration
from qwenvl_lora.qwenvl_semantic_v.model.language_model import qwen3vl_text
from qwenvl_lora.train.trainer import qwen3vl_forward
from transformers import AutoProcessor, Trainer



extern_root = project_root / "extern"
sys.path.append(str(extern_root))
from depth_anything_3.api import DepthAnything3
from semantic_seg_head.semantic_head import FusionSegHead
local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Save model with PEFT support. PEFT Trainer automatically saves LoRA adapters and modules_to_save."""
    if trainer.deepspeed:
        torch.cuda.synchronize()
    trainer.save_model(output_dir)


def set_model_for_lora(model):
    """Freeze vision encoder and DA model. PEFT handles LLM freezing automatically."""
    # Freeze Vision Encoder
    for p in model.visual.parameters():
        p.requires_grad = False
    
    # Freeze Vision Merger/MLP
    for p in model.visual.merger.parameters():
        p.requires_grad = False
    
    # Freeze DA model (depth estimation)
    base = model.base_model.model if hasattr(model, 'base_model') else model.model
    if hasattr(base, 'da') and base.da is not None:
        for p in base.da.parameters():
            p.requires_grad = False


def _restore_patch_to_image(pixel_values, image_grid_thw):
    """Restore patches to video format."""
    patch_size, temporal_patch_size, merge_size, channel = 16, 2, 2, 3
    
    pv = pixel_values.cpu().float()
    thw = image_grid_thw.cpu()
    
    split_sizes = (thw[:, 0] * thw[:, 1] * thw[:, 2]).tolist()
    patches_list = torch.split(pv, split_sizes)
    video = []
    
    for flatten_patches, grid in zip(patches_list, thw):
        grid_t, grid_h, grid_w = grid.tolist()
        
        patches = flatten_patches.view(
            grid_t, grid_h // merge_size, grid_w // merge_size,
            merge_size, merge_size, channel,
            temporal_patch_size, patch_size, patch_size
        )
        
        patches = patches.permute(0, 6, 5, 1, 3, 7, 2, 4, 8).reshape(
            grid_t * temporal_patch_size, channel,
            (grid_h // merge_size) * merge_size * patch_size,
            (grid_w // merge_size) * merge_size * patch_size
        )
        video.append(patches.unsqueeze(0))
    
    video = torch.cat(video, dim=0)
    return torch.clamp(video * 0.5 + 0.5, 0.0, 1.0)


def create_get_video_features_with_da(original_get_video_features):
    """Create enhanced get_video_features with DA integration."""
    def get_video_features_with_da(self, pixel_values_videos, video_grid_thw, video_path):
        import pickle
        
        # Cache vision encoder features
        cache_dir = Path("**/**/vision_features")
        cache_dir.mkdir(parents=True, exist_ok=True)
        video_name = Path(str(video_path)).stem
        vision_cache_file = cache_dir / f"{video_name}.pkl"
        
        if vision_cache_file.exists() and video_path is not None:
            try:
                with open(vision_cache_file, 'rb') as f:
                    cached = pickle.load(f)
                video_embeds = tuple([emb.to(device=pixel_values_videos.device, dtype=pixel_values_videos.dtype) 
                                    for emb in cached['video_embeds']])
                deepstack_video_embeds = [ds.to(device=pixel_values_videos.device, dtype=pixel_values_videos.dtype) 
                                        for ds in cached['deepstack_video_embeds']]
            except:
                video_embeds, deepstack_video_embeds = original_get_video_features(pixel_values_videos, video_grid_thw)
                if vision_cache_file:
                    with open(vision_cache_file, 'wb') as f:
                        pickle.dump({
                            'video_embeds': [emb.cpu() for emb in video_embeds],
                            'deepstack_video_embeds': [ds.cpu() for ds in deepstack_video_embeds],
                        }, f)         
        else:
            video_embeds, deepstack_video_embeds = original_get_video_features(pixel_values_videos, video_grid_thw)
            if vision_cache_file:
                with open(vision_cache_file, 'wb') as f:
                    pickle.dump({
                        'video_embeds': [emb.cpu() for emb in video_embeds],
                        'deepstack_video_embeds': [ds.cpu() for ds in deepstack_video_embeds],
                    }, f)
        
        # Return early if DA or cross_net not available
        if not (hasattr(self, 'da') and hasattr(self, 'cross_net') and 
                self.da is not None and self.cross_net is not None):
            return video_embeds, deepstack_video_embeds
        
        # Restore video and resize
        video = _restore_patch_to_image(pixel_values_videos, video_grid_thw)
        B, S, C, H, W = video.shape
        target_H, target_W = 378, 504
        
        if H != target_H or W != target_W:
            video = torch.nn.functional.interpolate(
                video.view(B * S, C, H, W), size=(target_H, target_W),
                mode='bilinear', align_corners=False
            ).view(B, S, C, target_H, target_W)
        
        da_device = next(self.cross_net.parameters()).device
        da_dtype = next(self.cross_net.parameters()).dtype
        video = video.to(device=da_device, dtype=da_dtype)
        
        # Cache DA features
        cache_dir = Path("**/**/da_features")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{video_name}.pkl"
        
        if cache_file.exists() and video_path is not None:
            try:
                with open(cache_file, 'rb') as f:
                    cached = pickle.load(f)
                camera_token = cached['camera_token'].to(device=da_device, dtype=da_dtype)
                image_token = cached['image_token'].to(device=da_device, dtype=da_dtype)
                extrinsic = cached['extrinsic'].to(device=da_device, dtype=da_dtype)
                intrinsic = cached['intrinsic'].to(device=da_device, dtype=da_dtype)
                depth_map = cached['depth_map'].to(device=da_device, dtype=da_dtype)
                semantic_feats = cached['semantic_feats'].to(device=da_device, dtype=da_dtype)
            except:
                output = self.da(image=video, export_feat_layers=[9, 25, 39])
                last_layer_tokens = output.tokens['anyview'][-1]
                image_token = last_layer_tokens[0].to(device=da_device, dtype=da_dtype)
                camera_token = last_layer_tokens[1].to(device=da_device, dtype=da_dtype)
                extrinsic, intrinsic, depth_map = output["extrinsics"], output["intrinsics"], output["depth"].to(device=da_device, dtype=da_dtype)
                feat_layer_9,feat_layer_25,feat_layer_39 = output.aux['feat_layer_9'].to(device=da_device, dtype=da_dtype),output.aux['feat_layer_25'].to(device=da_device, dtype=da_dtype),output.aux['feat_layer_39'].to(device=da_device, dtype=da_dtype)
                da_feats = {'layer_9': feat_layer_9[0].permute(0, 3, 1, 2),
                'layer_25': feat_layer_25[0].permute(0, 3, 1, 2),
                'layer_39': feat_layer_39[0].permute(0, 3, 1, 2)}
                semantic_feats = self.fusion_head(da_feats, depth_map.view(B*S, 1, target_H, target_W ), target_H, target_W , video.view(B*S, 3, target_H, target_W ))
                semantic_feats = F.interpolate(semantic_feats, size=(target_H // 14, target_W // 14), mode='bilinear', align_corners=False)
                if cache_file:
                    with open(cache_file, 'wb') as f:
                        pickle.dump({
                            'camera_token': camera_token.cpu(), 'image_token': image_token.cpu(),
                            'extrinsic': extrinsic.cpu(), 'intrinsic': intrinsic.cpu(), 'depth_map': depth_map.cpu(),
                            'semantic_feats':semantic_feats.cpu(),
                        }, f)
        else:
            output = self.da(image=video, export_feat_layers=[9, 25, 39])
            last_layer_tokens = output.tokens['anyview'][-1]
            image_token = last_layer_tokens[0].to(device=da_device, dtype=da_dtype)
            camera_token = last_layer_tokens[1].to(device=da_device, dtype=da_dtype)
            extrinsic, intrinsic, depth_map = output["extrinsics"], output["intrinsics"], output["depth"].to(device=da_device, dtype=da_dtype)
            feat_layer_9,feat_layer_25,feat_layer_39 = output.aux['feat_layer_9'].to(device=da_device, dtype=da_dtype),output.aux['feat_layer_25'].to(device=da_device, dtype=da_dtype),output.aux['feat_layer_39'].to(device=da_device, dtype=da_dtype)
            da_feats = {'layer_9': feat_layer_9[0].permute(0, 3, 1, 2),
             'layer_25': feat_layer_25[0].permute(0, 3, 1, 2),
             'layer_39': feat_layer_39[0].permute(0, 3, 1, 2)}
            semantic_feats = self.fusion_head(da_feats, depth_map.view(B*S, 1, target_H, target_W ), target_H, target_W , video.view(B*S, 3, target_H, target_W ))
            semantic_feats = F.interpolate(semantic_feats, size=(target_H // 14, target_W // 14), mode='bilinear', align_corners=False)
            
            if cache_file:
                with open(cache_file, 'wb') as f:
                    pickle.dump({
                        'camera_token': camera_token.cpu(), 'image_token': image_token.cpu(),
                        'extrinsic': extrinsic.cpu(), 'intrinsic': intrinsic.cpu(), 'depth_map': depth_map.cpu(),
                        'semantic_feats':semantic_feats.cpu(),
                    }, f)

        # Fuse with cross attention
        batch_video_tokens = []
        for embeds, grid in zip(video_embeds, video_grid_thw):
            grid_t, grid_h, grid_w = grid.tolist()
            grid_h, grid_w = grid_h // 2, grid_w // 2
            video_token_single = embeds.reshape(grid_t, grid_h * grid_w, -1)
            batch_video_tokens.append(video_token_single)
        
        merged_video = torch.stack(batch_video_tokens, dim=0)
        fused_video = self.cross_net(merged_video, image_token, camera_token, depth_map, intrinsic, extrinsic, H=H, W=W, semantic_feats=semantic_feats)

        fused_video = fused_video + merged_video  # Residual connection
        
        # Flatten back to match original format
        enhanced_embeds = []
        for i, grid in enumerate(video_grid_thw):
            fused_flat = fused_video[i].reshape(-1, fused_video.shape[-1])
            enhanced_embeds.append(fused_flat)
        
        return tuple(enhanced_embeds), deepstack_video_embeds
    
    return get_video_features_with_da


def create_forward_with_video_path(self):
    """Create forward function that passes video_path to get_video_features."""
    def forward_with_video_path(
        self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
        inputs_embeds=None, pixel_values=None, pixel_values_videos=None, image_grid_thw=None,
        video_grid_thw=None, cache_position=None, **kwargs
    ):
        video_path = kwargs.get('video_path', None)
        
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        
        image_mask, video_mask = None, None
        
        if pixel_values is not None:
            image_embeds, deepstack_image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        
        if pixel_values_videos is not None:
            video_embeds, deepstack_video_embeds = self.get_video_features(
                pixel_values_videos, video_grid_thw, video_path=video_path
            )
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
            
        
        # Handle visual_pos_masks and deepstack_visual_embeds
        visual_pos_masks, deepstack_visual_embeds = None, None
        if image_mask is not None and video_mask is not None:
            image_mask, video_mask = image_mask[..., 0], video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
                embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif image_mask is not None:
            visual_pos_masks = image_mask[..., 0]
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            visual_pos_masks = video_mask[..., 0]
            deepstack_visual_embeds = deepstack_video_embeds
        
        if position_ids is None:
            attention_mask_tensor = (
                attention_mask if not isinstance(attention_mask, dict) else attention_mask["full_attention"]
            )
            if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
                attention_mask_tensor = torch.diagonal(attention_mask_tensor[:, 0], dim1=1, dim2=2)
                if attention_mask_tensor.dtype.is_floating_point:
                    attention_mask_tensor = attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min
                    attention_mask_tensor = attention_mask_tensor.long()
            position_ids, rope_deltas = self.get_rope_index(input_ids, image_grid_thw, video_grid_thw, attention_mask_tensor)
        else:
            rope_deltas = None
        
        outputs = self.language_model(
            attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values,
            inputs_embeds=inputs_embeds, cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
            )
            
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModelOutputWithPast
        return Qwen3VLModelOutputWithPast(
            last_hidden_state=outputs[0],
            past_key_values=outputs.past_key_values if hasattr(outputs, 'past_key_values') else None,
            rope_deltas=rope_deltas,
        )
    
    return forward_with_video_path


def train(attn_implementation="flash_attention_2"):
    global local_rank
    
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)
    
    # Apply replace_qwen2_vl_attention_class BEFORE loading the model if needed
    # This is important for data_flatten and data_packing
    if data_args.data_flatten or data_args.data_packing:
        replace_qwen2_vl_attention_class()
        
        # Replace the custom model's attention forward method
        qwen3vl_text.Qwen3VLTextAttention.forward = qwen3vl_forward
    
    # Load DA model and create cross_net
    da_model = DepthAnything3.from_pretrained("./extern/DA3NESTED-GIANT-LARGE")
    from qwenvl_lora.train.cross_attention_davoxsemantic_v_sc_attention import DualStreamCameraImageVideoFusion
    cross_net = DualStreamCameraImageVideoFusion(
        video_embed_dim=2560, camera_dim=3072, image_dim=3072, semantic_dim=32,
        num_heads=8, dropout=0.1, voxel_size=0.5, pos_embed_dim=128,
    )

    fusion_head = FusionSegHead(
            da3_channels=[1536],  
            embedding_dim=32,
            features=128
        )
    fusion_head.load_state_dict(torch.load('./extern/semantic_seg_head/model_epoch.pth'))


    # Load custom Qwen3VL model from qwenvl_mine
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        attn_implementation=attn_implementation,
        torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        trust_remote_code=True,
    )
    data_args.model_type = "qwen3vl"
    
    # Attach DA and cross_net
    model.model.da = da_model
    model.model.cross_net = cross_net
    model.model.fusion_head = fusion_head
    model.model.restore_patch_to_image = _restore_patch_to_image

    
    # Monkey patch get_video_features and forward
    original_get_video_features = model.model.get_video_features
    model.model.get_video_features = types.MethodType(
        create_get_video_features_with_da(original_get_video_features), model.model
    )
    model.model.forward = types.MethodType(create_forward_with_video_path(model.model), model.model)
    
    # Load processor and tokenizer
    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=True
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, 
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length, 
        padding_side="right", 
        use_fast=False,
        trust_remote_code=True
    )
    
    model.config.use_cache = False
    
    # Apply LoRA configuration from command line arguments
    target_modules_list = [m.strip() for m in model_args.lora_target_modules.split(',')]

    peft_config = LoraConfig(
        r=model_args.lora_r,
        lora_alpha=model_args.lora_alpha,
        target_modules=target_modules_list,
        lora_dropout=model_args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        modules_to_save=["cross_net"]  # Save cross_net with LoRA adapters
    )
    
    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
    
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    set_model_for_lora(model)
    
    # Create trainer and train
    data_module = make_supervised_data_module(processor, data_args=data_args)
    trainer = Trainer(model=model, processing_class=tokenizer, args=training_args, **data_module)
    
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("Checkpoint found, resuming training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    
    trainer.save_state()
    model.config.use_cache = True
    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    processor.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
