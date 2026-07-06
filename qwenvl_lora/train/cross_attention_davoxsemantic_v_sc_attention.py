import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict

class CameraImageVideoCrossAttention(nn.Module):
    """
    Cross-attention module that fuses camera tokens, image tokens, and video embeddings.

    Inputs:
        - deepstack_video_embeds (Q): (batch, 16, w*h, 2560) - 16-frame video features
        - camera_token (K):           (batch, 32, 1, 2048) - 32-frame camera parameters
        - image_token (V):            (batch, 32, patch_num, 2048) - 32-frame image features

    Output:
        - fused_video_embeds:         (batch, 16, w*h, 2560) - fused video features
    """

    def __init__(
            self,
            video_embed_dim: int = 2560,
            camera_dim: int = 2048,
            image_dim: int = 2048,
            num_heads: int = 8,
            dropout: float = 0.1,
            use_temporal_align: bool = True,
    ):
        super().__init__()

        self.video_embed_dim = video_embed_dim
        self.camera_dim = camera_dim
        self.image_dim = image_dim
        self.num_heads = num_heads
        self.head_dim = video_embed_dim // num_heads
        self.use_temporal_align = use_temporal_align

        assert video_embed_dim % num_heads == 0, "video_embed_dim must be divisible by num_heads"

        # Query projection (from deepstack_video_embeds)
        self.q_proj = nn.Linear(video_embed_dim, video_embed_dim)

        # Key projection (from camera_token)
        self.k_camera_proj = nn.Linear(camera_dim, video_embed_dim)

        # Value projection (from image_token)
        self.v_image_proj = nn.Linear(image_dim, video_embed_dim)

        # Temporal alignment: 32 frames -> 16 frames.
        # No extra parameters are needed; forward uses average pooling or sampling.

        # Output projection
        self.out_proj = nn.Linear(video_embed_dim, video_embed_dim)

        # Layer norm
        self.norm = nn.LayerNorm(video_embed_dim)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        self.scale = self.head_dim ** -0.5

    def temporal_align(
            self,
            camera_token: torch.Tensor,  # (B, 32, 1, D)
            image_token: torch.Tensor  # (B, 32, P, D)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Align 32-frame camera and image tokens to 16 frames.

        Returns:
            camera_aligned: (B, 16, 1, D)
            image_aligned:  (B, 16, P, D)
        """
        if camera_token.dim() == 3:
            B, T32, D_cam = camera_token.shape
            camera_token = camera_token.unsqueeze(2)
        elif camera_token.dim() == 4:
            B, T32, _, D_cam = camera_token.shape
        _, _, P, D_img = image_token.shape

        if self.use_temporal_align:
            # Average every two frames into one frame.
            # camera_token: (B, 32, 1, D) -> (B, 16, 1, D)
            camera_reshaped = camera_token.view(B, 16, 2, 1, D_cam)  # (B, 16, 2, 1, D)
            camera_aligned = camera_reshaped.mean(dim=2)  # (B, 16, 1, D)

            # image_token: (B, 32, P, D) -> (B, 16, P, D)
            image_reshaped = image_token.view(B, 16, 2, P, D_img)  # (B, 16, 2, P, D)
            image_aligned = image_reshaped.mean(dim=2)  # (B, 16, P, D)
        else:
            # Simple stride sampling: keep one frame every two frames.
            camera_aligned = camera_token[:, ::2, :, :]  # (B, 16, 1, D)
            image_aligned = image_token[:, ::2, :, :]  # (B, 16, P, D)

        return camera_aligned, image_aligned

    def forward(
            self,
            video_embeds: torch.Tensor,  # (B, 16, W*H, 2560)
            camera_token: torch.Tensor,  # (B, 32, 1, 2048)
            image_token: torch.Tensor,  # (B, 32, P, 2048)
            attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            video_embeds: Video features (B, 16, W*H, 2560)
            camera_token: Camera parameters (B, 32, 1, 2048)
            image_token: Image features (B, 32, P, 2048)
            attention_mask: Optional attention mask

        Returns:
            fused_embeds: Fused features (B, 16, W*H, 2560)
        """
        B, T16, WH, D_video = video_embeds.shape

        # Step 1: Temporal alignment (32 frames -> 16 frames)
        camera_aligned, image_aligned = self.temporal_align(camera_token, image_token)
        # camera_aligned: (B, 16, 1, 2048)
        # image_aligned:  (B, 16, P, 2048)

        # Step 2: Project to a shared feature dimension.
        # Query: from video embeds
        Q = self.q_proj(video_embeds)  # (B, 16, W*H, D_video)

        # Key: from camera tokens, repeated to match the number of image patches.
        K_camera = self.k_camera_proj(camera_aligned)  # (B, 16, 1, D_video)
        _, _, P, _ = image_aligned.shape
        K_camera = K_camera.repeat(1, 1, P, 1)  # (B, 16, P, D_video) - repeated to P patches

        # Value: from image token
        V_image = self.v_image_proj(image_aligned)  # (B, 16, P, D_video)

        # Step 3: Fuse K and V by adding camera and image features.
        # K: camera information plus image positional information.
        K = K_camera + V_image  # (B, 16, P, D_video) - additive fusion
        V = V_image  # (B, 16, P, D_video) - values use image features

        # Step 4: Multi-head attention
        # Reshape for multi-head: (B, T, N, D) -> (B, T, N, num_heads, head_dim)
        Q = Q.reshape(B, T16, WH, self.num_heads, self.head_dim)
        K = K.reshape(B, T16, -1, self.num_heads, self.head_dim)  # (B, 16, 1+P, H, D_h)
        V = V.reshape(B, T16, -1, self.num_heads, self.head_dim)

        # Transpose for attention: (B, T, num_heads, N, head_dim)
        Q = Q.permute(0, 1, 3, 2, 4)  # (B, 16, H, W*H, D_h)
        K = K.permute(0, 1, 3, 2, 4)  # (B, 16, H, 1+P, D_h)
        V = V.permute(0, 1, 3, 2, 4)  # (B, 16, H, 1+P, D_h)

        # Attention scores: (B, T, H, W*H, 1+P)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        # Numerical stability: clamp overly large values.
        attn_scores = torch.clamp(attn_scores, min=-50, max=50)

        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention: (B, T, H, W*H, D_h)
        attn_output = torch.matmul(attn_weights, V)

        # Reshape back: (B, T, W*H, num_heads, head_dim) -> (B, T, W*H, D_video)
        attn_output = attn_output.permute(0, 1, 3, 2, 4).contiguous()
        attn_output = attn_output.reshape(B, T16, WH, D_video)

        # Step 5: Output projection
        output = self.out_proj(attn_output)
        output = self.dropout(output)

        # Step 6: Residual connection + Layer norm
        output = self.norm(output + video_embeds)

        # Detect NaNs for debugging.
        if torch.isnan(output).any():
            print("[Warning] NaN detected in cross_net output!")
            print(f"  - video_embeds has NaN: {torch.isnan(video_embeds).any()}")
            print(f"  - Q has NaN: {torch.isnan(Q).any()}")
            print(f"  - attn_scores has NaN: {torch.isnan(attn_scores).any()}")

        return output
# ==========================================
# Part 1: Core Geometry Computation (Physical Binding Strategy)
# ==========================================

class CameraImageVideoCrossAttention(nn.Module):
    """
    Cross-attention module that fuses camera tokens, image tokens, and video embeddings.

    Inputs:
        - deepstack_video_embeds (Q): (batch, 16, w*h, 2560) - 16-frame video features
        - camera_token (K):           (batch, 32, 1, 2048) - 32-frame camera parameters
        - image_token (V):            (batch, 32, patch_num, 2048) - 32-frame image features

    Output:
        - fused_video_embeds:         (batch, 16, w*h, 2560) - fused video features
    """

    def __init__(
            self,
            video_embed_dim: int = 2560,
            camera_dim: int = 2048,
            image_dim: int = 2048,
            num_heads: int = 8,
            dropout: float = 0.1,
            use_temporal_align: bool = True,
    ):
        super().__init__()

        self.video_embed_dim = video_embed_dim
        self.camera_dim = camera_dim
        self.image_dim = image_dim
        self.num_heads = num_heads
        self.head_dim = video_embed_dim // num_heads
        self.use_temporal_align = use_temporal_align

        assert video_embed_dim % num_heads == 0, "video_embed_dim must be divisible by num_heads"

        # Query projection (from deepstack_video_embeds)
        self.q_proj = nn.Linear(video_embed_dim, video_embed_dim)

        # Key projection (from camera_token)
        self.k_camera_proj = nn.Linear(camera_dim, video_embed_dim)

        # Value projection (from image_token)
        self.v_image_proj = nn.Linear(image_dim, video_embed_dim)

        # Temporal alignment: 32 frames -> 16 frames.
        # No extra parameters are needed; forward uses average pooling or sampling.

        # Output projection
        self.out_proj = nn.Linear(video_embed_dim, video_embed_dim)

        # Layer norm
        self.norm = nn.LayerNorm(video_embed_dim)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        self.scale = self.head_dim ** -0.5

    def temporal_align(
            self,
            camera_token: torch.Tensor,  # (B, 32, 1, D)
            image_token: torch.Tensor  # (B, 32, P, D)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Align 32-frame camera and image tokens to 16 frames.

        Returns:
            camera_aligned: (B, 16, 1, D)
            image_aligned:  (B, 16, P, D)
        """
        if camera_token.dim() == 3:
            B, T32, D_cam = camera_token.shape
            camera_token = camera_token.unsqueeze(2)
        elif camera_token.dim() == 4:
            B, T32, _, D_cam = camera_token.shape
        _, _, P, D_img = image_token.shape

        if self.use_temporal_align:
            # Average every two frames into one frame.
            # camera_token: (B, 32, 1, D) -> (B, 16, 1, D)
            camera_reshaped = camera_token.view(B, 16, 2, 1, D_cam)  # (B, 16, 2, 1, D)
            camera_aligned = camera_reshaped.mean(dim=2)  # (B, 16, 1, D)

            # image_token: (B, 32, P, D) -> (B, 16, P, D)
            image_reshaped = image_token.view(B, 16, 2, P, D_img)  # (B, 16, 2, P, D)
            image_aligned = image_reshaped.mean(dim=2)  # (B, 16, P, D)
        else:
            # Simple stride sampling: keep one frame every two frames.
            camera_aligned = camera_token[:, ::2, :, :]  # (B, 16, 1, D)
            image_aligned = image_token[:, ::2, :, :]  # (B, 16, P, D)

        return camera_aligned, image_aligned

    def forward(
            self,
            video_embeds: torch.Tensor,  # (B, 16, W*H, 2560)
            camera_token: torch.Tensor,  # (B, 32, 1, 2048)
            image_token: torch.Tensor,  # (B, 32, P, 2048)
            attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            video_embeds: Video features (B, 16, W*H, 2560)
            camera_token: Camera parameters (B, 32, 1, 2048)
            image_token: Image features (B, 32, P, 2048)
            attention_mask: Optional attention mask

        Returns:
            fused_embeds: Fused features (B, 16, W*H, 2560)
        """
        B, T16, WH, D_video = video_embeds.shape

        # Step 1: Temporal alignment (32 frames -> 16 frames)
        camera_aligned, image_aligned = self.temporal_align(camera_token, image_token)
        # camera_aligned: (B, 16, 1, 2048)
        # image_aligned:  (B, 16, P, 2048)

        # Step 2: Project to a shared feature dimension.
        # Query: from video embeds
        Q = self.q_proj(video_embeds)  # (B, 16, W*H, D_video)

        # Key: from camera tokens, repeated to match the number of image patches.
        K_camera = self.k_camera_proj(camera_aligned)  # (B, 16, 1, D_video)
        _, _, P, _ = image_aligned.shape
        K_camera = K_camera.repeat(1, 1, P, 1)  # (B, 16, P, D_video) - repeated to P patches

        # Value: from image token
        V_image = self.v_image_proj(image_aligned)  # (B, 16, P, D_video)

        # Step 3: Fuse K and V by adding camera and image features.
        # K: camera information plus image positional information.
        K = K_camera + V_image  # (B, 16, P, D_video) - additive fusion
        V = V_image  # (B, 16, P, D_video) - values use image features

        # Step 4: Multi-head attention
        # Reshape for multi-head: (B, T, N, D) -> (B, T, N, num_heads, head_dim)
        Q = Q.reshape(B, T16, WH, self.num_heads, self.head_dim)
        K = K.reshape(B, T16, -1, self.num_heads, self.head_dim)  # (B, 16, 1+P, H, D_h)
        V = V.reshape(B, T16, -1, self.num_heads, self.head_dim)

        # Transpose for attention: (B, T, num_heads, N, head_dim)
        Q = Q.permute(0, 1, 3, 2, 4)  # (B, 16, H, W*H, D_h)
        K = K.permute(0, 1, 3, 2, 4)  # (B, 16, H, 1+P, D_h)
        V = V.permute(0, 1, 3, 2, 4)  # (B, 16, H, 1+P, D_h)

        # Attention scores: (B, T, H, W*H, 1+P)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        # Numerical stability: clamp overly large values.
        attn_scores = torch.clamp(attn_scores, min=-50, max=50)

        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention: (B, T, H, W*H, D_h)
        attn_output = torch.matmul(attn_weights, V)

        # Reshape back: (B, T, W*H, num_heads, head_dim) -> (B, T, W*H, D_video)
        attn_output = attn_output.permute(0, 1, 3, 2, 4).contiguous()
        attn_output = attn_output.reshape(B, T16, WH, D_video)

        # Step 5: Output projection
        output = self.out_proj(attn_output)
        output = self.dropout(output)

        # Step 6: Residual connection + Layer norm
        output = self.norm(output+video_embeds)

        # Detect NaNs for debugging.
        if torch.isnan(output).any():
            print("[Warning] NaN detected in cross_net output!")
            print(f"  - video_embeds has NaN: {torch.isnan(video_embeds).any()}")
            print(f"  - Q has NaN: {torch.isnan(Q).any()}")
            print(f"  - attn_scores has NaN: {torch.isnan(attn_scores).any()}")

        return output

class LogFourier3DPosition(nn.Module):
    def __init__(self, output_dim, num_bands=64, max_resolution=100.0):
        super().__init__()
        # start_freq covers large scales, e.g., 100 meters; end_freq covers fine details, e.g., 1 cm.
        start_freq = 1.0 / max_resolution
        end_freq = 1.0 / 0.01 
        
        self.register_buffer(
            "bands", 
            torch.logspace(math.log10(start_freq), math.log10(end_freq), steps=num_bands, base=10.0)
        )
        # Project 3 (xyz) * 2 (sin/cos) * num_bands features to the target dimension.
        self.proj = nn.Linear(3 * 2 * num_bands, output_dim)

    def forward(self, xyz):
        # xyz shape: [B, T, L, 3]
        B, T, L, _ = xyz.shape
        xyz = xyz.float()
        # [1, 1, 1, num_bands]
        bands = self.bands.view(1, 1, 1, -1)
        # [B, T, L, 3, num_bands]
        x = xyz.unsqueeze(-1) * bands * 2 * math.pi
        
        fourier_feats = torch.cat([torch.sin(x), torch.cos(x)], dim=-1) # [B, T, L, 3, 2*num_bands]
        fourier_feats = fourier_feats.view(B, T, L, -1) # [B, T, L, 3*2*num_bands]
        
        fourier_feats = fourier_feats.to(dtype=self.proj.weight.dtype)
        return self.proj(fourier_feats)

class CrossAttentionFeatureFusion(nn.Module):
    def __init__(self, query_dim=2560, context_dim=32, num_heads=8, dropout=0.1, pos_embed_dim=128):
        """
        Args:
            query_dim: Video feature dimension, e.g., 2560.
            context_dim: Conditioning feature dimension, e.g., 32 for a 32-channel input.
            num_heads: Number of attention heads.
        """
        super().__init__()
        
        self.pos_encoder = LogFourier3DPosition(output_dim=pos_embed_dim)

        assert query_dim % num_heads == 0, f"query_dim {query_dim} must be divisible by num_heads {num_heads}"
        
        self.num_heads = num_heads
        self.head_dim = query_dim // num_heads 
        self.scale = self.head_dim ** -0.5
        
        inner_dim = query_dim 

        # 1. Projection layers.

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)   
        self.to_k = nn.Linear(context_dim+pos_embed_dim, inner_dim, bias=False) 
        self.to_v = nn.Linear(context_dim+pos_embed_dim, inner_dim, bias=False) 

        # 2. Output layer.
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )
        
        # 3. Normalization layer.
        self.norm = nn.LayerNorm(query_dim)

    def _process_context(self, context, batch_size):
        """
        Process the context input.
        Input: [32, 32, 27, 36] (T, C, H, W)
        Output: [B, T, H*W, C], preserving the input frame count.
        """
        # 1. Add the batch dimension.
        if context.dim() == 4:
            context = context.unsqueeze(0) # [1, 32, 32, 27, 36]
        
        if context.shape[0] != batch_size:
            context = context.expand(batch_size, -1, -1, -1, -1)

        # 2. Reorder dimensions: [B, T, C, H, W] -> [B, T, H, W, C]
        context = context.permute(0, 1, 3, 4, 2) 

        
        # 4. Flatten spatial dimensions: [B, T, H, W, C] -> [B, T, H*W, C]
        B, T, H, W, C = context.shape
        context = context.reshape(B, T, H * W, C)
        
        return context

    def forward(self, x, context, world_points):
        """
        x:       [B, 32, L, D] -> [1, 32, 300, 2560] (input is expanded to 32 frames)
        context: [T, C, H, W]  -> [32, 32, 27, 36]
        Returns: [B, 16, L, D] -> [1, 16, 300, 2560] (output is compressed back to 16 frames)
        """
        B, T, L, D = x.shape  # T is 32 here.
        
        # --- Step 0: Preprocess context ---
        # Context keeps 32 frames here, matching x.
        context_processed = self._process_context(context, batch_size=B) # [B, 32, 972, 32]

        wp_flat = world_points.reshape(B, T, -1, 3)
        pos_embeds = self.pos_encoder(wp_flat)

        context_processed = torch.cat([context_processed, pos_embeds], dim=-1)

        # Merge batch and time for parallel computation.
        # x_flat: [32, 300, 2560]
        x_flat = x.reshape(B * T, L, D) 
        # context_flat: [32, 972, 32]
        context_flat = context_processed.reshape(B * T, -1, context_processed.shape[-1])



        # --- Step 1: Projection ---
        q = self.to_q(x_flat)       
        k = self.to_k(context_flat) 
        v = self.to_v(context_flat) 

        # --- Step 2: Split into attention heads ---
        q = q.view(B * T, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B * T, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B * T, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # --- Step 3: Flash attention over 32 frames in parallel ---
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)

        # --- Step 4: Restore shape ---
        out = out.transpose(1, 2).contiguous().view(B * T, -1, D)
        out = self.to_out(out) 

        # --- Step 5: Residual connection at the 32-frame scale ---
        out = out.reshape(B, T, L, D) # [1, 32, 300, 2560]
        out = self.norm(x + out)      # Residual addition.

        # --- Step 6: Temporal compression (32 frames -> 16 frames) ---
        # Equivalent target operation: qwen_final = qwen_fused.view(B, T_q, 2, L_q, -1).mean(dim=2).
        # Here T=32, so reshape to (B, 16, 2, L, D).
        target_T = T // 2 # 16
        
        # [1, 16, 2, 300, 2560] -> mean(dim=2) -> [1, 16, 300, 2560]
        out = out.view(B, target_T, 2, L, D).mean(dim=2)

        return out

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Tuple
import numpy as np

# ==========================================
# Part 1: Geometry Projection Helper Functions
# ==========================================

def pad_extrinsics(extrinsics):
    """Ensure extrinsics are 4x4 matrices."""
    if extrinsics.shape[-2:] == (3, 4):
        batch_dims = extrinsics.shape[:-2] 
        bottom = torch.tensor([0, 0, 0, 1], device=extrinsics.device, dtype=extrinsics.dtype)
        view_shape = [1] * (len(batch_dims) + 1) + [4]
        bottom = bottom.view(view_shape).expand(list(batch_dims) + [1, 4])
        return torch.cat([extrinsics, bottom], dim=-2)
    return extrinsics

# ==========================================
# Part 2: Core Projection Logic with High-Precision Grid Sampling
# ==========================================

def vectorized_compute_voxel_ids(depth_maps, intrinsics, extrinsics, 
                                 target_hw, voxel_size=0.05):
    """
    Use grid_sample for sub-pixel-aligned voxel ID computation.
    """
    # Ensure depth maps have shape (B, N, H, W).
    if depth_maps.dim() == 5 and depth_maps.shape[-1] == 1:
        depth_maps = depth_maps.squeeze(-1)
        
    device = depth_maps.device
    B, N, H_depth, W_depth = depth_maps.shape
    H_target, W_target = target_hw
    
    # 1. Build a normalized grid in [-1, 1].
    ys = torch.linspace(-1, 1, H_target, device=device)
    xs = torch.linspace(-1, 1, W_target, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    
    # (B*N, H_target, W_target, 2)
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B*N, -1, -1, -1)
    
    # 2. Sample depth with bilinear interpolation.
    depth_reshaped = depth_maps.view(B*N, 1, H_depth, W_depth)
    sampled_depth = F.grid_sample(
        depth_reshaped.float(), grid, mode='bilinear', padding_mode='border', align_corners=False
    ).view(B, N, H_target, W_target)
    
    # 3. Map back to pixel coordinates for back-projection.
    # map [-1, 1] to [0, W-1]
    u_pixel = (grid_x + 1) / 2 * (W_depth - 1)
    v_pixel = (grid_y + 1) / 2 * (H_depth - 1)
    u_pixel = u_pixel.view(1, 1, H_target, W_target).expand(B, N, -1, -1)
    v_pixel = v_pixel.view(1, 1, H_target, W_target).expand(B, N, -1, -1)
    
    # 4. Back-project to camera coordinates.
    ones = torch.ones_like(u_pixel)
    pixel_coords = torch.stack([u_pixel, v_pixel, ones], dim=-1).view(B, N, -1, 3)
    
    inv_K = torch.linalg.inv(intrinsics.float()) 
    cam_points = torch.matmul(inv_K, pixel_coords.transpose(-2, -1))
    flat_depth = sampled_depth.view(B, N, 1, -1)
    cam_points = cam_points * flat_depth
    
    # 5. Transform to world coordinates.
    ones_row = torch.ones(B, N, 1, cam_points.shape[-1], device=device)
    cam_points_h = torch.cat([cam_points, ones_row], dim=2)
    c2w = torch.linalg.inv(pad_extrinsics(extrinsics.float()))
    world_points = torch.matmul(c2w, cam_points_h)[:, :, :3, :]
    world_points = world_points.transpose(2, 3).view(B, N, H_target, W_target, 3)
    # print(f"3D Range (m) -> X:[{world_points[..., 0].min().item():.3f}, {world_points[..., 0].max().item():.3f}] ({(world_points[..., 0].max() - world_points[..., 0].min()).item():.3f}m) | Y:[{world_points[..., 1].min().item():.3f}, {world_points[..., 1].max().item():.3f}] ({(world_points[..., 1].max() - world_points[..., 1].min()).item():.3f}m) | Z:[{world_points[..., 2].min().item():.3f}, {world_points[..., 2].max().item():.3f}] ({(world_points[..., 2].max() - world_points[..., 2].min()).item():.3f}m)")
    
    # 6. Voxel Hashing
    valid_mask = (sampled_depth > 0.1) & (sampled_depth < 80.0)
    
    offset = 50000 
    voxel_coords = torch.floor(world_points / voxel_size).long()
    
    x = voxel_coords[..., 0] + offset
    y = voxel_coords[..., 1] + offset
    z = voxel_coords[..., 2] + offset
    
    # Hash voxel coordinates with large prime multipliers.
    voxel_ids = x * 73856093 + y * 19349663 + z * 83492791
    voxel_ids[~valid_mask] = -1
    
    return voxel_ids,world_points



def extract_token_voxel_ids_optimized(qwen_tokens, image_tokens, depth_maps, intrinsics, extrinsics,
                                    image_original_size, voxel_size):
    """
    [Final Solution] Physical binding strategy with integer indexing.
    """
    # print("--> Using Physical Binding Strategy (Integer Index Gathering)...")
    
    # 1. Compute image-token voxel IDs as the high-resolution reference.
    # Assume each image token corresponds to a 14x14 patch.
    H_img_orig, W_img_orig = image_original_size
    H_i, W_i = H_img_orig // 14, W_img_orig // 14
    
    # Ensure the number of image tokens is correct.
    expected_img_tokens = H_i * W_i
    actual_img_tokens = image_tokens.shape[2]
    
    # Automatically adjust the grid size to match the token count.
    if expected_img_tokens != actual_img_tokens:
        # print(f"[Warning] Image Token count mismatch! Expected {H_i}x{W_i}={expected_img_tokens}, got {actual_img_tokens}")
        # If it does not match, infer the true grid size while preserving aspect ratio.
        ratio = W_img_orig / H_img_orig
        H_i = int(np.sqrt(actual_img_tokens / ratio))
        W_i = int(actual_img_tokens // H_i)
        # print(f" -> Auto-inferred Image Grid: {H_i}x{W_i} (= {H_i*W_i} tokens)")

    image_ids,world_points = vectorized_compute_voxel_ids(
        depth_maps, intrinsics, extrinsics,
        target_hw=(H_i, W_i),
        voxel_size=voxel_size
    ) # (B, N, H_i, W_i)
    
    # 2. Bind Qwen tokens to image-token locations.
    # Qwen token shape: (B, N, H_q, W_q, C)
    H_q, W_q = qwen_tokens.shape[2], qwen_tokens.shape[3] 
    
    # Generate image-grid indices corresponding to the Qwen grid.
    idx_h = torch.linspace(0, H_i - 1, H_q, device=depth_maps.device).long()
    idx_w = torch.linspace(0, W_i - 1, W_q, device=depth_maps.device).long()
    
    # Gather
    sampled_h = torch.index_select(image_ids, 2, idx_h) # (B, N, H_q, W_i)
    qwen_ids = torch.index_select(sampled_h, 3, idx_w)  # (B, N, H_q, W_q)
    
    # print(f"--> Qwen IDs gathered from Image IDs map using nearest indices.")
    # print(f"    Qwen Grid: {H_q}x{W_q}, Source Image Grid: {H_i}x{W_i}")
    
    return {'qwen_voxel_ids': qwen_ids, 'image_voxel_ids': image_ids},world_points




class VoxelAwareAttention(nn.Module):
    """
    Sparse physical attention between Qwen tokens and image tokens.
    Attention is computed only when both tokens belong to the same 3D voxel.
    """
    def __init__(
            self,
            qwen_dim: int = 2560,
            image_dim: int = 2048,
            num_heads: int = 8,
            dropout: float = 0.1,
            voxel_size: float = 0.5, 
    ):
        super().__init__()

        self.qwen_dim = qwen_dim
        self.image_dim = image_dim
        self.num_heads = num_heads
        self.head_dim = qwen_dim // num_heads
        self.voxel_size = voxel_size
        self.scale = self.head_dim ** -0.5

        assert qwen_dim % num_heads == 0

        self.q_proj = nn.Linear(qwen_dim, qwen_dim)
        self.k_proj = nn.Linear(image_dim, qwen_dim)
        self.v_proj = nn.Linear(image_dim, qwen_dim)
        self.out_proj = nn.Linear(qwen_dim, qwen_dim)
        
        self.norm = nn.LayerNorm(qwen_dim)
        self.dropout = nn.Dropout(dropout)

    def create_voxel_mask(self, q_ids, k_ids):
        """
        Generate a strict physical mask.
        q_ids: (B, T, L_q)
        k_ids: (B, T, L_k)
        Returns: (B, T, 1, L_q, L_k)
        """
        # (B, T, L_q, 1) == (B, T, 1, L_k) -> (B, T, L_q, L_k)
        # True only when voxel IDs are equal.

        mask = (q_ids.unsqueeze(-1) == k_ids.unsqueeze(-2))
        
        # Exclude invalid regions with ID=-1, such as background, sky, or invalid depth.
        valid_q = (q_ids != -1).unsqueeze(-1)
        valid_k = (k_ids != -1).unsqueeze(-2)
        mask = mask & valid_q & valid_k
        
        # Add the head dimension for broadcasting: (B, T, 1, L_q, L_k).
        return mask.unsqueeze(2)

    def _attention_forward(self, qwen_tokens, image_tokens, camera_tokens, voxel_mask):
        """
        Pure attention computation for easier checkpointing.
        """
        B, T, L_q, _ = qwen_tokens.shape
        _, _, L_k, _ = image_tokens.shape
        # print(camera_tokens.shape,'camera_tokens',image_tokens.shape)
        # camera_tokens = camera_tokens.unsqueeze(2).expand(-1, -1, L_k, -1)

        if camera_tokens.dim() == 3:
            camera_tokens = camera_tokens.unsqueeze(2).expand(-1, -1, L_k, -1)
        elif camera_tokens.dim() == 4:
            camera_tokens = camera_tokens.expand(-1, -1, L_k, -1)
    
        Q = self.q_proj(qwen_tokens).view(B, T, L_q, self.num_heads, self.head_dim).transpose(2, 3)
        K = self.k_proj(image_tokens+camera_tokens).view(B, T, L_k, self.num_heads, self.head_dim).transpose(2, 3)
        V = self.v_proj(image_tokens).view(B, T, L_k, self.num_heads, self.head_dim).transpose(2, 3)

        # 1. Compute raw attention scores.
        # (B, T, H, Lq, Lk)
        attn_scores = torch.matmul(Q, K.transpose(-1, -2)) * self.scale

        # 2. Apply the physical mask.
        # If tokens are not in the same voxel, set the score to negative infinity so softmax yields 0.
        if voxel_mask is not None:
            # Use -1e9 instead of -inf for numerical stability.
            # print('attn_scores.shape,voxel_mask.shape',attn_scores.shape,voxel_mask.shape)
            # print(attn_scores[0,0,0,:2,:],attn_scores[:,:,:,0,:].shape)
            # print(voxel_mask[0,0,0,:2,:],voxel_mask[:,:,:,0,:].shape)
            attn_scores = attn_scores.masked_fill(~voxel_mask, -1e9)
            # print(attn_scores[0,0,0,:2,:])

        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # 3. Handle isolated points where no image token shares the same voxel as the Qwen token.
        # In this case, the full row is masked and softmax produces NaNs; replace them with 0.
        attn_weights = torch.nan_to_num(attn_weights, 0.0)
        
        attn_weights = self.dropout(attn_weights)

        # 4. Aggregate values.
        out = torch.matmul(attn_weights, V)
        out = out.transpose(2, 3).contiguous().view(B, T, L_q, self.qwen_dim)
        out = self.out_proj(out)
        return out

    def forward(
            self,
            qwen_tokens: torch.Tensor,      # (B, 16, Hq*Wq, D)
            image_tokens: torch.Tensor,     # (B, 32, Hi*Wi, D)
            camera_tokens: torch.Tensor,
            depth_maps: torch.Tensor,       # (B, 32, H_raw, W_raw)
            intrinsics: torch.Tensor,
            extrinsics: torch.Tensor,
            qwen_size: Tuple[int, int] = (15, 20),
            image_size: Tuple[int, int] = (27, 36),
    ) -> torch.Tensor:
        
        B, T_q, L_q, C_q = qwen_tokens.shape
        _, T_i, L_i, _ = image_tokens.shape

        # -------------------------------------------------------
        # 1. Compute voxel IDs with separate projection for geometric alignment.
        # -------------------------------------------------------
        # Compute voxel IDs separately on the Qwen grid and the image grid.
        # This gives each Qwen query its own precise 3D coordinate rather than estimating it via gather.
        qwen_h,qwen_w = qwen_size
        qwen_tokens = qwen_tokens.view(B, T_q, qwen_h, qwen_w, C_q)  # This shape assumption should be checked.


        H_orig, W_orig = depth_maps.shape[2], depth_maps.shape[3]
        result,world_points = extract_token_voxel_ids_optimized(
            qwen_tokens, image_tokens, depth_maps, intrinsics, extrinsics,
            image_original_size=(H_orig, W_orig),
            voxel_size=self.voxel_size
        )
        
        q_ids = result['qwen_voxel_ids']
        k_ids = result['image_voxel_ids']

        # -------------------------------------------------------
        # 2. Align the Qwen token timeline (16 -> 32).
        # -------------------------------------------------------

        if T_q * 2 == T_i:
            qwen_expanded = qwen_tokens.repeat_interleave(2, dim=1).view(B, T_i, L_q, -1)
        elif T_q == T_i:
            qwen_expanded = qwen_tokens
        else:
            raise ValueError(f"Frame mismatch: Qwen {T_q}, Image {T_i}")

        # -------------------------------------------------------
        # 3. Create the mask; it is small, only 300x972.
        # -------------------------------------------------------
        voxel_mask = self.create_voxel_mask(q_ids.flatten(2), k_ids.flatten(2))

        # -------------------------------------------------------
        # 4. Checkpointed attention to save memory.
        # -------------------------------------------------------
        attn_out = self._attention_forward(qwen_expanded, image_tokens, camera_tokens, voxel_mask)

        # -------------------------------------------------------
        # 5. Residual connection and temporal recovery (32 -> 16).
        # -------------------------------------------------------
        attn_out = self.dropout(attn_out)
        qwen_fused = self.norm(qwen_expanded + attn_out)

        # if T_q * 2 == T_i:
        #     # Simple average pooling back to the original frame rate.
        #     qwen_final = qwen_fused.view(B, T_q, 2, L_q, -1).mean(dim=2)
        # else:
        #     qwen_final = qwen_fused
            
        return qwen_fused,world_points

class DualStreamCameraImageVideoFusion(nn.Module):
    def __init__(
            self,
            video_embed_dim: int = 2560, # Qwen dim (Query)
            image_dim: int = 2048,       # Image dim
            camera_dim: int = 2048,      # Camera dim
            semantic_dim:int=32,
            num_heads: int = 8,
            dropout: float = 0.1,
            voxel_size: float = 0.5,
            pos_embed_dim: int=128,
    ):
        super().__init__()


        self.vox_attention = VoxelAwareAttention(qwen_dim=video_embed_dim, image_dim=image_dim, num_heads=num_heads, dropout=dropout, voxel_size=voxel_size)
        self.cross_attention = CrossAttentionFeatureFusion(query_dim=video_embed_dim, context_dim=semantic_dim, num_heads=num_heads, pos_embed_dim=pos_embed_dim)


    def forward(
            self,
            # Features
            video_embeds: torch.Tensor,     # (B, 16, Hq*Wq, D_video)
            image_token: torch.Tensor,      # (B, 32, Hi*Wi, D_image)
            camera_token: torch.Tensor,     # (B, 32, 1, D_cam)
            
            # Geometry
            depth_maps: torch.Tensor,       # (B, 32, H, W)
            intrinsics: torch.Tensor,       # (B, 32, 3, 3)
            extrinsics: torch.Tensor,       # (B, 32, 3, 4)
            
            # Meta
            H: int, 
            W: int,

            semantic_feats: torch.Tensor, 
    ) -> torch.Tensor:
        qwen_grid_size = (H // 32, W // 32)
        image_H,image_W = depth_maps.shape[2:]
        image_grid_size =(image_H//14,image_W//14)
        final_output, world_points = self.vox_attention(video_embeds, image_token, camera_token, depth_maps, intrinsics, extrinsics, qwen_grid_size, qwen_grid_size) 
        final_output = self.cross_attention(final_output, semantic_feats, world_points)
        
        return final_output



    
# 
