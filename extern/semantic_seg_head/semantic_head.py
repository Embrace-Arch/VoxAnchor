"""
Lightweight RGB-D U-Net Fusion Head
防止上采样问题的核心策略：
1. U-Net 架构：利用 Skip Connections 将高分辨率细节直接传导到输出层。
2. 多模态引导：同时利用 RGB (纹理) 和 Depth (几何) 修正上采样。
3. 门控精修：Gate 机制让网络自动判断"哪里该锐利(边缘)，哪里该平滑(内部)"。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthEncoder(nn.Module):
    """
    轻量级深度编码器：提取几何边界
    Output: [1/1, 1/4, 1/8, 1/16]
    """
    def __init__(self):
        super().__init__()
        # Level 0: 1/1 全分辨率 (保留最锐利的物理边缘)
        self.conv_0 = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(True)
        )
        # Level 1: 1/4
        self.conv_4 = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True)
        )
        # Level 2: 1/8
        self.conv_8 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(True)
        )
        # Level 3: 1/16
        self.conv_16 = nn.Sequential(
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(True)
        )

    def forward(self, depth, h_14, w_14):
        d_0 = self.conv_0(depth)        # [B, 16, H, W]
        d_4 = self.conv_4(d_0)          # [B, 64, H/4, W/4]
        d_8 = self.conv_8(d_4)          # [B, 128, H/8, W/8]
        d_16 = self.conv_16(d_8)        # [B, 256, H/16, W/16]
        
        # 强制对齐到 DA3 尺寸 (1/14) 和中间尺寸 (1/7)
        d_14 = F.interpolate(d_16, size=(h_14, w_14), mode='bilinear', align_corners=False)
        d_7 = F.interpolate(d_8, size=(h_14*2, w_14*2), mode='bilinear', align_corners=False)
        
        return d_0, d_4, d_7, d_14


class RGBEncoder(nn.Module):
    """
    [新增] 轻量级 RGB 编码器 (U-Net Encoder 部分)
    作用：提供颜色和纹理信息，防止"同几何异色"物体粘连。
    """
    def __init__(self):
        super().__init__()
        # Level 0: 1/1 (Stride 1) - 提取像素级纹理
        self.conv_0 = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(True),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(True)
        )
        # Level 1: 1/4 (Stride 4)
        self.conv_4 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True)
        )
        # Level 2: 1/8 (Stride 2)
        self.conv_8 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(True)
        )

    def forward(self, rgb, h_14, w_14):
        # RGB 输入 [B, 3, H, W]
        r_0 = self.conv_0(rgb)  # [B, 32, H, W]
        r_4 = self.conv_4(r_0)  # [B, 64, H/4, W/4]
        r_8 = self.conv_8(r_4)  # [B, 128, H/8, W/8]
        
        # 对齐中间尺寸 (1/7)
        r_7 = F.interpolate(r_8, size=(h_14*2, w_14*2), mode='bilinear', align_corners=False)
        
        return r_0, r_4, r_7


class GatedRefinementBlock(nn.Module):
    """
    门控精修块 (Smart Skip Connection)
    将 Low-Res 语义特征 与 High-Res (RGB+Depth) 引导特征融合
    """
    def __init__(self, low_channels, guide_channels, out_channels):
        super().__init__()
        # 融合层：将上采样后的特征与引导特征拼接
        self.fusion = nn.Sequential(
            nn.Conv2d(low_channels + guide_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True)
        )
        # 门控 (Gate)：学习一个 0~1 的权重图
        self.gate = nn.Sequential(
            nn.Conv2d(out_channels, 1, 1),
            nn.Sigmoid()
        )
        # 精修层：产生残差修正
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        
        # 投影层：如果输入输出通道不一致，需要投影
        self.proj = nn.Conv2d(low_channels, out_channels, 1) if low_channels != out_channels else nn.Identity()

    def forward(self, low_res, guide_feat):
        """
        Args:
            low_res: [B, C_low, H_low, W_low] - 低分辨率语义特征
            guide_feat: [B, C_guide, H_high, W_high] - 高分辨率引导特征 (RGB+Depth)
        
        Returns:
            refined: [B, C_out, H_high, W_high] - 精修后的特征
        """
        # 1. 上采样低分辨率特征
        target_h, target_w = guide_feat.shape[-2:]
        low_up = F.interpolate(low_res, size=(target_h, target_w), mode='bilinear', align_corners=False)
        
        # 2. 投影到输出通道（如果需要）
        low_up_proj = self.proj(low_up)
        
        # 3. 拼接 Skip Connection
        combined = torch.cat([low_up, guide_feat], dim=1)
        fused = self.fusion(combined)
        
        # 4. 门控残差修正
        # Gate=1 表示需要利用 RGB/Depth 强力修正 (通常是边缘)
        # Gate=0 表示保留原始语义 (通常是物体内部)
        g = self.gate(fused)
        return low_up_proj + g * self.refine(fused)


class FusionSegHead(nn.Module):
    """
    RGB-D U-Net 分割头
    
    特点：
    - 双流Encoder (RGB + Depth)
    - 多级Skip Connections
    - 门控精修机制
    - 全分辨率输出 (消除插值模糊)
    """
    def __init__(self, 
                 da3_channels=[3072], 
                 embedding_dim=16, 
                 features=256,
                 **kwargs):
        super().__init__()
        

        
        # --- 1. Encoders (U-Net Left) ---
        self.depth_encoder = DepthEncoder()
        self.rgb_encoder = RGBEncoder()

        
        # --- 2. DA3 Projections ---
        # Layer 9, 25, 39
        self.proj_l9 = nn.Conv2d(da3_channels[0], features, 1)
        self.proj_l25 = nn.Conv2d(da3_channels[0], features, 1)
        self.proj_l39 = nn.Conv2d(da3_channels[0], features, 1)

        
        # --- 3. Decoder (U-Net Right) ---
        
        # Stage 1: 1/14 语义底座
        # 输入: DA3(3层) + Depth(1/14)
        self.fusion_14 = nn.Sequential(
            nn.Conv2d(features*3 + 256, features*2, 3, padding=1, bias=False),
            nn.BatchNorm2d(features*2), nn.ReLU(True),
            nn.Conv2d(features*2, features, 3, padding=1)
        )
        
        # Stage 2: 1/7 精修
        # Guide: Depth(128) + RGB(128) = 256
        self.refine_7 = GatedRefinementBlock(features, 128 + 128, features)
        
        # Stage 3: 1/4 精修
        # Guide: Depth(64) + RGB(64) = 128
        self.refine_4 = GatedRefinementBlock(features, 64 + 64, features)
        
        # Stage 4: 1/1 终极精修 (全分辨率)
        # Guide: Depth(16) + RGB(32) = 48
        # 输出通道压缩到 32 以省显存
        self.refine_1 = GatedRefinementBlock(features, 16 + 32, 32)
        
        # Output Head
        self.emb_head = nn.Conv2d(32, embedding_dim, 1)

    def forward(self, da3_feats, depth, H, W, rgb_images):
        """
        Args:
            da3_feats: dict {'layer_9': [B,C,H/14,W/14], 'layer_25': ..., 'layer_39': ...}
            depth: [B, 1, H, W]
            H, W: 原始图像尺寸
            rgb_images: [B, 3, H, W] 原始RGB图像 (需要归一化到[0,1])
        
        Returns:
            embedding: [B, 16, H, W] - 全分辨率的embedding
        """
        # --- A. 准备 DA3 特征 ---
        if isinstance(da3_feats, dict):
            # 自动排序 keys，确保顺序: 9 -> 25 -> 39
            keys = sorted([k for k in da3_feats.keys() if 'layer' in k], 
                         key=lambda x: int(x.split('_')[-1]))
            l_9 = self.proj_l9(da3_feats[keys[0]])
            l_25 = self.proj_l25(da3_feats[keys[1]])
            l_39 = self.proj_l39(da3_feats[keys[2]])
        else:
            # 兼容旧代码
            l_9 = l_25 = l_39 = self.proj_l39(da3_feats)
        
        h_14, w_14 = l_39.shape[-2:]
        
        # --- B. 运行 Encoders ---
        # 1. 深度特征
        d_0, d_4, d_7, d_14 = self.depth_encoder(depth, h_14, w_14)
        
        # 2. RGB 特征 (U-Net Skip Connections)
        # 确保 RGB 尺寸匹配且归一化
        if rgb_images.shape[-2:] != (H, W):
            rgb_images = F.interpolate(rgb_images, size=(H, W), mode='bilinear', align_corners=False)
        
        # 检查是否需要归一化 (假设输入可能是[0,255]或[0,1])
        if rgb_images.max() > 1.0:
            rgb_images = rgb_images / 255.0
            
        r_0, r_4, r_7 = self.rgb_encoder(rgb_images, h_14, w_14)
        
        # --- C. 运行 Decoder (U-Net Right Side) ---
        
        # Stage 1: 1/14 语义融合
        base = torch.cat([l_9, l_25, l_39, d_14], dim=1)
        base = self.fusion_14(base)  # [B, 256, H/14, W/14]
        
        # Stage 2: 1/7 结构精修 (Depth + RGB)
        guide_7 = torch.cat([d_7, r_7], dim=1)  # [B, 256, H/7, W/7]
        f_7 = self.refine_7(base, guide_7)      # [B, 256, H/7, W/7]
        
        # Stage 3: 1/4 细节精修
        guide_4 = torch.cat([d_4, r_4], dim=1)  # [B, 128, H/4, W/4]
        f_4 = self.refine_4(f_7, guide_4)       # [B, 256, H/4, W/4]
        
        # Stage 4: 1/1 终极精修 (全分辨率)
        # 这里是防止上采样模糊的关键！
        guide_1 = torch.cat([d_0, r_0], dim=1)  # [B, 48, H, W] - 最锐利的边缘 + 最丰富的颜色
        f_1 = self.refine_1(f_4, guide_1)       # [B, 32, H, W]
        
        # --- D. 输出 ---
        emb = F.normalize(self.emb_head(f_1), p=2, dim=1, eps=1e-6)  # [B, 16, H, W]
        
        return emb
