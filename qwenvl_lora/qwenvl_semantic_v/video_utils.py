import torch

def _restore_patch_to_image(pixel_values, image_grid_thw):
    """将patch还原为视频（保持在原设备上）"""
    patch_size = 16
    temporal_patch_size = 2
    merge_size = 2
    channel = 3

    pv = pixel_values.cpu().float()
    thw = image_grid_thw.cpu()

    # 计算每个视频的patch数
    split_sizes = (thw[:, 0] * thw[:, 1] * thw[:, 2]).tolist()
    patches_list = torch.split(pv, split_sizes)
    video = []
    for batch_idx, (flatten_patches, grid) in enumerate(zip(patches_list, thw)):
        grid_t, grid_h, grid_w = grid.tolist()

        # 反向操作: flatten_patches.reshape(batch, grid_t*grid_h*grid_w, C*T*P*P)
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
    # 反归一化: [-1, 1] -> [0, 1]，保持在原设备和dtype
    video = torch.clamp(video * 0.5 + 0.5, 0.0, 1.0)

    return video  # 保持原dtype，后续会转换为vggt所需dtype