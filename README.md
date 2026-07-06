# VoxAnchor

Official repository for **VoxAnchor: Explicit Voxel Semantic Grounding for Spatial Understanding in Videos**.

This repository contains the public training and evaluation code for VoxAnchor. LoRA checkpoints and large model weights are not stored in Git and will be released separately.

## Environment

The released code was tested in a Linux CUDA environment with Python 3.10, CUDA 11.8, PyTorch 2.6.0+cu118, Transformers 4.57.1, FlashAttention 2.7.4.post1, DeepSpeed 0.17.1, PEFT 0.18.1, and qwen-vl-utils 0.0.14.

```bash
conda create -n voxanchor python=3.10 -y
conda activate voxanchor
pip install --upgrade pip
pip install -r requirements.txt

cd my-thinking-in-space
pip install -e .
```

If FlashAttention cannot be built during the bulk installation, install PyTorch first and then run:

```bash
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## Motivation

VoxAnchor targets spatial reasoning in videos by grounding visual observations in a continuous 3D spatiotemporal representation, instead of relying only on disconnected frame-level 2D tokens.

![VoxAnchor motivation](assets/motivation.png)

## Method Overview

VoxAnchor combines visual tokens, geometric features, and semantic grounding through voxel-aware attention for video spatial understanding.

![VoxAnchor method overview](assets/method.png)

## Release Plan

- Training and evaluation code: released
- Semantic fusion head checkpoint: included under `extern/semantic_seg_head/model_epoch.pth`
- LoRA checkpoints: to be released separately
- Environment configuration: released in `requirements.txt`
