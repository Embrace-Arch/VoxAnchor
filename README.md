# VoxAnchor

Official repository for **VoxAnchor: Explicit Voxel Semantic Grounding for Spatial Understanding in Videos**.

This repository contains the public training and evaluation code for VoxAnchor. LoRA checkpoints and large model weights are not stored in Git and will be released separately.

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
- Full environment and data preparation notes: coming soon
