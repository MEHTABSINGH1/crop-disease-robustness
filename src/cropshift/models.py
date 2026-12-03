"""Backbones (all ImageNet-1k scale, 5-28M parameters) from timm.

Two controlled pairs are built in:
* CNN vs. Transformer at similar size: ResNet-50 / ConvNeXt-T vs. DeiT-S.
* Supervised vs. self-supervised pre-training with the SAME architecture:
  DeiT-S (supervised ImageNet-1k) vs. ViT-S/16 DINO (self-supervised, no labels).
"""
from __future__ import annotations

import timm
import torch.nn as nn

BACKBONES = {
    # tv2 weights: timm's a1 ResNet-50 weights overflow fp16 inside layer3 (inf -> NaN)
    "resnet50":       ("resnet50.tv2_in1k",             "cnn"),
    "efficientnet_b0": ("efficientnet_b0.ra_in1k",      "cnn"),
    "convnext_tiny":  ("convnext_tiny.fb_in1k",         "cnn"),
    "deit_small":     ("deit_small_patch16_224.fb_in1k", "vit"),
    "vit_small_dino": ("vit_small_patch16_224.dino",    "vit"),
}
LABEL = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-T",
         "deit_small": "DeiT-S (sup.)", "vit_small_dino": "ViT-S DINO (self-sup.)"}


def build(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    timm_name, _ = BACKBONES[name]
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes)


def family(name: str) -> str:
    return BACKBONES[name][1]


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
