"""Feature extraction with a pretrained ResNet18.

This is the PatchCore idea (Roth et al., CVPR 2022) with a smaller
backbone: patch features from two ResNet layers are pooled over a small
neighbourhood and concatenated, then pooled to a 32x32 patch grid, so
each image becomes a grid of patch embeddings. ResNet18 is used instead
of the paper's WideResNet50 because it runs comfortably on CPU and the
weights are small.
"""

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class FeatureExtractor:
    """ResNet18 truncated after layer2 and layer3."""

    def __init__(self, image_size=256, device="cpu"):
        self.image_size = image_size
        self.device = device
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        backbone = models.resnet18(weights=weights)
        backbone.eval()
        self.backbone = backbone.to(device)
        for param in self.backbone.parameters():
            param.requires_grad_(False)

    def _forward(self, images):
        x = torch.from_numpy(images).to(self.device)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        mean = torch.from_numpy(IMAGENET_MEAN).to(self.device).view(1, 3, 1, 1)
        std = torch.from_numpy(IMAGENET_STD).to(self.device).view(1, 3, 1, 1)
        x = (x - mean) / std
        with torch.no_grad():
            x = self.backbone.conv1(x)
            x = self.backbone.bn1(x)
            x = self.backbone.relu(x)
            x = self.backbone.maxpool(x)
            x = self.backbone.layer1(x)
            layer2 = self.backbone.layer2(x)
            layer3 = self.backbone.layer3(layer2)
        return layer2, layer3

    @staticmethod
    def _neighbourhood(feat, patch=3):
        """Average each patch with its 3x3 neighbourhood (stride 1)."""
        pad = patch // 2
        pooled = nn.functional.avg_pool2d(
            nn.functional.pad(feat, (pad, pad, pad, pad), mode="reflect"),
            kernel_size=patch, stride=1)
        return pooled

    def extract(self, images, batch_size=16):
        """Return patch features of shape (N, H, W, D)."""
        all_feats = []
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            layer2, layer3 = self._forward(batch)
            layer2 = self._neighbourhood(layer2)
            layer3 = self._neighbourhood(layer3)
            # Upsample layer3 to layer2 resolution and concatenate, then
            # pool to a 32x32 patch grid to keep the memory bank small.
            layer3_up = nn.functional.interpolate(
                layer3, size=layer2.shape[2:], mode="bilinear",
                align_corners=False)
            feats = torch.cat([layer2, layer3_up], dim=1)
            feats = nn.functional.avg_pool2d(feats, kernel_size=2, stride=2)
            all_feats.append(feats.permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(all_feats, axis=0)

    feature_dim = 128 + 256
