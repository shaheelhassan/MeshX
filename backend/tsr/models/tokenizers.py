import math
import torch
import torch.nn as nn
from PIL import Image
from typing import Iterable, List, Union
import numpy as np
from transformers import ViTConfig, ViTModel


class DINOSingleImageTokenizer(nn.Module):
    """Offline-capable DINO ViT-B/16 tokenizer matching TripoSR checkpoint keys."""

    def __init__(
        self,
        image_size: int = 512,
        patch_size: int = 16,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
    ):
        super().__init__()
        self.image_size = image_size
        config = ViTConfig(
            image_size=224,
            patch_size=patch_size,
            num_channels=3,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            qkv_bias=True,
            hidden_act="gelu",
            layer_norm_eps=1e-12,
        )
        # Instantiate empty architecture without downloading from HuggingFace
        self.model = ViTModel(config, add_pooling_layer=False)

        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, 3, H, W) in [0, 1]
        images = (images - self.image_mean) / self.image_std
        outputs = self.model(pixel_values=images, interpolate_pos_encoding=True)
        return outputs.last_hidden_state

    def detokenize(self, *args, **kwargs):
        raise NotImplementedError


class Triplane1DTokenizer(nn.Module):
    def __init__(self, plane_size: int = 32, num_channels: int = 1024):
        super().__init__()
        self.plane_size = plane_size
        self.num_channels = num_channels
        self.embeddings = nn.Parameter(
            torch.randn(
                (3, num_channels, plane_size, plane_size),
                dtype=torch.float32,
            )
            * (1.0 / math.sqrt(num_channels))
        )

    def forward(self, batch_size: int) -> torch.Tensor:
        from einops import rearrange, repeat
        return rearrange(
            repeat(self.embeddings, "Np Ct Hp Wp -> B Np Ct Hp Wp", B=batch_size),
            "B Np Ct Hp Wp -> B Ct (Np Hp Wp)",
        )

    def detokenize(self, tokens: torch.Tensor) -> torch.Tensor:
        from einops import rearrange
        return rearrange(
            tokens,
            "B Ct (Np Hp Wp) -> B Np Ct Hp Wp",
            Np=3,
            Hp=self.plane_size,
            Wp=self.plane_size,
        )
