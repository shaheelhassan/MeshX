import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from typing import Tuple


class MarchingCubeHelper(nn.Module):
    """Pure-Python/skimage marching cubes with density smoothing for clean surfaces."""

    def __init__(self, resolution: int):
        super().__init__()
        self.resolution = resolution

    def forward(
        self,
        level: torch.Tensor,
        threshold: float = 0.0,
        smooth_sigma: float = 0.8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        vol = (
            level.detach()
            .cpu()
            .numpy()
            .reshape(self.resolution, self.resolution, self.resolution)
            .astype(np.float32, copy=False)
        )

        # Lightly blur the density field to remove voxel stair-stepping before extraction
        if smooth_sigma > 0.0:
            vol = gaussian_filter(vol, sigma=smooth_sigma)

        vol_min, vol_max = float(vol.min()), float(vol.max())
        if not (vol_min < threshold < vol_max):
            threshold = vol_min + (vol_max - vol_min) * 0.5
        if vol_max - vol_min < 1e-6:
            return (
                torch.zeros((0, 3), dtype=torch.float32),
                torch.zeros((0, 3), dtype=torch.int64),
            )

        verts, faces, _normals, _values = marching_cubes(
            vol,
            level=float(threshold),
            spacing=(1.0 / (self.resolution - 1),) * 3,
        )
        v_pos = torch.from_numpy(np.ascontiguousarray(verts, dtype=np.float32))
        t_pos_idx = torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64))
        return v_pos, t_pos_idx
