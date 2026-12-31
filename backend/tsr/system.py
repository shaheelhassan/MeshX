import os
import gc
import time
import logging
from typing import Callable, Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import trimesh

from .models.tokenizers import DINOSingleImageTokenizer, Triplane1DTokenizer
from .models.transformer.transformer_1d import Transformer1D
from .models.network_utils import TriplaneUpsampleNetwork, NeRFMLP
from .models.nerf_renderer import TriplaneNeRFRenderer, scale_tensor
from .isosurface import MarchingCubeHelper
from .bake_texture import bake_texture_from_triplane
from .utils import to_gradio_3d_orientation

logger = logging.getLogger("tsr")


def _supports_fast_fp16(device: torch.device) -> bool:
    """Use fp16 autocast only on Volta+ (SM >= 7.0); Pascal (GTX 1050) is faster in fp32."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    return major >= 7


def _remove_small_components(mesh: trimesh.Trimesh, min_face_ratio: float = 0.02) -> trimesh.Trimesh:
    """Keep the main surface(s) and discard tiny floating noise blobs."""
    parts = mesh.split(only_watertight=False)
    if len(parts) <= 1:
        return mesh
    max_faces = max(len(p.faces) for p in parts)
    keep = [p for p in parts if len(p.faces) >= max(20, int(max_faces * min_face_ratio))]
    if not keep:
        keep = [max(parts, key=lambda p: len(p.faces))]
    return trimesh.util.concatenate(keep) if len(keep) > 1 else keep[0]


class TSR(nn.Module):
    """TripoSR model wrapper loading local image_to_3d.ckpt directly offline."""

    def __init__(self):
        super().__init__()
        self.image_tokenizer = DINOSingleImageTokenizer(image_size=512)
        self.tokenizer = Triplane1DTokenizer(plane_size=32, num_channels=1024)
        self.backbone = Transformer1D(
            in_channels=1024,
            num_attention_heads=16,
            attention_head_dim=64,
            num_layers=16,
            cross_attention_dim=768,
        )
        self.post_processor = TriplaneUpsampleNetwork(in_channels=1024, out_channels=40)
        self.decoder = NeRFMLP(in_channels=120, n_neurons=64, n_hidden_layers=9)
        self.renderer = TriplaneNeRFRenderer(
            radius=0.87,
            feature_reduction="concat",
            density_activation="trunc_exp",
            density_bias=-1.0,
            color_activation="sigmoid",
            num_samples_per_ray=128,
        )
        self.isosurface_helper: Optional[MarchingCubeHelper] = None

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device: str = "cpu") -> "TSR":
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        t0 = time.time()
        logger.info("Building TripoSR architecture...")
        model = cls()

        logger.info(f"Loading weights from {ckpt_path}...")
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        del state_dict
        gc.collect()

        if missing:
            logger.warning(f"Missing keys ({len(missing)}): {missing[:10]}")
        if unexpected:
            logger.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:10]}")

        model.eval()
        model.to(device)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info(f"Model loaded onto {device} in {time.time() - t0:.2f}s")
        return model

    def set_marching_cubes_resolution(self, resolution: int):
        if self.isosurface_helper is not None and self.isosurface_helper.resolution == resolution:
            return
        self.isosurface_helper = MarchingCubeHelper(resolution)

    def _preprocess_tensor(self, image: Image.Image, device: torch.device) -> torch.Tensor:
        img = image.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(device, non_blocking=True)

    @torch.inference_mode()
    def forward_scene_codes(
        self,
        image: Image.Image,
        device: str = "cpu",
    ) -> torch.Tensor:
        dev = torch.device(device)
        rgb = self._preprocess_tensor(image, dev)
        use_amp = _supports_fast_fp16(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            input_image_tokens = self.image_tokenizer(rgb)
            tokens = self.tokenizer(batch_size=1)
            tokens = self.backbone(tokens, encoder_hidden_states=input_image_tokens)
            scene_codes = self.post_processor(self.tokenizer.detokenize(tokens))
        return scene_codes[0].float()  # (3, 40, 64, 64)

    @torch.inference_mode()
    def extract_mesh(
        self,
        scene_code: torch.Tensor,
        has_vertex_color: bool = True,
        resolution: int = 192,
        threshold: float = 25.0,
        chunk_size: int = 16384,
        smooth_iterations: int = 8,
        bake_texture: bool = True,
        texture_resolution: int = 1024,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> Tuple[trimesh.Trimesh, Optional[Image.Image]]:
        self.set_marching_cubes_resolution(resolution)
        dev = scene_code.device
        is_cuda = dev.type == "cuda"
        use_amp = _supports_fast_fp16(dev)

        # Keep chunk sizes large on CUDA so the GPU stays saturated with minimal Python overhead
        step = max(16384 if is_cuda else 4096, int(chunk_size))
        self.renderer.set_chunk_size(0)  # We handle batching directly below

        if progress_cb:
            progress_cb(42, f"Evaluating density grid on {dev.type.upper()} ({resolution}^3)")

        # Compute slice-by-slice directly on GPU to minimize RAM/VRAM spikes
        r = self.renderer.radius
        lin = torch.linspace(-r, r, resolution, device=dev, dtype=torch.float32)
        yy, zz = torch.meshgrid(lin, lin, indexing="ij")
        yz_plane = torch.stack([yy, zz], dim=-1).reshape(-1, 2)  # (R*R, 2)
        plane_size = yz_plane.shape[0]

        density_vol = np.empty((resolution, resolution, resolution), dtype=np.float32)
        x_vals = lin.detach().cpu().numpy()

        # Process multiple X-slices per GPU launch to maximize GPU utilization
        slices_per_batch = max(1, min(resolution, step // max(1, plane_size)))
        # Ensure we always process at least enough points to fill the GPU
        total_slices = resolution

        t_eval = time.time()
        for x0 in range(0, total_slices, slices_per_batch):
            x1 = min(total_slices, x0 + slices_per_batch)
            xs = lin[x0:x1]
            # Build batch of 3D coordinates directly on GPU
            n_sl = x1 - x0
            x_col = xs.repeat_interleave(plane_size).unsqueeze(-1)
            yz_rep = yz_plane.repeat(n_sl, 1)
            pts = torch.cat([x_col, yz_rep], dim=-1)  # (n_sl * R * R, 3)

            if pts.shape[0] > step:
                out_parts = []
                for j in range(0, pts.shape[0], step):
                    p = pts[j:j + step]
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        res = self.renderer.query_triplane(self.decoder, p, scene_code)
                    out_parts.append(res["density_act"].squeeze(-1).float())
                dens = torch.cat(out_parts, dim=0)
            else:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    res = self.renderer.query_triplane(self.decoder, pts, scene_code)
                dens = res["density_act"].squeeze(-1).float()

            density_vol[x0:x1] = dens.reshape(n_sl, resolution, resolution).cpu().numpy()

            if progress_cb and (x1 == total_slices or x0 % max(1, total_slices // 8) == 0):
                pct = 42 + int(28 * (x1 / total_slices))
                progress_cb(pct, f"Evaluating density ({x1}/{total_slices})")

        logger.info(f"Density grid ({resolution}^3) evaluated on {dev} in {time.time() - t_eval:.2f}s")

        if progress_cb:
            progress_cb(72, "Extracting & smoothing surface")

        smooth_sigma = 0.8 if smooth_iterations > 0 else 0.0
        v_pos, t_pos_idx = self.isosurface_helper(
            torch.from_numpy(density_vol),
            threshold=threshold,
            smooth_sigma=smooth_sigma,
        )
        del density_vol

        if v_pos.shape[0] == 0 or t_pos_idx.shape[0] == 0:
            raise RuntimeError("Empty mesh generated. Try adjusting threshold or using a clearer subject image.")

        v_pos_world = scale_tensor(v_pos, (0, 1), (-r, r))

        mesh = trimesh.Trimesh(
            vertices=v_pos_world.numpy(),
            faces=t_pos_idx.numpy(),
            process=True,
        )

        # Remove tiny floating noise fragments & clean up / close holes
        mesh = _remove_small_components(mesh, min_face_ratio=0.02)
        try:
            trimesh.repair.fix_winding(mesh)
            trimesh.repair.fix_inversion(mesh)
            trimesh.repair.fill_holes(mesh)
        except Exception as e:
            logger.warning(f"Mesh repair warning: {e}")

        # Taubin smoothing removes voxel roughness without shrinking geometry
        if smooth_iterations > 0 and len(mesh.vertices) > 0:
            if progress_cb:
                progress_cb(78, f"Smoothing mesh ({smooth_iterations} iters)")
            trimesh.smoothing.filter_taubin(
                mesh,
                lamb=0.5,
                nu=-0.53,
                iterations=int(smooth_iterations),
            )

        texture_img: Optional[Image.Image] = None
        did_bake = False
        if bake_texture and len(mesh.faces) > 0:
            try:
                mesh, texture_img = bake_texture_from_triplane(
                    self,
                    mesh,
                    scene_code,
                    texture_resolution=texture_resolution,
                    chunk_size=step,
                    use_amp=use_amp,
                    progress_cb=progress_cb,
                )
                did_bake = True
            except Exception as e:
                logger.warning(f"UV texture baking failed, falling back to vertex colors: {e}")

        # Sample vertex colors if baking is disabled or fell back
        if not did_bake and has_vertex_color:
            if progress_cb:
                progress_cb(88, "Sampling vertex colors")
            verts_t = torch.from_numpy(np.ascontiguousarray(mesh.vertices, dtype=np.float32))
            color_chunks = []
            for i in range(0, verts_t.shape[0], step):
                pts = verts_t[i:i + step].to(dev, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = self.renderer.query_triplane(self.decoder, pts, scene_code)
                color_chunks.append(out["color"].float().cpu())
            rgb = torch.cat(color_chunks, dim=0).numpy()
            rgb_u8 = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
            rgba = np.concatenate(
                [rgb_u8, np.full((rgb_u8.shape[0], 1), 255, dtype=np.uint8)],
                axis=-1,
            )
            mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=rgba)

        if progress_cb:
            progress_cb(94, "Finalizing geometry")

        mesh = to_gradio_3d_orientation(mesh)
        # Ensure clean smooth vertex normals are written to GLB/OBJ
        mesh.fix_normals()
        _ = mesh.vertex_normals
        return mesh, texture_img
