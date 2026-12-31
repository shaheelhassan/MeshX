import logging
import time
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
import torch
import trimesh
import xatlas
from PIL import Image

logger = logging.getLogger("tsr.bake")


def _rasterize_uv_positions(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    texture_resolution: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fast UV-space 3D position rasterizer using OpenCV for C++ triangle ID filling
    and vectorized NumPy for exact barycentric interpolation.

    Returns:
        pos_map: (H, W, 3) float32 3D world positions for each texel
        mask: (H, W) bool mask of covered texels
    """
    res = int(texture_resolution)
    # Image row 0 = top (V = 1.0), row res-1 = bottom (V = 0.0)
    uv_px = np.empty_like(uvs, dtype=np.float32)
    uv_px[:, 0] = uvs[:, 0] * (res - 1)
    uv_px[:, 1] = (1.0 - uvs[:, 1]) * (res - 1)

    # Render triangle indices (+1 so 0 means empty background) into an int32 buffer
    tri_id_map = np.zeros((res, res), dtype=np.int32)
    tri_pts = np.round(uv_px[faces]).astype(np.int32)
    for tid in range(len(faces)):
        cv2.fillConvexPoly(tri_id_map, tri_pts[tid], int(tid + 1))

    mask = tri_id_map > 0
    ys, xs = np.nonzero(mask)
    pos_map = np.zeros((res, res, 3), dtype=np.float32)
    if len(xs) == 0:
        return pos_map, mask

    tids = tri_id_map[ys, xs] - 1
    f_sel = faces[tids]  # (N, 3)

    a = uv_px[f_sel[:, 0]]
    b = uv_px[f_sel[:, 1]]
    c = uv_px[f_sel[:, 2]]
    p = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=-1)

    v0 = b - a
    v1 = c - a
    v2 = p - a

    d00 = np.sum(v0 * v0, axis=-1)
    d01 = np.sum(v0 * v1, axis=-1)
    d11 = np.sum(v1 * v1, axis=-1)
    d20 = np.sum(v2 * v0, axis=-1)
    d21 = np.sum(v2 * v1, axis=-1)

    denom = d00 * d11 - d01 * d01
    safe_denom = np.where(np.abs(denom) > 1e-8, denom, 1.0)
    w_b = (d11 * d20 - d01 * d21) / safe_denom
    w_c = (d00 * d21 - d01 * d20) / safe_denom
    w_a = 1.0 - w_b - w_c

    # Clamp degenerate slivers softly to valid triangle bounds
    bad = np.abs(denom) <= 1e-8
    if np.any(bad):
        w_a[bad] = 1.0 / 3.0
        w_b[bad] = 1.0 / 3.0
        w_c[bad] = 1.0 / 3.0

    w_a = np.clip(w_a, 0.0, 1.0)
    w_b = np.clip(w_b, 0.0, 1.0)
    w_c = np.clip(w_c, 0.0, 1.0)
    w_sum = np.maximum(w_a + w_b + w_c, 1e-8)
    w_a /= w_sum
    w_b /= w_sum
    w_c /= w_sum

    va = vertices[f_sel[:, 0]]
    vb = vertices[f_sel[:, 1]]
    vc = vertices[f_sel[:, 2]]
    interp_pos = (
        va * w_a[:, None] + vb * w_b[:, None] + vc * w_c[:, None]
    ).astype(np.float32)

    pos_map[ys, xs] = interp_pos
    return pos_map, mask


def _dilate_uv_seams(rgb: np.ndarray, mask: np.ndarray, iterations: int = 8) -> np.ndarray:
    """
    Propagate edge colors outward into empty UV gutter pixels to prevent black seams
    and mipmap bleeding.
    """
    out = rgb.copy()
    valid = mask.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)

    for _ in range(iterations):
        dilated_mask = cv2.dilate(valid, kernel, iterations=1)
        border = (dilated_mask > 0) & (valid == 0)
        if not np.any(border):
            break

        # Masked box average of neighboring valid texels
        masked_rgb = out.astype(np.float32) * valid[..., None]
        sum_rgb = cv2.blur(masked_rgb, (3, 3))
        sum_w = cv2.blur(valid.astype(np.float32), (3, 3))
        fill_mask = border & (sum_w > 1e-6)
        if not np.any(fill_mask):
            break

        out[fill_mask] = np.clip(
            sum_rgb[fill_mask] / sum_w[fill_mask, None], 0.0, 255.0
        ).astype(np.uint8)
        valid[fill_mask] = 1

    return out


def bake_texture_from_triplane(
    model,
    mesh: trimesh.Trimesh,
    scene_code: torch.Tensor,
    texture_resolution: int = 1024,
    chunk_size: int = 32768,
    use_amp: bool = False,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Tuple[trimesh.Trimesh, Image.Image]:
    """
    Unwrap `mesh` with xatlas, sample RGB colors on GPU from TripoSR `scene_code`
    across the UV atlas, dilate seams, and return a textured `trimesh.Trimesh` + PIL image.
    """
    t0 = time.time()
    res = int(texture_resolution)

    if progress_cb:
        progress_cb(84, "Unwrapping UV atlas")

    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)

    # Guard against CPU stalls: xatlas on >35k-face meshes takes minutes on laptop CPUs
    max_bake_faces = 35000
    if len(faces) > max_bake_faces:
        raise RuntimeError(
            f"Mesh has {len(faces)} faces (> {max_bake_faces}); skipping slow CPU UV unwrap and using smooth vertex colors."
        )

    vmapping, indices, uvs = xatlas.parametrize(verts, faces)
    uv_verts = verts[vmapping]
    uv_faces = indices.astype(np.int64)
    uvs = np.ascontiguousarray(uvs, dtype=np.float32)

    logger.info(
        f"xatlas unwrap done in {time.time() - t0:.2f}s | "
        f"verts: {len(verts)} -> {len(uv_verts)}, faces: {len(uv_faces)}"
    )

    if progress_cb:
        progress_cb(88, f"Baking {res}x{res} UV texture")

    t1 = time.time()
    pos_map, mask = _rasterize_uv_positions(uv_verts, uv_faces, uvs, res)
    covered_positions = pos_map[mask]

    dev = scene_code.device
    is_cuda = dev.type == "cuda"
    step = max(32768 if is_cuda else 8192, int(chunk_size))

    rgb_out = np.zeros((res, res, 3), dtype=np.uint8)
    if len(covered_positions) > 0:
        pts_t = torch.from_numpy(np.ascontiguousarray(covered_positions, dtype=np.float32))
        color_chunks = []
        with torch.inference_mode():
            for i in range(0, pts_t.shape[0], step):
                pts = pts_t[i:i + step].to(dev, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = model.renderer.query_triplane(model.decoder, pts, scene_code)
                color_chunks.append(out["color"].float().cpu())
        rgb_float = torch.cat(color_chunks, dim=0).numpy()
        rgb_out[mask] = (np.clip(rgb_float, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Dilate seams so UV borders never bleed black
    rgb_out = _dilate_uv_seams(rgb_out, mask, iterations=10)
    texture_img = Image.fromarray(rgb_out, mode="RGB")

    logger.info(
        f"Texture baked ({res}x{res}, {len(covered_positions)} texels) on {dev} "
        f"in {time.time() - t1:.2f}s"
    )

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=texture_img,
        metallicFactor=0.0,
        roughnessFactor=0.72,
        doubleSided=True,
    )
    visual = trimesh.visual.TextureVisuals(uv=uvs, material=material)
    textured_mesh = trimesh.Trimesh(
        vertices=uv_verts,
        faces=uv_faces,
        visual=visual,
        process=False,
    )
    return textured_mesh, texture_img
