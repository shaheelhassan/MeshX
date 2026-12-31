import numpy as np
from PIL import Image
from typing import Optional
import trimesh


def remove_background(
    image: Image.Image,
    rembg_session=None,
) -> Image.Image:
    """Remove background using rembg if available, otherwise return RGBA image as-is."""
    if image.mode == "RGBA":
        arr = np.array(image)
        if np.any(arr[:, :, 3] < 250):
            return image

    try:
        import rembg
        return rembg.remove(image, session=rembg_session)
    except Exception:
        return image.convert("RGBA")


def resize_foreground(
    image: Image.Image,
    ratio: float = 0.85,
) -> Image.Image:
    """Crop tightly around the non-transparent foreground and pad to a square canvas."""
    image = image.convert("RGBA")
    arr = np.array(image)
    alpha = arr[:, :, 3]

    ys, xs = np.where(alpha > 10)
    if len(xs) == 0 or len(ys) == 0:
        return image

    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1
    fg = arr[y1:y2, x1:x2]

    size = max(fg.shape[0], fg.shape[1])
    ph = size - fg.shape[0]
    pw = size - fg.shape[1]
    pad_top = ph // 2
    pad_bottom = ph - pad_top
    pad_left = pw // 2
    pad_right = pw - pad_left

    fg_sq = np.pad(
        fg,
        ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
        mode="constant",
        constant_values=0,
    )

    new_size = max(1, int(fg_sq.shape[0] / ratio))
    pad_outer = (new_size - fg_sq.shape[0]) // 2
    pad_outer_rem = new_size - fg_sq.shape[0] - pad_outer
    fg_padded = np.pad(
        fg_sq,
        ((pad_outer, pad_outer_rem), (pad_outer, pad_outer_rem), (0, 0)),
        mode="constant",
        constant_values=0,
    )
    return Image.fromarray(fg_padded, mode="RGBA")


def composite_on_gray(image: Image.Image, gray_value: float = 0.5) -> Image.Image:
    """Composite RGBA foreground onto a neutral gray RGB background (TripoSR expectation)."""
    image = image.convert("RGBA")
    arr = np.array(image, dtype=np.float32) / 255.0
    alpha = arr[:, :, 3:4]
    rgb = arr[:, :, :3] * alpha + (1.0 - alpha) * gray_value
    return Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")


def prepare_image(
    image: Image.Image,
    do_remove_background: bool = True,
    foreground_ratio: float = 0.85,
    rembg_session=None,
) -> Image.Image:
    """Full image preprocessing pipeline for TripoSR."""
    if do_remove_background:
        rgba = remove_background(image, rembg_session=rembg_session)
        rgba = resize_foreground(rgba, ratio=foreground_ratio)
        return composite_on_gray(rgba, gray_value=0.5)
    return image.convert("RGB")


def to_gradio_3d_orientation(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Align extracted mesh to standard Y-up viewer orientation."""
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    # Center and normalize scale so it fits cleanly inside the viewport
    bounds = mesh.bounds
    if bounds is not None:
        center = (bounds[0] + bounds[1]) / 2.0
        mesh.apply_translation(-center)
        extent = np.max(bounds[1] - bounds[0])
        if extent > 1e-6:
            mesh.apply_scale(2.0 / extent)
    return mesh
