import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def scale_tensor(dat, inp_scale, tgt_scale):
    if inp_scale is None:
        inp_scale = (0, 1)
    if tgt_scale is None:
        tgt_scale = (0, 1)
    if isinstance(tgt_scale, torch.Tensor):
        assert dat.shape[-1] == tgt_scale.shape[-1]
    dat = (dat - inp_scale[0]) / (inp_scale[1] - inp_scale[0])
    dat = dat * (tgt_scale[1] - tgt_scale[0]) + tgt_scale[0]
    return dat


def trunc_exp(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(torch.clamp(x, max=15.0))


def chunk_batch(func, chunk_size: int, *args, **kwargs):
    if chunk_size <= 0:
        return func(*args, **kwargs)
    B = None
    for arg in list(args) + list(kwargs.values()):
        if isinstance(arg, torch.Tensor):
            B = arg.shape[0]
            break
    if B is None or B <= chunk_size:
        return func(*args, **kwargs)

    out_chunks = []
    for i in range(0, B, chunk_size):
        chunk_args = [arg[i:i + chunk_size] if isinstance(arg, torch.Tensor) else arg for arg in args]
        chunk_kwargs = {
            k: (v[i:i + chunk_size] if isinstance(v, torch.Tensor) else v)
            for k, v in kwargs.items()
        }
        out_chunks.append(func(*chunk_args, **chunk_kwargs))

    if isinstance(out_chunks[0], dict):
        return {k: torch.cat([c[k] for c in out_chunks], dim=0) for k in out_chunks[0]}
    elif isinstance(out_chunks[0], torch.Tensor):
        return torch.cat(out_chunks, dim=0)
    return out_chunks


class TriplaneNeRFRenderer(nn.Module):
    def __init__(
        self,
        radius: float = 0.87,
        feature_reduction: str = "concat",
        density_activation: str = "trunc_exp",
        density_bias: float = -1.0,
        color_activation: str = "sigmoid",
        num_samples_per_ray: int = 128,
        randomized: bool = False,
    ):
        super().__init__()
        self.radius = radius
        self.feature_reduction = feature_reduction
        self.density_activation = density_activation
        self.density_bias = density_bias
        self.color_activation = color_activation
        self.num_samples_per_ray = num_samples_per_ray
        self.randomized = randomized
        self.chunk_size = 0

    def set_chunk_size(self, chunk_size: int):
        self.chunk_size = max(0, int(chunk_size))

    def query_triplane(
        self,
        decoder: nn.Module,
        positions: torch.Tensor,
        triplane: torch.Tensor,
    ):
        def _query_chunk(x: torch.Tensor):
            # x: (N, 3) in [-radius, radius]
            x_scaled = scale_tensor(x, (-self.radius, self.radius), (-1, 1))
            indices2D = torch.stack(
                (x_scaled[..., [0, 1]], x_scaled[..., [0, 2]], x_scaled[..., [1, 2]]),
                dim=-3,
            )  # (3, N, 2)
            # triplane: (3, C, H, W)
            out = F.grid_sample(
                rearrange(triplane, "Np Cp Hp Wp -> Np Cp Hp Wp", Np=3),
                rearrange(indices2D, "Np N Nd -> Np () N Nd", Np=3),
                align_corners=False,
                mode="bilinear",
            )
            if self.feature_reduction == "concat":
                out = rearrange(out, "Np Cp () N -> N (Np Cp)", Np=3)
            elif self.feature_reduction == "mean":
                out = rearrange(out, "Np Cp () N -> Np N Cp", Np=3).mean(dim=0)
            else:
                raise ValueError(f"Unknown feature_reduction: {self.feature_reduction}")

            net_out = decoder(out)
            return net_out

        if self.chunk_size > 0:
            net_out = chunk_batch(_query_chunk, self.chunk_size, positions)
        else:
            net_out = _query_chunk(positions)

        density = net_out["density"] + self.density_bias
        if self.density_activation == "trunc_exp":
            density_act = trunc_exp(density)
        elif self.density_activation == "exp":
            density_act = torch.exp(torch.clamp(density, max=15.0))
        elif self.density_activation == "softplus":
            density_act = F.softplus(density)
        else:
            density_act = density

        color = net_out["features"]
        if self.color_activation == "sigmoid":
            color = torch.sigmoid(color)
        elif self.color_activation == "tanh":
            color = torch.tanh(color) * 0.5 + 0.5

        return {
            "density_act": density_act,
            "color": color,
        }
