import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class TriplaneUpsampleNetwork(nn.Module):
    def __init__(self, in_channels: int = 1024, out_channels: int = 40):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, triplanes: torch.Tensor) -> torch.Tensor:
        return rearrange(
            self.upsample(rearrange(triplanes, "B Np Ci Hp Wp -> (B Np) Ci Hp Wp")),
            "(B Np) Co Hp Wp -> B Np Co Hp Wp",
            Np=3,
        )


class NeRFMLP(nn.Module):
    def __init__(
        self,
        in_channels: int = 120,
        n_neurons: int = 64,
        n_hidden_layers: int = 9,
        activation: str = "silu",
        bias: bool = True,
        weight_init: str = "kaiming_uniform",
    ):
        super().__init__()
        act_cls = nn.SiLU if activation == "silu" else nn.ReLU
        layers = [
            nn.Linear(in_channels, n_neurons, bias=bias),
            act_cls(),
        ]
        for _ in range(n_hidden_layers - 1):
            layers.append(nn.Linear(n_neurons, n_neurons, bias=bias))
            layers.append(act_cls())
        # Output: 1 density + 3 RGB features
        layers.append(nn.Linear(n_neurons, 4, bias=bias))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        out = self.layers(x)
        density = out[..., :1]
        features = out[..., 1:]
        return {
            "density": density,
            "features": features,
        }
