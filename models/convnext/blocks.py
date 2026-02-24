import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNextBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 1e-6,
    ):
        super().__init__()

        pad = kernel_size // 2
        self.dwconv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            groups=in_channels,
            bias=True,
        )

        self.channel_proj = None
        if in_channels != out_channels:
            self.channel_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)

        self.norm = nn.GroupNorm(1, out_channels)

        hidden = int(out_channels * mlp_ratio)
        self.pw1 = nn.Conv2d(out_channels, 2 * hidden, kernel_size=1, bias=True)
        self.glu = nn.GLU(dim=1)  # (2*hidden) -> hidden
        self.pw2 = nn.Conv2d(hidden, out_channels, kernel_size=1, bias=True)

        self.gamma = nn.Parameter(layer_scale_init * torch.ones(out_channels)) if layer_scale_init > 0 else None

        # Residual / shortcut path
        self.use_res_identity = (in_channels == out_channels and stride == 1)
        if not self.use_res_identity:
            # Match both spatial (stride) and channels (out_channels)
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.dwconv(x)

        if self.channel_proj is not None:
            out = self.channel_proj(out)

        out = self.norm(out)

        out = self.pw1(out)
        out = self.glu(out)
        out = self.pw2(out)

        if self.gamma is not None:
            out = out * self.gamma[:, None, None]

        if self.use_res_identity:
            out = out + identity
        else:
            out = out + self.shortcut(identity)

        return out
