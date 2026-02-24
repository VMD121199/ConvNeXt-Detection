import torch
import torch.nn as nn
import torch.nn.functional as F
from .blocks import ConvNextBlock
from .layers import DownsampleLayer

class ConvNext(nn.Module):
    def __init__(self, in_chans, depths, dims, mlp_ratio, layer_scale_init):
        super().__init__()

        self.stem = nn.Sequential(
                            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4, padding=0), 
                            nn.GroupNorm(1, dims[0])
        )

        cur = 0
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        for i in range(4):
            blocks = []
            for _ in range(depths[i]):
                blocks.append(
                    ConvNextBlock(
                        in_channels=dims[i],
                        out_channels=dims[i],
                        kernel_size=7,
                        stride=1,
                        mlp_ratio=mlp_ratio,
                        layer_scale_init=layer_scale_init,
                    )
                )
                cur += 1
            self.stages.append(nn.Sequential(*blocks))

            if i < 3:
                self.downsamples.append(DownsampleLayer(dims[i], dims[i + 1]))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.Linear,)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)  # (B, dims[0], H/4,  W/4)

        c1 = self.stages[0](x)                      # (B, dims[0], H/4,  W/4)
        x  = self.downsamples[0](c1)                # (B, dims[1], H/8,  W/8)

        c2 = self.stages[1](x)                      # (B, dims[1], H/8,  W/8)
        x  = self.downsamples[1](c2)                # (B, dims[2], H/16, W/16)

        c3 = self.stages[2](x)                      # (B, dims[2], H/16, W/16)
        x  = self.downsamples[2](c3)                # (B, dims[3], H/32, W/32)

        c4 = self.stages[3](x)                      # (B, dims[3], H/32, W/32)

        return [c2, c3, c4]