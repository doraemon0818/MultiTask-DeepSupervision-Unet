import torch
import torch.nn as nn
import torch.nn.functional as F


class SnakeConv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        padding=1,
        offset_scale=0.02
    ):
        super().__init__()

        self.offset_scale = offset_scale

        self.offset_conv = nn.Conv2d(
            in_channels,
            2,
            kernel_size=3,
            padding=1
        )

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False
        )

        # ===== 关键 =====
        # 初始时offset=0
        nn.init.constant_(self.offset_conv.weight, 0.0)
        nn.init.constant_(self.offset_conv.bias, 0.0)

    def forward(self, x):

        B, C, H, W = x.shape

        # 学习偏移
        offset = self.offset_conv(x)

        # 构造标准网格
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing='ij'
        )

        grid = torch.stack((xx, yy), dim=-1)
        grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)

        # [B,2,H,W] -> [B,H,W,2]
        offset = offset.permute(0, 2, 3, 1)

        # 控制偏移幅度
        offset = self.offset_scale * torch.tanh(offset)

        # 新采样位置
        grid = grid + offset

        # 双线性采样
        x = F.grid_sample(
            x,
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )

        out = self.conv(x)

        return out