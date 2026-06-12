"""
改进的 UNet 模型架构
- 引入 TripletAttention 注意力机制
- 深度监督(Deep Supervision)：多个辅助输出
- 多任务学习：同时预测 mask、edge、skeleton
"""
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.append(r"C:\Users\ya\Desktop\多任务深监督Unet")
from module.TripletAttention import TripletAttention


class DoubleConv(nn.Module):
    """
    双卷积模块:Conv -> BN -> ReLU -> Conv -> BN -> ReLU
    UNet 的基本构建块，用于特征提取
    """
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super(DoubleConv, self).__init__()
        # 如果未指定中间通道数，则默认为输出通道数
        if mid_channels is None:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),  # 3x3卷积，保持尺寸不变
            nn.BatchNorm2d(mid_channels),  # 批量归一化
            nn.ReLU(inplace=True),  # ReLU激活函数
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Sequential):
    """
    下采样模块:MaxPool -> DoubleConv
    用于编码器路径，逐步减小特征图尺寸，增加通道数
    """
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__(
            nn.MaxPool2d(2, stride=2),  # 2x2最大池化，特征图尺寸减半
            DoubleConv(in_channels, out_channels)  # 双卷积提取特征
        )


class Up(nn.Module):
    """
    上采样模块:Upsample -> Concat -> DoubleConv
    用于解码器路径，逐步恢复特征图尺寸，并与编码器特征拼接
    """
    def __init__(self, in_channels, out_channels, bilinear=True):
        super(Up, self).__init__()
        if bilinear:
            # 使用双线性插值进行上采样
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            # 拼接后通道数为 in_channels，DoubleConv 中间通道设为 in_channels // 2
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            # 使用转置卷积进行上采样
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        x1: 来自上一层解码器的特征（需要上采样）
        x2: 来自编码器的跳跃连接特征
        """
        x1 = self.up(x1)
        # 计算尺寸差异并填充，确保 x1 和 x2 尺寸一致
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
        # 按通道维度拼接
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x


class OutConv(nn.Sequential):
    """
    输出卷积层:1x1卷积,用于生成最终的分割输出
    """
    def __init__(self, in_channels, num_classes):
        super(OutConv, self).__init__(
            nn.Conv2d(in_channels, num_classes, kernel_size=1)
        )


class UNet(nn.Module):
    """
    改进的 UNet 模型
    改进点：
    1. Bottleneck 处添加 TripletAttention 注意力机制
    2. 深度监督:4个不同尺度的辅助输出
    3. 多任务学习:同时输出 mask、edge、skeleton
    """
    def __init__(self,
                 in_channels: int = 1,
                 num_classes: int = 2,
                 bilinear: bool = True,
                 base_c: int = 64):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear

        # ===== 编码器路径 =====
        self.in_conv = DoubleConv(in_channels, base_c)              # 输入 -> 64通道
        self.down1 = Down(base_c, base_c * 2)                       # 64 -> 128通道
        self.down2 = Down(base_c * 2, base_c * 4)                   # 128 -> 256通道
        self.down3 = Down(base_c * 4, base_c * 8)                   # 256 -> 512通道
        
        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor)        # 512 -> 512/1024通道
        # Bottleneck 注意力模块
        self.triplet = TripletAttention()

        # ===== 解码器路径 =====
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)  # 512/1024 -> 256/512通道
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)   # 256/512 -> 128/256通道
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)   # 128/256 -> 64/128通道
        self.up4 = Up(base_c * 2, base_c, bilinear)                 # 64/128 -> 64通道

        # ===== 深度监督辅助输出 =====
        self.ds1 = nn.Conv2d(base_c * 8 // factor, num_classes, 1)  # 第1层辅助输出
        self.ds2 = nn.Conv2d(base_c * 4 // factor, num_classes, 1)  # 第2层辅助输出
        self.ds3 = nn.Conv2d(base_c * 2 // factor, num_classes, 1)  # 第3层辅助输出

        # ===== 多任务分支 =====
        # 边缘特征提取
        self.edge_feat = nn.Conv2d(base_c, 16, 3, padding=1)
        self.edge_head = nn.Conv2d(16, 1, 1)
        # 骨架特征提取
        self.skeleton_feat = nn.Conv2d(base_c, 16, 3, padding=1)
        self.skeleton_head = nn.Conv2d(16, 1, 1)
        # 最终 mask 输出（融合原始特征+边缘特征+骨架特征）
        self.mask_head = nn.Conv2d(base_c + 32, num_classes, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播
        返回字典包含：
            - mask: 主分割输出
            - edge: 边缘预测
            - skeleton: 骨架预测
            - aux1, aux2, aux3: 深度监督辅助输出
        """
        # ===== 编码器 =====
        x1 = self.in_conv(x)        # (N, 64, H, W)
        x2 = self.down1(x1)         # (N, 128, H/2, W/2)
        x3 = self.down2(x2)         # (N, 256, H/4, W/4)
        x4 = self.down3(x3)         # (N, 512, H/8, W/8)
        x5 = self.down4(x4)         # (N, 512, H/16, W/16)
        x5 = self.triplet(x5)       # 注意力增强

        # ===== 解码器 =====
        x = self.up1(x5, x4)        # (N, 256, H/8, W/8)
        aux1 = self.ds1(x)          # 辅助输出1
        x = self.up2(x, x3)         # (N, 128, H/4, W/4)
        aux2 = self.ds2(x)          # 辅助输出2
        x = self.up3(x, x2)         # (N, 64, H/2, W/2)
        aux3 = self.ds3(x)          # 辅助输出3
        x = self.up4(x, x1)         # (N, 64, H, W)

        # ===== 多任务分支 =====
        edge_feat = F.relu(self.edge_feat(x))        # 边缘特征 (N, 16, H, W)
        skeleton_feat = F.relu(self.skeleton_feat(x))  # 骨架特征 (N, 16, H, W)

        edge = self.edge_head(edge_feat)             # 边缘预测 (N, 1, H, W)
        skeleton = self.skeleton_head(skeleton_feat)  # 骨架预测 (N, 1, H, W)

        # 特征融合：原始特征 + 边缘特征 + 骨架特征
        fusion = torch.cat([x, edge_feat, skeleton_feat], dim=1)  # (N, 96, H, W)
        mask = self.mask_head(fusion)                  # 主输出 (N, 2, H, W)

        # ===== 辅助输出上采样到与主输出相同尺寸 =====
        target_size = mask.shape[2:]
        aux1 = F.interpolate(aux1, size=target_size, mode='bilinear', align_corners=True)
        aux2 = F.interpolate(aux2, size=target_size, mode='bilinear', align_corners=True)
        aux3 = F.interpolate(aux3, size=target_size, mode='bilinear', align_corners=True)

        return {"mask": mask, "edge": edge, "skeleton": skeleton,
                "aux1": aux1, "aux2": aux2, "aux3": aux3}


if __name__ == "__main__":
    model = UNet(in_channels=3, num_classes=2)
    input_tensor = torch.randn(1, 3, 256, 256)
    output = model(input_tensor)
    print(f"mask shape: {output['mask'].shape}")
    print(f"edge shape: {output['edge'].shape}")
    print(f"skeleton shape: {output['skeleton'].shape}")
