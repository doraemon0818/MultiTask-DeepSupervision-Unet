"""
训练和评估工具函数
包含:DiceLoss、多任务损失函数、训练循环、评估函数、学习率调度器
"""
import torch
from torch import nn
import train_utils.distributed_utils as utils
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss:用于衡量预测和真实掩码的重叠度
    常用于分割任务，对类别不平衡问题鲁棒
    """
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth  # 平滑项，防止除零

    def forward(self, pred, target):
        # pred: (N, C, H, W) 模型输出 logits
        # target: (N, H, W) 真实标签

        # Softmax 获取概率分布
        pred = torch.softmax(pred, dim=1)
        # 取前景类别（类别1）的概率
        pred = pred[:, 1]

        target = target.float()

        # 展平为一维向量
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)

        # 计算交集
        intersection = (pred * target).sum()

        # Dice 系数 = 2 * |A∩B| / (|A| + |B|)
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)

        # 返回 1 - Dice 作为损失（越小越好）
        return 1 - dice


# 二分类交叉熵损失（用于边缘和骨架预测）
bce_loss = nn.BCEWithLogitsLoss()
# Dice 损失实例
dice_fn = DiceLoss()


def criterion(outputs, mask, edge, skeleton, loss_weight=None):
    """
    多任务损失函数
    包含：主分割损失 + 深度监督辅助损失 + 边缘损失 + 骨架损失
    
    参数:
        outputs: 模型输出字典，包含 mask, aux1, aux2, aux3, edge, skeleton
        mask: 真实分割标签 (N, H, W)
        edge: 真实边缘标签 (N, H, W)
        skeleton: 真实骨架标签 (N, H, W)
        loss_weight: cross entropy 中各类别的权重
    
    返回:
        总损失及各子损失
    """
    pred_mask = outputs["mask"]      # 主分割输出
    pred_edge = outputs["edge"]      # 边缘预测
    pred_skeleton = outputs["skeleton"]  # 骨架预测
    pred_aux1 = outputs["aux1"]      # 辅助输出1（1/8尺度）
    pred_aux2 = outputs["aux2"]      # 辅助输出2（1/4尺度）
    pred_aux3 = outputs["aux3"]      # 辅助输出3（1/2尺度）

    # ===== 主分割损失 =====
    ce1 = F.cross_entropy(pred_mask, mask, weight=loss_weight)  # 交叉熵
    dice1 = dice_fn(pred_mask, mask)  # Dice Loss
    loss_mask = ce1 + dice1  # 两者相加

    # ===== 深度监督辅助损失 =====
    # 辅助输出1
    ce2 = F.cross_entropy(pred_aux1, mask, weight=loss_weight)
    dice2 = dice_fn(pred_aux1, mask)
    loss_aux1 = ce2 + dice2

    # 辅助输出2
    ce3 = F.cross_entropy(pred_aux2, mask, weight=loss_weight)
    dice3 = dice_fn(pred_aux2, mask)
    loss_aux2 = ce3 + dice3

    # 辅助输出3
    ce4 = F.cross_entropy(pred_aux3, mask, weight=loss_weight)
    dice4 = dice_fn(pred_aux3, mask)
    loss_aux3 = ce4 + dice4

    # ===== 边缘损失 =====
    loss_edge = bce_loss(pred_edge.squeeze(1), edge.float())

    # ===== 骨架损失 =====
    loss_skeleton = bce_loss(pred_skeleton.squeeze(1), skeleton.float())

    # ===== 总损失（加权求和） =====
    # 主损失权重最大，辅助损失逐层递减
    loss = (loss_mask
            + 0.2 * loss_aux1    # 辅助1权重
            + 0.1 * loss_aux2    # 辅助2权重
            + 0.05 * loss_aux3   # 辅助3权重
            + 0.2 * loss_edge    # 边缘权重
            + 0.2 * loss_skeleton)  # 骨架权重

    return loss, loss_mask, loss_aux1, loss_aux2, loss_aux3, loss_edge, loss_skeleton


def evaluate(model, data_loader, device, num_classes):
    """
    评估函数：在验证集上计算混淆矩阵和 Dice 系数
    
    参数:
        model: 待评估模型
        data_loader: 验证集数据加载器
        device: 运行设备
        num_classes: 类别数
    
    返回:
        confmat: 混淆矩阵
        dice: Dice 系数值
    """
    model.eval()  # 切换到评估模式
    confmat = utils.ConfusionMatrix(num_classes)  # 混淆矩阵统计
    dice = utils.DiceCoefficient(num_classes=num_classes, ignore_index=255)  # Dice 系数统计
    metric_logger = utils.MetricLogger(delimiter="  ")  # 指标日志
    header = 'Test:'

    with torch.no_grad():  # 不计算梯度
        for image, mask, edge, skeleton in metric_logger.log_every(data_loader, 100, header):
            image = image.to(device)
            mask = mask.to(device)
            edge = edge.to(device)
            skeleton = skeleton.to(device)

            output = model(image)
            output = output["mask"]  # 只取主分割输出

            # 更新混淆矩阵和 Dice 系数
            confmat.update(mask.flatten(), output.argmax(1).flatten())
            dice.update(output, mask)

        # 多进程同步（分布式训练时使用）
        confmat.reduce_from_all_processes()
        dice.reduce_from_all_processes()

    return confmat, dice.value.item()


def train_one_epoch(model, optimizer, data_loader, device, epoch, num_classes,
                    lr_scheduler, print_freq=10, scaler=None):
    """
    训练一个 epoch
    
    参数:
        model: 模型
        optimizer: 优化器
        data_loader: 训练集数据加载器
        device: 运行设备
        epoch: 当前 epoch 数
        num_classes: 类别数
        lr_scheduler: 学习率调度器
        print_freq: 打印频率
        scaler: 混合精度训练缩放器
    
    返回:
        平均损失及各子损失、学习率
    """
    model.train()  # 切换到训练模式
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)

    # 二分类时设置前景权重为2，解决类别不平衡
    if num_classes == 2:
        loss_weight = torch.as_tensor([1.0, 2.0], device=device)
    else:
        loss_weight = None

    for image, mask, edge, skeleton in metric_logger.log_every(data_loader, print_freq, header):
        image = image.to(device)
        mask = mask.to(device)
        edge = edge.to(device)
        skeleton = skeleton.to(device)

        # 混合精度训练（可选）
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            output = model(image)
            loss, loss_mask, loss_aux1, loss_aux2, loss_aux3, loss_edge, loss_skeleton = criterion(
                output, mask, edge, skeleton, loss_weight
            )

        # 反向传播
        optimizer.zero_grad()
        if scaler is not None:
            # 混合精度训练
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # 普通训练
            loss.backward()
            optimizer.step()

        # 更新学习率
        lr_scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(loss=loss.item(), lr=lr)

    return (metric_logger.meters["loss"].global_avg,
            loss_mask, loss_aux1, loss_aux2, loss_aux3, loss_edge, loss_skeleton, lr)


def create_lr_scheduler(optimizer, num_step: int, epochs: int,
                        warmup=True, warmup_epochs=1, warmup_factor=1e-3):
    """
    创建学习率调度器（带 warmup 和 cosine 衰减）
    
    参数:
        optimizer: 优化器
        num_step: 每个 epoch 的步数
        epochs: 总训练轮数
        warmup: 是否使用 warmup
        warmup_epochs: warmup 轮数
        warmup_factor: warmup 初始学习率倍率
    
    返回:
        LambdaLR 调度器
    """
    assert num_step > 0 and epochs > 0
    if warmup is False:
        warmup_epochs = 0

    def f(x):
        """
        计算当前步数 x 对应的学习率倍率因子
        x: 当前总步数
        """
        if warmup is True and x <= (warmup_epochs * num_step):
            # Warmup 阶段：学习率从 warmup_factor 线性增长到 1
            alpha = float(x) / (warmup_epochs * num_step)
            return warmup_factor * (1 - alpha) + alpha
        else:
            # 衰减阶段：学习率从 1 按 (1 - progress)^0.9 衰减到 0
            # 参考 DeepLabV2 的学习率策略
            return (1 - (x - warmup_epochs * num_step) / ((epochs - warmup_epochs) * num_step)) ** 0.9

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=f)
