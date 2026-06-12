import os
import random
import time
import datetime
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from src import UNet
from train_utils import train_one_epoch, evaluate, create_lr_scheduler
from my_dataset import FIVESDataset
import transforms as T


# ==================== 数据预处理类 ====================

class SegmentationPresetTrain:
    """训练集数据预处理：包含resize、随机翻转、归一化等增强操作"""
    def __init__(self, size=(512,512), hflip_prob=0.5, vflip_prob=0.5,
                 mean=(0.337, 0.153, 0.0649), std=(0.243, 0.124, 0.055)):
        trans = [T.Resize(size)]
        # 随机水平翻转
        if hflip_prob > 0:
            trans.append(T.RandomHorizontalFlip(hflip_prob))
        # 随机垂直翻转
        if vflip_prob > 0:
            trans.append(T.RandomVerticalFlip(vflip_prob))
        trans.extend([
            T.ToTensor(),              # 转换为Tensor并归一化到[0,1]
            T.Normalize(mean=mean, std=std),  # 标准化
        ])
        self.transforms = T.Compose(trans)

    def __call__(self, img, mask, edge, skeleton):
        return self.transforms(img, mask, edge, skeleton)


class SegmentationPresetEval:
    """验证集数据预处理：仅包含resize和标准化，不做数据增强"""
    def __init__(self, size=(512, 512), mean=(0.337, 0.153, 0.0649), std=(0.243, 0.124, 0.055)):
        self.transforms = T.Compose([
            T.Resize(size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])

    def __call__(self, img, mask, edge, skeleton):
        return self.transforms(img, mask, edge, skeleton)


def get_transform(train, mean=(0.337, 0.153, 0.0649), std=(0.243, 0.124, 0.055)):
    """根据训练/验证模式返回对应的数据预处理对象"""
    size = (512,512)

    if train:
        return SegmentationPresetTrain(size, mean=mean, std=std)
    else:
        return SegmentationPresetEval(size, mean=mean, std=std)


def create_model(num_classes):
    """创建UNet模型"""
    model = UNet(in_channels=3, num_classes=num_classes)
    return model


def main(args):
    # 设置随机种子以保证实验可复现性
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 配置训练设备和基础参数
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    batch_size = args.batch_size
    num_classes = args.num_classes + 1  # +1 用于背景类

    mean=(0.337, 0.153, 0.0649)
    std=(0.243, 0.124, 0.055)

    # 创建TensorBoard writer用于可视化训练过程
    writer = SummaryWriter(log_dir=f"runs/fives_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}")

    # 创建结果记录文件
    results_file = "results_fives_{}.txt".format(datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    
    # 加载训练集和验证集
    train_dataset = FIVESDataset(args.data_path,
                                 train=True,
                                 transforms=get_transform(train=True, mean=mean, std=std))

    val_dataset = FIVESDataset(args.data_path,
                               train=False,
                               transforms=get_transform(train=False, mean=mean, std=std))

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")

    # 创建DataLoader
    num_workers = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size,
                                               num_workers=num_workers,
                                               shuffle=True,
                                               pin_memory=True,
                                               collate_fn=train_dataset.collate_fn)

    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=1,
                                             num_workers=num_workers,
                                             pin_memory=True,
                                             collate_fn=val_dataset.collate_fn)

    # 创建模型并加载到设备
    model = create_model(num_classes=num_classes)
    model.to(device)
    # 可选：加载预训练权重
    # weights_path = r"save_weights\xxx.pth"
    # model.load_state_dict(torch.load(weights_path, map_location='cpu')['model'])
    

    # 配置优化器，仅优化需要梯度的参数
    params_to_optimize = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params_to_optimize,
        lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
    )
    # 混合精度训练缩放器
    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    # 创建学习率调度器（包含warmup）
    lr_scheduler = create_lr_scheduler(optimizer, len(train_loader), args.epochs, warmup=True)
    
    # 从检查点恢复训练
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        args.start_epoch = checkpoint['epoch'] + 1
        if args.amp:
            scaler.load_state_dict(checkpoint["scaler"])

    best_dice = 0.
    start_time = time.time()
    # 开始训练循环
    for epoch in range(args.start_epoch, args.epochs):
        mean_loss, loss_mask, loss_aux1, loss_aux2, loss_aux3, loss_edge, loss_skeleton, lr = train_one_epoch(model, optimizer,
                                         train_loader, device, epoch,
                                         num_classes, lr_scheduler=lr_scheduler,
                                         print_freq=10, scaler=scaler)
        
        # 记录训练损失到TensorBoard
        writer.add_scalar("train/loss_mask", loss_mask.item(), epoch)
        writer.add_scalar("train/loss_aux1", loss_aux1.item(), epoch)
        writer.add_scalar("train/loss_aux2", loss_aux2.item(), epoch)
        writer.add_scalar("train/loss_aux3", loss_aux3.item(), epoch)
        writer.add_scalar("train/loss_edge", loss_edge.item(), epoch)
        writer.add_scalar("train/loss_skeleton", loss_skeleton.item(), epoch)
        writer.add_scalar("train/lr", lr, epoch)
    

        # 验证模型性能
        confmat, dice = evaluate(model, val_loader, device=device, num_classes=num_classes)
        val_info = str(confmat)
        print(val_info)
        print(f"dice coefficient: {dice:.3f}")
        
        # 记录验证指标到TensorBoard
        writer.add_scalar("val/dice", dice, epoch)
        acc_global, acc, iu = confmat.compute()
        writer.add_scalar("val/mean_iou", iu.mean().item(), epoch)
        for i in range(num_classes):
            writer.add_scalar(f"val/iou_class_{i}", iu[i].item(), epoch)

        # 将训练结果写入文件
        with open(results_file, "a") as f:
            train_info = f"[epoch: {epoch}]\n" \
                         f"train_loss: {mean_loss:.4f}\n" \
                         f"lr: {lr:.6f}\n" \
                         f"dice coefficient: {dice:.3f}\n"
            f.write(train_info + val_info + "\n\n")

        # 如果启用best模式，仅保存dice最高的模型
        if args.save_best is True:
            if best_dice < dice:
                best_dice = dice
            else:
                continue

        # 构建保存文件字典
        save_file = {"model": model.state_dict(),
                     "optimizer": optimizer.state_dict(),
                     "lr_scheduler": lr_scheduler.state_dict(),
                     "epoch": epoch,
                     "args": args}
        if args.amp:
            save_file["scaler"] = scaler.state_dict()

        # 保存模型权重
        if args.save_best is True:
            torch.save(save_file, "save_weights/fives_best0.pth")
        else:
            torch.save(save_file, "save_weights/fives_model_{}.pth".format(epoch))

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("training time {}".format(total_time_str))
    writer.close()


def parse_args():
    """解析命令行参数"""
    import argparse
    parser = argparse.ArgumentParser(description="pytorch unet training for FIVES dataset")

    parser.add_argument("--data-path", default="./", help="FIVES dataset root")
    parser.add_argument("--num-classes", default=1, type=int)
    parser.add_argument("--device", default="cuda", help="training device")
    parser.add_argument("-b", "--batch-size", default=2, type=int)
    parser.add_argument("--epochs", default=100, type=int, metavar="N",
                        help="number of total epochs to train")

    parser.add_argument('--lr', default=0.01, type=float, help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                        help='momentum')
    parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                        metavar='W', help='weight decay (default: 1e-4)',
                        dest='weight_decay')
    parser.add_argument('--print-freq', default=1, type=int, help='print frequency')
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--save-best', default=True, type=bool, help='only save best dice weights')
    parser.add_argument("--amp", default=False, type=bool,
                        help="Use torch.cuda.amp for mixed precision training")

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    # 创建权重保存目录
    if not os.path.exists("./save_weights"):
        os.mkdir("./save_weights")
    main(args)
