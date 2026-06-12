# 多任务深监督 UNet - FIVES 眼底图像分割

基于 PyTorch 实现的改进版 UNet，用于 FIVES 眼底图像血管分割。模型融合了以下改进：

- **TripletAttention 注意力机制**：在 Bottleneck 处引入三分支注意力，增强特征表达
- **深度监督（Deep Supervision）**：4 个不同尺度的辅助输出，加速收敛并提升性能
- **多任务学习**：同时预测分割 mask、边缘（edge）和骨架（skeleton）

## 项目结构

```
├── src/
│   └── unet.py              # UNet 模型定义
├── my_dataset.py            # FIVES 数据集加载
├── transforms.py            # 数据增强与预处理
├── train_fives.py           # 训练脚本
├── predict_fives.py         # 推理/预测脚本
├── compute_mean_std.py      # 计算数据集均值和标准差
├── FIVES/                   # FIVES 数据集目录
│   ├── train/
│   │   ├── Original/        # 原始图像
│   │   ├── Ground truth/    # 分割标注
│   │   ├── Edges/           # 边缘标注
│   │   └── Skeletons/       # 骨架标注
│   └── test/
│       ├── Original/
│       ├── Ground truth/
│       ├── Edges/
│       └── Skeletons/
└── save_weights/            # 模型权重保存目录
```

## 环境要求

- Python >= 3.7
- PyTorch >= 1.10
- torchvision
- numpy
- Pillow
- TensorBoard

## 数据集

使用 [FIVES](https://github.com/AlanChou/FIVES) 眼底图像数据集。数据集应放置于项目根目录下的 `FIVES/` 文件夹中，包含 `train` 和 `test` 两个子集，每个子集包含以下四个文件夹：

- `Original/`：原始眼底图像
- `Ground truth/`：血管分割标注
- `Edges/`：边缘标注
- `Skeletons/`：骨架标注

## 使用方法

### 训练

```bash
python train_fives.py --data-path ./ --epochs 100 --batch-size 2 --lr 0.01
```

常用参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data-path` | `./` | 数据集根目录 |
| `--num-classes` | `1` | 分割类别数（不含背景） |
| `--batch-size` | `2` | 批次大小 |
| `--epochs` | `100` | 训练轮数 |
| `--lr` | `0.01` | 初始学习率 |
| `--momentum` | `0.9` | SGD 动量 |
| `--weight-decay` | `1e-4` | 权重衰减 |
| `--resume` | `''` | 从检查点恢复训练 |
| `--save-best` | `True` | 仅保存最佳 Dice 权重 |
| `--amp` | `False` | 启用混合精度训练 |

### 推理

修改 `predict_fives.py` 中的权重路径和图像路径后运行：

```bash
python predict_fives.py
```

### 查看训练日志

```bash
tensorboard --logdir runs/
```

## 模型输出

模型前向传播返回一个字典，包含：

- `mask`：主分割输出
- `edge`：边缘预测
- `skeleton`：骨架预测
- `aux1` ~ `aux3`：深度监督辅助输出


