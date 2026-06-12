"""
图像分割数据增强模块
支持同时对图像、掩码、边缘、骨架四种数据进行同步变换
"""
import numpy as np
import random

import torch
from torchvision import transforms as T
from torchvision.transforms import functional as F


def pad_if_smaller(img, size, fill=0):
    """
    如果图像最小边长小于给定size，则用数值fill进行padding
    参数:
        img: PIL图像
        size: 目标最小边长
        fill: 填充值
    返回:
        padding后的图像
    """
    min_size = min(img.size)
    if min_size < size:
        ow, oh = img.size
        padh = size - oh if oh < size else 0
        padw = size - ow if ow < size else 0
        img = F.pad(img, (0, 0, padw, padh), fill=fill)
    return img


class Compose:
    """
    组合多个变换操作，按顺序依次应用
    """
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, mask, edge, skeleton):
        """依次应用所有变换"""
        for t in self.transforms:
            image, mask, edge, skeleton = t(image, mask, edge, skeleton)
        return image, mask, edge, skeleton


class RandomResize(object):
    """
    随机缩放：在[min_size, max_size]范围内随机选择一个尺寸进行缩放
    """
    def __init__(self, min_size, max_size=None):
        self.min_size = min_size
        self.max_size = max_size if max_size is not None else min_size

    def __call__(self, image, mask, edge, skeleton):
        size = random.randint(self.min_size, self.max_size)
        image = F.resize(image, size)
        # 掩码、边缘、骨架使用最近邻插值，避免产生新类别值
        mask = F.resize(mask, size, interpolation=T.InterpolationMode.NEAREST)
        edge = F.resize(edge, size, interpolation=T.InterpolationMode.NEAREST)
        skeleton = F.resize(skeleton, size, interpolation=T.InterpolationMode.NEAREST)
        return image, mask, edge, skeleton


class Resize(object):
    """
    固定尺寸缩放
    """
    def __init__(self, size):
        self.size = size

    def __call__(self, image, mask, edge, skeleton):
        image = F.resize(image, self.size)
        mask = F.resize(mask, self.size, interpolation=T.InterpolationMode.NEAREST)
        edge = F.resize(edge, self.size, interpolation=T.InterpolationMode.NEAREST)
        skeleton = F.resize(skeleton, self.size, interpolation=T.InterpolationMode.NEAREST)
        return image, mask, edge, skeleton


class RandomHorizontalFlip(object):
    """
    随机水平翻转
    """
    def __init__(self, flip_prob):
        self.flip_prob = flip_prob

    def __call__(self, image, mask, edge, skeleton):
        if random.random() < self.flip_prob:
            image = F.hflip(image)
            mask = F.hflip(mask)
            edge = F.hflip(edge)
            skeleton = F.hflip(skeleton)
        return image, mask, edge, skeleton


class RandomVerticalFlip(object):
    """
    随机垂直翻转
    """
    def __init__(self, flip_prob):
        self.flip_prob = flip_prob

    def __call__(self, image, mask, edge, skeleton):
        if random.random() < self.flip_prob:
            image = F.vflip(image)
            mask = F.vflip(mask)
            edge = F.vflip(edge)
            skeleton = F.vflip(skeleton)
        return image, mask, edge, skeleton


class RandomCrop(object):
    """
    随机裁剪：从图像中随机裁剪出指定大小的区域
    """
    def __init__(self, size):
        self.size = size

    def __call__(self, image, mask, edge, skeleton):
        # 先确保图像足够大
        image = pad_if_smaller(image, self.size)
        mask = pad_if_smaller(mask, self.size, fill=255)  # 掩码填充255（忽略区域）
        edge = pad_if_smaller(edge, self.size, fill=0)
        skeleton = pad_if_smaller(skeleton, self.size, fill=0)

        # 获取随机裁剪参数
        crop_params = T.RandomCrop.get_params(image, (self.size, self.size))
        # 对四种数据使用相同的裁剪参数
        image = F.crop(image, *crop_params)
        mask = F.crop(mask, *crop_params)
        edge = F.crop(edge, *crop_params)
        skeleton = F.crop(skeleton, *crop_params)
        return image, mask, edge, skeleton


class CenterCrop(object):
    """
    中心裁剪：从图像中心裁剪出指定大小的区域
    """
    def __init__(self, size):
        self.size = size

    def __call__(self, image, mask, edge, skeleton):
        image = F.center_crop(image, self.size)
        mask = F.center_crop(mask, self.size)
        edge = F.center_crop(edge, self.size)
        skeleton = F.center_crop(skeleton, self.size)
        return image, mask, edge, skeleton


class ToTensor(object):
    """
    转换为Tensor格式
    - 图像：转为 (C, H, W) 并归一化到 [0, 1]
    - 掩码/边缘/骨架：转为 int64 类型的 Tensor
    """
    def __call__(self, image, mask, edge, skeleton):
        image = F.to_tensor(image)
        mask = torch.as_tensor(np.array(mask), dtype=torch.int64)
        edge = torch.as_tensor(np.array(edge), dtype=torch.int64)
        skeleton = torch.as_tensor(np.array(skeleton), dtype=torch.int64)
        return image, mask, edge, skeleton


class Normalize(object):
    """
    图像归一化：减去均值，除以标准差
    掩码/边缘/骨架不做归一化
    """
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image, mask, edge, skeleton):
        image = F.normalize(image, mean=self.mean, std=self.std)
        return image, mask, edge, skeleton
