import os
from PIL import Image
import numpy as np
from torch.utils.data import Dataset

class FIVESDataset(Dataset):
    """FIVES数据集加载类"""
    def __init__(self, root: str, train: bool, transforms=None):
        super(FIVESDataset, self).__init__()
        self.flag = "train" if train else "test"
        data_root = os.path.join(root, "FIVES", self.flag)
        assert os.path.exists(data_root), f"path '{data_root}' does not exists."
        self.transforms = transforms
        
        # 获取原始图像文件名列表
        img_names = [i for i in os.listdir(os.path.join(data_root, "Original")) if i.endswith(".png")]
        img_names.sort()  # 排序保证一致性
        self.img_list = [os.path.join(data_root, "Original", i) for i in img_names]
        # 对应的Ground truth路径
        self.gt_list = [os.path.join(data_root, "Ground truth", i) for i in img_names]
        self.edge_list = [
            os.path.join(data_root, "Edges", i)
            for i in img_names
        ]

        self.skeleton_list = [
            os.path.join(data_root, "Skeletons", i)
            for i in img_names
        ]
        # 检查文件是否存在
        for i in self.gt_list:
            if os.path.exists(i) is False:
                raise FileNotFoundError(f"file {i} does not exists.")

    def __getitem__(self, idx):
        img = Image.open(self.img_list[idx]).convert('RGB')

        mask = Image.open(self.gt_list[idx]).convert('L')

        edge = Image.open(self.edge_list[idx]).convert('L')

        skeleton = Image.open(
            self.skeleton_list[idx]
        ).convert('L')
        
        # 转换为二值mask (0和1)
        mask = np.array(mask)
        mask = (mask > 0).astype(np.uint8)

        edge = np.array(edge)
        edge = (edge > 0).astype(np.uint8)

        skeleton = np.array(skeleton)
        skeleton = (skeleton > 0).astype(np.uint8)

        mask = Image.fromarray(mask)

        edge = Image.fromarray(edge)

        skeleton = Image.fromarray(skeleton)

        if self.transforms is not None:
            img, mask, edge, skeleton = self.transforms(img, mask,edge,skeleton)

        return img, mask, edge, skeleton

    def __len__(self):
        return len(self.img_list)

    @staticmethod
    def collate_fn(batch):
        images, masks, edges, skeletons = list(zip(*batch))
        batched_imgs = cat_list(images, fill_value=0)
        batched_masks = cat_list(masks, fill_value=255)
        batched_edges = cat_list(edges, fill_value=255)
        batched_skeletons = cat_list(
            skeletons,
            fill_value=255
        )
        return batched_imgs, batched_masks, batched_edges, batched_skeletons


def cat_list(images, fill_value=0):
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs


