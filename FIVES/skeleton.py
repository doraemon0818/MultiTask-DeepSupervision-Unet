import os
import cv2
import numpy as np

from skimage.morphology import skeletonize

mask_dir = r"FIVES\test\Ground truth"
save_dir = r"FIVES\test\Skeletons"

os.makedirs(save_dir, exist_ok=True)

for name in os.listdir(mask_dir):

    mask = cv2.imread(
        os.path.join(mask_dir, name),
        0
    )

    mask = mask > 127

    skel = skeletonize(mask)

    skel = (skel * 255).astype(np.uint8)

    cv2.imwrite(
        os.path.join(save_dir, name),
        skel
    )