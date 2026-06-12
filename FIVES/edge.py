import cv2
import os

mask_dir = r"FIVES\train\Ground truth"
save_dir = r"FIVES\train\Edges"

os.makedirs(save_dir, exist_ok=True)

for name in os.listdir(mask_dir):

    mask = cv2.imread(
        os.path.join(mask_dir, name),
        0
    )

    edge = cv2.Canny(mask, 50, 150)

    cv2.imwrite(
        os.path.join(save_dir, name),
        edge
    )