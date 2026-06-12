import os
from PIL import Image
import numpy as np
from tqdm import tqdm


img_dir = r'FIVES/train/Original'

sum_rgb = np.zeros(3)
sum_sq_rgb = np.zeros(3)
pixel_num = 0

img_list = [
    f for f in os.listdir(img_dir)
    if f.endswith('.png')
]

for img_name in tqdm(img_list):

    img_path = os.path.join(
        img_dir,
        img_name
    )

    img = Image.open(
        img_path
    ).convert('RGB')

    img = np.array(
        img,
        dtype=np.float32
    ) / 255.0

    h, w, c = img.shape

    pixel_num += h * w

    sum_rgb += img.sum(
        axis=(0, 1)
    )

    sum_sq_rgb += (
        img ** 2
    ).sum(
        axis=(0, 1)
    )

mean = sum_rgb / pixel_num

std = np.sqrt(
    sum_sq_rgb / pixel_num
    -
    mean ** 2
)

print("\nMean:")
print(mean)

print("\nStd:")
print(std)