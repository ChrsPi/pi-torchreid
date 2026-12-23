"""Draws a small dataset in the layout of Market-1501, to try the library without a real one.

    python toy_data.py toy-data

It writes 48 people as a shirt and trousers of random colours, seen by two cameras.
"""

from pathlib import Path
import sys

import numpy as np
from PIL import Image

random = np.random.default_rng(0)
folder = Path(sys.argv[1], "market1501", "Market-1501-v15.09.15")

for person in range(1, 49):
    shirt, trousers = random.uniform(40, 215, (2, 3))
    for number in range(8):
        camera = number % 2 + 1
        pixels = np.full((128, 64, 3), 128.0)  # a grey background
        left = random.integers(4, 20)
        pixels[24:70, left : left + 40] = shirt
        pixels[70:120, left + 6 : left + 34] = trousers
        pixels *= 0.8 if camera == 2 else 1.1
        pixels += random.normal(0, 15, pixels.shape)

        # The first 32 people are for training. Of the others, each camera's first image is a query.
        part = "bounding_box_train" if person <= 32 else "query" if number < 2 else "bounding_box_test"
        (folder / part).mkdir(parents=True, exist_ok=True)
        name = f"{person:04d}_c{camera}s1_{number:06d}_00.jpg"
        Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(folder / part / name)
