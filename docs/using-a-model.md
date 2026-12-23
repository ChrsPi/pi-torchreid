# Using a model

A finished model is one file, `model.safetensors`. It holds the weights and how to prepare images for them, so you never set a mean, a size or an interpolation yourself. It cannot run code when it is loaded.

You get one by [training](training.md) or by [converting old weights](coming-from-torchreid.md#convert-old-weights).

## In a Python program

```python
import pi_torchreid

extractor = pi_torchreid.FeatureExtractor("model.safetensors")
embeddings = extractor(["crops/a.jpg", "crops/b.jpg"])
print(embeddings.shape)  # one row per image, float32, on the CPU
```

It uses the first GPU, or the CPU if there is none. `device="cpu"` chooses.

You can give it:

- one image or a list. An image is a path, a PIL image, or a NumPy array `[H, W, 3]` of type `uint8` in the order red, green, blue. The images can have different sizes.
- a PyTorch tensor `[B, 3, H, W]` of type `uint8`: a batch of RGB images from 0 to 255 that already have the size `extractor.model.preprocess.size`. It is normalised, but not resized.

The images should be cropped to one object each, like the training images. The library does not detect objects.

### Crops of a video frame

A tracker needs embeddings for every box of a frame. Give all crops in one call, because a GPU is much faster with batches:

```python
import numpy as np

frame = np.zeros((720, 1280, 3), dtype=np.uint8)  # your video frame, in RGB
boxes = [(100, 200, 180, 400), (600, 150, 690, 380)]  # x1, y1, x2, y2

crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]
embeddings = extractor(crops)
```

- OpenCV reads images as blue, green, red. Turn them around with `frame[..., ::-1]`.
- An empty list gives an empty result, so a frame without boxes needs no special case.
- `FeatureExtractor("model.safetensors", precision="bf16")` can be faster on a GPU. It changes the embeddings slightly, so use the same precision for all images that you compare.

## Compare embeddings

Use the metric that belongs to the model. It is in `extractor.metric`.

```python
import torch
from torch.nn import functional


def distances(query, gallery, metric):
    if metric == "cosine":
        return 1 - functional.normalize(query) @ functional.normalize(gallery).T
    return torch.cdist(query, gallery)  # euclidean


result = distances(embeddings, embeddings, extractor.metric)  # small means alike
```

- Embeddings are not normalised. Without `normalize`, a dot product is not the cosine similarity.
- Never compare embeddings of two different models.
- There is no threshold that fits every model. Choose one from distances between images of your own, of which you know who is in them.

## A folder of images

```bash
pi-torchreid extract --weights model.safetensors --images crops --out features.npz
```

This also searches subfolders. NumPy reads the result:

```python
import numpy as np

features = np.load("features.npz")
print(features["embeddings"].shape)  # one row per image
print(features["paths"][0])          # the image of the first row, relative to the folder
print(features["metric"])            # how to compare them
```

`--precision bf16` can be faster on a GPU.

This finds the five images that are most similar to another one, with `distances` from above:

```python
gallery = torch.from_numpy(features["embeddings"])
query = extractor("crops/a.jpg")
nearest = distances(query, gallery, features["metric"])[0].argsort()[:5]
print(features["paths"][nearest])
```

## Export to ONNX

An ONNX file runs without PyTorch and without this library, for example in ONNX Runtime or OpenVINO. The export needs the [`export` extra](getting-started.md#extras) and PyTorch 2.8 or newer.

```bash
pi-torchreid export --weights model.safetensors --out model.onnx
```

- **Input `images`:** `uint8` RGB images `[B, 3, H, W]` from 0 to 255, resized to the size of the model. `B` can be any number. Do not normalise them: the file does.
- **Output `embeddings`:** `float32 [B, D]`, the same as from PyTorch up to rounding.
- **Metadata:** `size` (height and width), `interpolation` and `metric`.

To use the file with ONNX Runtime, install it with `pip install onnxruntime`:

```python
import json

import numpy as np
import onnxruntime
from PIL import Image

session = onnxruntime.InferenceSession("model.onnx")
metadata = session.get_modelmeta().custom_metadata_map
height, width = json.loads(metadata["size"])
interpolation = {"bilinear": Image.Resampling.BILINEAR, "bicubic": Image.Resampling.BICUBIC}[metadata["interpolation"]]

image = Image.open("crops/a.jpg").convert("RGB").resize((width, height), interpolation)
batch = np.asarray(image).transpose(2, 0, 1)[None]
(embeddings,) = session.run(None, {"images": batch})
```

Resize as PIL does. When it shrinks an image, it averages pixels. Most functions of OpenCV do not, and give other embeddings.

## Share a model

`model.safetensors` contains no paths of your machine. It names the licence of the pretrained backbone, which may have conditions for models derived from it. See [licences](models.md#licences).

A model with a backbone or head from another package needs that package to be loaded. The file names it.
