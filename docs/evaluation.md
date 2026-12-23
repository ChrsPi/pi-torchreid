# Evaluation

```bash
pi-torchreid eval --weights model.safetensors data.root=reid-data
```

This tests on the datasets that the config of the model names. `data.test` chooses others, and must be given for a [converted model](coming-from-torchreid.md), which names none. The model file does not record where your datasets are, so give `data.root` unless they are in `reid-data`.

The results are printed as one line of JSON, and as a table among the messages. To keep them, add `> results.json`: messages go to the other output stream.

## The scores

For each *query* image, the images of the *gallery* are sorted by their distance. The scores say how well that puts images of the same individual first. All are from 0 to 1.

| Score | Meaning |
|---|---|
| `rank1`, `rank5`, `rank10`, `rank20` | the share of queries with a right image among the first 1, 5, 10 or 20. These are points of the CMC curve |
| `mAP` | mean average precision, which considers all right images and not only the first |
| `mINP` | how early the hardest right image is found: the number of right images divided by the place of the last one |

- As in the protocol of Market-1501, gallery images of the same individual from the same camera as the query are left out, because they are often nearly the same picture.
- At equal distances, wrong images come first. A model that gives every image the same embedding therefore scores near 0.

`eval.metric` is `cosine` or `euclidean`. A model file records the metric it was trained with, and `eval` uses that one.

## Test on other datasets

A model is most useful if it works on images from places it has not seen. Name such datasets in `data.test`:

```bash
pi-torchreid eval --weights model.safetensors "data.test=[market1501, msmt17]"
```

The same list in a training config scores all of them at the end of the run. It is an error to train on query images of a test dataset.

The published OSNet models for this [cross-dataset setting](model-zoo.md#cross-dataset) were trained with `RandomHorizontalFlip` and `ColorJitter`, without random erasing. OSNet-IBN and OSNet-AIN were designed for it.

## Splits

Some datasets have several splits into training and test images. Set one with the option `split`, for training and testing alike:

```yaml
data:
  train: [{name: viper, split: 0}]
  test: [{name: viper, split: 0}]
```

| Dataset | Splits | Usual protocol |
|---|---|---|
| `viper`, `cuhk01` | 0 to 19 | train on the ten even splits, and average all 20. Splits 0 and 1 have the same training images, with query and gallery swapped, and so on |
| `grid`, `ilids`, `prid` | 0 to 9 | average all 10 |
| `cuhk03` | one with 767 training people, the default | |
| `cuhk03` with `classic_split: true` | 0 to 19 | average all 20 |
| the others | one | |

The random splits are the same on every machine. The classic protocol of CUHK03 draws one gallery image per person, repeats this ten times and averages the ranks. The library does so by itself.

A loop trains and averages. [Training](training.md#from-python) says why the examples on this page start with `if __name__`:

```python
from statistics import mean

import pi_torchreid

if __name__ == "__main__":
    scores = []
    for split in range(0, 20, 2):
        data = [
            f"data.train=[{{name: viper, split: {split}}}]",
            f"data.test=[{{name: viper, split: {split}}}, {{name: viper, split: {split + 1}}}]",
        ]
        config = pi_torchreid.load_config("my.yaml", data)
        results = pi_torchreid.train(config, f"runs/viper_{split}")
        scores += [result["rank1"] for result in results.values()]
    print(f"rank 1 over {len(scores)} splits: {mean(scores):.3f}")
```

## Re-ranking

```bash
pi-torchreid eval --weights model.safetensors eval.rerank=true
```

[Re-ranking](https://arxiv.org/abs/1701.08398) (Zhong et al., CVPR 2017) also considers which images are near to each other. It uses the whole test set at once, so say so when you report its scores.

It compares every image with every other. That takes 1.5 GB of memory for the 19,000 test images of Market-1501, but 35 GB for the 94,000 of MSMT17. The library refuses to start if the memory cannot suffice.

## Test robustness

`data.eval_transforms` degrades the test images before the model sees them:

```bash
pi-torchreid eval --weights model.safetensors \
  "data.eval_transforms=[{name: resolution, scale: 0.5}, {name: jpeg, quality: 30}]"
```

| Transform | Option and default |
|---|---|
| `resolution` | `scale: 0.5` shrinks the image and enlarges it again |
| `jpeg` | `quality: 50` |
| `gaussian_blur` | `sigma: 2.0`, in pixels |
| `gaussian_noise` | `std: 0.1`, as a share of the full brightness |
| `brightness` | `factor: 0.7`; below 1 is darker |
| `contrast` | `factor: 0.5`; below 1 is flatter |
| `rotation` | `angle: 10.0`, in degrees |
| `grayscale` | none |

They apply to images that already have the input size of the model.

## Look at the results

`save_ranked_images` writes one picture per query: the query, then the nearest gallery images, with a green border if they are right and a red one if not. `save_activation_maps` shows which parts of an image the features come from.

```python
from pi_torchreid.checkpoint import load_model
from pi_torchreid.datasets import load_test_datasets
from pi_torchreid.evaluation import distance_function, embed_images, save_activation_maps, save_ranked_images

if __name__ == "__main__":
    model, header = load_model("model.safetensors")
    model.to("cpu")  # or "cuda"
    dataset = load_test_datasets(header.config.data)["market1501"]

    query = embed_images(model, dataset.query)
    gallery = embed_images(model, dataset.gallery)
    distances = distance_function(header.metric)(query, gallery)

    same_camera = dataset.ignore_same_camera
    save_ranked_images("ranked", distances[:20], dataset.query[:20], dataset.gallery, ignore_same_camera=same_camera)
    save_activation_maps("maps", model, dataset.query[:20])
```

The pictures leave out the images that the scores leave out. That is what `ignore_same_camera` says: for a dataset without camera labels it is `False`, and otherwise no right image would be shown.

What a map shows depends on the backbone. The [reference](api/evaluation.md) explains it.

## From Python

```python
import pi_torchreid
from pi_torchreid.checkpoint import load_model

if __name__ == "__main__":
    model, header = load_model("model.safetensors")
    results = pi_torchreid.evaluate(model, header.config)  # on the device of the model
    print(results["market1501"]["rank1"])
```

A dataset can bring [its own protocol](extending.md#dataset).
