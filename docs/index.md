# Pi-Torchreid

Pi-Torchreid is a [PyTorch](https://pytorch.org/) library for object re-identification: finding images of the same person, vehicle or other object among many. It trains models that turn an image into an embedding, scores them on the usual datasets, and uses them from the command line or from Python.

It continues [Torchreid](https://github.com/KaiyangZhou/deep-person-reid) by Kaiyang Zhou and is developed independently of it.

**Use it**

- [Getting started](getting-started.md): install the library, train a first model and embed images with it.
- [Training](training.md): configs, recipes, resuming and speed.
- [Evaluation](evaluation.md): scores, splits, cross-dataset tests and re-ranking.
- [Using a model](using-a-model.md): embeddings in your own program, for a folder of images, or through ONNX.

**Look it up**

- [Datasets](datasets.md): where to get them, where to put them, and how to add your own.
- [Models](models.md): backbones, heads, licences and speed.
- [Model zoo](model-zoo.md): published Torchreid weights that can be converted.
- [Coming from Torchreid](coming-from-torchreid.md): what replaces what.

**Build on it**

- [Extending](extending.md): add a backbone, head, loss or dataset from a package of your own.
- [API reference](api/index.md)
- [Design](design/core-api.md): how the library works, and why.
- [Contributing](contributing.md) and the [changelog](changelog.md)

```{toctree}
:hidden:

getting-started
training
evaluation
using-a-model
```

```{toctree}
:hidden:
:caption: Look up

datasets
models
model-zoo
coming-from-torchreid
```

```{toctree}
:hidden:
:caption: Build on it

extending
api/index
design/core-api
contributing
changelog
```
