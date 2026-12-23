# API reference

What most programs need can be imported from `pi_torchreid` itself:

| Name | Purpose |
|---|---|
| [`FeatureExtractor`](inference.md) | embed images in a program |
| [`extract`, `export_onnx`](inference.md) | embed a folder, write an ONNX file |
| [`load_config`, `Config`](config.md) | read and check configs |
| [`train`, `resume`, `Trainer`](training.md) | train |
| [`benchmark`](training.md) | measure speed |
| [`evaluate`](evaluation.md) | score a model |
| [`build_model`, `ReIDModel`, `Backbone`](models.md) | models |
| [`BackboneOutput`, `FeatureInfo`, `ReIDOutput`, `Batch`, `EmbeddingSet`](types.md) | what the parts pass to each other |
| [`Preprocess`](models.md) | image size and normalisation |
| [`Dataset`](datasets.md) | datasets |
| [`BACKBONES`, `HEADS`, `LOSSES`, `DATASETS`, `TRANSFORMS`, `TRAINERS`](registry.md) | names of parts |

Loading and saving models is in [`pi_torchreid.checkpoint`](checkpoints.md), and loading torchreid's weights in [`pi_torchreid.legacy`](checkpoints.md).

```{toctree}
:hidden:

inference
checkpoints
config
training
evaluation
models
types
datasets
registry
```
