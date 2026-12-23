# Coming from Torchreid

Pi-Torchreid continues [Torchreid](https://github.com/KaiyangZhou/deep-person-reid) with new code. Your **weights** still work after a conversion. Your **datasets** can stay where they are, except a Market-1501 without the folder `Market-1501-v15.09.15`: create it, and move the image folders into it. Your **configs, commands and Python code** do not work any more, and there is no compatibility layer.

## Convert old weights

```bash
pi-torchreid convert model.pth.tar-250 --arch osnet_x1_0 --out model.safetensors
```

`--arch` is the old model name:

- `resnet50`, `resnet50_fc512`, `resnet50_ibn_a`, `resnet50_ibn_b`
- `pcb_p4`, `pcb_p6`
- `osnet_x1_0`, `osnet_x0_75`, `osnet_x0_5`, `osnet_x0_25`, `osnet_ibn_x1_0`
- `osnet_ain_x1_0`, `osnet_ain_x0_75`, `osnet_ain_x0_5`, `osnet_ain_x0_25`

The embeddings are those of torchreid. Tests compare every one of these models with saved results of the old code. A file that does not fit exactly is refused.

Old files do not say how images were prepared or compared. `convert` assumes torchreid's defaults and prints them: 256x128 pixels, the mean and standard deviation of ImageNet, and Euclidean distance. If you trained with other settings, give them:

```bash
pi-torchreid convert model.pth.tar-100 --arch pcb_p6 --out model.safetensors \
  --input-size 384 128 --metric cosine
```

Then use the new file for [evaluation](evaluation.md), [embeddings](using-a-model.md) or [fine-tuning](training.md#fine-tune-a-model). To keep training with an old model, write its parts into the config:

| Old model | `backbone` | `head` |
|---|---|---|
| `resnet50` | `{name: resnet50}` | `{name: linear}` |
| `resnet50_fc512` | `{name: resnet50, last_stride: 1, fc_dim: 512}` | `{name: linear}` |
| `resnet50_ibn_a` | `{name: resnet50, ibn: a}` | `{name: linear}` |
| `resnet50_ibn_b` | `{name: resnet50, ibn: b}` | `{name: linear}` |
| `pcb_p4` | `{name: resnet50, last_stride: 1}` | `{name: pcb, parts: 4}` |
| `pcb_p6` | `{name: resnet50, last_stride: 1}` | `{name: pcb, parts: 6}` |
| any OSNet | its old name, such as `{name: osnet_x1_0}` | `{name: linear}` |

Only the weights are converted. An interrupted run of torchreid cannot be resumed.

## Commands and Python

| Torchreid | Pi-Torchreid |
|---|---|
| `scripts/main.py --config-file x.yaml` | `pi-torchreid train --config x.yaml` |
| the same with `test.evaluate True` | `pi-torchreid eval --weights model.safetensors "data.test=[market1501]"`. A converted model names no test dataset, so `data.test` is needed |
| the same with `model.resume` | `pi-torchreid train --resume runs/x/last.pt` |
| `ImageDataManager`, `build_model`, `build_optimizer`, `Engine.run` | `pi_torchreid.load_config` and `pi_torchreid.train` |
| `utils.FeatureExtractor(model_name, model_path)` | [`pi_torchreid.FeatureExtractor("model.safetensors")`](using-a-model.md). It returns embeddings on the CPU. A tensor must be `uint8` and not normalised; for normalised images there is `extractor.model.embed` |
| `data.register_image_dataset` | `DATASETS.register`, see [below](#a-dataset-class) |
| `tools/visualize_actmap.py`, `test.visrank` | [`save_activation_maps` and `save_ranked_images`](evaluation.md#look-at-the-results) |
| `tools/parse_test_res.py` | results are JSON; see [splits](evaluation.md#splits) |

### A dataset class

An old class needs these changes. [A dataset of your own](datasets.md#a-dataset-of-your-own) shows a complete one.

1. The base class is `pi_torchreid.Dataset`, not `ImageDataset`. Helpers such as `check_before_run` are gone.
2. Set `self.train`, `self.query` and `self.gallery` instead of calling `super().__init__(train, query, gallery)`.
3. Each image has four values. Add `0` as the fourth if yours have three.
4. Do not renumber the training images from 0. The library does that, and a pid must mean the same individual in all three lists.
5. Put `@DATASETS.register("my_dataset")` above the class.

## Configs

Many defaults differ. A key that your old file left out therefore has to be written down now, or the model trains with other settings: the default weight decay, for example, is a hundred times as large. This config is torchreid's defaults in the new form. Start with it, and then change what your old file sets:

```yaml
model:
  input_size: [256, 128]
  backbone: {name: resnet50}
  head: {name: linear}
losses:
  - {name: cross_entropy, label_smoothing: 0.1}
data:
  train: [market1501]
  test: [market1501]
  sampler: {name: random}
optim: {name: Adam, lr: 3.0e-4, weight_decay: 5.0e-4}
train:
  epochs: 60
  batch_size: 32
  warmup_epochs: 0
  schedule: {name: step, milestones: [20, 40]}
  precision: fp32
eval: {metric: euclidean}
```

The recipes `market1501_osnet_x1_0` and `market1501_resnet50` are two of torchreid's own files in the new form.

| Torchreid | Pi-Torchreid |
|---|---|
| `model.name` | `model.backbone` and `model.head`, see [above](#convert-old-weights) |
| `model.pretrained`, `model.load_weights` | `model.init`: `pretrained`, `random` or a file |
| `data.sources`, `data.targets` | `data.train`, `data.test` |
| `data.height`, `data.width` | `model.input_size` |
| `data.norm_mean`, `data.norm_std` | none: the backbone knows them |
| `data.combineall` | `all_images: true` at a dataset in `data.train` |
| `data.split_id` | `split` at a dataset. The random splits are now the same everywhere, and an old `splits.json` is not read |
| `data.save_dir` | `--run-dir` |
| `data.transforms`, `aug.train.*` | `data.transforms`, a list with options |
| `random_crop.scale_factor`, `random_patch.prob_happen` | `scale`, `p` |
| `aug.test.*` | `data.eval_transforms`, a list with options |
| `market1501.use_500k_distractors` | `distractors: true` at the dataset |
| `cuhk03.labeled_images`, `cuhk03.classic_split` | `labeled: true` and `classic_split: true` at the dataset |
| `cuhk03.use_metric_cuhk03` | none: the classic split always uses it |
| `sampler.train_sampler: RandomSampler` | `data.sampler: {name: random}` |
| `RandomIdentitySampler`, `sampler.num_instances` | `{name: identity, images_per_id: 4}` |
| `RandomDomainSampler`, `sampler.num_cams` | `{name: domain, cameras_per_batch: 4}` |
| `RandomDatasetSampler`, `sampler.num_datasets` | `{name: dataset, datasets_per_batch: 2}` |
| `train.optim: adam` | `optim: {name: Adam}` |
| `train.optim: amsgrad` | `optim: {name: Adam, amsgrad: true}` |
| `train.optim: radam` | `optim: {name: RAdam}` |
| `train.optim: sgd` | `optim: {name: SGD, momentum: 0.9}` |
| `train.optim: rmsprop` | `optim: {name: RMSprop, momentum: 0.9}` |
| `sgd.*`, `rmsprop.alpha` | options of `optim` with the same names |
| `adam.beta1`, `adam.beta2` | `betas: [0.9, 0.999]` in `optim` |
| `train.lr`, `train.weight_decay` | `optim.lr`, `optim.weight_decay` |
| `train.staged_lr`, `train.base_lr_mult` | `optim.backbone_lr`, the rate itself |
| `train.max_epoch`, `train.batch_size` | `train.epochs`, `train.batch_size` |
| `train.fixbase_epoch` | `train.freeze_backbone_epochs` |
| `train.lr_scheduler: single_step` | `train.schedule: {name: step, milestones: [20, 40]}`. The old rate fell again after every `stepsize` epochs, so list all multiples of it below the number of epochs |
| `train.lr_scheduler: multi_step` | `{name: step, milestones: [30, 50]}`, the same numbers as in `stepsize` |
| `train.lr_scheduler: cosine` | `{name: cosine}` |
| `train.gamma` | `gamma` in `train.schedule` |
| `loss.name: softmax`, `loss.softmax.label_smooth` | `{name: cross_entropy, label_smoothing: 0.1}` in `losses` |
| `loss.name: triplet` | both `cross_entropy` and `triplet` in `losses`. Their `weight` was `weight_x`, by default 0, and `weight_t` |
| `loss.triplet.margin` | `margin` of `triplet` |
| `test.dist_metric`, `test.rerank`, `test.batch_size` | `eval.metric`, `eval.rerank`, `eval.batch_size` |
| `test.normalize_feature` | `eval.metric: cosine`, which ranks the same |
| `test.eval_freq` | `eval.every` |

`data.root`, `data.workers`, `train.precision` and `train.seed` keep their names. Other keys that are not listed have no replacement. See [what is gone](#what-is-gone).

## What behaves differently

| Now | Why |
|---|---|
| The defaults are those of another method: a vision transformer with a BNNeck head, cross-entropy and triplet loss, AdamW, warmup and cosine distance | The [design](design/core-api.md) explains the choice. The [config above](#configs) brings the old ones back |
| Training uses bf16 | A training step was almost twice as fast as with fp32 for ResNet-50 and PE-Core ViT-S/16. `train.precision: fp32` brings back the old behaviour |
| Biases and normalisation weights get no weight decay | This is usual for vision transformers |
| The learning rate changes at every step, not every epoch | It makes warmup and cosine smooth |
| `random_crop` cuts at a random place | The old one always cut the same central part of tall images |
| At equal distances, wrong images rank first | The score no longer depends on the order of the gallery |
| Training on query images of a test dataset is an error | Such scores mean nothing |
| Market-1501, VIPeR, GRID and i-LIDS are not downloaded | Their servers use plain HTTP, where files can be replaced on the way. An archive that you put in place is still extracted |
| The finished model is that of the last epoch | Choosing the best epoch by its test score makes a model look better than it is |

## What is gone

- All other models: use the original Torchreid, or a similar backbone from timm.
- Video re-identification, and DukeMTMC-reID, which its authors withdrew.
- Training on several GPUs with `DataParallel`.
- Training only chosen layers (`open_layers`). The whole backbone can be frozen.
- Choosing the ranks that are reported (`test.ranks`) and the first epoch that is evaluated (`test.start_eval`).
- Unlabelled training images from the target dataset (`load_train_targets`), and applying transforms several times (`k_tfm`).
- Counting FLOPs. `pi-torchreid benchmark` measures the real speed instead.
- Export to OpenVINO and TFLite. OpenVINO reads [ONNX files](using-a-model.md#export-to-onnx) itself.
- The Cython extension. Scoring is fast without it.
- The code of research projects in `projects/`. It is still in the git history.
