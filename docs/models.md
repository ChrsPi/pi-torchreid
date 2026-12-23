# Models

A model is a **backbone**, which turns an image into features, and a **head**, which turns the features into an embedding and, for training, into guesses who is in the image. Any backbone works with any head.

```yaml
model:
  input_size: [256, 128]
  backbone: {name: resnet50, last_stride: 1}
  head: {name: pcb, parts: 6}
```

## Backbones

| `name` | Model | Options |
|---|---|---|
| `timm` | a model of [timm](https://github.com/huggingface/pytorch-image-models), see below | `model`, and those of timm |
| `resnet50` | [ResNet-50](https://arxiv.org/abs/1512.03385) | `last_stride: 1` doubles the feature map. `ibn: a` or `b` gives [IBN-Net](https://arxiv.org/abs/1807.09441). `fc_dim: 512` adds a layer |
| `osnet_x1_0`, `osnet_x0_75`, `osnet_x0_5`, `osnet_x0_25` | [OSNet](https://arxiv.org/abs/1905.00953) in four widths | |
| `osnet_ibn_x1_0` | OSNet-IBN | |
| `osnet_ain_x1_0`, `osnet_ain_x0_75`, `osnet_ain_x0_5`, `osnet_ain_x0_25` | [OSNet-AIN](https://arxiv.org/abs/1910.06827) | |

The default is PE-Core ViT-S/16. This choice is provisional until we have results on the usual datasets.

### Backbones from timm

`model` is the name in timm with the tag of its weights:

```yaml
model:
  input_size: [256, 128]
  backbone: {name: timm, model: vit_small_patch16_dinov3.lvd1689m}
```

These families are tested:

| Family | Example for `model` |
|---|---|
| [PE-Core](https://arxiv.org/abs/2504.13181) | `vit_pe_core_small_patch16_384.fb` |
| [SigLIP 2](https://arxiv.org/abs/2502.14786) | `vit_base_patch16_siglip_224.v2_webli` |
| [DINOv3](https://arxiv.org/abs/2508.10104), ViT | `vit_small_patch16_dinov3.lvd1689m` |
| DINOv3, ConvNeXt | `convnext_tiny.dinov3_lvd1689m` |

Plain vision transformers and ordinary CNNs of timm work too. Models without a plain feature map, such as Swin and Hiera, are rejected with an error. For a vision transformer, the height and width must be multiples of its patch size, which is 16 for those above. A size that does not fit is an error.

## Heads

| `name` | Embedding | Options |
|---|---|---|
| `bnneck` (default) | the pooled feature after batch norm ([Luo et al.](https://arxiv.org/abs/1903.07071)). The triplet loss gets the feature before it | |
| `linear` | the pooled feature, as in torchreid's OSNet and ResNet | |
| `pcb` | the features of horizontal strips, normalised and joined ([PCB](https://arxiv.org/abs/1711.09349)) | `parts: 6`, `reduced_dim: 256` |

The size of the embedding decides how fast a search is and how much memory it needs. PCB with 6 parts on ResNet-50 gives 12,288 numbers per image, OSNet 512, and the default backbone 384.

## Licences

Pi-Torchreid has the MIT licence. Pretrained weights have licences of their own:

| Weights | Licence |
|---|---|
| PE-Core, SigLIP 2 | Apache-2.0 |
| DINOv3 | [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) of Meta |
| ResNet-50 of torchvision | BSD-3-Clause |
| OSNet | MIT |

If you share a model that started from DINOv3 weights, you must do so under Meta's licence and include a copy. The library prints a notice when you use one.

`model.safetensors` records the source and licence of the backbone. The datasets have terms of their own. Read them before you share or sell a model that was trained on them.

## Speed

Measured on one RTX 4070 Ti SUPER in batches of 64 with bf16. Training is a whole step with cross-entropy and triplet loss, without reading images.

| Model | Input | Parameters (M) | Training img/s | Training memory (GB) | Inference img/s |
|---|---|---|---|---|---|
| `osnet_x1_0` | 256x128 | 2.6 | 1390 | 2.7 | 5200 |
| `resnet50` | 256x128 | 25.0 | 1570 | 2.3 | 5360 |
| `resnet50` with `pcb` | 256x128 | 25.2 | 1220 | 2.6 | 4270 |
| PE-Core ViT-S/16 | 256x128 | 23.7 | 1430 | 2.2 | 5200 |
| PE-Core ViT-S/16 | 384x384 | 23.7 | 300 | 8.1 | 900 |
| DINOv3 ViT-S/16 | 256x128 | 21.9 | 1360 | 2.3 | 4770 |
| DINOv3 ConvNeXt-T | 256x128 | 28.4 | 1300 | 3.2 | 4260 |
| SigLIP2 ViT-B/16 | 256x128 | 93.4 | 680 | 4.6 | 2360 |
| DINOv3 ConvNeXt-S | 256x128 | 50.0 | 830 | 5.1 | 2680 |
| DINOv3 ViT-B/16 | 256x128 | 86.2 | 550 | 5.3 | 1770 |

A second run on a busier machine differed by up to 13%, and by 25% for DINOv3 ViT-B/16. The [design](design/core-api.md#speed) has the details.

`pi-torchreid benchmark` measures any config on your machine:

```bash
pi-torchreid benchmark --config market1501_pe_core_s16 \
  model.backbone.model=vit_small_patch16_dinov3.lvd1689m
```
