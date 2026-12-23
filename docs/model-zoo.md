# Model zoo

These are the models that were published with [Torchreid](https://github.com/KaiyangZhou/deep-person-reid), reduced to those that this library can load. Weights and scores are the work of its author. In December 2026 we downloaded every model below and loaded it with this library. We did not measure the scores again.

There are no published models of the new recipes yet.

## Use one

Download a file, then convert it with the name in the column `--arch`. On the command line, [gdown](https://github.com/wkentaro/gdown), which is installed with the library, reads the links to Google Drive. If Google refuses, which can happen after many downloads, open the link in a browser.

```bash
gdown 1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA -O osnet_market.pth
pi-torchreid convert osnet_market.pth --arch osnet_x1_0 --out osnet_market.safetensors
```

All of them were trained and tested with images of 256x128 and the mean and standard deviation of ImageNet, which `convert` assumes. They were tested with Euclidean distance, which it assumes too, unless a table below says `cosine`. Then add `--metric cosine`.

The OSNet models trained on ImageNet and MSMT17 are also on [Hugging Face](https://huggingface.co/kaiyangzhou/osnet), under the MIT licence.

## How to read the tables

- Scores are *rank-1 (mAP)* in percent.
- All models were trained with cross-entropy loss. "Flip" is `RandomHorizontalFlip`, "crop" is `random_crop` and "colour" is `ColorJitter`.
- Parameters and GFLOPs count only the layers that are used for embedding an image.
- DukeMTMC-reID was withdrawn by its authors, and this library does not support it. Its numbers are kept for reference.
- The Torchreid page also lists MLFN, HACNN and MobileNetV2, which only the original Torchreid can load.

## Trained and tested on the same dataset

| `--arch` | Parameters (M) | GFLOPs | Augmentation | Market-1501 | DukeMTMC-reID | MSMT17 |
|---|---|---|---|---|---|---|
| `resnet50` | 23.5 | 2.7 | flip, crop | [87.9 (70.4)](https://drive.google.com/file/d/1dUUZ4rHDWohmsQXCRe2C_HbYkzz94iBV/view) | [78.3 (58.9)](https://drive.google.com/file/d/17ymnLglnc64NRvGOitY3BqMRS9UWd1wg/view) | [63.2 (33.9)](https://drive.google.com/file/d/1ep7RypVDOthCRIAqDnn4_N-UhkkFHJsj/view) |
| `resnet50_fc512` | 24.6 | 4.1 | flip, crop | [90.8 (75.3)](https://drive.google.com/file/d/1kv8l5laX_YCdIGVCetjlNdzKIA3NvsSt/view) | [81.0 (64.0)](https://drive.google.com/file/d/13QN8Mp3XH81GK4BPGXobKHKyTGH50Rtx/view) | [69.6 (38.4)](https://drive.google.com/file/d/1fDJLcz4O5wxNSUvImIIjoaIF9u1Rwaud/view) |
| `osnet_x1_0` | 2.2 | 0.98 | flip | [94.2 (82.6)](https://drive.google.com/file/d/1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA/view) | [87.0 (70.2)](https://drive.google.com/file/d/1QZO_4sNf4hdOKKKzKc-TZU9WW1v6zQbq/view) | [74.9 (43.8)](https://drive.google.com/file/d/112EMUfBPYeYg70w-syK6V6Mx8-Qb9Q1M/view) |
| `osnet_x0_75` | 1.3 | 0.57 | flip | [93.7 (81.2)](https://drive.google.com/file/d/1ozRaDSQw_EQ8_93OUmjDbvLXw9TnfPer/view) | [85.8 (69.8)](https://drive.google.com/file/d/1IE3KRaTPp4OUa6PGTFL_d5_KQSJbP0Or/view) | [72.8 (41.4)](https://drive.google.com/file/d/1QEGO6WnJ-BmUzVPd3q9NoaO_GsPNlmWc/view) |
| `osnet_x0_5` | 0.6 | 0.27 | flip | [92.5 (79.8)](https://drive.google.com/file/d/1PLB9rgqrUM7blWrg4QlprCuPT7ILYGKT/view) | [85.1 (67.4)](https://drive.google.com/file/d/1KoUVqmiST175hnkALg9XuTi1oYpqcyTu/view) | [69.7 (37.5)](https://drive.google.com/file/d/1UT3AxIaDvS2PdxzZmbkLmjtiqq7AIKCv/view) |
| `osnet_x0_25` | 0.2 | 0.08 | flip | [91.2 (75.0)](https://drive.google.com/file/d/1z1UghYvOTtjx7kEoRfmqSMu-z62J6MAj/view) | [82.0 (61.4)](https://drive.google.com/file/d/1eumrtiXT4NOspjyEV4j8cHmlOaaCGk5l/view) | [61.4 (29.5)](https://drive.google.com/file/d/1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF/view) |

## Cross-dataset

These models are tested on a dataset that they were not trained on. All were trained with flip and colour.

### Market-1501 to DukeMTMC-reID

| `--arch` | `--metric` | Rank-1 | Rank-5 | Rank-10 | mAP | Weights |
|---|---|---|---|---|---|---|
| `osnet_ibn_x1_0` | euclidean | 48.5 | 62.3 | 67.4 | 26.7 | [download](https://drive.google.com/file/d/1uWW7_z_IcUmRNPqQOrEBdsvic94fWH37/view) |
| `osnet_ain_x1_0` | cosine | 52.4 | 66.1 | 71.2 | 30.5 | [download](https://drive.google.com/file/d/14bNFGm0FhwHEkEpYKqKiDWjLNhXywFAd/view) |

### DukeMTMC-reID to Market-1501

| `--arch` | `--metric` | Rank-1 | Rank-5 | Rank-10 | mAP | Weights |
|---|---|---|---|---|---|---|
| `osnet_ibn_x1_0` | euclidean | 57.7 | 73.7 | 80.0 | 26.1 | [download](https://drive.google.com/file/d/1CNxL1IP0BjcE1TSttiVOID1VNipAjiF3/view) |
| `osnet_ain_x1_0` | cosine | 61.0 | 77.0 | 82.5 | 30.6 | [download](https://drive.google.com/file/d/1hypJvq8G04SOby6jvF337GEkg5K_bmCw/view) |

### MSMT17 to Market-1501 and DukeMTMC-reID

Trained on all images of MSMT17, including its test set.

| `--arch` | `--metric` | Market-1501 | DukeMTMC-reID | Weights |
|---|---|---|---|---|
| `resnet50` | euclidean | 46.3 (22.8) | 52.3 (32.1) | [download](https://drive.google.com/file/d/1yiBteqgIZoOeywE8AhGmEQl7FTVwrQmf/view) |
| `osnet_x1_0` | euclidean | 66.6 (37.5) | 66.0 (45.3) | [download](https://drive.google.com/file/d/1IosIFlLiulGIjwW3H8uMRmx3MzPwf86x/view) |
| `osnet_x0_75` | euclidean | 63.6 (35.5) | 65.3 (44.5) | [download](https://drive.google.com/file/d/1fhjSS_7SUGCioIf2SWXaRGPqIY9j7-uw/view) |
| `osnet_x0_5` | euclidean | 64.3 (34.9) | 65.2 (43.3) | [download](https://drive.google.com/file/d/1DHgmb6XV4fwG3n-CnCM0zdL9nMsZ9_RF/view) |
| `osnet_x0_25` | euclidean | 59.9 (31.0) | 61.5 (39.6) | [download](https://drive.google.com/file/d/1Kkx2zW89jq_NETu4u42CFZTMVD5Hwm6e/view) |
| `osnet_ibn_x1_0` | euclidean | 66.5 (37.2) | 67.4 (45.6) | [download](https://drive.google.com/file/d/1q3Sj2ii34NlfxA4LvmHdWO_75NDRmECJ/view) |
| `osnet_ain_x1_0` | cosine | 70.1 (43.3) | 71.1 (52.7) | [download](https://drive.google.com/file/d/1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal/view) |

### From several datasets to another

From [Zhou et al., TPAMI 2021](https://arxiv.org/abs/1910.06827). MS is MSMT17, M is Market-1501, D is DukeMTMC-reID and C is CUHK03. All were tested with cosine distance, so convert them with `--metric cosine`. They were trained for 50 epochs with [this config of Torchreid](https://github.com/KaiyangZhou/deep-person-reid/blob/master/configs/im_osnet_ain_x1_0_softmax_256x128_amsgrad_cosine.yaml).

| `--arch` | MS+D+C to M | MS+M+C to D | MS+D+M to C | D+M+C to MS |
|---|---|---|---|---|
| `osnet_x1_0` | [72.5 (44.2)](https://drive.google.com/file/d/1tuYY1vQXReEd8N8_npUkc7npPDDmjNCV/view) | [65.2 (47.0)](https://drive.google.com/file/d/1UxUI4NsE108UCvcy3O1Ufe73nIVPKCiu/view) | [23.9 (23.3)](https://drive.google.com/file/d/1kAA6qHJvbaJtyh1b39ZyEqWROwUgWIhl/view) | [33.2 (12.6)](https://drive.google.com/file/d/1wAHuYVTzj8suOwqCNcEmu6YdbVnHDvA2/view) |
| `osnet_ibn_x1_0` | [73.0 (44.9)](https://drive.google.com/file/d/14sH6yZwuNHPTElVoEZ26zozOOZIej5Mf/view) | [64.6 (45.7)](https://drive.google.com/file/d/1Sk-2SSwKAF8n1Z4p_Lm_pl0E6v2WlIBn/view) | [25.7 (25.4)](https://drive.google.com/file/d/1actHP7byqWcK4eBE1ojnspSMdo7k2W4G/view) | [39.8 (16.2)](https://drive.google.com/file/d/1BGOSdLdZgqHe2qFafatb-5sPY40JlYfp/view) |
| `osnet_ain_x1_0` | [73.3 (45.8)](https://drive.google.com/file/d/1nIrszJVYSHf3Ej8-j6DTFdWz8EnO42PB/view) | [65.6 (47.2)](https://drive.google.com/file/d/1YjJ1ZprCmaKG6MH2P9nScB9FL_Utf9t1/view) | [27.4 (27.1)](https://drive.google.com/file/d/1IxIg5P0cei3KPOJQ9ZRWDE_Mdrz01ha2/view) | [40.2 (16.2)](https://drive.google.com/file/d/1KcoUKzLmsUoGHI7B6as_Z2fXL50gzexS/view) |

## Backbones trained on ImageNet

The library downloads these by itself when a config uses such a backbone with `init: pretrained`. They were not trained for re-identification.

| Model | Weights |
|---|---|
| `osnet_x1_0` | [download](https://drive.google.com/file/d/1LaG1EJpHrxdAxKnSCJ_i0u-nbxSAeiFY/view) |
| `osnet_x0_75` | [download](https://drive.google.com/file/d/1uwA9fElHOk3ZogwbeY5GkLI6QPTX70Hq/view) |
| `osnet_x0_5` | [download](https://drive.google.com/file/d/16DGLbZukvVYgINws8u8deSaOqjybZ83i/view) |
| `osnet_x0_25` | [download](https://drive.google.com/file/d/1rb8UN5ZzPKRc_xvtHlyDh-cSz88YX9hs/view) |
| `osnet_ibn_x1_0` | [download](https://drive.google.com/file/d/1sr90V6irlYYDd4_4ISU2iruoRG8J__6l/view) |
| `osnet_ain_x1_0` | [download](https://drive.google.com/file/d/1-CaioD9NaqbHK_kzSMW8VE4_3KcsRjEo/view) |
| `osnet_ain_x0_75` | [download](https://drive.google.com/file/d/1apy0hpsMypqstfencdH-jKIUEFOW4xoM/view) |
| `osnet_ain_x0_5` | [download](https://drive.google.com/file/d/1KusKvEYyKGDTUBVRxRiz55G31wkihB6l/view) |
| `osnet_ain_x0_25` | [download](https://drive.google.com/file/d/1SxQt2AvmEcgWNhaRb2xC4rP6ZwVDP0Wt/view) |
