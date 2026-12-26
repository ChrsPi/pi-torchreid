# Datasets

All datasets lie in one folder, `data.root`, which is `reid-data` unless you set it. A config names those to use:

```yaml
data:
  root: reid-data
  train: [market1501, {name: cuhk03, labeled: true}]
  test: [market1501]
```

If files are missing, the error says which ones are expected where.

## Where to get them

The library hosts no dataset. These are the original sources, checked in December 2026. Several are gone, and we know of no official replacement for those. If you get a copy from somewhere else, check its licence, and compare the numbers of images that the library logs with those below.

| `name` | Shows | Source |
|---|---|---|
| [`abo`](#amazon-berkeley-objects) | products | [project page](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) |
| [`vric`](#vric) | vehicles | [project page](https://qmul-vric.github.io/) |
| [`randperson`](#randperson) | people, rendered | [project page](https://github.com/VideoObjectSearch/RandPerson) |
| [`market1501`](#market-1501) | people | gone: the domain of the project page is for sale |
| [`msmt17`](#msmt17) | people | [on request](https://www.pkuvmc.com/dataset.html), with a signed agreement |
| [`cuhk03`](#cuhk03) | people | [project page](http://www.ee.cuhk.edu.hk/~xgwang/CUHK_identification.html), which answered "no access from here" |
| [`cuhk01`](#cuhk01) | people | the same page |
| [`cuhk02`](#cuhk02) | people | the same page |
| [`cuhksysu`](#cuhk-sysu) | people, training only | [Google Drive](https://drive.google.com/file/d/1XmiNVrfK2ZmI0ZZ2HHT80HHbDrnE4l3W/view) |
| [`grid`](#grid) | people | [project page](https://personal.ie.cuhk.edu.hk/~ccloy/downloads_qmul_underground_reid.html) |
| [`prid`](#prid-2011) | people | [project page](https://www.tugraz.at/institute/icg/research/team-bischof/learning-recognition-surveillance/downloads/prid11) |
| [`sensereid`](#sensereid) | people, testing only | [Google Drive](https://drive.google.com/file/d/0B56OfSrVI8hubVJLTzkwV2VaOWM/view), which asks for a sign-in |
| [`viper`](#viper) | people | [a server](http://users.soe.ucsc.edu/~manduchi/VIPeR.v1.0.zip) whose certificate could not be verified |
| [`ilids`](#i-lids) | people | gone |
| [`veri_carla`](#veri-carla) | vehicles, simulated | [project page](https://github.com/sekilab/VehicleReIdentificationDataset) |
| [`university1652`](#university-1652) | buildings from the air | [project page](https://github.com/layumi/University1652-Baseline) |

The library can extract an archive that you put next to the folder it belongs in: `abo-images-small.tar`, `Market-1501-v15.09.15.zip`, `CUHK01.zip`, `underground_reid.zip`, `VIPeR.v1.0.zip`, `i-LIDS_Pedestrian.tgz`, `randperson_subset.tar.gz`, `University-Release.zip` and `VRIC.zip`. Only ABO, VRIC, RandPerson and University-1652 are downloaded if they are missing.

The easiest to start with are ABO for products, VRIC for vehicles and RandPerson for people. Everybody can get them, and RandPerson shows no real people.

## Vehicles, buildings and other objects

### Amazon Berkeley Objects

Furniture, lamps, bags and other products in photos of a shop: from several sides, in a room, and close-ups of the material. [Paper](https://arxiv.org/abs/2110.06199)

```text
reid-data/abo/
    abo-mvr.csv.xz
    images/small/
```

If they are missing, the library downloads the split (4 MB) and the images (3.3 GB) from the authors' server. The images have the licence CC BY 4.0: credit Amazon.com for the images, and the authors for the dataset.

This is the official split, without its rendered images:

| | Products | Images |
|---|---|---|
| training | 49,066 | 187,912 |
| validation, with `validation: true` | 854 | 4707 |
| test | 836 | 4313 |

Each image of the test is a query, and all the others are its gallery. The 18 test and 9 validation products with a single image are not scored. The paper does not say what is in its gallery, so its results cannot be compared directly. Choose your settings with `test: [{name: abo, validation: true}]`, and use the test products only for the final result.

### VRIC

Vehicles in real traffic cameras, often small, blurred or half hidden. 2811 training and 2811 test vehicles; 54,808 training, 2811 query and 2811 gallery images. [Paper](https://arxiv.org/abs/1809.09409)

```text
reid-data/vric/VRIC/
    train_images/
    probe_images/
    gallery_images/
    vric_train.txt
    vric_probe.txt
    vric_gallery.txt
```

If the folder is missing, the library downloads the archive (131 MB) from the authors' Google Drive. Each test vehicle has exactly one right answer in the gallery.

There is no official validation set. To choose settings, hold out some of the training vehicles, with the option in both lists:

```yaml
data:
  train: [{name: vric, validation: true}]
  test: [{name: vric, validation: true}]
```

This trains on 2281 vehicles with 43,989 images, and tests on 530 others with 5427 query and 530 gallery images. The library refuses a config with the option only in `test`, because it would train on the queries.

The dataset is for research only. It must not be used commercially or passed on, and its licence is that of [UA-DETRAC](https://arxiv.org/abs/1511.04136), from which the images come.

### VeRi-CARLA

600 training and 50 test vehicles from a simulator; 50,949 training, 424 query and 3823 gallery images. Unlike the others, it has no folder of its own:

```text
reid-data/
    image_train/
    image_query/
    image_gallery/
```

File names are a time, a number and the vehicle, as in `20220710050044_3_44.jpg`. The project page calls the number a camera. As in torchreid, the library counts only two cameras for each date, one for even and one for odd numbers.

### University-1652

1652 buildings of 72 universities, seen by drone and satellite: 701 for training, 37,855 query images of 701 others, and 951 gallery images. [Paper](https://arxiv.org/abs/2002.12186)

```text
reid-data/university1652/University-Release/
    train/
    test/query_drone/
    test/gallery_satellite/
```

The authors ask you to [request the dataset](https://github.com/layumi/University1652-Baseline/blob/master/Request.md). If the folder is missing, the library downloads the archive (8.6 GB) from their Google Drive.

## Person datasets

### RandPerson

8000 rendered people, 19 cameras in 11 scenes; 132,145 images. This is the subset that the authors trained on. [Paper](https://arxiv.org/abs/2006.12774)

```text
reid-data/randperson/randperson_subset/randperson_subset/
```

If the folder is missing, the library downloads the archive (1.4 GB) from the authors' Google Drive.

The authors tested on other datasets, so there is no official test set. **This split is our own**:

| | People | Images |
|---|---|---|
| training | 4000 | 66,015 |
| validation, with `validation: true` | 2000 | 4132 query, 28,866 gallery |
| test | 2000 | 4115 query, 29,017 gallery |

Choose your settings with `test: [{name: randperson, validation: true}]`, and use the test people only for the final result. The [reference](api/datasets.md) says how the images are divided. The project has the Apache-2.0 licence.

### Market-1501

1501 people, 6 cameras; 12,936 training, 3368 query and 15,913 gallery images. [Paper](https://openaccess.thecvf.com/content_iccv_2015/html/Zheng_Scalable_Person_Re-Identification_ICCV_2015_paper.html)

```text
reid-data/market1501/Market-1501-v15.09.15/
    bounding_box_train/
    query/
    bounding_box_test/
    images/               only for the distractors
```

`{name: market1501, distractors: true}` adds the 500,000 distractors in `images/` to the gallery.

### MSMT17

4101 people, 15 cameras; 30,248 training, 11,659 query and 82,161 gallery images. [Paper](https://arxiv.org/abs/1711.08565)

```text
reid-data/msmt17/MSMT17_V1/
    train/
    test/
    list_train.txt
    list_val.txt
    list_query.txt
    list_gallery.txt
```

`MSMT17_V2/` works too, with the folders `mask_train_v2/` and `mask_test_v2/`. The 2373 images of `list_val.txt` are used only with `all_images: true`.

### CUHK03

1467 people, seen by pairs of cameras; 14,097 images from a detector, or 14,096 with boxes drawn by hand. The usual split has 7365 training, 1400 query and 5332 gallery images, and with `labeled: true` 7368, 1400 and 5328. The paper counts fewer, 13,164 images of 1360 people. [Paper](https://openaccess.thecvf.com/content_cvpr_2014/html/Li_DeepReID_Deep_Filter_2014_CVPR_paper.html)

```text
reid-data/cuhk03/
    cuhk03_release/cuhk-03.mat
    cuhk03_new_protocol_config_detected.mat
    cuhk03_new_protocol_config_labeled.mat
```

The two small files define the usual split with 767 training and 700 test people. They come from the [authors of that protocol](https://github.com/zhunzhong07/person-re-ranking/tree/master/evaluation/data/CUHK03).

Reading `cuhk-03.mat` needs the [`cuhk03` extra](getting-started.md#extras). The images are extracted once, into `images_detected/` or `images_labeled/`.

| Option | Default | Meaning |
|---|---|---|
| `labeled` | `false` | use the boxes drawn by hand, not those of a detector |
| `classic_split` | `false` | use the original splits with 100 test people, and their own way of scoring |
| `split` | `0` | 0 to 19, with `classic_split` |

### CUHK01

971 people, 2 cameras, 4 images each: 1940 training, 972 query and 972 gallery images. The option `split` is 0 to 19. Some people are also in CUHK02.

```text
reid-data/cuhk01/campus/      extracted from cuhk01/CUHK01.zip
```

### CUHK02

1816 people, 10 cameras, 4 images each: 6308 training, 478 query and 478 gallery images. `P5` is the test set. Some people are also in CUHK01.

```text
reid-data/cuhk02/Dataset/
    P1/cam1/, P1/cam2/
    ...
    P5/cam1/, P5/cam2/
```

### CUHK-SYSU

11,934 people; 34,574 images. For training only. It has no camera labels. [Paper](https://arxiv.org/abs/1604.01850)

```text
reid-data/cuhksysu/cropped_images/
```

### GRID

250 people in pairs of images and 775 more gallery images, 8 cameras: 250 training, 125 query and 900 gallery images. The option `split` is 0 to 9.

```text
reid-data/grid/underground_reid/
    probe/
    gallery/
    features_and_partitions.mat
```

### PRID 2011

200 people seen by both cameras, and 549 more by one: 200 training, 100 query and 649 gallery images. The option `split` is 0 to 9. Only the single-shot version is used.

```text
reid-data/prid2011/prid_2011/single_shot/
    cam_a/
    cam_b/
```

### SenseReID

522 query people with 1040 images; 1717 gallery people with 3388. For testing only.

```text
reid-data/sensereid/SenseReID/
    test_probe/
    test_gallery/
```

### VIPeR

632 people, 2 cameras, one image from each: 632 training, 316 query and 316 gallery images. The option `split` is 0 to 19.

```text
reid-data/viper/VIPeR/
    cam_a/
    cam_b/
```

### i-LIDS

119 people; 476 images. The 60 test people have one query and one gallery image each. The option `split` is 0 to 9, and also changes the number of training images.

```text
reid-data/ilids/i-LIDS_Pedestrian/Persons/
```

[Evaluation](evaluation.md#splits) says how the splits are used.

## A dataset of your own

Write a class that lists your images, and register it under a name. This one reads a table:

```python
# my_products.py
import csv
from pathlib import Path

from pi_torchreid import DATASETS, Dataset


@DATASETS.register("my_products")
class MyProducts(Dataset):
    ignore_same_camera = False  # these images have no camera labels

    def __init__(self, root, labels="labels.csv"):
        splits = {"train": [], "query": [], "gallery": []}
        with open(Path(root) / labels) as file:
            for row in csv.DictReader(file):
                splits[row["split"]].append((str(Path(root) / row["path"]), int(row["pid"]), 0, 0))
        self.train, self.query, self.gallery = splits.values()
```

`labels.csv` lies in `data.root` and names one image per line:

```text
path,pid,split
images/0001.jpg,17,train
images/0002.jpg,17,train
images/0003.jpg,58,query
images/0004.jpg,58,gallery
```

Each image is a tuple of four values:

- **path** of the file.
- **pid**, a whole number for the individual. The same number means the same individual in all three lists.
- **camid**, a whole number for the camera, or 0 if you do not know it. Without cameras, set `ignore_same_camera = False`. Otherwise every right match is skipped.
- **dsetid**, a whole number for the source, if you join images from several. Otherwise 0.

The people or objects in `query` and `gallery` should not be in `train`. The lists must be the same each time the class is built, so give a random split a generator of its own with a fixed seed.

In a script or notebook, importing the module is enough:

```python
import my_products  # registers the dataset
import pi_torchreid

if __name__ == "__main__":  # see "From Python" on the page about training
    data = ["data.root=my-data", "data.train=[my_products]", "data.test=[my_products]"]
    config = pi_torchreid.load_config("my.yaml", data)
    results = pi_torchreid.train(config, "runs/my_products")
```

For the command line, put the class into [a small package](extending.md) that you install. Then `pi-torchreid` finds it by itself.
