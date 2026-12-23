"""The built-in datasets on small folders in the true layout, and joining them for training."""

from collections import defaultdict
import glob
from pathlib import Path
import random
import re
import socket
import sys
import tarfile
import types
import zipfile

import gdown
import numpy as np
from PIL import Image
import pytest
from scipy.io import savemat
import torch

from pi_torchreid import DATASETS, Dataset, EmbeddingSet, build_model, evaluate
from pi_torchreid.config import DataConfig
from pi_torchreid.data.datasets import init_image_dataset  # the old code, deleted in step 7
from pi_torchreid.datasets import files, load_test_datasets, load_training_data
from pi_torchreid.datasets.build import check_test_images

from .conftest import toy_run_config

# --- folders in the true layout --------------------------------------------------------
# The files are empty, which also proves that no image is opened just to be listed.


def touch(folder, *names):
    for name in names:
        path = Path(folder) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def make_market1501(root):
    folder = root / "market1501" / "Market-1501-v15.09.15"
    for pid in (2, 7, 11):
        touch(folder / "bounding_box_train", *(f"{pid:04d}_c{c}s1_000{n}51_01.jpg" for c in (1, 3, 6) for n in (1, 2)))
    for pid in (1, 5, 1501):
        touch(folder / "query", f"{pid:04d}_c1s1_001051_00.jpg")
        touch(folder / "bounding_box_test", *(f"{pid:04d}_c{c}s1_00{n}251_01.jpg" for c in (1, 2, 4) for n in (1, 2)))
    touch(folder / "bounding_box_test", "-1_c1s1_000401_03.jpg", "0000_c2s1_000301_02.jpg", "Thumbs.db")
    touch(folder / "images", "0000_c1s1_000001_00.jpg", "-1_c3s1_000002_00.jpg")


def make_msmt17(root, version="MSMT17_V1", train="train", test="test"):
    folder = root / "msmt17" / version

    def line(pid, camera, number):
        return f"{pid:04d}/{pid:04d}_{number:03d}_{camera:02d}_0303morning_0015_0.jpg {pid}\n"

    lists = {
        "train": [line(pid, camera, camera) for pid in range(4) for camera in (1, 9, 15)],
        "val": [line(pid, camera, camera) for pid in range(4) for camera in (2,)],
        "query": [line(pid, 3, 0) for pid in range(3)],
        "gallery": [line(pid, camera, camera) for pid in range(5) for camera in (3, 4)],
    }
    for name, lines in lists.items():
        images = folder / (train if name in ("train", "val") else test)
        touch(images, *(entry.split()[0] for entry in lines))
        (folder / f"list_{name}.txt").write_text("".join(lines))


def make_cuhk01(root):
    touch(root / "cuhk01" / "campus", *(f"{pid:04d}{n:03d}.png" for pid in range(1, 12) for n in range(1, 5)))


def make_cuhk02(root):
    for pair, people in enumerate((4, 3, 2, 2, 3), 1):
        for camera in (1, 2):
            names = (f"{pid:03d}_{camera}_{n}.png" for pid in range(1, people + 1) for n in (1, 2))
            touch(root / "cuhk02" / "Dataset" / f"P{pair}" / f"cam{camera}", *names)


def make_cuhksysu(root):
    names = (f"p{pid}_s{scene}_1.jpg" for pid in (1, 22, 11422) for scene in (5, 16929))
    touch(root / "cuhksysu" / "cropped_images", *names)


def make_grid(root):
    folder = root / "grid" / "underground_reid"
    pairs = [f"{pid:04d}_{{}}_25004_107_32_106_221.jpeg" for pid in range(1, 251)]
    touch(folder / "probe", *(name.format(1 + i % 7) for i, name in enumerate(pairs)))
    touch(folder / "gallery", *(name.format(8) for name in pairs))
    touch(folder / "gallery", *(f"0000_{camera}_{n}_1_1_1_1.jpeg" for camera in (1, 5) for n in range(3)))
    generator = np.random.default_rng(3)
    cells = np.empty((1, 10), object)
    for i in range(10):
        people = np.sort(generator.permutation(250)[:125] + 1)
        cells[0, i] = {"idxProbe": people, "idxGallery": people, "idxPersonID": people}
    savemat(folder / "features_and_partitions.mat", {"trainIdxAll": cells, "features": np.zeros((3, 3))})


def make_ilids(root):
    folder = root / "ilids" / "i-LIDS_Pedestrian" / "Persons"
    touch(folder, *(f"{pid:04d}{n:03d}.jpg" for pid in range(1, 120) for n in range(1, 5)))


def make_prid(root):
    folder = root / "prid2011" / "prid_2011" / "single_shot"
    touch(folder / "cam_a", *(f"person_{pid:04d}.png" for pid in range(1, 386)))
    touch(folder / "cam_b", *(f"person_{pid:04d}.png" for pid in range(1, 750)))


def make_sensereid(root):
    folder = root / "sensereid" / "SenseReID"
    touch(folder / "test_probe", *(f"{pid:05d}_{n}.jpg" for pid in (3, 8) for n in (0, 1)))
    touch(folder / "test_gallery", *(f"{pid:05d}_{n}.jpg" for pid in (3, 5, 8, 21) for n in (0, 1)))


def make_university1652(root):
    folder = root / "university1652" / "University-Release"
    for view, extension in (("drone", "jpeg"), ("satellite", "jpg"), ("street", "PNG")):
        touch(folder / "train" / view, *(f"{pid:04d}/image-{n}.{extension}" for pid in (839, 842) for n in (1, 2)))
    touch(folder / "train" / "street", "0839/desktop.ini")
    touch(folder / "test" / "query_drone", *(f"{pid:04d}/image-{n:02d}.jpeg" for pid in (1, 9) for n in (1, 2)))
    touch(folder / "test" / "gallery_satellite", *(f"{pid:04d}/{pid:04d}.jpg" for pid in (1, 9, 10)))


def make_veri_carla(root):
    for folder, vehicles, dates in (
        ("train", (44, 45, 60), (10, 13)),
        ("query", (1, 44), (11,)),
        ("gallery", (1, 44), (11, 10)),
    ):
        names = (f"202207{date}0500{v:02d}_{f}_{v}.jpg" for date in dates for v in vehicles for f in (3, 4, 12))
        touch(root / f"image_{folder}", *names, "not-an-image.jpg")


def make_viper(root):
    for camera in "ab":
        names = (f"{pid:03d}_{45 if camera == 'a' else 90}.bmp" for pid in range(0, 33, 3))
        touch(root / "viper" / "VIPeR" / f"cam_{camera}", *names)


# CUHK03 is a MATLAB 7.3 file, which only h5py can read. Tests must run without that
# package, so the content is described by arrays in which a text refers to another array.
def cuhk03_arrays():
    generator = np.random.default_rng(5)
    arrays, people_of_pair = {}, (5, 3, 2, 2, 2)

    def refer(array):
        arrays[f"r{len(arrays)}"] = array
        return f"r{len(arrays) - 1}"

    for kind in ("detected", "labeled"):
        pairs = []
        for pair, count in enumerate(people_of_pair):
            cells = np.empty((count, 10), object)
            for person, number in np.ndindex(cells.shape):
                # Some have fewer images, and one has none from the second camera.
                empty = number % 5 == 4 or (pair, person) == (0, 1) and number > 4
                image = generator.integers(0, 256, (6, 4, 3), np.uint8)
                cells[person, number] = refer(np.zeros(2, np.uint64) if empty else image.T)
            pairs.append(refer(cells.T))
        arrays[kind] = np.array([pairs], object)
    everyone = [(pair + 1, person + 1) for pair, count in enumerate(people_of_pair) for person in range(count)]
    tests = [generator.permutation(everyone)[:4].astype(float) for _ in range(20)]
    arrays["testsets"] = np.array([[refer(people.T) for people in tests]], object)
    return arrays


def write_hdf5(path, arrays):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as file:
        for name, array in arrays.items():
            if array.dtype != object:
                file[name] = array
        for name in sorted(name for name in arrays if name.startswith("r")) + ["detected", "labeled", "testsets"]:
            if name not in file:
                references = np.empty(arrays[name].shape, h5py.ref_dtype)
                for position, target in np.ndenumerate(arrays[name]):
                    references[position] = file[target].ref
                file.create_dataset(name, data=references, dtype=h5py.ref_dtype)


class StandInFile(dict):
    """What the code uses of ``h5py.File``."""

    def __init__(self, path, mode):
        assert mode == "r" and Path(path).is_file()
        super().__init__(cuhk03_arrays())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def make_cuhk03(root):
    folder = root / "cuhk03"
    touch(folder / "cuhk03_release", "cuhk-03.mat")
    for shift, kind in enumerate(("detected", "labeled")):
        people = [(1, 1), (1, 3), (2, 1), (3, 2), (5, 1)]
        images = [f"{a}_{b:03d}_{1 + n // 6}_{n:02d}.png" for a, b in people for n in (1, 2, 6, 7)]
        cells = np.empty((len(images), 1), object)
        cells[:, 0] = images
        positions = np.arange(len(images)) + 1
        config = {
            "filelist": cells,
            "labels": np.repeat([1, 3, 900, 901, 1400], 4).astype(np.uint16)[:, None],
            "train_idx": positions[: 12 - shift][:, None],
            "query_idx": positions[12::4][:, None],
            "gallery_idx": positions[13::2][:, None],
        }
        savemat(folder / f"cuhk03_new_protocol_config_{kind}.mat", config)


MAKERS = {name.removeprefix("make_"): make for name, make in list(globals().items()) if name.startswith("make_")}

# One use of each dataset, or more if options change the lists: options, and the old ones.
CASES = [
    ("market1501", {}, {}),
    ("market1501", {"distractors": True}, {"market1501_500k": True}),
    ("msmt17", {}, {}),
    *(("cuhk01", {"split": split}, {"split_id": split}) for split in (0, 1, 7, 18)),
    ("cuhk02", {}, {}),
    *(
        ("cuhk03", {"labeled": labeled, **new}, {"cuhk03_labeled": labeled, **old})
        for labeled in (False, True)
        for new, old in (
            ({}, {}),
            ({"classic_split": True}, {"cuhk03_classic_split": True}),
            ({"classic_split": True, "split": 19}, {"cuhk03_classic_split": True, "split_id": 19}),
        )
    ),
    ("cuhksysu", {}, {}),
    *(("grid", {"split": split}, {"split_id": split}) for split in (0, 9)),
    *(("ilids", {"split": split}, {"split_id": split}) for split in (0, 4, 9)),
    *(("prid", {"split": split}, {"split_id": split}) for split in (0, 9)),
    ("sensereid", {}, {}),
    ("university1652", {}, {}),
    ("veri_carla", {}, {}),
    *(("viper", {"split": split}, {"split_id": split}) for split in (0, 1, 19)),
]
CASE_IDS = [f"{name}-{'-'.join(map(str, options.values()))}" for name, options, _ in CASES]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise ConnectionError("no network in tests")

    monkeypatch.setattr(gdown, "download", refuse)


@pytest.fixture(autouse=True)
def readable_cuhk03(monkeypatch):
    def write(path, image):
        Image.fromarray(image).save(path)

    monkeypatch.setitem(sys.modules, "h5py", types.SimpleNamespace(File=StandInFile))
    monkeypatch.setitem(sys.modules, "imageio", types.SimpleNamespace(imwrite=write))


def build(name, root, **options):
    return DATASETS.build(name, str(root), **options)


def relative(items, root):
    return [(Path(path).relative_to(root).as_posix(), *labels) for path, *labels in items]


def contents(root):
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))


def test_every_built_in_dataset_is_tested():
    package = "pi_torchreid.datasets."
    built_in = {name for name in DATASETS.names() if DATASETS.get(name).__module__.startswith(package)}
    assert built_in == set(MAKERS) == {name for name, _, _ in CASES}


# --- the same as the old code; delete with it in step 7 ----------------------------------


@pytest.fixture
def old_random_state(monkeypatch):
    """The state in which a default run of the old code made its random splits."""
    state, numpy_state = random.getstate(), np.random.get_state()
    random.seed(1)
    np.random.seed(1)
    # The old i-LIDS splits also depended on the order of the files on disk.
    unsorted = glob.glob
    monkeypatch.setattr(glob, "glob", lambda *args, **kwargs: sorted(unsorted(*args, **kwargs)))
    yield
    random.setstate(state)
    np.random.set_state(numpy_state)


def compare(old, new, *, cameras=True):
    """Checks for the same images, cameras and sources, and the same people up to their number."""
    old, new = ({path: labels for path, *labels in items} for items in (old, new))
    assert old.keys() == new.keys()
    pids = {(old[path][0], new[path][0]) for path in old}
    assert len(pids) == len({a for a, _ in pids}) == len({b for _, b in pids}), "people were split or merged"
    if cameras:
        assert {path: labels[1:] for path, labels in old.items()} == {path: labels[1:] for path, labels in new.items()}


@pytest.mark.parametrize(("name", "options", "old_options"), CASES, ids=CASE_IDS)
def test_same_as_old_code(tmp_path, old_random_state, name, options, old_options):
    old_root, root = tmp_path / "old", tmp_path / "new"
    for folder in (old_root, root):
        MAKERS[name](folder)
    new = build(name, root, **options)
    old = init_image_dataset(name, root=str(old_root), **old_options)
    everything = init_image_dataset(name, root=str(old_root), **old_options, combineall=True)

    # The old University-1652 gave each image a camera of its own, so that none was skipped.
    cameras = name != "university1652"
    assert new.ignore_same_camera == cameras
    old_parts = {part: relative(getattr(old, part), old_root) for part in ("train", "query", "gallery")}
    parts = {part: relative(getattr(new, part), root) for part in ("train", "query", "gallery")}
    if name != "sensereid":  # the old code listed its test images as training images too
        compare(old_parts["train"], parts["train"], cameras=cameras)
        compare(relative(everything.train, old_root), relative(new.all_images(), root), cameras=cameras)
        assert len(old_parts["train"]) == len(parts["train"])
    if name == "cuhksysu":  # the old code had a dummy query
        assert new.train_only and old._train_only
        return
    compare(old_parts["query"] + old_parts["gallery"], parts["query"] + parts["gallery"], cameras=cameras)
    for part in ("query", "gallery"):
        assert {item[0] for item in old_parts[part]} == {item[0] for item in parts[part]}
        assert len(old_parts[part]) == len(parts[part])
    assert {item[0] for item in old_parts["gallery"] if item[1] in old._junk_pids} == {
        item[0] for item in parts["gallery"] if item[1] in new.junk_pids
    }


# --- the built-in datasets -------------------------------------------------------------


@pytest.mark.parametrize(("name", "options", "_"), CASES, ids=CASE_IDS)
def test_lists_do_not_depend_on_the_file_system_or_global_random_state(tmp_path, monkeypatch, name, options, _):
    MAKERS[name](tmp_path)
    dataset = build(name, tmp_path, **options)
    before = contents(tmp_path)
    unsorted, state = glob.glob, random.getstate()
    monkeypatch.setattr(glob, "glob", lambda *args, **kw: sorted(unsorted(*args, **kw), key=lambda x: x[::-1]))
    random.seed(99)
    np.random.seed(99)
    again = build(name, tmp_path, **options)
    random.setstate(state)
    for part in ("train", "query", "gallery"):
        items = list(getattr(dataset, part))
        assert items == list(getattr(again, part))
        assert len(set(items)) == len(items)
        assert all(Path(path).is_file() for path, _, _, _ in items)
        assert min((camid for _, _, camid, _ in items), default=0) >= 0
    assert contents(tmp_path) == before, "something was written"


@pytest.mark.parametrize(("name", "options", "_"), CASES, ids=CASE_IDS)
def test_train_and_test_share_no_pid(tmp_path, name, options, _):
    MAKERS[name](tmp_path)
    dataset = build(name, tmp_path, **options)
    query = {pid for _, pid, _, _ in dataset.query}
    assert query <= {pid for _, pid, _, _ in dataset.gallery}
    assert query.isdisjoint(dataset.junk_pids)
    assert {pid for _, pid, _, _ in dataset.train}.isdisjoint(
        pid for _, pid, _, _ in (*dataset.query, *dataset.gallery)
    )


@pytest.mark.parametrize("name", MAKERS)
def test_missing_dataset_says_what_goes_where(tmp_path, name):
    folder = {"prid": "prid2011", "veri_carla": "image_train"}.get(name, name)
    with pytest.raises(FileNotFoundError, match=rf"(?s){folder}.* is expected in .*docs/datasets.rst"):
        build(name, tmp_path)


def test_incomplete_dataset_names_the_missing_folder(tmp_path):
    make_market1501(tmp_path)
    for path in (tmp_path / "market1501").rglob("query/*"):
        path.unlink()
    with pytest.raises(FileNotFoundError, match=r"no \*\.jpg in .*query\. Market-1501 is expected"):
        build("market1501", tmp_path)


@pytest.mark.parametrize(
    ("name", "count"), [("cuhk01", 20), ("viper", 20), ("grid", 10), ("ilids", 10), ("prid", 10), ("cuhk03", 1)]
)
def test_split_must_exist(tmp_path, name, count):
    MAKERS[name](tmp_path)
    for split in (count, -1, "0", True):
        with pytest.raises(ValueError, match=f"{name} has .*split.*got split {split!r}"):
            build(name, tmp_path, split=split)


def test_flags_are_booleans(tmp_path):
    with pytest.raises(ValueError, match="cuhk03: labeled must be true or false, got 'detected'"):
        build("cuhk03", tmp_path, labeled="detected")
    with pytest.raises(ValueError, match="market1501: distractors must be true or false"):
        build("market1501", tmp_path, distractors="500k")


def test_unexpected_names_are_errors(tmp_path):
    make_market1501(tmp_path)
    touch(tmp_path / "market1501" / "Market-1501-v15.09.15" / "bounding_box_train", "copy of 2.jpg")
    with pytest.raises(ValueError, match=r"copy of 2\.jpg does not have the name"):
        build("market1501", tmp_path)


def test_hidden_files_are_not_images(tmp_path):
    make_market1501(tmp_path)
    folder = tmp_path / "market1501" / "Market-1501-v15.09.15" / "bounding_box_train"
    count = len(build("market1501", tmp_path).train)
    touch(folder, "._0002_c1s1_000151_01.jpg")
    assert len(build("market1501", tmp_path).train) == count


def test_msmt17_uses_version_2_if_it_is_alone(tmp_path):
    make_msmt17(tmp_path, "MSMT17_V2", "mask_train_v2", "mask_test_v2")
    v2 = build("msmt17", tmp_path)
    assert "MSMT17_V2/mask_train_v2/0000/" in Path(v2.train[0][0]).as_posix()
    assert "MSMT17_V2/mask_test_v2/0000/" in Path(v2.query[0][0]).as_posix()
    make_msmt17(tmp_path)
    assert "MSMT17_V1/train/" in Path(build("msmt17", tmp_path).train[0][0]).as_posix()


def test_msmt17_names_a_bad_line(tmp_path):
    make_msmt17(tmp_path)
    with open(tmp_path / "msmt17" / "MSMT17_V1" / "list_query.txt", "a") as file:
        file.write("\nimage.jpg\n")
    with pytest.raises(ValueError, match=r"list_query\.txt, line 5: .*'image\.jpg'"):
        build("msmt17", tmp_path)


def test_ilids_with_other_images_is_an_error(tmp_path):
    make_ilids(tmp_path)
    touch(tmp_path / "ilids" / "i-LIDS_Pedestrian" / "Persons", "0001005.jpg")
    with pytest.raises(ValueError, match="476 images of 119 people, got 477 of 119"):
        build("ilids", tmp_path)


def test_veri_carla_warns_once_and_ignores_other_files(tmp_path, caplog):
    make_veri_carla(tmp_path)
    cameras = {item[2] for item in build("veri_carla", tmp_path).train}
    assert [record.message for record in caplog.records if "Skipped 3 files" in record.message]
    assert len(caplog.records) == 1
    assert cameras == {0, 1, 4, 5}


def test_cuhk03_reads_real_hdf5(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "h5py")
    for root in (tmp_path / "stand_in", tmp_path / "real"):
        make_cuhk03(root)
    write_hdf5(tmp_path / "real" / "cuhk03" / "cuhk03_release" / "cuhk-03.mat", cuhk03_arrays())
    options = {"classic_split": True, "split": 3}
    real = build("cuhk03", tmp_path / "real", **options)
    monkeypatch.setitem(sys.modules, "h5py", types.SimpleNamespace(File=StandInFile))
    stand_in = build("cuhk03", tmp_path / "stand_in", **options)
    assert relative(real.train, tmp_path / "real") == relative(stand_in.train, tmp_path / "stand_in")
    for (path, *_), (other, *_) in zip(real.query, stand_in.query, strict=True):
        assert Path(path).read_bytes() == Path(other).read_bytes()


def test_cuhk03_extracts_the_images_as_stored(tmp_path):
    make_cuhk03(tmp_path)
    arrays = cuhk03_arrays()
    dataset = build("cuhk03", tmp_path)
    first = arrays[arrays[arrays["detected"][0][0]].T[0, 0]].T
    assert dataset.train[0][0].endswith("1_001_1_01.png")
    assert np.array_equal(np.asarray(Image.open(dataset.train[0][0])), first)


def test_cuhk03_interrupted_extraction_is_repeated(tmp_path, monkeypatch):
    make_cuhk03(tmp_path)
    save, saved = Image.Image.save, []

    def interrupted(image, path):
        if len(saved) == 5:
            raise KeyboardInterrupt
        saved.append(path)
        save(image, path)

    with monkeypatch.context() as patch:
        patch.setattr(Image.Image, "save", interrupted)
        with pytest.raises(KeyboardInterrupt):
            build("cuhk03", tmp_path)
    assert not [name for name in contents(tmp_path) if name.endswith(".png")]
    build("cuhk03", tmp_path)

    # Afterwards the new protocol needs neither the release nor h5py.
    (tmp_path / "cuhk03" / "cuhk03_release" / "cuhk-03.mat").unlink()
    monkeypatch.setitem(sys.modules, "h5py", None)
    dataset = build("cuhk03", tmp_path)

    Path(dataset.train[0][0]).unlink()  # as after an interrupted extraction by torchreid
    with pytest.raises(FileNotFoundError, match="1 images are missing .*Delete that folder"):
        build("cuhk03", tmp_path)


def test_cuhk03_without_h5py_says_what_to_install(tmp_path, monkeypatch):
    make_cuhk03(tmp_path)
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match=r"pip install 'pi-torchreid\[cuhk03\]'"):
        build("cuhk03", tmp_path)


@pytest.mark.parametrize("classic", [True, False])
def test_cuhk03_classic_split_has_its_own_scoring(tmp_path, monkeypatch, classic):
    make_cuhk03(tmp_path)
    calls = []
    for place in ("cuhk03.single_shot_cmc_and_map", "base.cmc_and_map"):
        monkeypatch.setattr(
            f"pi_torchreid.datasets.{place}", lambda *args, place=place, **kwargs: calls.append((place, args)) or {}
        )
    build("cuhk03", tmp_path, classic_split=classic).evaluate("query", "gallery", lambda a, b: (a, b))
    ((place, (distances, query, gallery)),) = calls
    assert place == ("cuhk03.single_shot_cmc_and_map" if classic else "base.cmc_and_map")
    assert (distances, query, gallery) == (("query", "gallery"), "query", "gallery")


def test_cuhk03_classic_split_scores_perfect_embeddings(tmp_path):
    make_cuhk03(tmp_path)
    dataset = build("cuhk03", tmp_path, classic_split=True)
    pids, camids, dsetids = (torch.tensor([item[i] for item in dataset.query]) for i in (1, 2, 3))
    images = EmbeddingSet(pids[:, None].float(), pids, camids, dsetids)
    results = dataset.evaluate(images, images, lambda a, b: torch.cdist(a.embeddings, b.embeddings))
    assert results["rank1"] == results["mAP"] == 1.0


# --- archives ----------------------------------------------------------------------------


def pack(source, archive, extra=()):
    archive.parent.mkdir(parents=True, exist_ok=True)
    names = [name for name in contents(source) if (source / name).is_file()]
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive, "w") as file:
            for name in names:
                file.write(source / name, name)
            for name in extra:
                file.writestr(name, "x")
    else:
        with tarfile.open(archive, "w:gz") as file:
            for name in names:
                file.add(source / name, name)
            for name in extra:
                file.addfile(tarfile.TarInfo(name))


ARCHIVES = {
    "market1501": "Market-1501-v15.09.15.zip",
    "viper": "VIPeR.v1.0.zip",
    "grid": "underground_reid.zip",
    "ilids": "i-LIDS_Pedestrian.tgz",
    "university1652": "University-Release.zip",
}


@pytest.fixture
def requests(tmp_path, monkeypatch):
    """Answers downloads from Google Drive, and lists the addresses that were asked for."""
    asked = []

    def send(url, path, quiet=None):
        assert url.startswith("https://drive.google.com/")
        asked.append(url)
        make_university1652(tmp_path / "source")
        pack(tmp_path / "source" / "university1652", tmp_path / "served.zip")
        Path(path).write_bytes((tmp_path / "served.zip").read_bytes())

    monkeypatch.setattr(gdown, "download", send)
    return asked


def assert_same_lists(name, root, source):
    dataset, expected = build(name, root), build(name, source)
    for part in ("train", "query", "gallery"):
        assert relative(getattr(dataset, part), root) == relative(getattr(expected, part), source)


@pytest.mark.parametrize("name", ARCHIVES)
def test_archive_put_there_by_hand_is_extracted(tmp_path, name):
    MAKERS[name](tmp_path / "source")
    pack(tmp_path / "source" / name, tmp_path / "root" / name / ARCHIVES[name])
    assert_same_lists(name, tmp_path / "root", tmp_path / "source")
    assert len(list((tmp_path / "root" / name).iterdir())) == 2, "only the archive and what was in it"


def test_download(tmp_path, requests):
    root = tmp_path / "new" / "root"
    build("university1652", root)
    assert_same_lists("university1652", root, tmp_path / "source")
    assert len(requests) == 1
    assert len(list((root / "university1652").iterdir())) == 2, "only the archive and what was in it"


def test_nothing_is_asked_from_other_servers(tmp_path, monkeypatch):
    """Without encryption, anybody on the way could send another file."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("used the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    for name in sorted(MAKERS.keys() - {"university1652"}):
        with pytest.raises(FileNotFoundError, match=r"(?s)is expected in.*docs/datasets\.rst"):
            build(name, tmp_path / "typo")
    assert not (tmp_path / "typo").exists()


def test_interrupted_download_and_extraction_are_repeated(tmp_path, monkeypatch, requests):
    folder = tmp_path / "root" / "university1652"

    def interrupted_download(url, path, quiet=None):
        Path(path).write_bytes(b"PK")
        raise KeyboardInterrupt

    def interrupted_extraction(archive, target):
        archive.extract(archive.namelist()[0], target)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(gdown, "download", interrupted_download)
        with pytest.raises(KeyboardInterrupt):
            build("university1652", tmp_path / "root")
    assert contents(folder) == []

    with monkeypatch.context() as patch:
        patch.setattr(zipfile.ZipFile, "extractall", interrupted_extraction)
        with pytest.raises(KeyboardInterrupt):
            build("university1652", tmp_path / "root")
    assert contents(folder) == ["University-Release.zip"]

    assert build("university1652", tmp_path / "root").train
    assert len(requests) == 1, "a complete archive is not downloaded again"


def test_an_answer_that_is_no_archive_is_not_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(gdown, "download", lambda url, path, quiet: Path(path).write_text("<html>Moved</html>"))
    with pytest.raises(FileNotFoundError, match="not an archive.*University-1652 is expected in"):
        build("university1652", tmp_path)
    assert contents(tmp_path) == ["university1652"]


def test_a_download_must_be_complete(tmp_path, monkeypatch, requests):
    send = gdown.download

    def cut_short(url, path, quiet=None):
        send(url, path)
        Path(path).write_bytes(Path(path).read_bytes()[:-100])

    monkeypatch.setattr(gdown, "download", cut_short)
    with pytest.raises(FileNotFoundError, match="not an archive"):
        build("university1652", tmp_path / "root")
    assert contents(tmp_path / "root") == ["university1652"]


def test_cuhk01_is_extracted_from_an_archive_put_there_by_hand(tmp_path):
    make_cuhk01(tmp_path / "source")
    pack(tmp_path / "source" / "cuhk01", tmp_path / "root" / "cuhk01" / "CUHK01.zip")
    assert len(build("cuhk01", tmp_path / "root").train) == 20


@pytest.mark.parametrize("archive", ["Data.zip", "Data.tgz"])
@pytest.mark.parametrize("escape", ["../../escaped.txt", "Data/../../../escaped.txt", "{root}/escaped.txt"])
def test_archives_cannot_write_elsewhere(tmp_path, archive, escape):
    make_cuhk01(tmp_path / "source" / "Data")
    path = tmp_path / "a" / "b" / archive
    pack(tmp_path / "source", path, extra=[escape.format(root=tmp_path)])
    try:
        files.extract_dataset(path.parent / "Data", archive, source="")
    except ValueError as error:
        assert "unsafe" in str(error)
    # zipfile drops ".." itself, so that the file is harmless.
    assert all(found.is_relative_to(path.parent / "Data") for found in tmp_path.rglob("escaped.txt"))
    assert not list(tmp_path.rglob("unfinished-*"))


def test_unusable_archives(tmp_path):
    folder, archive = tmp_path / "Data", tmp_path / "Data.zip"
    archive.write_bytes(b"not a zip file")
    with pytest.raises(ValueError, match=r"(?s)Data\.zip is damaged.*Replace it"):
        files.extract_dataset(folder, archive.name, source="")
    archive.unlink()
    touch(tmp_path / "source", "Other/image.jpg")
    pack(tmp_path / "source", archive)
    with pytest.raises(ValueError, match=r"has no files in a folder Data\. Look there"):
        files.extract_dataset(folder, archive.name, source="Look there")
    assert not folder.exists()


def test_existing_folder_is_used_without_the_archive(tmp_path):
    make_university1652(tmp_path)
    assert build("university1652", tmp_path).train


# --- joining datasets ----------------------------------------------------------------------


@pytest.fixture
def shop(monkeypatch):
    """A dataset without files, whose lists are its options."""

    class Shop(Dataset):
        junk_pids = frozenset({-1})

        def __init__(self, root, train=(), query=(), gallery=(), train_only=False):
            self.root, self.train_only = root, train_only
            self.train, self.query, self.gallery = (
                [(f"{root}/{image[0]}", *image[1:]) for image in part] for part in (train, query, gallery)
            )

    monkeypatch.setitem(DATASETS._factories, "shop", Shop)

    def config(train=(), test=(), root="r"):
        train, test = ([{"name": "shop", **options} for options in entries] for entries in (train, test))
        return DataConfig(root=root, train=train, test=test)

    return config


def test_training_labels_are_renumbered_without_collisions(shop):
    first = {"train": [["a", 7, 5, 0], ["b", 3, 2, 0], ["c", 12, 5, 0], ["d", 7, 2, 0]]}
    second = {"train": [["e", 7, 5, 4], ["f", 3, 5, 9], ["g", 3, 6, 4]]}
    data = load_training_data(shop([first, second]))
    assert data.items == [
        ("r/a", 1, 1, 0),
        ("r/b", 0, 0, 0),
        ("r/c", 2, 1, 0),
        ("r/d", 1, 0, 0),
        ("r/e", 4, 2, 1),
        ("r/f", 3, 2, 2),
        ("r/g", 3, 3, 1),
    ]
    assert data.num_classes == 5


def test_an_image_may_be_in_one_training_dataset_only(shop):
    first, second = {"train": [["a", 1, 0, 0], ["b", 2, 0, 0]]}, {"train": [["c", 1, 0, 0], ["b", 2, 0, 0]]}
    with pytest.raises(ValueError, match="1 images twice, in 'shop' and 'shop', such as r/b"):
        load_training_data(shop([first, second]))


def test_query_images_must_not_be_trained_on(shop):
    images = {"train": [["a", 1, 0, 0]], "query": [["q", 2, 0, 0], ["p", 2, 0, 0]], "gallery": [["g", 2, 1, 0]]}
    closed_set = images | {"gallery": images["train"]}  # searches the training images

    def check(train, test):
        config = shop([train], [test, closed_set])
        check_test_images(load_training_data(config), load_test_datasets(config))

    check(images, images)
    with pytest.raises(ValueError, match="2 of the 2 query images of 'shop' are also training.*such as r/p"):
        check(images | {"all_images": True}, images)
    other_split = {"query": [["a", 1, 0, 0], ["z", 3, 0, 0]], "gallery": [["y", 1, 1, 0]]}
    with pytest.raises(ValueError, match="1 of the 2 query images of 'shop'.*same split"):
        check(images, other_split)


def test_images_are_the_same_if_their_paths_lead_to_one_file(shop, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "real").mkdir()
    for name in "abc":
        (tmp_path / "real" / name).touch()
    (tmp_path / "linked").symlink_to("real")
    (tmp_path / "views").mkdir()
    (tmp_path / "views" / "x").symlink_to(tmp_path / "real" / "a")

    def config(name, train=(), test=()):
        # The dataset puts root before each name, so root is a folder that all of these share.
        return shop([{"train": [["real/a", 1, 0, 0], ["real/b", 1, 0, 0]]}, *train], test, root=name)

    for other in ("linked/a", "views/x", "real/../linked/a"):
        with pytest.raises(ValueError, match=f"1 images twice.*such as {tmp_path}/{re.escape(other)}"):
            load_training_data(config(str(tmp_path), train=[{"train": [[other, 5, 0, 0]]}]))
        test = config(".", test=[{"query": [[other, 5, 0, 0]], "gallery": [["real/c", 5, 1, 0]]}])
        trained = load_training_data(config(str(tmp_path)))  # by absolute paths, the queries by relative ones
        with pytest.raises(ValueError, match=f"1 of the 1 query images.*such as ./{re.escape(other)}"):
            check_test_images(trained, load_test_datasets(test))
    data = load_training_data(config(str(tmp_path), train=[{"train": [["linked/c", 5, 0, 0]]}]))
    assert data.items[-1][0] == f"{tmp_path}/linked/c"  # read by the path the dataset gave


def test_a_dataset_that_splits_at_random_gets_the_same_split_each_time(monkeypatch):
    class Shuffled(Dataset):
        def __init__(self, root):
            pids = list(range(40))
            random.shuffle(pids)
            np.random.shuffle(pids[:20])
            pids = [pids[i] for i in torch.randperm(40)]
            items = [(f"{pid}_{camera}", pid, camera, 0) for pid in pids for camera in (0, 1)]
            self.train, self.query, self.gallery = items[:40], items[40::2], items[41::2]

    monkeypatch.setitem(DATASETS._factories, "shuffled", Shuffled)
    config = DataConfig(train=["shuffled"], test=["shuffled"])
    random.seed(5), np.random.seed(5), torch.manual_seed(5)
    states = random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state().tolist()
    data = load_training_data(config)
    tested = load_test_datasets(config)["shuffled"]
    assert (random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state().tolist()) == states
    assert {path for path, *_ in data.items}.isdisjoint(path for path, *_ in tested.query)
    random.seed(6), np.random.seed(6), torch.manual_seed(6)
    assert load_training_data(config) == data


def test_fingerprint_follows_the_images_but_not_the_root(shop):
    images = [["a", 1, 0, 0], ["b", 2, 0, 0], ["c", 2, 1, 0]]

    def fingerprint(images, root="r"):
        return load_training_data(shop([{"train": images}], root=root)).fingerprint(root)

    original = fingerprint(images)
    assert original.startswith("3 images (")
    assert fingerprint(images, root="elsewhere/") == fingerprint(images, root="~/x") == original
    others = [
        images[:2],
        images[::-1],
        [images[0], ["b2", 2, 0, 0], images[2]],
        [images[0], images[1], ["c", 1, 1, 0]],
    ]
    assert len({original, *map(fingerprint, others)}) == 5


def test_all_images_joins_the_test_images_with_consistent_labels(shop):
    entry = {
        "train": [["a", 2, 0, 0], ["z", -1, 0, 0]],
        "query": [["b", 1, 1, 0]],
        "gallery": [["c", 1, 0, 0], ["b", 1, 1, 0], ["d", -1, 3, 0], ["e", 2, 1, 0]],
    }
    assert load_training_data(shop([entry])).items == [("r/a", 0, 0, 0)]
    data = load_training_data(shop([{**entry, "all_images": True}]))
    assert data.items == [("r/a", 1, 0, 0), ("r/b", 0, 1, 0), ("r/c", 0, 0, 0), ("r/e", 1, 1, 0)]
    assert data.num_classes == 2


def test_all_images_changes_nothing_for_a_training_only_dataset(tmp_path):
    make_cuhksysu(tmp_path)
    plain, everything = (
        load_training_data(DataConfig(root=str(tmp_path), train=[{"name": "cuhksysu", "all_images": all_images}]))
        for all_images in (False, True)
    )
    assert plain == everything
    assert plain.num_classes == 3


def test_joining_real_layouts(tmp_path):
    """Each dataset numbers its people, cameras and sources from the same labels."""
    for name in ("market1501", "msmt17", "cuhk02"):
        MAKERS[name](tmp_path)
    train = ["market1501", {"name": "msmt17", "all_images": True}, "cuhk02"]
    data = load_training_data(DataConfig(root=str(tmp_path), train=train))
    labels = defaultdict(lambda: (set(), set(), set()))
    for path, *item in data.items:
        for values, label in zip(labels[Path(path).relative_to(tmp_path).parts[0]], item, strict=True):
            values.add(label)
    for i in range(3):
        columns = [values[i] for values in labels.values()]
        assert set.union(*columns) == set(range(sum(map(len, columns)))), "gaps or collisions"
    people = {name: len(values[0]) for name, values in labels.items()}
    assert people == {"market1501": 3, "msmt17": 4 + 5, "cuhk02": 4 + 3 + 2 + 2}
    assert data.num_classes == sum(people.values())


def test_test_datasets_keep_their_labels_and_get_unique_names(shop, toy_data):
    lists = {"query": [["q", 40, 7, 3]], "gallery": [["g", 40, 8, 3]]}
    datasets = load_test_datasets(shop(test=[lists, lists, lists]))
    assert list(datasets) == ["shop", "shop_2", "shop_3"]
    assert datasets["shop_2"].query == [("r/q", 40, 7, 3)]
    assert load_test_datasets(shop()) == {}

    # The same dataset in train and test has different numbers in each.
    config = DataConfig(root=toy_data, train=["toy"], test=["toy"])
    assert {item[1] for item in load_training_data(config).items} == set(range(6))
    assert {item[1] for item in load_test_datasets(config)["toy"].query} == set(range(7, 11))


def test_root_may_start_with_the_home_folder(shop, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    lists = {"query": [["q", 1, 0, 0]], "gallery": [["g", 1, 1, 0]]}
    assert load_test_datasets(shop(test=[lists], root="~/reid"))["shop"].root == str(tmp_path / "reid")


def test_mistakes_name_the_dataset(shop, monkeypatch, tmp_path):
    query, gallery = [["q", 1, 0, 0]], [["g", 1, 1, 0]]
    with pytest.raises(ValueError, match=r"data\.train is empty"):
        load_training_data(shop())
    with pytest.raises(ValueError, match="'shop' has no training images; set all_images: true"):
        load_training_data(shop([{"query": query, "gallery": gallery}]))
    with pytest.raises(ValueError, match="'shop' is only for training"):
        load_test_datasets(shop(test=[{"train": query, "train_only": True}]))
    with pytest.raises(ValueError, match="'shop' cannot be tested on: its gallery is empty"):
        load_test_datasets(shop(test=[{"query": query}]))
    with pytest.raises(TypeError, match=r"dataset 'shop'.*'colour'.*Options: train=\(\)"):
        load_training_data(shop([{"colour": 1}]))
    with pytest.raises(ValueError, match=r"'shop': images are \(path, pid, camid, dsetid\).*train has \('r/a', 1, 0\)"):
        load_training_data(shop([{"train": [["a", 1, 0]]}]))
    with pytest.raises(ValueError, match="Unknown dataset 'shoop'. Available: .*shop"):
        load_training_data(DataConfig(train=["shoop"]))

    monkeypatch.setitem(DATASETS._factories, "function", lambda root: [])
    with pytest.raises(TypeError, match=r"'function' must extend pi_torchreid\.Dataset, got list"):
        load_test_datasets(DataConfig(test=["function"]))


# --- a protocol from a plugin --------------------------------------------------------------


def test_closed_set_protocol_scored_per_source(toy_data, toy_components, monkeypatch):
    """A dataset like WildlifeReID-10k: the gallery is the training images, and each source counts equally."""

    class ClosedSet(Dataset):
        ignore_same_camera = False

        def __init__(self, root, sources):
            toy = DATASETS.build("toy", root, sources=sources)
            self.train = [item for item in toy.train if not item[0].endswith("_0.png")]
            self.query = [item for item in toy.train if item[0].endswith("_0.png")]
            # A second source with fewer images must count as much as the first.
            self.query = [item for item in self.query if item[3] == 0 or item[2] == 3]
            self.gallery = self.train

        def evaluate(self, query, gallery, distance):
            results = {}
            for source in query.dsetids.unique():
                mine, theirs = query[query.dsetids == source], gallery[gallery.dsetids == source]
                right = theirs.pids[distance(mine, theirs).argmin(1)] == mine.pids
                people = [right[mine.pids == pid].float().mean() for pid in mine.pids.unique()]
                results[f"accuracy_source_{source}"] = float(torch.stack(people).mean())
            return results | {"accuracy": sum(results.values()) / len(results)}

    monkeypatch.setitem(DATASETS._factories, "closed_set", ClosedSet)
    entry = {"name": "closed_set", "sources": ["a", "b"]}
    config = DataConfig(root=toy_data, train=[entry], test=[entry])
    dataset = load_test_datasets(config)["closed_set"]
    data = load_training_data(config)
    assert [item[0] for item in data.items] == [item[0] for item in dataset.gallery]
    assert (data.num_classes, len(dataset.query)) == (12, 6 * 3 + 6)

    def embed(items, wrong_source=None):
        """The mean red and green of each image, which tell people apart; or nothing useful."""
        colours = [
            np.asarray(Image.open(path)).mean((0, 1))[:2] * (dsetid != wrong_source) for path, _, _, dsetid in items
        ]
        labels = (torch.tensor([item[i] for item in items]) for i in (1, 2, 3))
        return EmbeddingSet(torch.tensor(np.array(colours), dtype=torch.float32), *labels)

    def distance(query, gallery):
        return torch.cdist(query.embeddings, gallery.embeddings)

    perfect = dataset.evaluate(embed(dataset.query), embed(dataset.gallery), distance)
    assert perfect == {"accuracy_source_0": 1.0, "accuracy_source_1": 1.0, "accuracy": 1.0}
    # Every query of source 1 now gets the same answer, which is right for one of six people.
    half = dataset.evaluate(embed(dataset.query, 1), embed(dataset.gallery, 1), distance)
    assert half["accuracy_source_0"] == 1.0
    assert half["accuracy_source_1"] == pytest.approx(1 / 6)
    assert half["accuracy"] == pytest.approx((1 + 1 / 6) / 2)

    # The same through the whole evaluation, with a model that knows nothing.
    run = toy_run_config(toy_data, data={"train": [entry], "test": [entry]})
    results = evaluate(build_model(run.model, data.num_classes), run)
    assert list(results) == ["closed_set"]
    assert results["closed_set"].keys() == perfect.keys()
