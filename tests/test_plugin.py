"""Builds and installs a real plugin package, then uses it from another process."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

PYPROJECT = """
[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[project]
name = "my-reid"
version = "0.1"
dependencies = ["pi-torchreid"]

[project.entry-points."pi_torchreid.plugins"]
my_reid = "my_reid"

[tool.setuptools]
packages = ["my_reid", "my_layers"]
"""

# A plugin may keep its code in a package that its entry point does not name.
LAYERS = """
from torch import nn
from pi_torchreid import HEADS, ReIDOutput

@HEADS.register("sibling")
class Sibling(nn.Module):
    def __init__(self, info, num_classes):
        super().__init__()
        self.classifier = nn.Linear(info.pooled_dim, num_classes)

    def forward(self, features):
        x = features.pooled
        return ReIDOutput(x, {"global": self.classifier(x)}, {"global": x})
"""

# The head is the example in docs/design/core-api.md.
PLUGIN = """
print("importing my_reid")
from functools import partial
from torch import nn
from my_layers import Sibling
from pi_torchreid import BACKBONES, HEADS, Backbone, BackboneOutput, Preprocess, ReIDOutput

@BACKBONES.register("tiny")
class Tiny(Backbone):
    source = "my-reid/tiny"
    licence = "mit"

    def __init__(self, input_size, pretrained, width=8):
        super().__init__()
        self.preprocess = Preprocess(input_size or (64, 32))
        self.conv = nn.Conv2d(3, width, 8, stride=8)

    def forward(self, images):
        patches = self.conv(images)
        return BackboneOutput(patches.mean((2, 3)), patches)

@HEADS.register("attention_pool")
class AttentionPoolHead(nn.Module):
    def __init__(self, info, num_classes, queries=4):
        super().__init__()
        self.score = nn.Conv2d(info.patch_dim, queries, 1)
        self.bn = nn.BatchNorm1d(info.patch_dim * queries)
        self.classifier = nn.Linear(info.patch_dim * queries, num_classes, bias=False)

    def forward(self, features):
        weights = self.score(features.patches).flatten(2).softmax(-1)
        parts = weights @ features.patches.flatten(2).transpose(1, 2)
        pooled = parts.flatten(1)
        embedding = self.bn(pooled)
        return ReIDOutput(embedding, {"global": self.classifier(embedding)}, {"global": pooled})

HEADS.register("own_partial")(partial(AttentionPoolHead, queries=2))
HEADS.register("sibling_partial")(partial(Sibling))
"""

CONFIG = """
model:
  init: random
  input_size: [48, 24]
  backbone: {name: tiny, width: 16}
"""

USE = """
import sys
import torch
from pi_torchreid import HEADS, build_model, load_config
from pi_torchreid.registry import load_plugins

assert "my_reid" not in sys.modules, "plugins must wait for the first lookup"
config = load_config("config.yaml", ["model.head.name=attention_pool", "model.head.queries=6"])
model = build_model(config.model, num_classes=5)
assert "my_reid" in sys.modules
assert "attention_pool" in HEADS.names()

output = model(torch.rand(2, 3, 48, 24))
assert output.embedding.shape == (2, 6 * 16)
assert output.logits["global"].shape == (2, 5)

(plugin,) = load_plugins()
assert (plugin.name, plugin.dist.name, plugin.dist.version) == ("my_reid", "my-reid", "0.1")

config = load_config("config.yaml", ["model.head.name=attention_pool", "model.head.querys=6"])
try:
    build_model(config.model, num_classes=5)
except TypeError as error:
    assert "querys" in str(error) and "queries=4" in str(error)
else:
    raise AssertionError("a misspelt option was accepted")
print("done")
"""


SAVE = """
from pi_torchreid import HEADS, Config, build_model
from pi_torchreid.checkpoint import load_model, save_model

def plugins_saved_with(backbone, head):
    backbone = {"name": backbone} if backbone == "tiny" else {"name": backbone, "last_stride": 1}
    config = Config.model_validate({"model": {"init": "random", "backbone": backbone, "head": {"name": head}}})
    save_model("model.safetensors", build_model(config.model, 5), config, 5)
    return load_model("model.safetensors")[1].plugins

for head in HEADS_TO_TRY:
    assert plugins_saved_with("resnet50", head) == {"my-reid": "0.1"}, head
assert plugins_saved_with("tiny", "linear") == {"my-reid": "0.1"}
assert plugins_saved_with("resnet50", "linear") == {}
"""


def install(source: Path, target: Path) -> None:
    """Installs a package into a directory of its own, never into the running environment."""
    uv = os.environ.get("UV") or shutil.which("uv")
    if uv is None:
        pytest.skip("installing a package needs uv")
    command = [uv, "pip", "install", "--python", sys.executable, "--target", str(target)]
    # Build with the setuptools that is already installed, so that no network is needed.
    subprocess.run([*command, "--offline", "--no-deps", "--no-build-isolation", str(source)], check=True)


@pytest.fixture(scope="module")
def installed_plugin(tmp_path_factory):
    source, target = tmp_path_factory.mktemp("source"), tmp_path_factory.mktemp("target")
    (source / "my_reid").mkdir()
    (source / "pyproject.toml").write_text(PYPROJECT)
    (source / "my_reid" / "__init__.py").write_text(PLUGIN)
    (source / "my_layers").mkdir()
    (source / "my_layers" / "__init__.py").write_text(LAYERS)
    install(source, target)
    return target


def run(code: str, cwd: Path, *paths: Path) -> str:
    inherited = os.environ.get("PYTHONPATH", "")  # the library may be found through it
    environment = os.environ | {"PYTHONPATH": os.pathsep.join([*map(str, paths), inherited])}
    result = subprocess.run([sys.executable, "-c", code], cwd=cwd, env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_installed_plugin_works_from_a_config(installed_plugin, tmp_path):
    (tmp_path / "config.yaml").write_text(CONFIG)
    assert run(USE, tmp_path, installed_plugin).split("\n") == ["importing my_reid", "done", ""]


def test_plugin_imported_by_hand_is_not_registered_twice(installed_plugin, tmp_path):
    code = "import my_reid\nfrom pi_torchreid import HEADS\nassert 'attention_pool' in HEADS.names()"
    assert run(code, tmp_path, installed_plugin) == "importing my_reid\n"


@pytest.mark.parametrize(
    ("before", "heads"),
    [
        ("", ["attention_pool", "own_partial", "sibling", "sibling_partial"]),
        ("import my_reid", ["attention_pool", "own_partial", "sibling_partial"]),
    ],
    ids=["entry_point", "imported_by_hand"],
)
def test_checkpoints_name_the_plugin(installed_plugin, tmp_path, before, heads):
    run(f"{before}\nHEADS_TO_TRY = {heads}\n{SAVE}", tmp_path, installed_plugin)


def test_plugin_is_absent_when_not_installed(tmp_path):
    run("from pi_torchreid import HEADS\nassert 'attention_pool' not in HEADS.names()", tmp_path)


def test_import_stays_light(tmp_path):
    run("import sys, pi_torchreid\nassert 'timm' not in sys.modules", tmp_path)
