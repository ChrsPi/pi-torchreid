from pydantic import ValidationError
import pytest

from pi_torchreid.config import Config, apply_overrides, load_config

# The example in docs/design/core-api.md.
EXAMPLE = """
model:
  init: pretrained
  input_size: [256, 128]
  backbone: {name: timm, model: vit_pe_core_small_patch16_384.fb}
  head: {name: bnneck}
losses:
  - {name: cross_entropy, weight: 1.0, label_smoothing: 0.1}
  - {name: triplet, weight: 0.5, margin: 0.3, streams: {global: 1.0, "part_*": 0.5}}
data:
  root: reid-data
  train: [market1501, {name: msmt17, all_images: true}]
  test: [market1501, {name: cuhk03, labeled: true}]
  sampler: {name: identity, images_per_id: 4}
  transforms: [{name: RandomHorizontalFlip}, {name: random_erase, p: 0.5}]
optim:
  {name: AdamW, lr: 3e-4, backbone_lr: 3.0e-5, layer_decay: 0.75, weight_decay: 0.05, eps: 1e-6}
train: {trainer: standard, epochs: 60, batch_size: 64, warmup_epochs: 5, precision: bf16, seed: 1}
eval: {metric: cosine}
"""


@pytest.fixture
def load(tmp_path):
    def load(text, *overrides):
        path = tmp_path / "config.yaml"
        path.write_text(text)
        return load_config(path, overrides)

    return load


def test_design_example(load):
    config = load(EXAMPLE)
    assert config.model.input_size == (256, 128)
    assert config.model.backbone.options == {"model": "vit_pe_core_small_patch16_384.fb"}
    assert config.model.head.options == {}
    assert config.losses[1].weight == 0.5
    assert config.losses[1].options == {"margin": 0.3, "streams": {"global": 1.0, "part_*": 0.5}}
    assert config.data.train[0].name == "market1501"
    assert config.data.train[1].all_images and config.data.train[1].options == {}
    assert config.data.test[1].options == {"labeled": True}
    assert config.data.sampler.options == {"images_per_id": 4}
    assert config.optim.lr == 3e-4
    assert config.optim.options == {"eps": 1e-6}


def test_dump_reads_back_equal(load):
    config = load(EXAMPLE)
    assert Config.model_validate(config.model_dump(mode="json")) == config
    assert Config.model_validate_json(config.model_dump_json()) == config


def test_empty_file_gives_the_defaults(load):
    config = load("")
    assert config == Config()
    assert config.model.backbone.name == "timm"
    assert config.model.head.name == "bnneck"
    assert [loss.name for loss in config.losses] == ["cross_entropy", "triplet"]


def test_defaults_are_not_shared():
    first = Config()
    first.train.epochs = 1
    first.losses[0].weight = 5
    first.data.train.append("changed")
    assert Config().train.epochs == 60
    assert Config().losses[0].weight == 1
    assert Config().data.train == []


@pytest.mark.parametrize("text", ["3e-4", "3E-4", "3.0e-4", "0.3e-3", ".3e-3", "+3e-4", "0.0003"])
def test_scientific_notation_is_a_number(load, text):
    options = load(f"optim: {{lr: {text}, eps: {text}}}").optim
    assert options.lr == pytest.approx(3e-4)
    # Options reach a constructor unvalidated, so they must already be numbers.
    assert options.options["eps"] == pytest.approx(3e-4)
    assert load("", f"optim.eps={text}").optim.options["eps"] == pytest.approx(3e-4)


@pytest.mark.parametrize("text", ["1e5", "1.5e3"])
def test_positive_exponent_is_a_number(load, text):
    assert load(f"losses: [{{name: x, scale: {text}}}]").losses[0].options["scale"] == float(text)


@pytest.mark.parametrize("text", ["e5", "1e", "resnet50", "1e5x", "3e-4-b"])
def test_other_text_stays_text(load, text):
    assert load(f"model: {{backbone: {{name: x, option: {text}}}}}").model.backbone.options["option"] == text


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("trian: {epochs: 1}", "trian"),
        ("model: {input_sise: [256, 128]}", "model.input_sise"),
        ("data: {roots: x}", "data.roots"),
        ("train: {epocs: 1}", "train.epocs"),
        ("train: {schedule: {milestone: [3]}}", "train.schedule.milestone"),
        ("eval: {metrics: cosine}", "eval.metrics"),
    ],
)
def test_misspelt_keys_are_errors(load, text, key):
    with pytest.raises(ValidationError, match=rf"(?m)^{key}\n.*not permitted"):
        load(text)


def test_misspelt_override_is_an_error(load):
    with pytest.raises(ValidationError, match="train.epocs"):
        load(EXAMPLE, "train.epocs=3")


@pytest.mark.parametrize(
    "text",
    [
        "model: {init: pretraned}",
        "model: {input_size: [256]}",
        "model: {input_size: [256, 0]}",
        "model: {backbone: {model: x}}",
        "optim: {lr: fast}",
        "optim: {lr: .inf}",
        "optim: {layer_decay: 1.5}",
        "data: {sampler: {name: identiy}}",
        "train: {precision: bf32}",
        "train: {schedule: {name: step}}",
        "train: {schedule: {milestones: [3]}}",
        "eval: {metric: manhattan}",
    ],
)
def test_wrong_values_are_errors(load, text):
    with pytest.raises(ValidationError):
        load(text)


def test_unknown_attribute_cannot_be_set():
    with pytest.raises(ValueError, match="epocs"):
        Config().train.epocs = 3


def test_overrides(load):
    config = load(
        EXAMPLE,
        "model.head.name=attention_pool",
        "model.head.queries=6",
        "data.root=/data",
        "data.test=[msmt17]",
        "losses.1.margin=0.5",
        "optim.backbone_lr=",
        "train.compile=true",
        "data.root=/other",  # the last one wins
    )
    assert config.model.head.name == "attention_pool"
    assert config.model.head.options == {"queries": 6}
    assert config.data.root == "/other"
    assert [dataset.name for dataset in config.data.test] == ["msmt17"]
    assert config.losses[1].options["margin"] == 0.5
    assert config.optim.backbone_lr is None
    assert config.train.compile is True


def test_overrides_add_missing_sections(load):
    config = load("train:\n", "train.epochs=3", "model.head.parts=4", "model.init=runs/a=b.safetensors")
    assert config.train.epochs == 3
    assert (config.model.head.name, config.model.head.options) == ("bnneck", {"parts": 4})
    assert config.model.init == "runs/a=b.safetensors"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("train.epochs", "key.path=value"),
        ("=3", "key.path=value"),
        ("train..epochs=3", "key.path=value"),
        ("losses.2.weight=1", "losses is a list of 2"),
        ("losses.first.weight=1", "losses is a list of 2"),
        ("data.root.x=1", "data.root is 'reid-data', which has no keys"),
    ],
)
def test_impossible_overrides_are_errors(load, override, message):
    with pytest.raises(ValueError, match=message):
        load(EXAMPLE, override)


def test_apply_overrides_replaces_a_list_item():
    assert apply_overrides({"a": [1, 2]}, ["a.1=3e1"]) == {"a": [1, 30.0]}


def test_file_must_hold_a_mapping(load):
    with pytest.raises(ValueError, match="must contain a mapping, got list"):
        load("- train")


def test_yaml_cannot_run_code(load):
    with pytest.raises(Exception, match="could not determine a constructor"):
        load("model: !!python/object/apply:os.getcwd []")
