import pytest
from torch import nn

from pi_torchreid import registry
from pi_torchreid.registry import BACKBONES, DATASETS, HEADS, LOSSES, TRAINERS, TRANSFORMS, Registry, construct


@pytest.fixture
def shapes():
    shapes = Registry("shape")

    @shapes.register("box")
    class Box:
        def __init__(self, unit, width=1, height=1):
            self.value = (unit, width, height)

    return shapes


def test_register_and_build(shapes):
    assert shapes.build("box", "cm", height=3).value == ("cm", 1, 3)
    assert shapes.names() == ["box"]


def test_register_returns_what_it_is_given(shapes):
    def circle():
        return "circle"

    assert shapes.register("circle")(circle) is circle
    assert shapes.build("circle") == "circle"


def test_duplicate_name_is_an_error_and_keeps_the_first(shapes):
    with pytest.raises(ValueError, match="shape 'box' is already registered, by .*Box"):
        shapes.register("box")(dict)
    assert shapes.build("box", "cm").value == ("cm", 1, 1)


def test_unknown_name_lists_what_is_available(shapes):
    with pytest.raises(ValueError, match="Unknown shape 'bx'. Available: box"):
        shapes.build("bx")


def test_unknown_option_lists_the_accepted_ones(shapes):
    with pytest.raises(TypeError, match=r"Cannot build shape 'box': .*'widht'.*Options: width=1, height=1"):
        shapes.build("box", "cm", widht=2)


def test_supplied_argument_is_not_an_option(shapes):
    with pytest.raises(TypeError, match="multiple values for argument 'unit'"):
        shapes.build("box", "cm", unit="mm")


def test_option_may_be_called_name():
    named = Registry("named")
    named.register("dict")(lambda **options: options)
    assert named.build("dict", name="x", self="y") == {"name": "x", "self": "y"}


def test_module_without_a_constructor_rejects_options():
    losses = Registry("loss")
    losses.register("plain")(type("Plain", (nn.Module,), {}))
    assert isinstance(losses.build("plain"), nn.Module)
    with pytest.raises(TypeError, match="margin"):
        losses.build("plain", margin=0.3)


def test_error_inside_a_constructor_is_not_hidden(shapes):
    @shapes.register("broken")
    def broken(size=1):
        raise TypeError("from inside")

    with pytest.raises(TypeError, match="^from inside$"):
        shapes.build("broken")


def test_construct_checks_options_without_a_registry():
    assert construct("sampler", "pair", lambda **options: options, name=1, kind=2) == {"name": 1, "kind": 2}
    with pytest.raises(TypeError, match=r"Cannot build optimiser 'sgd': .*'lrr'.*Options: lr=0.1"):
        construct("optimiser", "sgd", lambda params, lr=0.1: None, [], lrr=1)


def test_builtin_components_are_registered():
    assert {"osnet_x1_0", "osnet_ain_x0_25", "resnet50", "timm"} <= set(BACKBONES.names())
    assert {"linear", "bnneck", "pcb"} <= set(HEADS.names())
    assert {"market1501", "msmt17", "cuhk03", "veri_carla"} <= set(DATASETS.names())
    assert {"cross_entropy", "triplet"} <= set(LOSSES.names())
    assert {"random_crop", "random_erase", "random_patch"} <= set(TRANSFORMS.names())
    assert "standard" in TRAINERS.names()


class FakePlugin:
    module = "fake"
    dist = None

    def __init__(self, name, load):
        self.name = name
        self.load = load


@pytest.fixture
def install(monkeypatch):
    """Replaces the installed plugins, and forgets that any were loaded."""

    def install(*plugins):
        monkeypatch.setattr(registry, "_plugins", registry._PluginLoader())
        monkeypatch.setattr(registry, "entry_points", lambda group: plugins)

    return install


def test_plugins_load_once_at_first_lookup(shapes, install):
    calls = []
    install(FakePlugin("one", lambda: calls.append("one")))
    shapes.register("ball")(lambda: "ball")
    assert calls == []
    shapes.build("ball")
    shapes.names()
    Registry("other").names()
    assert calls == ["one"]
    assert [plugin.name for plugin in registry.load_plugins()] == ["one"]


def test_plugin_may_look_up_a_component_while_loading(shapes, install):
    install(FakePlugin("extends", lambda: shapes.register("cube")(shapes.get("box"))))
    assert shapes.names() == ["box", "cube"]


def test_broken_plugin_is_named_at_every_lookup(shapes, install):
    calls = []

    def fail():
        calls.append(1)
        raise ImportError("no module named missing")

    install(FakePlugin("bad", fail))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Plugin 'bad' .* failed to load: ImportError: no module") as error:
            shapes.get("box")
        assert isinstance(error.value.__cause__, ImportError)
    assert calls == [1]


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, SystemExit])
def test_interrupted_plugin_stops_now_and_is_named_later(shapes, install, interruption):
    def interrupt():
        raise interruption

    install(FakePlugin("slow", interrupt), FakePlugin("next", lambda: None))
    with pytest.raises(interruption):
        shapes.get("box")
    with pytest.raises(RuntimeError, match=f"Plugin 'slow' .* failed to load: {interruption.__name__}: \nRestart"):
        shapes.get("box")


def test_provider_is_the_plugin_that_registered_a_name(shapes, install):
    def register_as(module, name):
        """Runs a registration in another module."""
        exec(f"shapes.register({name!r})(dict)", {"__name__": module, "shapes": shapes})

    first = FakePlugin("first", lambda: (register_as("fake.heads", "own"), register_as("second_reid", "dependency")))
    second = FakePlugin("second", lambda: register_as("sibling_of_second", "sibling"))
    second.module = "second_reid.plugin"
    install(first, second)
    register_as("fake", "by hand")
    register_as("no_plugin", "notebook")
    providers = {name: shapes.provider(name) for name in shapes.names()}
    assert providers == {
        "own": first,
        "by hand": first,
        "dependency": second,  # imported by the first plugin, before its own entry point was loaded
        "sibling": second,
        "notebook": None,
        "box": None,
    }
    assert HEADS.provider("bnneck") is None
    with pytest.raises(ValueError, match="Unknown shape"):
        shapes.provider("bx")
