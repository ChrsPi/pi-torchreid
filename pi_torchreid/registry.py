"""Named components, and the plugins that add to them.

Other packages extend the library by registering components and naming their module in
the ``pi_torchreid.plugins`` entry-point group:

.. code-block:: toml

    [project.entry-points."pi_torchreid.plugins"]
    my_reid = "my_reid"

Built-in components register when ``pi_torchreid`` is imported. Installed plugins are
imported once, the first time any registry is looked at.
"""

from collections.abc import Callable
from importlib.metadata import EntryPoint, entry_points
import inspect
import threading
from typing import Any, TypeVar

__all__ = [
    "BACKBONES",
    "DATASETS",
    "HEADS",
    "LOSSES",
    "PLUGIN_GROUP",
    "TRAINERS",
    "TRANSFORMS",
    "Registry",
    "load_plugins",
]

PLUGIN_GROUP = "pi_torchreid.plugins"

T = TypeVar("T", bound=Callable[..., Any])


class _PluginLoader:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._started = False
        self._loaded: list[EntryPoint] = []
        self._error: RuntimeError | None = None

    def load(self) -> tuple[EntryPoint, ...]:
        with self._lock:
            # Set before importing, because a plugin may use a registry while it is imported.
            if not self._started:
                self._started = True
                for plugin in sorted(entry_points(group=PLUGIN_GROUP), key=lambda p: p.name):
                    try:
                        plugin.load()
                    except Exception as error:
                        package = f"{plugin.dist.name} {plugin.dist.version}" if plugin.dist else "unknown package"
                        self._error = RuntimeError(
                            f"Plugin {plugin.name!r} ({package}) failed to load: {type(error).__name__}: {error}"
                        )
                        self._error.__cause__ = error
                        break
                    self._loaded.append(plugin)
            # A failed plugin may be half registered, so it is reported each time, not retried.
            if self._error is not None:
                raise self._error
            return tuple(self._loaded)


_plugins = _PluginLoader()


def load_plugins() -> tuple[EntryPoint, ...]:
    """Imports the installed plugins, once per process, and returns their entry points.

    Each has a ``name``, a ``module`` and a ``dist`` with the package's name and version.
    """
    return _plugins.load()


class Registry:
    """Maps names to the classes or functions that build one kind of component."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._factories: dict[str, Callable[..., Any]] = {}

    def register(self, name: str) -> Callable[[T], T]:
        """Returns a decorator that adds a class or function under ``name``."""

        def decorator(factory: T) -> T:
            if name in self._factories:
                raise ValueError(f"{self.kind} {name!r} is already registered, by {_describe(self._factories[name])}")
            self._factories[name] = factory
            return factory

        return decorator

    def get(self, name: str) -> Callable[..., Any]:
        """Returns what was registered under ``name``."""
        load_plugins()
        if name not in self._factories:
            raise ValueError(f"Unknown {self.kind} {name!r}. Available: {', '.join(self.names()) or 'none'}")
        return self._factories[name]

    def build(self, name: str, /, *args: Any, **options: Any) -> Any:
        """Calls what was registered under ``name``.

        ``args`` are the positional arguments the library supplies for this kind of
        component; ``options`` come from the user's config. Options that the constructor
        does not accept raise a ``TypeError`` before it runs.
        """
        factory = self.get(name)
        signature = inspect.signature(factory)
        try:
            signature.bind(*args, **options)
        except TypeError as error:
            accepted = ", ".join(str(p) for p in list(signature.parameters.values())[len(args) :])
            raise TypeError(f"Cannot build {self.kind} {name!r}: {error}. Options: {accepted or 'none'}") from None
        return factory(*args, **options)

    def names(self) -> list[str]:
        """Returns every registered name, sorted."""
        load_plugins()
        return sorted(self._factories)


def _describe(factory: Callable[..., Any]) -> str:
    return f"{getattr(factory, '__module__', '?')}.{getattr(factory, '__qualname__', repr(factory))}"


BACKBONES = Registry("backbone")
HEADS = Registry("head")
LOSSES = Registry("loss")
DATASETS = Registry("dataset")
TRANSFORMS = Registry("transform")
TRAINERS = Registry("trainer")
