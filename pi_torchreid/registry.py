"""Named components, and the plugins that add to them.

Other packages extend the library by registering components and naming their module in
the ``pi_torchreid.plugins`` entry-point group:

.. code-block:: toml

    [project.entry-points."pi_torchreid.plugins"]
    my_reid = "my_reid"

Built-in components register when ``pi_torchreid`` is imported. Installed plugins are
imported once, the first time any registry is looked at.
"""

from collections.abc import Callable, Container
from importlib.metadata import EntryPoint, entry_points
import inspect
import sys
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
    "construct",
    "load_plugins",
    "unused_name",
]

PLUGIN_GROUP = "pi_torchreid.plugins"

T = TypeVar("T", bound=Callable[..., Any])


class _PluginLoader:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._started = False
        self._loaded: list[EntryPoint] = []
        self._error: RuntimeError | None = None
        self.loading: EntryPoint | None = None

    def load(self) -> tuple[EntryPoint, ...]:
        with self._lock:
            # Set before importing, because a plugin may use a registry while it is imported.
            if not self._started:
                self._started = True
                for plugin in sorted(entry_points(group=PLUGIN_GROUP), key=lambda p: p.name):
                    self.loading = plugin
                    try:
                        plugin.load()
                    except BaseException as error:
                        package = f"{plugin.dist.name} {plugin.dist.version}" if plugin.dist else "unknown package"
                        self._error = RuntimeError(
                            f"Plugin {plugin.name!r} ({package}) failed to load: {type(error).__name__}: {error}\n"
                            "Restart Python to try again."
                        )
                        self._error.__cause__ = error
                        if not isinstance(error, Exception):  # Ctrl-C must still stop the program now
                            raise
                        break
                    finally:
                        self.loading = None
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
        # The package that registered each name, and the plugin that was being loaded.
        self._origins: dict[str, tuple[str, EntryPoint | None]] = {}

    def register(self, name: str) -> Callable[[T], T]:
        """Returns a decorator that adds a class or function under ``name``."""
        # The factory's own module would not do: it can be a partial, or another package's class.
        package = sys._getframe(1).f_globals.get("__name__", "").partition(".")[0]

        def decorator(factory: T) -> T:
            if name in self._factories:
                raise ValueError(f"{self.kind} {name!r} is already registered, by {_describe(self._factories[name])}")
            self._factories[name] = factory
            self._origins[name] = package, _plugins.loading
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
        return construct(self.kind, name, self.get(name), *args, **options)

    def provider(self, name: str) -> EntryPoint | None:
        """Returns the installed plugin that registered ``name``, or None if there is none."""
        self.get(name)
        package, loaded_by = self._origins.get(name, ("", None))
        # A plugin that was imported by hand, or by another plugin, is known by its package.
        same_package = [plugin for plugin in load_plugins() if plugin.module.partition(".")[0] == package]
        if same_package and not any(plugin is loaded_by for plugin in same_package):
            return same_package[0]
        return loaded_by

    def names(self) -> list[str]:
        """Returns every registered name, sorted."""
        load_plugins()
        return sorted(self._factories)


def construct(kind: str, name: str, factory: Callable[..., Any], /, *args: Any, **options: Any) -> Any:
    """Calls ``factory`` as :meth:`Registry.build` does, for components that no registry holds.

    ``kind`` and ``name`` are for the error message about options it does not accept.
    """
    signature = inspect.signature(factory)
    try:
        signature.bind(*args, **options)
    except TypeError as error:
        accepted = ", ".join(str(p) for p in list(signature.parameters.values())[len(args) :])
        raise TypeError(f"Cannot build {kind} {name!r}: {error}. Options: {accepted or 'none'}") from None
    return factory(*args, **options)


def unused_name(name: str, used: Container[str]) -> str:
    """Returns ``name``, or ``name_2``, ``name_3`` and so on: the first that is not in ``used``."""
    candidate, number = name, 1
    while candidate in used:
        number += 1
        candidate = f"{name}_{number}"
    return candidate


def _describe(factory: Callable[..., Any]) -> str:
    return f"{getattr(factory, '__module__', '?')}.{getattr(factory, '__qualname__', repr(factory))}"


BACKBONES = Registry("backbone")
HEADS = Registry("head")
LOSSES = Registry("loss")
DATASETS = Registry("dataset")
TRANSFORMS = Registry("transform")
TRAINERS = Registry("trainer")
