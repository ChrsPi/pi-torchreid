"""The new modules must outlive the old ones. Delete this file together with those."""

import ast
from pathlib import Path

import pytest

import pi_torchreid

ROOT = Path(pi_torchreid.__file__).parent
OLD = ("data", "engine", "models", "optim", "losses.cross_entropy_loss", "losses.hard_mine_triplet_loss")
NEW = [
    *ROOT.glob("*.py"),
    *(path for folder in ("backbones", "heads", "datasets", "evaluation") for path in (ROOT / folder).glob("*.py")),
    *(ROOT / "losses" / name for name in ("streams.py", "cross_entropy.py", "triplet.py")),
]


@pytest.mark.parametrize("path", [p for p in NEW if p.name not in ("legacy.py", "__init__.py")], ids=lambda p: p.name)
def test_new_modules_do_not_import_old_ones(path):
    imported = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "imports are absolute"
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    assert not {name for name in imported if f"{name}.".startswith(tuple(f"pi_torchreid.{old}." for old in OLD))}
