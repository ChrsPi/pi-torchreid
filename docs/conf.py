"""Settings of the documentation site. contributing.md says how to build it."""

project = "Pi-Torchreid"
copyright = "2018-2026, Kaiyang Zhou and contributors"  # noqa: A001  Sphinx wants this name

extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode"]
include_patterns = ["*.md", "api/*.md", "design/*.md"]
myst_heading_anchors = 3  # so that links such as page.md#section work, as they do on GitHub

autodoc_default_options = {"members": True, "undoc-members": True, "exclude-members": "model_config"}
autodoc_member_order = "bysource"
autodoc_inherit_docstrings = False  # a forward() would get the text of torch.nn.Module
python_maximum_signature_line_length = 88

# Every reference in a docstring must lead somewhere, except those to other packages.
nitpicky = True
nitpick_ignore_regex = [
    ("py:.*", r"(PIL|annotated_types|collections|importlib|numpy|os|pathlib|pydantic|torch)\..*"),
    ("py:.*", r"FieldInfo|NoneType|[GL][et]|dict\[str|pi_torchreid\.registry\.T"),  # parts of type hints
    ("py:.*", r"pi_torchreid\.config\.\w*Config"),  # shown as source, where they are easier to read
]

html_theme = "furo"
html_title = project
html_theme_options = {
    "source_repository": "https://github.com/ChrsPi/pi-torchreid/",
    "source_branch": "main",
    "source_directory": "docs/",
}
