# Config

These classes define all keys of a config, with their defaults. [Training](../training.md#the-config-section-by-section) explains them with examples.

A class that extends `ComponentConfig` chooses a part by its `name`. Its further keys are options, which go to the constructor of that part. A dataset without options can be written as just its name.

```{literalinclude} ../../pi_torchreid/config.py
:start-at: class ComponentConfig
:end-before: def recipe_names
```

## Reading and writing

```{eval-rst}
.. autofunction:: pi_torchreid.load_config
.. autofunction:: pi_torchreid.config.save_config
.. autofunction:: pi_torchreid.config.apply_overrides
.. autofunction:: pi_torchreid.config.recipe_names
```
