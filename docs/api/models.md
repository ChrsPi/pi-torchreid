# Models

```{eval-rst}
.. autoclass:: pi_torchreid.ReIDModel
.. autofunction:: pi_torchreid.build_model
.. autofunction:: pi_torchreid.measure_features
.. automodule:: pi_torchreid.model
   :exclude-members: ReIDModel, build_model, measure_features
.. autoclass:: pi_torchreid.Preprocess
```

## Backbones

```{eval-rst}
.. autoclass:: pi_torchreid.Backbone
.. autofunction:: pi_torchreid.backbones.weight_decay_groups
.. autoclass:: pi_torchreid.backbones.timm.TimmBackbone
   :no-members:
.. autoclass:: pi_torchreid.backbones.resnet.ResNet50
   :no-members:
.. autoclass:: pi_torchreid.backbones.osnet.OSNet
   :no-members:
```

## Heads

```{eval-rst}
.. automodule:: pi_torchreid.heads
   :no-members:

.. autoclass:: pi_torchreid.heads.bnneck.BNNeckHead
   :no-members:
.. autoclass:: pi_torchreid.heads.linear.LinearHead
   :no-members:
.. autoclass:: pi_torchreid.heads.pcb.PCBHead
   :no-members:
```
