"""Heads: backbone features to :class:`~pi_torchreid.types.ReIDOutput`.

A head is any ``nn.Module`` built as ``(info, num_classes, **options)``, the first two by
position, with ``forward(BackboneOutput) -> ReIDOutput``. ``info`` is a
:class:`~pi_torchreid.types.FeatureInfo`. A head:

- returns the same fields in train and eval mode, so only dropout and batch norm differ;
- fills ``logits`` with one entry per classifier and ``metric_features`` with one per
  feature meant for triplet-style losses. The single stream of a simple head is called
  ``global``, and numbered streams ``part_0``, ``part_1`` and so on;
- owns every learnable weight that is not the backbone's, including class centres;
- works with any backbone, so it reads sizes from ``info``;
- may define ``embed(BackboneOutput) -> Tensor``, which returns the same ``embedding``
  without computing logits. Evaluation and extraction then run faster.

Each module registers its head in ``HEADS`` when imported here.
"""

from pi_torchreid.heads import bnneck, linear, pcb
