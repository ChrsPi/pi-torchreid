Pi-Torchreid
============

A general object re-identification library for PyTorch, and the continuation of `Torchreid <https://github.com/KaiyangZhou/deep-person-reid>`_. Installation instructions, a feature overview and a first training example are in the `README <https://github.com/ChrsPi/pi-torchreid#readme>`_.

These pages can be built locally from the repository root with

.. code-block:: shell

    uv run --with-requirements docs/requirements.txt sphinx-build docs docs/_build/html


.. toctree::
    :hidden:

    user_guide
    datasets
    evaluation

.. toctree::
    :caption: Package Reference
    :hidden:

    pkg/data
    pkg/engine
    pkg/losses
    pkg/metrics
    pkg/models
    pkg/optim
    pkg/utils

.. toctree::
    :caption: Resources
    :hidden:

    AWESOME_REID.md
    MODEL_ZOO.md


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
