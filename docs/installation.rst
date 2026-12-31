Installation
============

From PyPI:

.. code-block:: sh

   pip install entity-linkings

From the source:

.. code-block:: sh

   git clone git@github.com:naist-nlp/entity-linkings.git
   cd entity-linkings
   pip install .    # or: uv sync

The pipeline, which finds the mentions of a text with spaCy, needs its English model:

.. code-block:: sh

   python -m spacy download en_core_web_sm

FlashAttention through the ``kernels`` package (see ``--attn_implementation``) is in the
``flash`` dependency group:

.. code-block:: sh

   uv sync --group flash
