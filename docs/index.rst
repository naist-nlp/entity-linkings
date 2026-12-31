entity-linkings
===============

*entity-linkings* is a unified library for entity linking. It links the mentions of a
text to the entities of a dictionary in two steps: a **candidate retriever** finds the
entities a mention may be, and a **candidate reranker** picks one of them.

Every model can be trained, evaluated and run from the command line, or from Python,
and a trained one can be shared on the Hugging Face Hub.

.. note::

   This documentation was written with the help of generative AI. If you find anything
   that may be wrong or unclear, please let us know on
   `GitHub Issues <https://github.com/YuSawan/entity-linkings/issues>`_.

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   installation
   quickstart
   configuration
   training
   hub
   data

.. toctree::
   :maxdepth: 2
   :caption: Reference

   models
   cli
   api
