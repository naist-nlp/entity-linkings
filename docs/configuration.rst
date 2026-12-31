Configuration
=============

A model is set up from a few files, which ``entitylinkings-gen-config`` writes with
their default values:

.. code-block:: sh

   entitylinkings-gen-config --output_dir configs/

It writes one file per model (e.g. ``e5bm25.yaml``), ``indexer.yaml`` and
``training_args.yaml``.

The model config
----------------

``--retriever_config`` (or ``--reranker_config``) sets what the model is and is trained
to do: its tokens, prefixes, lengths, pooling, loss and so on. The fields of each model
are in :doc:`models`. They sit under the id of the model:

.. code-block:: yaml

   e5bm25:
     model_name_or_path: intfloat/e5-base
     max_context_length: 128
     temperature: 0.05

Training saves the config with the model, as ``retriever_config.json``
(``reranker_config.json`` for a reranker). A trained model is then loaded with it:

* Evaluating, indexing or running it takes no ``--retriever_config``. Passing one is an
  error, as its values could differ from those the model was trained with.
* Training from it keeps that config too, and a ``--retriever_config`` given then changes
  only the values it sets.
* To change its config without training, edit ``retriever_config.json``.

Models that are not trained here (BM25, Prior, a base model on the Hub such as
``intfloat/e5-base``) are configured from ``--retriever_config``, or the defaults.

The indexer config
------------------

``--indexer_config`` (``indexer.yaml``) sets how the index is built and searched: batch
sizes, HNSW and ``fp16``. It does not change what the model has learned, so it is not
saved with it, and the same model can be indexed one way on one machine and another way
on the next. It is one file under an ``indexer:`` key, shared by all retrievers, each of
which takes the fields its indexer has (see
:class:`~entity_linkings.candidate_retriever.bm25.indexer.BM25Indexer.Config` and
:class:`~entity_linkings.candidate_retriever.dualencoder.indexer.FaissIndexer.Config`).
Any command can take it.

The training arguments
----------------------

``--training_config`` (``training_args.yaml``) holds the training arguments under a
``training_arguments:`` key. They are the same whatever the model. Any field of Hugging
Face's ``TrainingArguments`` can be set there, e.g. ``fp16``, ``bf16`` or
``gradient_checkpointing``, beyond those the file is generated with (see
:class:`~entity_linkings.trainer.TrainingArguments`). The epochs, the batch sizes and the
output directory are set with the options of the training commands.

The attention implementation
----------------------------

``--attn_implementation`` (e.g. ``kernels-community/flash-attn2``) sets the attention the
encoders are loaded with. Which ones work depends on the machine, so it is not saved
either.
