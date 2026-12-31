Quick Start
===========

Command line
------------

An entity linking system is set up in three steps: train a retriever, build its index,
and train a reranker over its candidates. BM25 and Prior are not trained, and go
straight to building the index.

.. code-block:: sh

   # 1. Train a retriever
   entitylinkings-train-retrieval \
       --retriever_id e5bm25 \
       --train_file train.jsonl \
       --validation_file validation.jsonl \
       --dictionary_id_or_path dictionary.jsonl \
       --output_dir save_model/ \
       --num_hard_negatives 4 \
       --retriever_config e5bm25.yaml \
       --training_config training_args.yaml

   # 2. Build its index
   entitylinkings-build-index \
       --retriever_id e5bm25 \
       --retriever_model_name_or_path save_model/ \
       --dictionary_id_or_path dictionary.jsonl \
       --output_dir e5bm25_index/

   # 3. Train a reranker over its candidates
   entitylinkings-train-reranker \
       --reranker_id fevry \
       --reranker_model_name_or_path google-bert/bert-base-uncased \
       --retriever_id e5bm25 \
       --retriever_model_name_or_path save_model/ \
       --retriever_index_dir e5bm25_index/ \
       --dictionary_id_or_path dictionary.jsonl \
       --train_file train.jsonl \
       --validation_file validation.jsonl \
       --num_candidates 30 \
       --output_dir save_fevry/ \
       --training_config training_args.yaml

Then evaluate them:

.. code-block:: sh

   entitylinkings-eval-retrieval \
       --retriever_id e5bm25 \
       --retriever_model_name_or_path save_model/ \
       --retriever_index_dir e5bm25_index/ \
       --dictionary_id_or_path dictionary.jsonl \
       --test_file test.jsonl \
       --output_dir result/

   entitylinkings-eval-reranker \
       --reranker_id fevry \
       --reranker_model_name_or_path save_fevry/ \
       --retriever_id e5bm25 \
       --retriever_model_name_or_path save_model/ \
       --retriever_index_dir e5bm25_index/ \
       --dictionary_id_or_path dictionary.jsonl \
       --test_file test.jsonl \
       --output_dir result/

The YAML files are generated with their default values by ``entitylinkings-gen-config``
(see :doc:`configuration`). Every option of every command is in :doc:`cli`.

To log to W&B, set ``report_to: wandb`` in ``training_args.yaml`` for training, and pass
``--wandb`` for evaluation. Either way, the run is configured with W&B's environment
variables, such as ``WANDB_PROJECT`` and ``WANDB_NAME``.

Python
------

This links a mention with ChatEL over the candidates of Prior, with the ZELDA dictionary.

.. code-block:: python

   from entity_linkings import ELPipeline, get_rerankers, get_retrievers, load_dictionary

   # The dictionary, by its id or from a local file
   dictionary = load_dictionary("zelda")

   # The retriever
   retriever_cls = get_retrievers("prior")
   retriever = retriever_cls(
       dictionary,
       config=retriever_cls.Config(model_name_or_path="mention_counter.json"),
   )

   # The reranker (optional), which reranks the candidates of the retriever
   reranker_cls = get_rerankers("chatel")
   reranker = reranker_cls(
       retriever,
       config=reranker_cls.Config(model_name_or_path="gpt-4o", token="<API_KEY>"),
   )

   # The pipeline, with the reranker, or with the retriever alone
   pipeline = ELPipeline(reranker)

   predictions = pipeline.predict("NAIST is in Ikoma.", spans=[(0, 5)])
   print(predictions[0].start, predictions[0].end, predictions[0].id)
   print(dictionary(predictions[0].id)["name"])

Without ``spans``, ``predict`` finds the mentions with spaCy. The ids that
:func:`~entity_linkings.get_retrievers` and :func:`~entity_linkings.get_rerankers` take
are listed by :func:`~entity_linkings.get_retriever_ids` and
:func:`~entity_linkings.get_reranker_ids`, and the models are described in :doc:`models`.

A trained model is loaded with its ``from_pretrained``:

.. code-block:: python

   retriever = get_retrievers("e5bm25").from_pretrained("save_model/", dictionary)
   reranker = get_rerankers("fevry").from_pretrained("save_fevry/", retriever)
