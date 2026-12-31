Sharing Models on the Hugging Face Hub
======================================

A trained retriever or reranker is uploaded with ``push_to_hub``. It uploads what
``save_pretrained`` writes: the weights, the tokenizer and ``retriever_config.json``
(``reranker_config.json`` for a reranker). Log in with ``hf auth login``, or set
``HF_TOKEN``, beforehand.

.. code-block:: python

   from entity_linkings import get_retrievers, load_dictionary

   dictionary = load_dictionary("dictionary.jsonl")
   retriever_cls = get_retrievers("e5bm25")
   retriever = retriever_cls.from_pretrained("save_model/", dictionary)
   retriever.push_to_hub("your-name/e5bm25-custom", private=True)

The repository id can then be given wherever the directory of a trained model can:
``--retriever_model_name_or_path`` and ``--reranker_model_name_or_path`` of every command,
``from_pretrained``, and ``Config(model_name_or_path=...)``. The model is downloaded and
used as a local directory would be: the commands and ``from_pretrained`` load it with its
saved config, and training from it starts from its weights and keeps that config but for
the values a ``--retriever_config`` (or ``--reranker_config``) sets.
``Config(model_name_or_path=...)`` takes its weights with the values of that ``Config``.

.. code-block:: sh

   entitylinkings-eval-retrieval \
       --retriever_id e5bm25 \
       --retriever_model_name_or_path your-name/e5bm25-custom \
       --dictionary_id_or_path dictionary.jsonl \
       --test_file test.jsonl \
       --output_dir result/

* The dictionary is not uploaded. Pass the one the model was trained with when loading
  it. FEVRY holds a weight for each entity, so it refuses a dictionary with a different
  number of entities.
* The index is not uploaded either. Build it with ``entitylinkings-build-index``.
* BM25, Prior and ChatEL have no weights to save, so they cannot be pushed.
* A private repository is loaded with the same login or ``HF_TOKEN``.

A repository id that holds no ``retriever_config.json`` (or ``reranker_config.json``) is a
base model, such as ``intfloat/e5-base``, and is passed to Hugging Face as it is.
