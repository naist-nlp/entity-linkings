Python API
==========

Loading models and dictionaries
-------------------------------

.. autofunction:: entity_linkings.get_retrievers

.. autofunction:: entity_linkings.get_rerankers

.. autofunction:: entity_linkings.get_retriever_ids

.. autofunction:: entity_linkings.get_reranker_ids

.. autofunction:: entity_linkings.get_model_ids

.. autofunction:: entity_linkings.load_dictionary

.. autoclass:: entity_linkings.EntityDictionary
   :members: __call__, get_label_id, get_from_title, get_entity_ids, get_entity_names, get_entity_descriptions, convert_description, with_encoding

Retrievers and rerankers
------------------------

What every retriever and reranker has. The models themselves are in :doc:`models`.

.. autoclass:: entity_linkings.RetrieverBase
   :members: Config, from_pretrained, save_pretrained, push_to_hub, train, evaluate, predict, retrieve_candidates, create_indexer, make_indexer_config, load_config
   :show-inheritance:

.. autoclass:: entity_linkings.RerankerBase
   :members: Config, from_pretrained, save_pretrained, push_to_hub, train, evaluate, predict, load_config
   :show-inheritance:

.. autoclass:: entity_linkings.utils.SavedModelMixin
   :members: push_to_hub, load_config, save_config, with_local_model

Pipeline
--------

.. autoclass:: entity_linkings.ELPipeline
   :members: predict, evaluate, ner_predict

.. autoclass:: entity_linkings.utils.BaseSystemOutput
   :no-members:

Training
--------

.. autoclass:: entity_linkings.trainer.TrainingArguments
   :no-members:
   :no-show-inheritance:
