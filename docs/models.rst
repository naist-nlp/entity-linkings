Models
======

The id of each model is what ``--retriever_id`` and ``--reranker_id`` take, and what
:func:`~entity_linkings.get_retrievers` and :func:`~entity_linkings.get_rerankers` look it
up by. The fields of its ``Config`` are those of its YAML file (see :doc:`configuration`).
How to train, evaluate and run them is in :class:`~entity_linkings.RetrieverBase` and
:class:`~entity_linkings.RerankerBase`.

Candidate retrievers
--------------------

.. list-table::
   :header-rows: 1

   * - id
     - Model
     - Trained
   * - ``bm25``
     - :class:`~entity_linkings.candidate_retriever.bm25.bm25.BM25`
     -
   * - ``prior``
     - :class:`~entity_linkings.candidate_retriever.prior.prior.PRIOR`
     -
   * - ``dualencoder``
     - :class:`~entity_linkings.candidate_retriever.dualencoder.dualencoder.DUALENCODER`
       (`Wu et al., 2020 <https://aclanthology.org/2020.emnlp-main.519/>`__)
     - Yes
   * - ``textembedding``
     - :class:`~entity_linkings.candidate_retriever.textembedding.textembedding.TEXTEMBEDDING`
     - Yes
   * - ``e5bm25``
     - :class:`~entity_linkings.candidate_retriever.e5bm25.e5bm25.E5BM25`
       (`Nakatani et al., 2025 <https://aclanthology.org/2025.coling-main.486/>`__)
     - Yes

.. autoclass:: entity_linkings.candidate_retriever.bm25.bm25.BM25
   :no-members:

   .. autoclass:: entity_linkings.candidate_retriever.bm25.bm25.BM25.Config
      :no-members:

.. autoclass:: entity_linkings.candidate_retriever.prior.prior.PRIOR
   :no-members:

.. autoclass:: entity_linkings.candidate_retriever.dualencoder.dualencoder.DUALENCODER
   :no-members:

   .. autoclass:: entity_linkings.candidate_retriever.dualencoder.dualencoder.DUALENCODER.Config
      :no-members:

.. autoclass:: entity_linkings.candidate_retriever.textembedding.textembedding.TEXTEMBEDDING
   :no-members:

   .. autoclass:: entity_linkings.candidate_retriever.textembedding.textembedding.TEXTEMBEDDING.Config
      :no-members:

.. autoclass:: entity_linkings.candidate_retriever.e5bm25.e5bm25.E5BM25
   :no-members:

   .. autoclass:: entity_linkings.candidate_retriever.e5bm25.e5bm25.E5BM25.Config
      :no-members:

Indexers
~~~~~~~~

The fields of ``indexer.yaml``, which each retriever takes those of its indexer from.

.. autoclass:: entity_linkings.candidate_retriever.base.IndexerBase.Config
   :no-members:

.. autoclass:: entity_linkings.candidate_retriever.bm25.indexer.BM25Indexer.Config
   :no-members:

.. autoclass:: entity_linkings.candidate_retriever.dualencoder.indexer.FaissIndexer.Config
   :no-members:

Candidate rerankers
-------------------

.. list-table::
   :header-rows: 1

   * - id
     - Model
     - Trained
   * - ``crossencoder``
     - :class:`~entity_linkings.candidate_reranker.crossencoder.crossencoder.CROSSENCODER`
       (`Wu et al., 2020 <https://aclanthology.org/2020.emnlp-main.519/>`__)
     - Yes
   * - ``fevry``
     - :class:`~entity_linkings.candidate_reranker.fevry.fevry.FEVRY`
       (`Févry et al., 2020 <https://arxiv.org/abs/2005.14253>`__)
     - Yes
   * - ``extend``
     - :class:`~entity_linkings.candidate_reranker.extend.extend.EXTEND`
       (`Barba et al., 2022 <https://aclanthology.org/2022.acl-long.177>`__)
     - Yes
   * - ``fusioned``
     - :class:`~entity_linkings.candidate_reranker.fusioned.fusioned.FUSIONED`
       (`Wang et al., 2024 <https://aclanthology.org/2024.naacl-long.363>`__)
     - Yes
   * - ``chatel``
     - :class:`~entity_linkings.candidate_reranker.chatel.chatel.CHATEL`
       (`Ding et al., 2024 <https://aclanthology.org/2024.lrec-main.275>`__)
     -

.. autoclass:: entity_linkings.candidate_reranker.crossencoder.crossencoder.CROSSENCODER
   :no-members:

   .. autoclass:: entity_linkings.candidate_reranker.crossencoder.crossencoder.CROSSENCODER.Config
      :no-members:

.. autoclass:: entity_linkings.candidate_reranker.fevry.fevry.FEVRY
   :no-members:

   .. autoclass:: entity_linkings.candidate_reranker.fevry.fevry.FEVRY.Config
      :no-members:

.. autoclass:: entity_linkings.candidate_reranker.extend.extend.EXTEND
   :no-members:

   .. autoclass:: entity_linkings.candidate_reranker.extend.extend.EXTEND.Config
      :no-members:

.. autoclass:: entity_linkings.candidate_reranker.fusioned.fusioned.FUSIONED
   :no-members:

   .. autoclass:: entity_linkings.candidate_reranker.fusioned.fusioned.FUSIONED.Config
      :no-members:

.. autoclass:: entity_linkings.candidate_reranker.chatel.chatel.CHATEL
   :no-members:

   .. autoclass:: entity_linkings.candidate_reranker.chatel.chatel.CHATEL.Config
      :no-members:
