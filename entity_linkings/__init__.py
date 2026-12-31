import os
from typing import Optional

import datasets

from .candidate_reranker import RERANKER_ID2CLS, RerankerBase
from .candidate_retriever import RETRIEVER_ID2CLS, RetrieverBase
from .data_utils import EntityDictionary
from .pipeline import ELPipeline


def get_retriever_ids() -> list[str]:
    '''The ids of the retrievers, for get_retrievers: the class names in lower case.

    Returns:
        ``["bm25", "prior", "textembedding", "e5bm25", "dualencoder"]``.
    '''
    ids = list(RETRIEVER_ID2CLS.keys())
    return ids


def get_reranker_ids() -> list[str]:
    '''The ids of the rerankers, for get_rerankers: the class names in lower case.

    Returns:
        ``["crossencoder", "chatel", "fevry", "extend", "fusioned"]``.
    '''
    ids = list(RERANKER_ID2CLS.keys())
    return ids


def get_model_ids() -> list[str]:
    '''The ids of the retrievers, then of the rerankers.'''
    ids = list(RETRIEVER_ID2CLS.keys()) + list(RERANKER_ID2CLS.keys())
    return ids


def load_dictionary(
        dictionary_name_or_path: str,
        nil_id: str = "-1",
        nil_name: str = "[NIL]",
        nil_description: str = "[NIL] is an entity that does not exist in this dictionary.",
        default_description: str = """{name} is an entity in this dictionary.""",
        cache_dir: Optional[str|os.PathLike] = None,
    ) -> EntityDictionary:
    '''Load an entity dictionary, from a JSON Lines file or the Hub.

    Each line of the file is an entity, with an ``id``, a ``name`` and a ``description``.
    The NIL entity is added to the end, to link the mentions of entities missing from it.

    Args:
        dictionary_name_or_path: A JSON Lines file, or the id of a public dictionary such
            as ``"zelda"``, which is loaded from the ``naist-nlp`` organization on the Hub.
        nil_id: The id of the NIL entity. A gold label missing from the dictionary
            resolves to it as well.
        nil_name: The name of the NIL entity.
        nil_description: The description of the NIL entity.
        default_description: The description of an entity that has none, formatted with
            its ``name``.
        cache_dir: Where the datasets library caches what it downloads and processes.

    Returns:
        The dictionary.
    '''
    if os.path.isfile(dictionary_name_or_path):
        dictionary = datasets.load_dataset("json", data_files=dictionary_name_or_path, cache_dir=cache_dir, split="train")
    else:
        if not dictionary_name_or_path.startswith("naist-nlp/"):
            dictionary_name_or_path = f"naist-nlp/{dictionary_name_or_path}"
        dictionary = datasets.load_dataset(dictionary_name_or_path, 'dictionary', split='kb', cache_dir=cache_dir)

    return EntityDictionary(
        dictionary=dictionary,
        nil_id=nil_id,
        nil_name=nil_name,
        nil_description=nil_description,
        default_description=default_description,
        cache_dir=cache_dir,
    )


def get_retrievers(name: str) -> type[RetrieverBase]:
    '''The retriever class with the id name.

    Args:
        name: One of get_retriever_ids(), e.g. ``"e5bm25"``.

    Returns:
        The class, to be built with a dictionary and a ``Config``, or loaded with
        ``from_pretrained``.

    Raises:
        ValueError: If no retriever has the id.
    '''
    if name not in get_retriever_ids():
        raise ValueError(f"The id should be one of {get_retriever_ids()}.")
    return RETRIEVER_ID2CLS[name]


def get_rerankers(name: str) -> type[RerankerBase]:
    '''The reranker class with the id name.

    Args:
        name: One of get_reranker_ids(), e.g. ``"fevry"``.

    Returns:
        The class, to be built with a retriever and a ``Config``, or loaded with
        ``from_pretrained``.

    Raises:
        ValueError: If no reranker has the id.
    '''
    if name not in get_reranker_ids():
        raise ValueError(f"The id should be one of {get_reranker_ids()}.")
    return RERANKER_ID2CLS[name]


__all__ = [
    "get_retriever_ids",
    "get_reranker_ids",
    "get_model_ids",
    "load_dictionary",
    "get_retrievers",
    "get_rerankers",
    "EntityDictionary",
    "RetrieverBase",
    "RerankerBase",
    "ELPipeline",
]
