import abc
import logging
from dataclasses import dataclass, fields
from typing import Any, ClassVar, Optional, cast

import numpy as np
from datasets import Dataset
from transformers.trainer_utils import TrainOutput

from entity_linkings.data_utils import EntityDictionary
from entity_linkings.trainer import TrainingArguments
from entity_linkings.utils import BaseSystemOutput, SavedModelMixin

logger = logging.getLogger(__name__)

# Written next to the weights of a trained retriever, so that evaluating it or building
# its index does not depend on the YAML it was trained with staying unchanged.
CONFIG_NAME = "retriever_config.json"


class IndexerBase(abc.ABC):
    @dataclass
    class Config:
        '''How the index is built and searched.

        None of it changes what the model has learned, so it is not saved with a trained
        retriever, and the same model can be indexed one way on one machine and another
        way on the next. Each indexer extends it with the settings it has.

        Attributes:
            search_batch_size: Queries per search in retrieve_candidates when the caller
                passes no batch_size.
        '''
        search_batch_size: int = 32

        def to_dict(self) -> dict[str, Any]:
            return self.__dict__

    def __init__(self, dictionary: EntityDictionary, config: Optional[Config] = None) -> None:
        self.config = config if config is not None else self.Config()
        self.dictionary = dictionary
        self.entity_ids = self.dictionary.get_entity_ids()
        self.num_entities = len(self.dictionary)

    def _initialize(self) -> None:
        raise NotImplementedError

    def build_index(self, index_path: str | None = None) -> None:
        raise NotImplementedError

    def save_index(self, index_path: str, ensure_ascii: bool = False) -> None:
        raise NotImplementedError

    def load(self, index_path: str) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def search_knn(self, query: str|list[str], top_k: int, ignore_ids: Optional[list[str]|list[list[str]]] = None) -> tuple[np.ndarray, list[list[str]]]:
        raise NotImplementedError

    @staticmethod
    def normalize_ignore_ids(
            ignore_ids: Optional[list[str]|list[list[str]]],
            num_queries: int
        ) -> list[set[str]]:
        '''Turn either accepted shape into one set of ids per query.

        A flat list means the same ids are unwanted for every query. Indexing it by the
        query position instead, as the callers used to, picks out a single string and
        then tests the candidate against it as a substring.
        '''
        if not ignore_ids:
            return [set() for _ in range(num_queries)]
        if isinstance(ignore_ids[0], list):
            per_query = cast(list[list[str]], ignore_ids)
            if len(per_query) != num_queries:
                raise ValueError(
                    f"ignore_ids holds {len(per_query)} lists for {num_queries} queries; "
                    "pass one list per query, or a single flat list to apply to them all."
                )
            return [set(ids) for ids in per_query]
        shared = set(cast(list[str], ignore_ids))
        return [shared for _ in range(num_queries)]


class RetrieverBase(SavedModelMixin, abc.ABC):
    '''The base class of the retrievers, which search the dictionary for the candidates of a mention.

    A retriever is made with a dictionary and its ``Config``, or loaded with
    from_pretrained. Its index of the dictionary is built when it is first needed, or
    loaded from ``index_path``.

    Args:
        dictionary: The entities to retrieve.
        config: What the model is and is trained to do. Saved with a trained retriever.
        index_path: The directory of an index saved by its indexer (see
            ``entitylinkings-build-index``), to load rather than build.
        indexer_config: How the index is built and searched, an ``IndexerConfig``. Not
            saved with the retriever.
        attn_implementation: Attention implementation the encoders are loaded with, e.g.
            ``"kernels-community/flash-attn2"``. Not saved with the retriever.
    '''
    @dataclass
    class Config:
        '''What the model is and is trained to do. Saved with it by save_pretrained.

        Attributes:
            model_name_or_path: The model: a base model to train from, a trained
                retriever's directory, or its repository on the Hub.
        '''
        model_name_or_path: Optional[str] = None

        def to_dict(self) -> dict[str, Any]:
            return self.__dict__

    CONFIG_NAME = CONFIG_NAME
    CONFIG_KIND = "retriever"
    CONFIG_OPTION = "--retriever_config"

    # The config of the indexer the retriever builds (see create_indexer)
    IndexerConfig: ClassVar[type[IndexerBase.Config]] = IndexerBase.Config

    def __init__(
            self,
            dictionary: EntityDictionary,
            config: Optional[Config] = None,
            index_path: Optional[str] = None,
            indexer_config: Optional[IndexerBase.Config] = None,
            attn_implementation: Optional[str] = None,
        ) -> None:
        '''
        index_path is part of the signature the CLIs call through get_retrievers, which
        hands back a type[RetrieverBase]. Each subclass decides what to do with it.

        attn_implementation can be "flash_attention_2" (needs flash-attn) or
        "kernels-community/flash-attn2" (needs kernels), and both need fp16 or bf16 on a
        GPU. None leaves it to transformers (SDPA). Which ones work depends on the
        machine, so it is not saved with the model. Retrievers with no encoder ignore it.
        '''
        self.dictionary = dictionary
        self.config = self.with_local_model(config if config is not None else self.Config())
        self.indexer_config = indexer_config if indexer_config is not None else self.IndexerConfig()
        self.attn_implementation = attn_implementation

    @classmethod
    def make_indexer_config(cls, values: Optional[dict[str, Any]] = None) -> IndexerBase.Config:
        '''IndexerConfig from the indexer config shared by every retriever.

        Args:
            values: The fields of the indexer config, as under the ``indexer:`` key of
                ``indexer.yaml``.

        Raises:
            TypeError: If no indexer has one of the fields.

        The shared config may hold settings of other indexers (index_batch_size given to
        BM25, say), which are skipped. A key that no indexer has is an error, as it is
        most likely misspelt.
        '''
        values = values or {}
        unknown = sorted(set(values) - all_indexer_fields())
        if unknown:
            raise TypeError(f"No indexer has {unknown}. The indexer config takes {sorted(all_indexer_fields())}.")
        names = {f.name for f in fields(cls.IndexerConfig)}
        return cls.IndexerConfig(**{k: v for k, v in values.items() if k in names})

    @classmethod
    def from_pretrained(
            cls,
            model_name_or_path: str,
            dictionary: EntityDictionary,
            index_path: Optional[str] = None,
            indexer_config: Optional[IndexerBase.Config] = None,
            attn_implementation: Optional[str] = None,
        ) -> "RetrieverBase":
        '''The retriever saved by save_pretrained or push_to_hub, with the config saved with it.

        Args:
            model_name_or_path: Its directory, or its repository on the Hub.
            dictionary: The entities to retrieve: the dictionary it was trained with, or
                another one for a retriever that encodes the entities' text.
            index_path: The directory of an index saved by its indexer, to load rather
                than build.
            indexer_config: How the index is built and searched.
            attn_implementation: Attention implementation the encoders are loaded with.

        Returns:
            The retriever.
        '''
        return cls(
            dictionary,
            config=cls.load_config(model_name_or_path),
            index_path=index_path,
            indexer_config=indexer_config,
            attn_implementation=attn_implementation,
        )

    def save_pretrained(self, save_directory: str) -> None:
        '''Save what from_pretrained needs to load this retriever back: its weights and its model config.

        Retrievers with no weights (BM25, Prior) have nothing to save. Prior also reads its
        mention counts from model_name_or_path, which from_pretrained would point here.
        '''
        raise NotImplementedError(f"{type(self).__name__} cannot be saved with save_pretrained.")

    def create_indexer(self, index_path: str | None = None) -> IndexerBase:
        '''The index of the dictionary, loaded from index_path, or built if it is None.'''
        raise NotImplementedError

    def train(self, train_dataset: Dataset, eval_dataset: Optional[Dataset] = None, num_hard_negatives: int = 0, training_args: Optional[TrainingArguments] = None) -> TrainOutput:
        '''Train the retriever, and save it with its config to ``training_args.output_dir``.

        Args:
            train_dataset: The mentions to train on, in the format of a custom dataset.
            eval_dataset: The mentions to validate on.
            num_hard_negatives: Hard negatives per mention, searched for in the index
                before training (built from the model trained from, unless it was loaded).
                0 uses the in-batch negatives only.
            training_args: The training arguments.

        Returns:
            What the Trainer returns.

        Raises:
            NotImplementedError: For a retriever that is not trained (BM25, Prior).
        '''
        raise NotImplementedError

    def evaluate(self, dataset: Dataset, **args: int) -> dict[str, float]:
        '''How well the gold entities of the mentions of dataset are retrieved from the whole dictionary.

        Args:
            dataset: The mentions, in the format of a custom dataset.
            batch_size: Mentions per search.

        Returns:
            ``recall@1``, ``recall@10``, ``recall@50``, ``recall@100`` and ``mrr@100``.
        '''
        raise NotImplementedError

    def predict(self, sentence: str, spans: Optional[list[tuple[int, int]]] = None, top_k: int = 5) -> list[list[BaseSystemOutput]]:
        '''The candidates of the mentions of sentence.

        Args:
            sentence: The text.
            spans: The mentions, as (start, end) character offsets.
            top_k: Candidates per mention.

        Returns:
            The top_k candidates of each mention, in the order of spans, the best first.
        '''
        raise NotImplementedError

    def retrieve_candidates(self, dataset: Dataset, top_k: int = 5, only_negative: bool = False, batch_size: Optional[int] = None, **args: int) -> list[list[str]]:
        '''The ids of the candidates of each mention of dataset, as a reranker is trained and evaluated with.

        Args:
            dataset: The mentions, in the format of a custom dataset.
            top_k: Candidates per mention.
            only_negative: Leave the gold entities out, as hard negatives.
            batch_size: Mentions per search. ``search_batch_size`` of the indexer config
                if None.

        Returns:
            The ids, the best first, one list per mention in the order of the dataset.
        '''
        raise NotImplementedError


def all_indexer_fields() -> frozenset[str]:
    '''The fields of every indexer's Config, which together make up the shared indexer config.'''
    found: set[str] = set()
    pending: list[type[IndexerBase.Config]] = [IndexerBase.Config]
    while pending:
        config_cls = pending.pop()
        found |= {f.name for f in fields(config_cls)}
        pending.extend(config_cls.__subclasses__())
    return frozenset(found)
