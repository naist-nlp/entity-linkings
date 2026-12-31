import json
import math
import os
from dataclasses import dataclass
from logging import getLogger
from typing import Literal, Optional, Union

import bm25s
import numpy as np
from bm25s.hf import BM25HF
from bm25s.tokenization import Tokenized
from tqdm.auto import tqdm

from entity_linkings.data_utils import EntityDictionary

from ..base import IndexerBase

logger = getLogger(__name__)


def name_and_description(entity: dict) -> str:
    '''The text an entity is indexed as with query_type_for_candidate "description".

    Its name alone if it has no description. The default description the models encode
    such an entity with would only add the same words to every one of them, which BM25
    would match.
    '''
    return f"{entity['name']}: {entity['description']}" if entity.get("description") else entity["name"]


def description_or_name(entity: dict) -> str:
    '''The text searched with for a gold entity with query_type_for_candidate "description".'''
    return entity["description"] if entity.get("description") else entity["name"]


class BM25Indexer(IndexerBase):
    '''
    BM25 retriever using bm25s (https://github.com/xhluca/bm25s)
    '''

    @dataclass
    class Config(IndexerBase.Config):
        '''How the BM25 index is built and searched.

        Attributes:
            n_threads: Threads bm25s indexes and searches with, -1 for all of them.
            search_batch_size: Queries searched at a time.
        '''
        n_threads: int = -1
        search_batch_size: int = 1024

    config: Config

    def __init__(
            self,
            dictionary: EntityDictionary,
            language: str = "en",
            subword_tokenizer: Optional[str] = None,
            query_type_for_candidate: Literal['mention', 'description'] = 'mention',
            config: Optional[Config] = None,
        ) -> None:
        super().__init__(dictionary, config)
        if subword_tokenizer is not None:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(subword_tokenizer)
            self.tokenize_func = self.subword_tokenize
        else:
            if language == "en":
                self.tokenize_func = self.whitespace_tokenize
            else:
                raise NotImplementedError(f"Language {language} is not supported yet.")
        self.n_threads = self.config.n_threads
        self.query_type_for_candidate = query_type_for_candidate
        self.batch_size = self.config.search_batch_size

    def whitespace_tokenize(self, texts: Union[str, list[str]]) -> Tokenized:
        def _tokenize(text: list[str]) -> list[str]:
            return [token for token in text]
        corpus_token = bm25s.tokenize(texts, token_pattern=r"(?u)\b[\w#]+\b", stopwords=[], stemmer=_tokenize)
        return corpus_token

    def subword_tokenize(self, texts: Union[str, list[str]]) -> Tokenized:
        corpus_ids = []
        tokens_to_idx: dict[str, int] = {}
        for text in texts:
            tokens = self.tokenizer.tokenize(text, add_special_tokens=False)
            doc_ids = []
            for token in tokens:
                if token not in tokens_to_idx:
                    tokens_to_idx[token] = len(tokens_to_idx)
                token_id = tokens_to_idx[token]
                doc_ids.append(token_id)
            corpus_ids.append(doc_ids)
        return Tokenized(ids=corpus_ids, vocab=tokens_to_idx)

    def _initialize(self) -> None:
        self.index = BM25HF()
        self.meta_ids_to_keys: dict[int, str] = {}

    def build_index(self, index_path: str | None = None) -> None:
        if index_path is not None and os.path.exists(os.path.join(index_path, "meta_bm25.json")):
            self.load(index_path)
        else:
            if index_path is None:
                logger.warning("Index path is not provided. The index will not be saved after building. Consider providing an index path to save the built index for future use.")
            self._initialize()
            descriptions = []
            for i, entity in enumerate(self.dictionary):
                self.meta_ids_to_keys[i] = entity["id"]
                if self.query_type_for_candidate == 'mention':
                    descriptions.append(entity['name'])
                else:
                    descriptions.append(name_and_description(entity))
            corpus_tokens = self.tokenize_func(descriptions)
            self.index.index(corpus_tokens)

    def search_knn(
            self,
            query: str|list[str],
            top_k: int,
            ignore_ids: Optional[list[str]|list[list[str]]] = None,
            batch_size: Optional[int] = None
        ) -> tuple[np.ndarray, list[list[str]]]:
        if top_k <= 0:
            raise RuntimeError("K is zero or under zero.")

        queries = [query] if isinstance(query, str) else query
        batch_size = batch_size if batch_size is not None else self.batch_size
        if not queries:
            return np.zeros((0, 0)), []

        unwanted = self.normalize_ignore_ids(ignore_ids, len(queries))
        additional_top_k = max((len(ids) for ids in unwanted), default=0)

        # The ignored ids are dropped after retrieval, so that many hits are fetched on
        # top of the K that are wanted. bm25s rejects a K larger than the corpus, so cap
        # K by what is left once the ignored ids are taken out, and never ask the index
        # for more rows than it holds.
        index_size = len(self.meta_ids_to_keys)
        selectable = max(index_size - additional_top_k, 0)
        if top_k > selectable:
            logger.warning(f"K is over the number of selectable entities. K is modified to {selectable}.")
            top_k = selectable
        fetch_k = min(top_k + additional_top_k, index_size)
        if fetch_k == 0:
            return np.zeros((len(queries), 0)), [[] for _ in queries]

        kept_scores, indices_keys = [], []
        pbar = tqdm(
            total=math.ceil(len(queries) / batch_size),
            desc='Search',
            disable=len(queries) <= batch_size
        )
        for offset in range(0, len(queries), batch_size):
            pbar.update()
            query_tokens = self.tokenize_func(queries[offset:offset + batch_size])
            results, scores = self.index.retrieve(
                query_tokens, k=fetch_k, n_threads=self.n_threads
            )
            # Each row is cut back to top_k, so the scores have to be cut the same way
            # or they stop lining up with the ids they belong to.
            for i in range(results.shape[0]):
                row_scores, candidate_ids = [], []
                for rank, idx in enumerate(results[i].tolist()):
                    key = self.meta_ids_to_keys[idx]
                    if key in unwanted[i + offset]:
                        continue
                    candidate_ids.append(key)
                    row_scores.append(scores[i][rank])
                    if len(candidate_ids) == top_k:
                        break
                indices_keys.append(candidate_ids)
                kept_scores.append(row_scores)
        pbar.close()
        return np.array(kept_scores), indices_keys

    def save_index(self, index_path: str, ensure_ascii: bool = False) -> None:
        logger.info("Serializing index to %s", index_path)
        self.index.save(index_path)
        meta_file = os.path.join(index_path, "meta_bm25.json")
        json.dump(self.meta_ids_to_keys, open(meta_file, 'w'), ensure_ascii=ensure_ascii)

    def load(self, index_path: str) -> None:
        self._initialize()
        logger.info("Deserializing index from %s", index_path)
        self.index = BM25HF.load(index_path, load_corpus=True)
        meta_file = os.path.join(index_path, "meta_bm25.json")
        self.meta_ids_to_keys.update({int(k): v for k, v in json.load(open(meta_file)).items()})
        logger.info(
            "Loaded index of type %s and size %d", type(self.index), len(self.meta_ids_to_keys)
        )

    def __len__(self) -> int:
        return len(self.meta_ids_to_keys)
