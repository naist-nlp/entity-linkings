import logging
from dataclasses import dataclass
from typing import Optional

from datasets import Dataset
from tqdm.auto import tqdm

from entity_linkings.data_utils import EntityDictionary
from entity_linkings.utils import BaseSystemOutput, calculate_recall_mrr

from ..base import IndexerBase, RetrieverBase
from .indexer import MentionPriorIndexer

logger = logging.getLogger(__name__)


class PRIOR(RetrieverBase):
    '''The entities a mention most often links to, from counts of mentions and their entities. Not trained.

    ``model_name_or_path`` of the Config is a JSON file of the counts, which maps a
    mention to the names of its entities and their counts, e.g.
    ``{"Apple": {"Apple": 12, "Apple River (Illinois)": 1}}``. The names are matched to
    the dictionary's with their spaces as underscores. A mention with no count is looked
    up lower cased without spaces, then without anything but letters and digits. The
    candidates are ranked by their counts, and filled up with entities at random.
    '''
    @dataclass
    class Config(RetrieverBase.Config): ...

    config: Config

    def __init__(
            self,
            dictionary: EntityDictionary,
            config: Optional[Config] = None,
            index_path: Optional[str] = None,
            indexer_config: Optional[IndexerBase.Config] = None,
            attn_implementation: Optional[str] = None,
        ) -> None:
        super().__init__(dictionary, config, indexer_config=indexer_config, attn_implementation=attn_implementation)
        self.indexer = self.create_indexer(index_path=index_path) if index_path is not None else None

    def create_indexer(self, index_path: str | None = None) -> MentionPriorIndexer:
        indexer = MentionPriorIndexer(dictionary=self.dictionary, mention_counter_path=self.config.model_name_or_path, config=self.indexer_config)
        indexer.build_index(index_path=index_path)
        return indexer

    def evaluate(self, dataset: Dataset, **args: int) -> dict[str, float]:
        if self.indexer is None:
            logger.warning("Indexer not found. Creating indexer with default settings. This may take some time if the index is large.")
            self.indexer = self.create_indexer(index_path=None)

        pbar = tqdm(total=(len(dataset)), desc='Evaluate')
        predictions = []
        for example in dataset:
            pbar.update()
            text = example['text']
            queries, labels = [], []
            for ent in example["entities"]:
                ent_labels = [self.dictionary(label)["id"] for label in ent['label']]
                if not ent_labels:
                    continue
                queries.append(text[ent["start"]: ent["end"]])
                labels.append(ent_labels)
            if len(queries) == 0:
                continue
            _, batch_indices = self.indexer.search_knn(queries, top_k=100)
            for i, indices in enumerate(batch_indices):
                preds = [{"id": self.dictionary(inds)["id"]} for inds in indices]
                predictions.append({"gold": labels[i], "predict": preds})
        pbar.close()
        metric = calculate_recall_mrr(predictions)
        return metric

    def predict(self, sentence: str, spans: Optional[list[tuple[int, int]]] = None, top_k: int = 5) -> list[list[BaseSystemOutput]]:
        if self.indexer is None:
            logger.warning("Indexer not found. Creating indexer with default settings. This may take some time if the index is large.")
            self.indexer = self.create_indexer(index_path=None)
        if not spans:
            raise ValueError("Spans must be provided for PRIOR prediction.")

        queries = []
        for b, e in spans:
            queries.append(sentence[b:e])
        _, indices = self.indexer.search_knn(queries, top_k=top_k)
        all_result = []
        for i, (b, e) in enumerate(spans):
            result = []
            query = queries[i]
            for _, ind in enumerate(indices[i]):
                entry = self.dictionary(ind)
                result.append(BaseSystemOutput(query=query, start=b, end=e, id=entry['id']))
            all_result.append(result)
        return all_result

    def retrieve_candidates(self, dataset: Dataset, top_k: int = 5, only_negative: bool = False, batch_size: Optional[int] = None, **args: int) -> list[list[str]]:
        if self.indexer is None:
            logger.warning("Indexer not found. Creating indexer with default settings. This may take some time if the index is large.")
            self.indexer = self.create_indexer(index_path=None)
        if batch_size is None:
            batch_size = self.indexer_config.search_batch_size

        all_candidates, queries, labels = [], [], []
        pbar = tqdm(total=(len(dataset)), desc='Retrieve candidates')
        for example in dataset:
            pbar.update()
            text = example['text']
            for ent in example["entities"]:
                # data_flatten drops mentions with no gold entity, and
                # dataset_preprocess checks that the candidates line up with it.
                if not ent['label']:
                    continue
                queries.append(text[ent["start"]: ent["end"]])
                labels.append([self.dictionary(label)["id"] for label in ent['label']])
            if len(queries) >= batch_size:
                _, batch_indices = self.indexer.search_knn(queries, top_k=top_k, ignore_ids=labels if only_negative else None)
                all_candidates.extend(batch_indices)
                queries, labels = [], []
        if len(queries) > 0:
            _, batch_indices = self.indexer.search_knn(queries, top_k=top_k, ignore_ids=labels if only_negative else None)
            all_candidates.extend(batch_indices)
        pbar.close()
        return all_candidates
