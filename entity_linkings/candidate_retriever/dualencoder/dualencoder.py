import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import torch
from datasets import Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    BatchEncoding,
    EvalPrediction,
    set_seed,
)
from transformers.trainer_utils import TrainOutput

from entity_linkings.data_utils import CollatorBase, EntityDictionary
from entity_linkings.trainer import (
    EntityLinkingTrainer,
    TrainingArguments,
    run_on_main_process,
)
from entity_linkings.utils import BaseSystemOutput, calculate_recall_mrr

from ..base import IndexerBase, RetrieverBase
from ..collator import CollatorForRetrieval, negative_flags
from .encoder import DualBERTModel
from .indexer import FaissIndexer
from .preprocessor import DualEncoderPreprocessor

logger = logging.getLogger(__name__)


def compute_metrics(p: EvalPrediction) -> dict[str, Any]:
    scores = p.predictions
    preds = scores.argmax(axis=1).ravel()
    labels = p.label_ids.ravel()
    mask = labels != -100
    preds = preds[mask]
    labels = labels[mask]

    num_corrects = (preds == labels).sum().item()
    num_golds = mask.sum().item()
    recall = num_corrects / num_golds if num_golds > 0 else float("nan")
    return {"recall": recall}


class DUALENCODER(RetrieverBase):
    '''The bi-encoder of BLINK (Wu et al., 2020): a mention encoder and an entity encoder.

    A mention is encoded in its context, marked with ``ent_start_token`` and
    ``ent_end_token``, and an entity as its name and description, joined by
    ``entity_token``. The candidates of a mention are the entities nearest to it, searched
    for in a faiss index of the dictionary, configured with ``FaissIndexer.Config``.
    '''

    @dataclass
    class Config(RetrieverBase.Config):
        '''
        Attributes:
            model_name_or_path: The base model both encoders start from, or a trained
                retriever.
            ent_start_token: The token added before the mention in its context.
            ent_end_token: The token added after the mention in its context.
            entity_token: The token between the name and the description of an entity.
            nil_token: The name the NIL entity is encoded with.
            nil_description: The description the NIL entity is encoded with.
            max_context_length: The tokens of the context of a mention, cut around it.
            max_candidate_length: The tokens of an entity.
            pooling: How a text becomes a vector: ``"first"`` (the first token),
                ``"mean"``, ``"last"``, or ``"concat"`` (the first and the last).
            distance: How near a mention is to an entity: ``"inner_product"``,
                ``"cosine"`` or ``"euclidean"``.
            temperature: The scores are divided by it in the training loss.
            context_window_chars: The characters of the text around a mention kept
                before tokenizing.
            inbatch_negatives: Compare a mention in training with the golds and the
                hard negatives of the other mentions of the batch as well. Off, it is
                compared with its own hard negatives only, which needs
                ``num_hard_negatives`` > 0.
        '''
        model_name_or_path: str = "google-bert/bert-base-uncased"
        ent_start_token: str = "[START_ENT]"
        ent_end_token: str = "[END_ENT]"
        entity_token: str = "[ENT]"
        nil_token: str = "[NIL]"
        nil_description: str = "[NIL] is an entity that does not exist in this dictionary."
        max_context_length: int = 128
        max_candidate_length: int = 50
        pooling: str = 'first'
        distance: str = 'inner_product'
        temperature: float = 1.0
        context_window_chars: int = 500
        inbatch_negatives: bool = True

    config: Config
    IndexerConfig = FaissIndexer.Config
    indexer_config: FaissIndexer.Config

    def __init__(
            self,
            dictionary: EntityDictionary,
            config: Optional[Config] = None,
            index_path: Optional[str] = None,
            indexer_config: Optional[IndexerBase.Config] = None,
            attn_implementation: Optional[str] = None,
        ) -> None:
        super().__init__(dictionary, config, indexer_config=indexer_config, attn_implementation=attn_implementation)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name_or_path)
        if os.path.exists(self.config.model_name_or_path):
            logger.info(f"Loading model from {self.config.model_name_or_path}")
            self.encoder = DualBERTModel.from_pretrained(
                self.config.model_name_or_path,
                pooling=self.config.pooling,
                distance=self.config.distance,
                temperature=self.config.temperature,
                attn_implementation=self.attn_implementation,
            )
        else:
            special_tokens = [self.config.ent_start_token, self.config.ent_end_token, self.config.entity_token, self.config.nil_token]
            self.tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
            self.encoder = DualBERTModel(
                model_name_or_path=self.config.model_name_or_path,
                pooling=self.config.pooling,
                distance=self.config.distance,
                temperature=self.config.temperature,
                attn_implementation=self.attn_implementation,
            )
            self.encoder.resize_token_embeddings(len(self.tokenizer))
        self.preprocessor = DualEncoderPreprocessor(
            self.tokenizer, self.config.ent_start_token, self.config.ent_end_token,
            self.config.entity_token, self.config.max_context_length,
            self.config.max_candidate_length, self.config.context_window_chars
        )
        self.dictionary = self.preprocessor.dictionary_preprocess(
            self.dictionary, nil_name=self.config.nil_token, nil_description=self.config.nil_description
        )
        # TODO(multi-GPU): every process loads the index here, as in TEXTEMBEDDING.__init__
        self.indexer = self.create_indexer(index_path=index_path) if index_path is not None else None

    def save_pretrained(self, save_directory: str) -> None:
        os.makedirs(save_directory, exist_ok=True)
        self.encoder.save_pretrained(save_directory)
        self.tokenizer.save_pretrained(save_directory)
        self.save_config(save_directory)

    def create_indexer(self, index_path: str | None = None) -> FaissIndexer:
        indexer = FaissIndexer(
            dictionary=self.dictionary,
            model=self.encoder,
            tokenizer=self.tokenizer,
            metric=self.config.distance,
            config=self.indexer_config,
            collator=self.create_index_collator()
        )
        indexer.build_index(index_path=index_path)
        return indexer

    def create_index_collator(self) -> CollatorBase:
        '''Collator used to encode the dictionary when building the index.'''
        return CollatorBase(self.tokenizer)

    def create_collator(self, num_hard_negatives: int = 0, **flags: bool) -> CollatorBase:
        '''Collator used during training. `flags` are the negative flags of CollatorForRetrieval.'''
        return CollatorForRetrieval(
            self.tokenizer,
            dictionary=self.dictionary,
            num_hard_negatives=num_hard_negatives,
            **flags,
        )

    def train(
            self,
            train_dataset: Dataset,
            eval_dataset: Optional[Dataset] = None,
            num_hard_negatives: int = 0,
            training_args: Optional[TrainingArguments] = None
        ) -> TrainOutput:
        if training_args is None:
            training_args = TrainingArguments()
        set_seed(training_args.seed)
        # Checked before mining, which may take long
        flags = negative_flags(self.config, num_hard_negatives)

        if num_hard_negatives > 0:
            def mine_hard_negatives() -> tuple[list[list[str]], Optional[list[list[str]]]]:
                if self.indexer is None:
                    self.indexer = self.create_indexer(index_path=None)
                train_candidates = self.retrieve_candidates(
                    train_dataset,
                    only_negative=True,
                    top_k=num_hard_negatives,
                )
                eval_candidates = None
                if eval_dataset is not None:
                    eval_candidates = self.retrieve_candidates(
                        eval_dataset,
                        only_negative=True,
                        top_k=num_hard_negatives,
                    )
                return train_candidates, eval_candidates

            # Indexing the whole dictionary and searching it is the same work on every
            # process, so under torchrun the main process does it for all of them.
            train_candidates, eval_candidates = run_on_main_process(training_args, mine_hard_negatives)

        processed_train_dataset = self.preprocessor.dataset_preprocess(train_dataset, train_candidates if num_hard_negatives > 0 else None)
        if eval_dataset is not None:
            processed_eval_dataset = self.preprocessor.dataset_preprocess(eval_dataset, eval_candidates if num_hard_negatives > 0 else None)

        trainer = EntityLinkingTrainer(
            model=self.encoder,
            args=training_args,
            data_collator=self.create_collator(num_hard_negatives, **flags),
            train_dataset=processed_train_dataset,
            eval_dataset=processed_eval_dataset if eval_dataset is not None else None,
            compute_metrics=compute_metrics
        )
        checkpoint = None
        if training_args.resume_from_checkpoint is not None:
            checkpoint = training_args.resume_from_checkpoint

        results = trainer.train(resume_from_checkpoint=checkpoint)
        trainer.log_metrics("train", results.metrics)
        # Under torchrun every process gets here; only the main one writes the files
        if training_args.output_dir is not None and trainer.is_world_process_zero():
            self.save_pretrained(training_args.output_dir)
            trainer.save_state()
            trainer.save_metrics("train", results.metrics)
        return results

    def convert_to_query(self, text: str, start: int, end: int) -> BatchEncoding:
        return self.preprocessor.process_context(text, start, end)

    def convert_to_queries(self, contexts: list[tuple[str, int, int]]) -> list[BatchEncoding]:
        '''convert_to_query of each (text, start, end), with the tokenizer called once for all.'''
        return self.preprocessor.process_contexts(contexts)

    @staticmethod
    def count_mentions(dataset: Dataset) -> int:
        '''Number of mentions with a gold entity, the ones iter_query_batches yields.'''
        num_mentions = 0
        for rows in dataset.select_columns(["entities"]).iter(batch_size=1000):
            num_mentions += sum(1 for entities in rows["entities"] for ent in entities if ent["label"])
        return num_mentions

    def iter_query_batches(self, dataset: Dataset, batch_size: int) -> Iterator[tuple[list[BatchEncoding], list[str]]]:
        '''The queries of the mentions with a gold entity and their labels, batch_size at a time.

        Each batch is built only when it is asked for. Building every query up front holds
        them all as Python objects (about 7 KB each), some 60 GB for nine million mentions.
        Mentions with no gold entity are left out: data_flatten drops them, and
        dataset_preprocess checks that the candidates line up with it.
        '''
        contexts: list[tuple[str, int, int]] = []
        labels = []
        for rows in dataset.select_columns(["text", "entities"]).iter(batch_size=1000):
            for text, entities in zip(rows["text"], rows["entities"]):
                for ent in entities:
                    if not ent["label"]:
                        continue
                    contexts.append((text, ent["start"], ent["end"]))
                    # As the entities they resolve to, as the retrieved ids are
                    labels.append([self.dictionary(label)["id"] for label in ent["label"]])
                    if len(contexts) == batch_size:
                        yield self.convert_to_queries(contexts), labels
                        contexts, labels = [], []
        if contexts:
            yield self.convert_to_queries(contexts), labels

    @torch.no_grad()
    def evaluate(self, dataset: Dataset, batch_size: int = 32, **args: int) -> dict[str, float]:
        '''Recall and MRR of the gold entities among those retrieved from the whole dictionary.'''
        self.encoder.eval()
        # A mention with no gold entity cannot be retrieved, so counting it would put a
        # ceiling under 1.0 on every recall. BM25 and PRIOR leave these out.
        if self.indexer is None:
            self.indexer = self.create_indexer(index_path=None)
        pbar = tqdm(total=(math.ceil(self.count_mentions(dataset) / batch_size)), desc='Evaluate')
        predictions = []
        for batch_queries, batch_labels in self.iter_query_batches(dataset, batch_size):
            pbar.update()
            _, batch_indices = self.indexer.search_knn(batch_queries, top_k=100)
            for j, indices in enumerate(batch_indices):
                preds = [{"id": self.dictionary(inds)["id"]} for inds in indices]
                predictions.append({"gold": batch_labels[j], "predict": preds})
        pbar.close()
        metric = calculate_recall_mrr(predictions)
        return metric

    @torch.no_grad()
    def predict(self, sentence: str, spans: Optional[list[tuple[int, int]]] = None, top_k: int = 5) -> list[list[BaseSystemOutput]]:
        if self.indexer is None:
            self.indexer = self.create_indexer(index_path=None)

        if not spans:
            raise ValueError("Spans must be provided for SpanEntityRetrieval prediction.")

        self.encoder.eval()
        inputs = self.convert_to_queries([(sentence, b, e) for b, e in spans])
        similarities, indices = self.indexer.search_knn(inputs, top_k=top_k)

        all_result = []
        for i, (b, e) in enumerate(spans):
            result = []
            for _, ind in enumerate(indices[i]):
                entry = self.dictionary(ind)
                result.append(BaseSystemOutput(query=sentence[b:e], start=b, end=e, id=entry['id']))
            all_result.append(result)
        return all_result

    @torch.no_grad()
    def retrieve_candidates(self, dataset: Dataset, top_k: int = 5, only_negative: bool = False, batch_size: Optional[int] = None, **args: int) -> list[list[str]]:
        if self.indexer is None:
            self.indexer = self.create_indexer(index_path=None)
        if batch_size is None:
            batch_size = self.indexer_config.search_batch_size

        self.encoder.eval()
        candidates = []
        pbar  = tqdm(total=self.count_mentions(dataset), desc='Retrieve candidates')
        for batch_queries, batch_labels in self.iter_query_batches(dataset, batch_size):
            pbar.update(len(batch_queries))
            _, batch_indices = self.indexer.search_knn(
                query=batch_queries,
                top_k=top_k,
                ignore_ids=batch_labels if only_negative else None
            )
            candidates.extend(batch_indices)
        pbar.close()
        return candidates
