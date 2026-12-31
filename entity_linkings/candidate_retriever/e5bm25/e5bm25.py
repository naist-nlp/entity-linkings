from dataclasses import dataclass
from typing import Optional

from datasets import Dataset
from transformers import set_seed
from transformers.trainer_utils import TrainOutput

from entity_linkings.data_utils import EntityDictionary
from entity_linkings.trainer import (
    EntityLinkingTrainer,
    TrainingArguments,
    run_on_main_process,
)

from ..base import IndexerBase
from ..bm25 import BM25
from ..bm25.indexer import BM25Indexer
from ..collator import CollatorForRetrieval, negative_flags
from ..dualencoder.dualencoder import compute_metrics
from ..textembedding import TEXTEMBEDDING


class E5BM25(TEXTEMBEDDING):
    """TEXTEMBEDDING trained with hard negatives from BM25 (Nakatani et al., 2025).

    In training, the hard negatives of a mention are taken from its top
    ``candidate_pool_size`` candidates by BM25, rather than from its own index. It is
    searched as TEXTEMBEDDING is.
    """

    @dataclass
    class Config(TEXTEMBEDDING.Config):
        """The fields of TEXTEMBEDDING.Config, and these.

        Attributes:
            candidate_pool_size: The candidates by BM25 the hard negatives are taken from.
            random_negative_sampling: Take the hard negatives at random from the pool,
                rather than the top ones.
            query_type_for_candidate: How BM25 searches, see BM25.Config.
            language: The language of BM25's tokenizer, see BM25.Config.
            subword_tokenizer: Split the texts for BM25 into subwords with the tokenizer
                of model_name_or_path.
        """
        model_name_or_path: str = "intfloat/e5-base"
        candidate_pool_size: int = 40
        random_negative_sampling: bool = True
        query_type_for_candidate: str = "mention"
        language: str = "en"
        subword_tokenizer: bool = False

    config: Config

    def __init__(
            self,
            dictionary: EntityDictionary,
            config: Optional[Config] = None,
            index_path: Optional[str] = None,
            indexer_config: Optional[IndexerBase.Config] = None,
            attn_implementation: Optional[str] = None,
        ) -> None:
        super().__init__(dictionary, config, index_path, indexer_config, attn_implementation)

    def train(
            self,
            train_dataset: Dataset,
            eval_dataset: Optional[Dataset] = None,
            num_hard_negatives: int = 0,
            training_args: Optional[TrainingArguments] = None
        ) -> TrainOutput:
        if num_hard_negatives > self.config.candidate_pool_size:
            raise ValueError(
                f"The number of hard negatives ({num_hard_negatives}) "
                f"cannot be larger than the candidate pool size ({self.config.candidate_pool_size})."
            )
        if training_args is None:
            training_args = TrainingArguments()
        set_seed(training_args.seed)
        flags = negative_flags(self.config, num_hard_negatives)

        def mine_candidates() -> tuple[list[list[str]], Optional[list[list[str]]]]:
            bm25_config = BM25.Config(
                model_name_or_path=training_args.output_dir,
                language=self.config.language,
                query_type_for_candidate=self.config.query_type_for_candidate,
                subword_tokenizer=self.config.model_name_or_path if self.config.subword_tokenizer else None,
            )
            bm25_retriever = BM25(
                self.dictionary, bm25_config,
                indexer_config=BM25Indexer.Config(n_threads=training_args.dataloader_num_workers),
            )
            train_candidates = bm25_retriever.retrieve_candidates(
                train_dataset,
                only_negative=True,
                top_k=self.config.candidate_pool_size,
            )
            eval_candidates = None
            if eval_dataset is not None:
                eval_candidates = bm25_retriever.retrieve_candidates(
                    eval_dataset,
                    only_negative=True,
                    top_k=self.config.candidate_pool_size,
                )
            return train_candidates, eval_candidates

        # Building the BM25 index and searching it is the same work on every process,
        # so under torchrun the main process does it for all of them.
        train_candidates, eval_candidates = run_on_main_process(training_args, mine_candidates)
        train_dataset = self.preprocessor.dataset_preprocess(train_dataset, train_candidates)
        if eval_dataset is not None:
            eval_dataset = self.preprocessor.dataset_preprocess(eval_dataset, eval_candidates)

        trainer = EntityLinkingTrainer(
            model=self.encoder,
            args=training_args,
            data_collator=CollatorForRetrieval(
                self.tokenizer,
                dictionary=self.dictionary,
                num_hard_negatives=num_hard_negatives,
                random_negative_sampling=self.config.random_negative_sampling,
                **flags,
            ),
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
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
