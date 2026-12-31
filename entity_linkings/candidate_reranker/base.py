import abc
from dataclasses import dataclass
from typing import Any, Optional

from datasets import Dataset
from transformers.trainer_utils import TrainOutput

from entity_linkings.candidate_retriever import RetrieverBase
from entity_linkings.trainer import TrainingArguments, run_on_main_process
from entity_linkings.utils import BaseSystemOutput, SavedConfigMixin


class RerankerBase(SavedConfigMixin, abc.ABC):
    '''
    Base class for re-ranking models
    '''
    @dataclass
    class Config:
        model_name_or_path: Optional[str] = None
        def to_dict(self) -> dict[str, Any]:
            return self.__dict__

    # Saved next to the weights of a trained reranker, as a retriever's are (see SavedConfigMixin)
    CONFIG_NAME = "reranker_config.json"
    CONFIG_KIND = "reranker"
    CONFIG_OPTION = "--reranker_config"

    def __init__(self, retriever: RetrieverBase, config: Optional[Config] = None) -> None:
        self.retriever = retriever
        self.dictionary = retriever.dictionary
        self.config = config if config is not None else self.Config()

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, retriever: RetrieverBase) -> "RerankerBase":
        '''The reranker saved by save_pretrained at model_name_or_path, over the candidates of retriever.'''
        return cls(retriever, config=cls.load_config(model_name_or_path))

    def save_pretrained(self, save_directory: str) -> None:
        '''Save what from_pretrained needs to load this reranker back: its weights, tokenizer and config.

        A reranker with no weights of its own (ChatEL, which asks an API) has nothing to save.
        '''
        raise NotImplementedError(f"{type(self).__name__} cannot be saved with save_pretrained.")

    def train(
            self,
            train_dataset: Dataset,
            eval_dataset: Optional[Dataset] = None,
            num_candidates: int = 30,
            training_args: Optional[TrainingArguments] = None
        ) -> TrainOutput:
        raise NotImplementedError

    def retrieve_training_candidates(
            self,
            train_dataset: Dataset,
            eval_dataset: Optional[Dataset],
            num_candidates: int,
            training_args: TrainingArguments,
        ) -> tuple[list[list[str]], Optional[list[list[str]]]]:
        '''The retriever's candidates for every mention to train and validate on.

        Searching them is the same work on every process, and an index the retriever has
        not loaded may only be built by the main one, so under torchrun the main process
        retrieves them for all of them.
        '''
        def retrieve() -> tuple[list[list[str]], Optional[list[list[str]]]]:
            train_candidates = self.retriever.retrieve_candidates(
                train_dataset,
                only_negative=True,
                top_k=num_candidates,
            )
            eval_candidates = None
            if eval_dataset is not None:
                eval_candidates = self.retriever.retrieve_candidates(
                    eval_dataset,
                    only_negative=True,
                    top_k=num_candidates,
                )
            return train_candidates, eval_candidates
        return run_on_main_process(training_args, retrieve)

    def evaluate(self, dataset: Dataset, num_candidates: int = 30, batch_size: int = 32, **args: int) -> dict[str, float]:
        raise NotImplementedError

    def predict(self, sentence: str, spans: list[tuple[int, int]], num_candidates: int=30) -> list[BaseSystemOutput]:
        raise NotImplementedError
