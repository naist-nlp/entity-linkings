import abc
from dataclasses import dataclass
from typing import Any, Optional

from datasets import Dataset
from transformers.trainer_utils import TrainOutput

from entity_linkings.candidate_retriever import RetrieverBase
from entity_linkings.trainer import TrainingArguments, run_on_main_process
from entity_linkings.utils import BaseSystemOutput, SavedModelMixin


class RerankerBase(SavedModelMixin, abc.ABC):
    '''The base class of the rerankers, which rank the candidates a retriever finds for a mention.

    A reranker is made with its retriever and its ``Config``, or loaded with
    from_pretrained. It links to the entities of the retriever's dictionary.

    Args:
        retriever: The retriever whose candidates it ranks.
        config: What the model is and is trained to do. Saved with a trained reranker.
    '''
    @dataclass
    class Config:
        '''What the model is and is trained to do. Saved with it by save_pretrained.

        Attributes:
            model_name_or_path: The model: a base model to train from, a trained
                reranker's directory, or its repository on the Hub.
        '''
        model_name_or_path: Optional[str] = None
        def to_dict(self) -> dict[str, Any]:
            return self.__dict__

    # Saved next to the weights of a trained reranker, as a retriever's are (see SavedModelMixin)
    CONFIG_NAME = "reranker_config.json"
    CONFIG_KIND = "reranker"
    CONFIG_OPTION = "--reranker_config"

    def __init__(self, retriever: RetrieverBase, config: Optional[Config] = None) -> None:
        self.retriever = retriever
        self.dictionary = retriever.dictionary
        self.config = self.with_local_model(config if config is not None else self.Config())

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, retriever: RetrieverBase) -> "RerankerBase":
        '''The reranker saved by save_pretrained or push_to_hub, with the config saved with it.

        Args:
            model_name_or_path: Its directory, or its repository on the Hub.
            retriever: The retriever whose candidates it ranks, with the dictionary the
                reranker was trained with.

        Returns:
            The reranker.
        '''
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
        '''Train the reranker, and save it with its config to ``training_args.output_dir``.

        Args:
            train_dataset: The mentions to train on, in the format of a custom dataset.
            eval_dataset: The mentions to validate on.
            num_candidates: Candidates per mention, from the retriever, to train on.
            training_args: The training arguments.

        Returns:
            What the Trainer returns.

        Raises:
            NotImplementedError: For a reranker that is not trained (ChatEL).
        '''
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
        '''How often the gold entity of a mention of dataset is ranked first among its candidates.

        Args:
            dataset: The mentions, in the format of a custom dataset.
            num_candidates: Candidates per mention, from the retriever.
            batch_size: Mentions per batch.

        Returns:
            ``top1_accuracy``.
        '''
        raise NotImplementedError

    def predict(self, sentence: str, spans: list[tuple[int, int]], num_candidates: int=30) -> list[BaseSystemOutput]:
        '''The entity of each mention of sentence: the best of its candidates.

        Args:
            sentence: The text.
            spans: The mentions, as (start, end) character offsets.
            num_candidates: Candidates per mention, from the retriever.

        Returns:
            One prediction per mention, in the order of spans.
        '''
        raise NotImplementedError
