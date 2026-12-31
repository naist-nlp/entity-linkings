import os
from dataclasses import dataclass
from typing import Optional

import torch
from datasets import Dataset
from torch.utils.data import DataLoader, SequentialSampler
from tqdm.auto import tqdm
from transformers import AutoTokenizer, set_seed
from transformers.trainer_utils import TrainOutput

from entity_linkings.data_utils import Preprocessor
from entity_linkings.trainer import EntityLinkingTrainer, TrainingArguments
from entity_linkings.utils import BaseSystemOutput, calculate_top1_accuracy

from ..base import RerankerBase, RetrieverBase
from ..utils import compute_metrics
from .collator import CollatorForFEVRY
from .span_classifier import SpanClassifier


class FEVRY(RerankerBase):
    '''The entity linker of Févry et al. (2020): a mention scored against an embedding learned for each entity.

    The embeddings are indexed by the rows of the dictionary it is trained with, so it is
    loaded with that dictionary, and refuses one with another number of entities.
    '''

    @dataclass
    class Config(RerankerBase.Config):
        '''
        Attributes:
            model_name_or_path: The base model of the mention encoder, or a trained
                reranker.
            ent_start_token: The token added before the mention in its context.
            ent_end_token: The token added after the mention in its context.
            nil_token: The token added to the tokenizer for the NIL entity.
            max_context_length: The tokens of the context of a mention, cut around it.
            context_window_chars: The characters of the text around a mention kept
                before tokenizing.
        '''
        model_name_or_path: str = "google-bert/bert-base-uncased"
        ent_start_token: str = "[START_ENT]"
        ent_end_token: str = "[END_ENT]"
        nil_token: str = "[NIL]"
        max_context_length: int = 128
        context_window_chars: int = 500

    config: Config

    def __init__(self, retriever: RetrieverBase, config: Optional[Config] = None) -> None:
        super().__init__(retriever, config)
        if os.path.exists(self.config.model_name_or_path):
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name_or_path)
            self.model = SpanClassifier.from_pretrained(self.config.model_name_or_path)
            # Its entity embeddings are indexed by the rows of the dictionary trained with
            num_entities = self.model.config["num_entities"]
            if num_entities != len(self.dictionary):
                raise ValueError(
                    f"{self.config.model_name_or_path} was trained with a dictionary of {num_entities} entities, "
                    f"but the one given holds {len(self.dictionary)}. Pass the dictionary it was trained with."
                )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name_or_path)
            special_tokens = [self.config.ent_start_token, self.config.ent_end_token, self.config.nil_token]
            self.tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
            self.model = SpanClassifier(self.config.model_name_or_path, len(self.dictionary))
            self.model.resize_token_embeddings(len(self.tokenizer))
        self.preprocessor = Preprocessor(
            self.tokenizer,
            self.config.ent_start_token,
            self.config.ent_end_token,
            max_context_length=self.config.max_context_length,
            context_window_chars=self.config.context_window_chars
        )

    def save_pretrained(self, save_directory: str) -> None:
        os.makedirs(save_directory, exist_ok=True)
        self.model.save_pretrained(save_directory)
        self.tokenizer.save_pretrained(save_directory)
        self.save_config(save_directory)

    def train(
            self,
            train_dataset: Dataset,
            eval_dataset: Optional[Dataset] = None,
            num_candidates: int = 30,
            training_args: Optional[TrainingArguments] = None
        ) -> TrainOutput:
        if training_args is None:
            training_args = TrainingArguments()
        set_seed(training_args.seed)

        train_candidates, eval_candidates = self.retrieve_training_candidates(
            train_dataset, eval_dataset, num_candidates, training_args
        )
        train_dataset = self.preprocessor.dataset_preprocess(train_dataset, train_candidates)

        if eval_dataset is not None:
            eval_dataset = self.preprocessor.dataset_preprocess(eval_dataset, eval_candidates)

        trainer = EntityLinkingTrainer(
            model=self.model,
            args=training_args,
            data_collator=CollatorForFEVRY(self.tokenizer, dictionary=self.dictionary, train=True),
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics,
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

    @torch.no_grad()
    def evaluate(self, dataset: Dataset, num_candidates: int = 30, batch_size: int = 32, **args: int) -> dict[str, float]:
        candidates = self.retriever.retrieve_candidates(
            dataset, only_negative=False, top_k=num_candidates,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()
        self.model.to(device)

        processed_dataset = self.preprocessor.dataset_preprocess(dataset, candidates)
        dataloader = DataLoader(
            processed_dataset,
            batch_size=batch_size,
            sampler=SequentialSampler(processed_dataset),
            collate_fn=CollatorForFEVRY(self.tokenizer, dictionary=self.dictionary, train=False),
        )

        num_corrects, num_golds = 0, 0
        pbar  = tqdm(total=len(dataloader), desc='Evaluate')
        for batch in dataloader:
            pbar.update()
            batch = batch.to(device)
            labels = batch.pop("labels") # (batch_size, n_candidates)
            _, scores = self.model(**batch) # (batch_size, n_candidates)
            preds = scores.argmax(axis=1).ravel()  # (batch_size, )]
            labels = labels.ravel()
            mask = labels != -100
            preds = preds[mask]
            labels = labels[mask]
            num_corrects += (preds == labels).sum().item()
            num_golds += mask.sum().item()
        pbar.close()
        metric = calculate_top1_accuracy(num_corrects, num_golds)
        return metric

    @torch.no_grad()
    def predict(self, sentence: str, spans: list[tuple[int, int]], num_candidates: int = 30) -> list[BaseSystemOutput]:
        predictions = self.retriever.predict(sentence, spans=spans, top_k=num_candidates)
        candidates = [[cand_id.id for cand_id in c] for c in predictions]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()
        self.model.to(device)

        collator = CollatorForFEVRY(self.tokenizer, dictionary=self.dictionary, train=False)
        all_result = []
        for i, (b, e) in enumerate(spans):
            encodings = self.preprocessor.process_context(sentence, b, e, candidates[i])
            encodings = collator([encodings])
            encodings = encodings.to(device)
            _, scores = self.model(**encodings)
            preds = scores.argmax(axis=1)[0].item()
            top1_entity = self.dictionary(candidates[i][preds])
            all_result.append(BaseSystemOutput(query=sentence[b:e], start=b, end=e, id=top1_entity['id']))
        return all_result
