import logging
from typing import Any, Callable, Iterator, Optional

from datasets import Dataset
from transformers import BatchEncoding, PreTrainedTokenizer, TrainingArguments

from .entity_dictionary import EntityDictionary
from .utils import cut_context_window, truncate_around_mention

logger = logging.getLogger(__name__)


def preprocess(
        dataset: Dataset,
        processing_func: Callable[[Dataset], Iterator[Any]],
        training_arguments: Optional[TrainingArguments] =None,
        desc: Optional[str] = None
        ) -> dict[str, Dataset]:
    def _preprocess(documents: Dataset) -> Any:
        features = [_ for _ in processing_func(documents)]
        outputs = {}
        for k in list(features[0].keys()):
            outputs[k] = [f[k] for f in features]
        return outputs

    if training_arguments:
        with training_arguments.main_process_first(desc="dataset map pre-processing"):
            column_names = dataset.column_names
            splits = dataset.map(_preprocess, batched=True, remove_columns=column_names, desc=desc)
    else:
        column_names = dataset.column_names
        splits = dataset.map(_preprocess, batched=True, remove_columns=column_names, desc=desc)

    return splits


def special_token_affixes(tokenizer: PreTrainedTokenizer) -> tuple[list[int], list[int]]:
    '''Work out what the tokenizer puts before and after a sequence.

    transformers 5 dropped build_inputs_with_special_tokens, which used to be asked
    this directly. A probe token is encoded with and without the special tokens
    instead, and the bare ids are located inside the decorated ones.
    '''
    bare = tokenizer.encode("x", add_special_tokens=False)
    decorated = tokenizer.encode("x", add_special_tokens=True)
    for i in range(len(decorated) - len(bare) + 1):
        if decorated[i : i + len(bare)] == bare:
            return decorated[:i], decorated[i + len(bare) :]
    # A tokenizer that rewrites the probe rather than wrapping it tells us nothing
    # about the affixes, so claim none rather than guess at a split.
    return [], []


class Preprocessor:
    def __init__(
            self,
            tokenizer: PreTrainedTokenizer,
            ent_start_token: str = "[START_ENT]",
            ent_end_token: str = "[END_ENT]",
            entity_token: str = "[ENT]",
            max_context_length: int = 250,
            max_candidate_length: int = 100,
            context_window_chars: int = 1000,
        ) -> None:
        self.tokenizer = tokenizer
        self.ent_start_token = ent_start_token
        self.ent_end_token = ent_end_token
        self.entity_token = entity_token
        self.max_context_length = max_context_length
        self.max_candidate_length = max_candidate_length
        self.context_window_chars = context_window_chars

        self.start_marker_id = self.tokenizer.convert_tokens_to_ids(self.ent_start_token)
        self.end_marker_id = self.tokenizer.convert_tokens_to_ids(self.ent_end_token)

        # Prepare prefix and suffix ids for special tokens
        head_ids, tail_ids = special_token_affixes(self.tokenizer)
        if self.tokenizer.cls_token:
            self.prefix_ids = [self.tokenizer.cls_token_id]
        else:
            self.prefix_ids = head_ids

        if self.tokenizer.sep_token:
            self.suffix_ids = [self.tokenizer.sep_token_id]
        else:
            self.suffix_ids = tail_ids

        self.offset_correction = len(self.prefix_ids)
        self.max_context_length = self.max_context_length - len(self.prefix_ids) - len(self.suffix_ids)

    def _process_context(self, text: str, start: int, end: int) -> str:
        context, new_start, new_end = cut_context_window(text, start, end, self.context_window_chars)
        return context[:new_start] + self.ent_start_token + context[new_start:new_end] + self.ent_end_token + context[new_end:]

    def process_context(self, text: str, start: int, end: int, candidate_ids: Optional[list[str]] = None, labels: Optional[list[str]] = None) -> BatchEncoding:
        marked_text = self._process_context(text, start, end)
        input_ids = self.tokenizer.encode(marked_text, add_special_tokens=False, truncation=False)
        encodings = self._context_encodings(input_ids)
        if labels is not None:
            encodings["labels"] = labels
        if candidate_ids is not None:
            encodings["candidates"] = candidate_ids
        return encodings

    def process_contexts(self, contexts: list[tuple[str, int, int]]) -> list[BatchEncoding]:
        '''process_context of each (text, start, end), tokenized in a single call.

        One call of the tokenizer per mention spends most of the time crossing into it,
        and keeps its batching across threads unused.
        '''
        if not contexts:
            return []
        marked_texts = [self._process_context(text, start, end) for text, start, end in contexts]
        all_input_ids = self.tokenizer(marked_texts, add_special_tokens=False, truncation=False)["input_ids"]
        return [self._context_encodings(input_ids) for input_ids in all_input_ids]

    def _context_encodings(self, input_ids: list[int]) -> BatchEncoding:
        '''The encoding of a mention from the ids of its marked context, cut around it.'''
        start_marker_idx = input_ids.index(self.start_marker_id)
        end_marker_idx = input_ids.index(self.end_marker_id)

        truncated_input_ids, mention_start, mention_end = truncate_around_mention(input_ids, self.max_context_length, start_marker_idx, end_marker_idx + 1)
        final_input_ids = self.prefix_ids + truncated_input_ids + self.suffix_ids
        final_start = mention_start + self.offset_correction
        final_end = mention_end + self.offset_correction

        encodings = BatchEncoding({
            "input_ids": final_input_ids,
            "attention_mask": [1] * len(final_input_ids),
            "start_positions": final_start,
            "end_positions": final_end,
        })
        return encodings

    def _candidate_text(self, name: str, description: str) -> str:
        return name + self.entity_token + description

    def process_candidate(self, name: str, description: str) -> BatchEncoding:
        encodings = self.tokenizer.encode(
            self._candidate_text(name, description),
            max_length=self.max_candidate_length,
            add_special_tokens=False
        )
        return encodings

    def process_candidates(self, names: list[str], descriptions: list[str]) -> list[Any]:
        '''process_candidate of each entity, tokenized in a single call.'''
        marked_texts = [self._candidate_text(name, description) for name, description in zip(names, descriptions)]
        return self.tokenizer(
            marked_texts,
            max_length=self.max_candidate_length,
            truncation=True,
            add_special_tokens=False
        )["input_ids"]

    def data_flatten(self, dataset: Dataset) -> Dataset:
        def _preprocess_example(examples: Dataset) -> Iterator[dict]:
            for id_, text, entities in zip(examples["id"], examples["text"], examples["entities"]):
                for ent in entities:
                    if not ent["label"]:
                        continue
                    yield {"id": id_, "text": text, "entity": ent}
        return preprocess(dataset, _preprocess_example, desc="Filtering")

    def dataset_preprocess(self, dataset: Dataset, candidates_ids: Optional[list[list[str]]] = None) -> Dataset:
        def _preprocess_example(examples: Dataset) -> Iterator[BatchEncoding]:
            # The whole batch goes through the tokenizer at once, as process_contexts does
            contexts = [(text, entity['start'], entity['end']) for text, entity in zip(examples["text"], examples["entity"])]
            for i, (encodings, entity) in enumerate(zip(self.process_contexts(contexts), examples["entity"])):
                if 'label' in entity and entity['label'] is not None:
                    encodings["labels"] = entity['label']
                if "candidates" in examples and examples["candidates"][i] is not None:
                    encodings["candidates"] = examples["candidates"][i]
                yield encodings
        flatten_dataset = self.data_flatten(dataset)
        if candidates_ids is not None:
            assert len(flatten_dataset) == len(candidates_ids)
            flatten_dataset = flatten_dataset.add_column("candidates", candidates_ids)
        processed_dataset = preprocess(flatten_dataset, _preprocess_example, desc="Preprocessing")
        return processed_dataset

    def dictionary_preprocess(
            self,
            dictionary: EntityDictionary,
            nil_name: Optional[str] = None,
            nil_description: Optional[str] = None,
        ) -> EntityDictionary:
        return dictionary.with_encoding(self.process_candidates, nil_name=nil_name, nil_description=nil_description)
