import random
from dataclasses import dataclass
from typing import Any, Iterator, Optional, cast

from datasets import Dataset
from transformers import BatchEncoding

from entity_linkings.data_utils import (
    EntityDictionary,
    Preprocessor,
    preprocess,
    truncate_around_mention,
)


def process_candidates(
        candidate_titles: list[str],
        gold_titles: list[str],
        separator: str = '*'
    )-> tuple[str, list[int], list[int], list[tuple[int, int]]]:
    context = ""
    candidates_offsets = []
    answer_starts, answer_ends = [], []
    for candidate_title in candidate_titles:
        candidate_start = len(context)
        candidate_end = candidate_start + len(candidate_title)
        candidates_offsets.append( (candidate_start, candidate_end) )
        if candidate_title in gold_titles:
            answer_starts.append(candidate_start)
            answer_ends.append(candidate_end)
        context += candidate_title + f" {separator} "
    return context, answer_starts, answer_ends, candidates_offsets


def compute_char_to_tokens(context: str, context_mask: list[bool], offsets_map: list[tuple[int, int]]) -> dict[int, int]:
    char2token = {}
    first = True
    for _t_idx, (m, cp) in enumerate(zip(context_mask, offsets_map)):
        if m:
            # A fast tokenizer hands back tuples, so the span is rebuilt rather than
            # written through: assigning into it raised TypeError as soon as a context
            # began with a tab or a full-width space.
            start, stop = cp
            while start < stop and context[start] == " ":
                start += 1

            # add prefix space seems to be bugged on some tokenizers
            if first:
                first = False
                if start != 0 and context[start - 1] != " ":
                    start -= 1
            cp = (start, stop)
            if cp[0] == cp[1]:
                assert context[cp[0] - 1] == " ", f"Token {_t_idx} found to occur at char span ({cp[0]}, {cp[1]}), which is impossible"
            for c in range(*cp):
                char2token[c] = _t_idx
    return char2token


@dataclass
class _CandidateInputs:
    '''The candidates of a mention as they go to the model, with where each one starts and
    ends in the text they are joined into, and where the gold ones do.'''
    ids: list[str]
    context: str
    answer_starts: list[int]
    answer_ends: list[int]
    offsets: list[tuple[int, int]]


class ExtendPreprocessor(Preprocessor):
    def __init__(
            self,
            dictionary: EntityDictionary,
            candidate_separator: str = "*",
            nil_name: Optional[str] = None,
            **kwargs: Any
        ) -> None:
        super().__init__(**kwargs)
        self.dictionary = dictionary
        self.candidate_separator = candidate_separator
        # Every mention looks up the names of all its candidates. Read from the dictionary,
        # each is a row of the Dataset, some hundreds of millions over a large training set.
        self.entity_names = dict(zip(dictionary.get_entity_ids(), dictionary.get_entity_names()))
        # The NIL candidate is written with the model's NIL token rather than the
        # dictionary's name for it, as the other models do.
        if nil_name is not None:
            self.entity_names[dictionary.nil_id] = nil_name
        self.nil_name = self.entity_names[dictionary.nil_id]

    def entity_name(self, entity_id: str) -> str:
        '''The name the dictionary gives the entity, the NIL one's for an unknown id.'''
        return self.entity_names.get(entity_id, self.nil_name)

    def process_context(
            self, text: str, start: int, end: int,
            candidate_ids: Optional[list[str]] = None, labels: Optional[list[str]] = None,
            train: bool = False
        ) -> BatchEncoding:
        if candidate_ids is None:
            raise ValueError("candidate_ids must be provided for ExtendPreprocessor.")

        input_ids = self.tokenizer.encode(self._process_context(text, start, end), add_special_tokens=False, truncation=False)
        truncated_input_ids = self._truncate_context(input_ids)
        candidates = self._candidate_inputs(candidate_ids, labels, train)

        encodings = self.tokenizer(
            self.tokenizer.decode(truncated_input_ids), candidates.context,
            return_offsets_mapping=True,
        )
        return self._locate_candidates(encodings, encodings.sequence_ids(), candidates, labels, train)

    def process_mentions(
            self, mentions: list[tuple[str, int, int, Optional[list[str]], Optional[list[str]]]],
            train: bool = False
        ) -> list[BatchEncoding]:
        '''process_context of each (text, start, end, candidate_ids, labels), with the
        tokenizer called once per step for all of them.

        The candidates are drawn in the order of the mentions, so the shuffles while
        training come out as they do one mention at a time.
        '''
        if not mentions:
            return []
        if any(candidate_ids is None for _, _, _, candidate_ids, _ in mentions):
            raise ValueError("candidate_ids must be provided for ExtendPreprocessor.")

        marked_texts = [self._process_context(text, start, end) for text, start, end, _, _ in mentions]
        all_input_ids = self.tokenizer(marked_texts, add_special_tokens=False, truncation=False)["input_ids"]
        contexts = self.tokenizer.batch_decode([self._truncate_context(input_ids) for input_ids in all_input_ids])
        all_candidates = [
            self._candidate_inputs(cast(list[str], candidate_ids), labels, train)
            for _, _, _, candidate_ids, labels in mentions
        ]

        batch = self.tokenizer(contexts, [candidates.context for candidates in all_candidates], return_offsets_mapping=True)
        return [
            self._locate_candidates(
                BatchEncoding({key: batch[key][i] for key in batch.keys()}),
                batch.sequence_ids(i), candidates, labels, train,
            )
            for i, (candidates, (_, _, _, _, labels)) in enumerate(zip(all_candidates, mentions))
        ]

    def _truncate_context(self, input_ids: list[int]) -> list[int]:
        # convert_tokens_to_ids is typed to give a list too, but is handed a single token
        start_marker_idx = input_ids.index(cast(int, self.start_marker_id))
        end_marker_idx = input_ids.index(cast(int, self.end_marker_id))
        truncated_input_ids, _, _ = truncate_around_mention(input_ids, self.max_context_length, start_marker_idx, end_marker_idx + 1)
        return truncated_input_ids

    def _candidate_inputs(self, candidate_ids: list[str], labels: Optional[list[str]], train: bool) -> "_CandidateInputs":
        if labels is not None:
            gold_titles = [self.entity_name(labels[0])]
            if train:
                candidate_ids = candidate_ids[:-1] + [labels[0]]
                random.shuffle(candidate_ids)
        else:
            gold_titles = []

        candidate_titles = [self.entity_name(cand) for cand in candidate_ids]
        candidate_context, answer_starts, answer_ends, candidates_offsets = process_candidates(
            candidate_titles, gold_titles, separator=self.candidate_separator
        )
        return _CandidateInputs(candidate_ids, candidate_context, answer_starts, answer_ends, candidates_offsets)

    def _locate_candidates(
            self, encodings: BatchEncoding, sequence_ids: list[Optional[int]],
            candidates: "_CandidateInputs", labels: Optional[list[str]], train: bool
        ) -> BatchEncoding:
        char2token = compute_char_to_tokens(
            candidates.context,
            [p == 1 for p in sequence_ids],
            encodings["offset_mapping"]
        )

        encodings["candidates"] = candidates.ids
        encodings["candidates_offsets"] = [
            (char2token[si], char2token[ei - 1] + 1)
            for si, ei in candidates.offsets
        ]
        if labels is not None:
            if train:
                encodings["start_positions"] = [char2token[ans_start] for ans_start in candidates.answer_starts]
                encodings["end_positions"] = [char2token[ans_end - 1] + 1 for ans_end in candidates.answer_ends]
            encodings["labels"] = labels

        return encodings

    def dataset_preprocess(self, dataset: Dataset, candidates_ids: Optional[list[list[str]]] = None, train: bool = False) -> Dataset:
        def _preprocess_example(examples: Dataset) -> Iterator[BatchEncoding]:
            mentions = [
                (
                    text, entity['start'], entity['end'],
                    examples["candidates"][i] if "candidates" in examples else None,
                    entity['label'] if 'label' in entity else None,
                )
                for i, (text, entity) in enumerate(zip(examples["text"], examples["entity"]))
            ]
            yield from self.process_mentions(mentions, train=train)
        flatten_dataset = self.data_flatten(dataset)
        if candidates_ids is not None:
            assert len(flatten_dataset) == len(candidates_ids)
            flatten_dataset = flatten_dataset.add_column("candidates", candidates_ids)
        processed_dataset = preprocess(flatten_dataset, _preprocess_example, desc="Preprocessing")
        return processed_dataset
