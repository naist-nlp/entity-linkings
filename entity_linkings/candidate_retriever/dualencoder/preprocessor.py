from transformers import BatchEncoding

from entity_linkings.data_utils import Preprocessor
from entity_linkings.data_utils.utils import truncate_around_mention


class DualEncoderPreprocessor(Preprocessor):
    def process_candidate(self, name: str, description: str) -> BatchEncoding:
        encodings  = self.tokenizer(
            self._candidate_text(name, description),
            padding=True,
            truncation=True,
            max_length=self.max_candidate_length,
        )
        return encodings

    def process_candidates(self, names: list[str], descriptions: list[str]) -> list[dict[str, list[int]]]:
        '''process_candidate of each entity, tokenized in a single call.

        Not padded: padding here would stretch every candidate to the longest of the
        batch, where process_candidate leaves each at its own length.
        '''
        marked_texts = [self._candidate_text(name, description) for name, description in zip(names, descriptions)]
        encodings = self.tokenizer(marked_texts, truncation=True, max_length=self.max_candidate_length)
        return [{key: encodings[key][i] for key in encodings.keys()} for i in range(len(marked_texts))]

    def _context_encodings(self, input_ids: list[int]) -> BatchEncoding:
        start_marker_idx = input_ids.index(self.start_marker_id)
        end_marker_idx = input_ids.index(self.end_marker_id)

        truncated_input_ids, _, _ = truncate_around_mention(input_ids, self.max_context_length, start_marker_idx, end_marker_idx + 1)
        final_input_ids = self.prefix_ids + truncated_input_ids + self.suffix_ids

        encodings = BatchEncoding({
            "input_ids": final_input_ids,
            "attention_mask": [1] * len(final_input_ids)
        })
        if "token_type_ids" in self.tokenizer.model_input_names:
            encodings["token_type_ids"] = [0] * len(final_input_ids)
        return encodings
