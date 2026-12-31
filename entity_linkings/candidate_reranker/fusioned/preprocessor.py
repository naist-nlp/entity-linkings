from typing import Any

from transformers import BatchEncoding

from entity_linkings.data_utils import (
    Preprocessor,
    truncate_around_mention,
)


class FusionedPreprocessor(Preprocessor):
    def __init__(self, title_token: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.title_token = title_token

    def _candidate_text(self, name: str, description: str) -> str:
        return self.title_token + name + self.entity_token + description

    def _context_encodings(self, input_ids: list[int]) -> BatchEncoding:
        start_marker_idx = input_ids.index(self.start_marker_id)
        end_marker_idx = input_ids.index(self.end_marker_id)

        truncated_input_ids, _, _ = truncate_around_mention(input_ids, self.max_context_length, start_marker_idx, end_marker_idx + 1)
        encodings = BatchEncoding({
            "input_ids": truncated_input_ids,
            "attention_mask": [1] * len(truncated_input_ids),
        })
        return encodings
