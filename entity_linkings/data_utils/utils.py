import bisect
import logging
import random
from typing import Any

from datasets import Dataset

from .entity_dictionary import EntityDictionary

logger = logging.getLogger(__name__)


def warn_unknown_labels(dataset: Dataset, dictionary: EntityDictionary, split: str = "dataset") -> int:
    '''Warn once about the gold labels missing from the dictionary, which count as NIL.

    Some are normal for a dataset with entities outside the knowledge base, so they are
    reported together, with their share and a few of them: a large share points at the
    wrong dictionary, or at ids written another way. The NIL id itself is in the
    dictionary, so a label meant as NIL is not counted.

    Returns the number of such labels.
    '''
    known = dictionary.id_to_index
    total, missing = 0, 0
    examples: dict[str, None] = {}
    for rows in dataset.select_columns(["entities"]).iter(batch_size=1000):
        for entities in rows["entities"]:
            for entity in entities:
                for label in entity["label"]:
                    total += 1
                    if label not in known:
                        missing += 1
                        if len(examples) < 5:
                            examples[label] = None
    if missing:
        logger.warning(
            f"{split}: {missing:,} of {total:,} gold labels ({missing / total:.1%}) are missing "
            f"from the dictionary and count as NIL, e.g. {list(examples)}."
        )
    return missing


def filter_nil_entities(dataset: Dataset, dictionary: EntityDictionary) -> Dataset:
    '''Leave out the NIL labels, and the mentions left with no label.

    An id missing from the dictionary counts as NIL, as the dictionary resolves it to the
    NIL entity. The NIL entity is taken out of the `candidates` as well.
    '''
    nil_index = dictionary.get_label_id(dictionary.nil_id)

    def is_nil(entity_id: str) -> bool:
        return dictionary.get_label_id(entity_id) == nil_index

    def filter_fn(example: dict[str, Any]) -> dict[str, Any]:
        entities = []
        for entity in example["entities"]:
            labels = [label for label in entity["label"] if not is_nil(label)]
            if labels:
                # Keep the other fields (negatives, ...) for whatever reads them next
                kept = {**entity, "label": labels}
                if entity.get("candidates") is not None:
                    kept["candidates"] = [c for c in entity["candidates"] if not is_nil(c)]
                entities.append(kept)
        example.update({"entities": entities})
        return example
    return dataset.map(filter_fn)


def sample_range_excluding(n: int, k: int, excluding: list[int]) -> list[int]:
    skips = [j - i for i, j in enumerate(sorted(excluding))]
    s = random.sample(range(n - len(skips)), k)
    return [i + bisect.bisect_right(skips, i) for i in s]


def cut_context_window(text: str, start: int, end: int, context_window_chars: int) -> tuple[str, int, int]:
    mention_center = (start + end) // 2
    half_window = context_window_chars // 2

    window_start = max(0, mention_center - half_window)
    window_end = min(len(text), window_start + context_window_chars)

    if window_end - window_start < context_window_chars:
        window_start = max(0, window_end - context_window_chars)

    context = text[window_start: window_end]
    new_start = start - window_start
    new_end = end - window_start
    if new_start < 0 or new_end > len(context):
        raise ValueError("Adjusted mention span is out of context bounds.")
    return context, new_start, new_end


def truncate_around_mention(
    tokens_ids: list[int],
    max_token_length: int,
    ent_start_idx: int,
    ent_end_idx: int
) -> tuple[list[int], int, int]:
    if len(tokens_ids) <= max_token_length:
        return tokens_ids, ent_start_idx, ent_end_idx

    # Compute window around mention
    mention_center = (ent_start_idx + ent_end_idx) // 2
    half_window = max_token_length // 2

    left_context_length = mention_center
    right_context_length = len(tokens_ids) - mention_center

    if left_context_length >= half_window and right_context_length >= half_window:
        # Both sides have enough space → symmetric window
        left = mention_center - half_window
        right = mention_center + half_window
    elif left_context_length < half_window:
        # Not enough on the left → start from 0, extend right
        left = 0
        right = min(len(tokens_ids), max_token_length)
    else:  # right_space < half_window
        # Not enough on the right → end at len(text_tokens), extend left
        right = len(tokens_ids)
        left = max(0, right - max_token_length)
    truncated_text_tokens = tokens_ids[left:right]

    new_ent_start_idx = max(0, ent_start_idx - left)
    new_ent_end_idx = min(len(truncated_text_tokens), ent_end_idx - left)
    assert len(truncated_text_tokens) <= max_token_length

    return truncated_text_tokens, new_ent_start_idx, new_ent_end_idx
