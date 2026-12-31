import logging
from importlib.resources import files

import pytest
from datasets import Dataset, load_dataset

import assets as test_data
from entity_linkings import load_dictionary

from .utils import (
    cut_context_window,
    filter_nil_entities,
    sample_range_excluding,
    truncate_around_mention,
    warn_unknown_labels,
)

dataset_path = str(files(test_data).joinpath("dataset_toy.jsonl"))
dictionary_path = str(files(test_data).joinpath("dictionary_toy.jsonl"))
dictionary = load_dictionary(dictionary_path)
dataset = load_dataset("json", data_files={"test": dataset_path})['test']

def test_filter_nil_entities() -> None:
    filtered_dataset = filter_nil_entities(dataset, dictionary)
    assert len(filtered_dataset) == len(dataset)
    # The other fields of an entity are kept, for evaluating within the candidates
    assert filtered_dataset[0]["entities"][0]["candidates"] == dataset[0]["entities"][0]["candidates"]
    assert filtered_dataset[0]["entities"][0]["negatives"] == dataset[0]["entities"][0]["negatives"]


def test_filter_nil_entities_leaves_out_nil_and_unknown_ids() -> None:
    def mention(label: list[str], candidates: list[str]) -> dict:
        return {"start": 0, "end": 5, "label": label, "candidates": candidates}

    rows = [{"text": "Apple", "entities": [
        mention(["000012"], ["000012", "-1", "not-in-dict", "000013"]),
        mention(["-1"], ["-1"]),                    # NIL
        mention(["not-in-dict"], ["000012"]),       # missing from the dictionary, so NIL as well
        mention(["-1", "000013"], ["000013"]),      # only the NIL label goes
    ]}]
    entities = filter_nil_entities(Dataset.from_list(rows), dictionary)[0]["entities"]
    assert [e["label"] for e in entities] == [["000012"], ["000013"]]
    assert [e["candidates"] for e in entities] == [["000012", "000013"], ["000013"]]


def test_sample_range_excluding() -> None:
    n, k = 10, 3
    excluding = [2, 5, 7]
    sampled = sample_range_excluding(n, k, excluding)
    assert len(sampled) == k
    for s in sampled:
        assert s not in excluding
        assert 0 <= s < n

def test_cut_context_window() -> None:
    text = "This is a sample text for testing the cut_context_window function."
    start, end = 10, 16  # "sample"
    context_window_chars = 30

    context, new_start, new_end = cut_context_window(text, start, end, context_window_chars)

    assert len(context) <= context_window_chars
    assert context[new_start:new_end] == "sample"

    # Test edge case where mention is at the start
    text_start = "sample text for testing the cut_context_window function."
    start_start, end_start = 0, 6  # "sample"
    context_start, new_start_start, new_end_start = cut_context_window(text_start, start_start, end_start, context_window_chars)
    assert context_start[new_start_start:new_end_start] == "sample"

    # Test edge case where mention is at the end
    text_end = "This is a sample text for testing the cut_context_window function sample"
    start_end, end_end = len(text_end) - 6, len(text_end)  # "sample"
    context_end, new_start_end, new_end_end = cut_context_window(text_end, start_end, end_end, context_window_chars)
    assert context_end[new_start_end:new_end_end] == "sample"


def test_truncate_around_mention() -> None:
    tokens_ids = list(range(100))
    max_token_length = 50
    ent_start_idx = 45
    ent_end_idx = 55

    truncated_ids, new_start, new_end = truncate_around_mention(
        tokens_ids, max_token_length, ent_start_idx, ent_end_idx
    )

    assert len(truncated_ids) <= max_token_length
    assert new_start >= 0 and new_end <= len(truncated_ids)
    assert new_end - new_start == ent_end_idx - ent_start_idx
    assert truncated_ids[new_start:new_end] == tokens_ids[ent_start_idx:ent_end_idx]


def test_warn_unknown_labels_reports_them_together(caplog: pytest.LogCaptureFixture) -> None:
    '''One warning for the split, with the count, the share and a few of the labels. The
    NIL id is in the dictionary, so a label meant as NIL is not counted.'''
    labelled = Dataset.from_list([{"id": "x", "text": "a b c d", "entities": [
        {"start": 0, "end": 1, "label": ["missing-1", "000011"]},
        {"start": 2, "end": 3, "label": [dictionary.nil_id]},
        {"start": 4, "end": 5, "label": ["missing-2"]},
    ]}])

    with caplog.at_level(logging.WARNING):
        assert warn_unknown_labels(labelled, dictionary, "validation") == 2
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert message.startswith("validation: 2 of 4 gold labels (50.0%)")
    assert "missing-1" in message and "missing-2" in message


def test_warn_unknown_labels_is_quiet_when_every_label_is_known(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert warn_unknown_labels(dataset, dictionary) == 0
    assert caplog.records == []
