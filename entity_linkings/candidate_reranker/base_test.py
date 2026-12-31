import json
import os
import tempfile
from importlib.resources import files
from typing import Any

import pytest
import torch

import assets as test_data
from entity_linkings import get_rerankers, get_retrievers, load_dictionary

from .base import RerankerBase

dictionary = load_dictionary(str(files(test_data).joinpath("dictionary_toy.jsonl")))
retriever = get_retrievers("bm25")(dictionary=dictionary)

# A trained reranker of each kind, with a config that differs from the defaults
RERANKERS: dict[str, dict[str, Any]] = {
    "crossencoder": {"model_name_or_path": "hf-internal-testing/tiny-random-BertModel", "max_context_length": 64},
    "fevry": {"model_name_or_path": "hf-internal-testing/tiny-random-BertModel", "max_context_length": 64},
    "extend": {"model_name_or_path": "hf-internal-testing/tiny-random-LongformerModel", "max_context_length": 64},
    "fusioned": {"model_name_or_path": "hf-internal-testing/tiny-random-T5ForConditionalGeneration", "max_context_length": 64},
}


@pytest.mark.parametrize("reranker_id", list(RERANKERS))
def test_from_pretrained_takes_back_what_save_pretrained_saved(reranker_id: str) -> None:
    reranker_cls = get_rerankers(reranker_id)
    model = reranker_cls(retriever, config=reranker_cls.Config(**RERANKERS[reranker_id]))
    with tempfile.TemporaryDirectory() as tmpdir:
        model.save_pretrained(tmpdir)
        saved = json.load(open(os.path.join(tmpdir, RerankerBase.CONFIG_NAME)))
        assert saved["reranker"] == reranker_cls.__name__

        loaded = reranker_cls.from_pretrained(tmpdir, retriever)
        assert loaded.config.model_name_or_path == tmpdir
        assert loaded.config.max_context_length == 64
        assert len(loaded.tokenizer) == len(model.tokenizer)
        expected = model.model.state_dict()
        actual = loaded.model.state_dict()
        assert actual.keys() == expected.keys()
        for name, weights in expected.items():
            torch.testing.assert_close(actual[name], weights, msg=name)

        # Evaluating it takes no YAML, and one given is refused rather than mixed in
        with pytest.raises(ValueError):
            reranker_cls.load_config(tmpdir, model={"max_context_length": 128})


def test_save_pretrained_is_left_to_rerankers_with_weights() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(NotImplementedError):
            RerankerBase(retriever).save_pretrained(tmpdir)
