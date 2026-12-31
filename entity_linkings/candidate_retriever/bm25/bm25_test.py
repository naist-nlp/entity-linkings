import json
import tempfile
from importlib.resources import files
from pathlib import Path
from typing import Literal

import pytest
from datasets import Dataset, load_dataset

import assets as test_data
from entity_linkings import load_dictionary
from entity_linkings.utils import BaseSystemOutput

from .bm25 import BM25
from .indexer import BM25Indexer

dataset_path = str(files(test_data).joinpath("dataset_toy.jsonl"))
dictionary_path = str(files(test_data).joinpath("dictionary_toy.jsonl"))
dictionary = load_dictionary(dictionary_path)
dataset = load_dataset("json", data_files={"test": dataset_path})['test']


@pytest.mark.retriever_bm25
class TestBM25Model:
    def test_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = BM25.Config(model_name_or_path=tmpdir)
            assert config.model_name_or_path == tmpdir
            assert BM25.IndexerConfig(n_threads=4).n_threads == 4

    def test_init(self) -> None:
        bm25_model = BM25(
            dictionary=dictionary,
            config=BM25.Config(),
            indexer_config=BM25.IndexerConfig(n_threads=4),
        )
        assert isinstance(bm25_model, BM25)
        assert bm25_model.dictionary is not None
        # Without an index_path the index is built on first use, so that constructing the
        # model does not pay for it.
        assert bm25_model.indexer is None
        bm25_model.predict("Steve Jobs founded Apple.", spans=[(0, 10)])
        assert isinstance(bm25_model.indexer, BM25Indexer)
        assert bm25_model.indexer.n_threads == 4

    def test_evaluate(self) -> None:
        bm25_model = BM25(dictionary=dictionary)
        metrics = bm25_model.evaluate(dataset)
        assert 'recall@1' in metrics
        assert 'recall@10' in metrics
        assert 'recall@50' in metrics
        assert 'recall@100' in metrics
        assert 'mrr@100' in metrics

    def test_predict(self) -> None:
        bm25_model = BM25(dictionary=dictionary)
        sentence = "Steve Jobs was found Apple."
        spans = [(21, 26)]
        top_k = 3
        predictions = bm25_model.predict(sentence, spans, top_k)
        assert isinstance(predictions, list)
        assert len(predictions) == len(spans)
        for preds in predictions:
            assert isinstance(preds, list)
            assert len(preds) == min(top_k, len(dictionary))
            for pred in preds:
                assert isinstance(pred, BaseSystemOutput)
                assert pred.id is not None and pred.start is not None and pred.end is not None

    @pytest.mark.parametrize("query_type", ['mention', 'description'])
    def test_retrieve_candidates(self, query_type: Literal['mention', 'description']) -> None:
        bm25_model = BM25(
            dictionary=dictionary,
            config=BM25.Config(
                query_type_for_candidate=query_type
            )
        )
        top_k = 5
        candidates = bm25_model.retrieve_candidates(dataset, top_k=top_k, negative=False, batch_size=3)
        assert isinstance(candidates, list)
        total_entities = sum(len(example["entities"]) for example in dataset)
        assert len(candidates) == total_entities
        for inds in candidates:
            assert isinstance(inds, list)
            assert len(inds) == top_k


@pytest.mark.retriever_bm25
class TestBM25LabelsMissingFromTheDictionary:
    '''A gold label missing from the dictionary resolves to NIL, and is compared as NIL.'''

    nil_name = dictionary(dictionary.nil_id)["name"]
    query = Dataset.from_list([{"id": "q", "text": nil_name, "entities": [
        {"start": 0, "end": len(nil_name), "label": ["missing-from-the-dictionary"]},
    ]}])

    def test_returning_nil_counts_as_right(self) -> None:
        model = BM25(dictionary=dictionary)
        assert model.retrieve_candidates(self.query, top_k=1)[0] == [dictionary.nil_id]
        assert model.evaluate(self.query)["recall@1"] == 1.0

    def test_nil_is_not_a_negative_of_itself(self) -> None:
        model = BM25(dictionary=dictionary)
        assert dictionary.nil_id not in model.retrieve_candidates(self.query, top_k=3, only_negative=True)[0]


@pytest.mark.retriever_bm25
class TestBM25EntitiesWithoutADescription:
    '''With query_type_for_candidate "description", an entity with none goes by its name.'''

    @pytest.fixture
    def model(self, tmp_path: Path) -> BM25:
        path = tmp_path / "dictionary.jsonl"
        path.write_text("\n".join(json.dumps(e) for e in [
            {"id": "1", "name": "NAIST"},
            {"id": "2", "name": "Ikoma", "description": "Ikoma is a city in Nara."},
        ]) + "\n")
        return BM25(dictionary=load_dictionary(str(path)), config=BM25.Config(query_type_for_candidate="description"))

    query = Dataset.from_list([{"id": "q", "text": "NAIST is in Ikoma.", "entities": [
        {"start": 0, "end": 5, "label": ["1"]},
    ]}])

    def test_is_not_indexed_as_none(self, model: BM25) -> None:
        # "NAIST: None" in the index matched any text saying "None"
        assert model.predict("None of them.", spans=[(0, 4)], top_k=1)[0][0].id != "1"

    def test_is_searched_for_by_its_name(self, model: BM25) -> None:
        assert model.retrieve_candidates(self.query, top_k=1)[0] == ["1"]
        assert model.evaluate(self.query)["recall@1"] == 1.0
