import tempfile
from importlib.resources import files

import numpy as np
import pytest
from datasets import load_dataset
from faiss import (
    METRIC_INNER_PRODUCT,
    METRIC_L2,
    IndexFlatIP,
    IndexFlatL2,
    IndexHNSWFlat,
)
from transformers import AutoTokenizer

import assets as test_data
from entity_linkings import load_dictionary

from .encoder import DualBERTModel
from .indexer import FaissIndexer
from .preprocessor import DualEncoderPreprocessor

model_name = 'google-bert/bert-base-uncased'
model = DualBERTModel(model_name_or_path=model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)
special_tokens = {"additional_special_tokens": ["[ENT]", "[START_ENT]", "[END_ENT]"]}
tokenizer.add_special_tokens(special_tokens)
model.resize_token_embeddings(len(tokenizer))

test_dataset_path = str(files(test_data).joinpath("dataset_toy.jsonl"))
dictionary_path = str(files(test_data).joinpath("dictionary_toy.jsonl"))
dictionary = load_dictionary(dictionary_path)
dataset = load_dataset("json", data_files={"test": test_dataset_path})['test']
preprocessor = DualEncoderPreprocessor(tokenizer, "[START_ENT]", "[END_ENT]", "[ENT]", 128, 128, 500)
processed_dictionary = preprocessor.dictionary_preprocess(dictionary)


class TestFaissIndexer:
    def test___init__(self) -> None:
        indexer = FaissIndexer(
            model = model,
            tokenizer=tokenizer,
            dictionary=processed_dictionary,
        )
        assert isinstance(indexer, FaissIndexer)
        assert indexer.model is model
        assert indexer.dictionary is processed_dictionary
        assert indexer.vector_size == model.hidden_size

    @pytest.mark.parametrize("metric",["inner_product", "cosine", "euclidean"])
    @pytest.mark.parametrize("use_hnsw",[True, False])
    def test_initialize(self, use_hnsw: bool, metric: str) -> None:
        indexer = FaissIndexer(
            model=model,
            tokenizer=tokenizer,
            dictionary=processed_dictionary,
            metric=metric,
            config=FaissIndexer.Config(use_hnsw=use_hnsw),
        )
        indexer._initialize()
        if use_hnsw:
            if metric == "euclidean":
                assert isinstance(indexer.index, IndexHNSWFlat) and indexer.index.metric_type == METRIC_L2
            else:
                assert isinstance(indexer.index, IndexHNSWFlat) and indexer.index.metric_type == METRIC_INNER_PRODUCT
        else:
            if metric == "euclidean":
                assert isinstance(indexer.index, IndexFlatL2)
            else:
                assert isinstance(indexer.index, IndexFlatIP)
        assert hasattr(indexer, "meta_ids_to_keys") and isinstance(indexer.meta_ids_to_keys, dict)
        assert len(indexer.meta_ids_to_keys) == indexer.index.ntotal == 0

    def test_build_index(self) -> None:
        indexer = FaissIndexer(
            model=model,
            tokenizer=tokenizer,
            dictionary=processed_dictionary,
        )
        indexer.build_index()
        assert isinstance(indexer.index, IndexFlatIP)
        assert isinstance(indexer.meta_ids_to_keys, dict)
        assert len(indexer.meta_ids_to_keys) == indexer.index.ntotal == len(dictionary)

    def test_build_index_refuses_a_missing_index_under_torchrun(self, monkeypatch: pytest.MonkeyPatch) -> None:
        indexer = FaissIndexer(model=model, tokenizer=tokenizer, dictionary=processed_dictionary)
        with tempfile.TemporaryDirectory() as tmpdir:
            monkeypatch.setenv("WORLD_SIZE", "2")
            with pytest.raises(FileNotFoundError, match="torchrun"):
                indexer.build_index(index_path=tmpdir)
            # An index that is there is still loaded under torchrun
            monkeypatch.setenv("WORLD_SIZE", "1")
            indexer.build_index(index_path=None)
            indexer.save_index(tmpdir)
            monkeypatch.setenv("WORLD_SIZE", "2")
            indexer.build_index(index_path=tmpdir)
            assert indexer.index.ntotal == len(dictionary)

    def test_build_index_under_torchrun_only_on_the_main_process(self, monkeypatch: pytest.MonkeyPatch) -> None:
        indexer = FaissIndexer(model=model, tokenizer=tokenizer, dictionary=processed_dictionary)
        monkeypatch.setenv("WORLD_SIZE", "2")
        monkeypatch.setenv("RANK", "1")
        with pytest.raises(RuntimeError, match="only the main process"):
            indexer.build_index(index_path=None)
        monkeypatch.setenv("RANK", "0")
        indexer.build_index(index_path=None)
        assert indexer.index.ntotal == len(dictionary)

    def test_build_index_builds_a_missing_index_in_a_single_process(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        indexer = FaissIndexer(model=model, tokenizer=tokenizer, dictionary=processed_dictionary)
        with tempfile.TemporaryDirectory() as tmpdir:
            indexer.build_index(index_path=tmpdir)
        assert indexer.index.ntotal == len(dictionary)

    @pytest.mark.parametrize("top_k", [0, 2, 5, 10])
    def test_search_knn(self, top_k: int) -> None:
        indexer = FaissIndexer(
            model=model,
            tokenizer=tokenizer,
            dictionary=processed_dictionary,
            config=FaissIndexer.Config(index_batch_size=2),
        )
        indexer.build_index()
        for data in dataset:
            query = data['text']
            if top_k <= 0:
                with pytest.raises(RuntimeError) as re:
                    indexer.search_knn(query, top_k)
                assert isinstance(re.value, RuntimeError)
                assert str(re.value) == "K is zero or under zero."
                break
            else:
                distances, indices = indexer.search_knn(query, top_k=top_k)
                assert isinstance(distances, np.ndarray) and isinstance(indices, list)
                if top_k > len(dictionary):
                    assert distances.shape[0] == len(indices) == 1
                    assert distances.shape[1] == len(indices[0]) == len(dictionary)
                else:
                    assert distances.shape[0] == len(indices) == 1
                    assert distances.shape[1] == len(indices[0]) == top_k

    @pytest.mark.parametrize("top_k", [2, 4])
    def test_search_knn_negatives(self, top_k: int) -> None:
        indexer = FaissIndexer(
            model=model,
            tokenizer=tokenizer,
            dictionary=processed_dictionary,
        )
        indexer.build_index()
        for text, entities in zip(dataset['text'], dataset['entities']):
            for ent in entities:
                if 'label' not in ent:
                    continue
                query = text
                labels = ent["label"]
                _, indices = indexer.search_knn(query, top_k, ignore_ids=labels)
                for i, inds in enumerate(indices):
                    assert len(inds) == top_k
                    for ind in inds:
                        assert ind not in labels[i]

    @pytest.mark.parametrize("num_ignored", [1, len(dictionary) - 1, len(dictionary)])
    def test_search_knn_caps_k_by_what_is_left_after_ignoring(self, num_ignored: int) -> None:
        # The ignored ids are fetched on top of top_k, which used to push K past the
        # number of vectors held. Faiss pads those rows with -1, and -1 is not a key of
        # meta_ids_to_keys.
        indexer = FaissIndexer(
            model=model,
            tokenizer=tokenizer,
            dictionary=processed_dictionary,
        )
        indexer.build_index()
        ignore_ids = [dictionary.get_entity_ids()[:num_ignored]]

        _, indices = indexer.search_knn(["Steve Jobs"], len(dictionary), ignore_ids=ignore_ids)

        assert len(indices[0]) == len(dictionary) - num_ignored
        assert not set(indices[0]) & set(ignore_ids[0])

    def test_save_and_load(self) -> None:
        indexer = FaissIndexer(
            model=model,
            tokenizer=tokenizer,
            dictionary=processed_dictionary,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            indexer.build_index(tmpdir)
            loaded_indexer = FaissIndexer(
                model=model,
                tokenizer=tokenizer,
                dictionary=processed_dictionary,
            )
            loaded_indexer.build_index(tmpdir)
            assert indexer.dictionary and loaded_indexer.dictionary
            assert indexer.meta_ids_to_keys == loaded_indexer.meta_ids_to_keys
            assert indexer.dictionary.id_to_index == loaded_indexer.dictionary.id_to_index

    def test_initialize_sets_hnsw_parameters(self) -> None:
        indexer = FaissIndexer(
            model=model,
            tokenizer=tokenizer,
            dictionary=processed_dictionary,
            config=FaissIndexer.Config(use_hnsw=True, n_hubs=16, ef_construction=64, ef_search=48),
        )
        indexer._initialize()
        assert indexer.index.hnsw.nb_neighbors(1) == 16
        assert indexer.index.hnsw.efConstruction == 64
        assert indexer.index.hnsw.efSearch == 48

    def test_search_knn_with_hnsw_widens_the_search_to_k(self, monkeypatch: pytest.MonkeyPatch) -> None:
        indexer = FaissIndexer(
            model=model,
            tokenizer=tokenizer,
            dictionary=processed_dictionary,
            config=FaissIndexer.Config(use_hnsw=True, ef_search=1),
        )
        indexer.build_index()
        breadths = []
        search = indexer.index.search

        def _search(x, k, params=None):  # type: ignore[no-untyped-def]
            breadths.append(params.efSearch)
            return search(x, k, params=params)

        monkeypatch.setattr(indexer.index, "search", _search)
        _, indices = indexer.search_knn(["Steve Jobs"], top_k=len(dictionary))
        assert breadths == [len(dictionary)]
        assert len(indices[0]) == len(dictionary)

    def test_load_applies_the_current_ef_search(self) -> None:
        indexer = FaissIndexer(
            model=model,
            tokenizer=tokenizer,
            dictionary=processed_dictionary,
            config=FaissIndexer.Config(use_hnsw=True, ef_search=16),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            indexer.build_index()
            indexer.save_index(tmpdir)
            loaded_indexer = FaissIndexer(
                model=model,
                tokenizer=tokenizer,
                dictionary=processed_dictionary,
                config=FaissIndexer.Config(use_hnsw=True, ef_search=256),
            )
            loaded_indexer.build_index(tmpdir)
        assert isinstance(loaded_indexer.index, IndexHNSWFlat)
        assert loaded_indexer.index.hnsw.efSearch == 256
    def test_len(self) -> None:
        indexer = FaissIndexer(
            model=model,
            tokenizer=tokenizer,
            dictionary=processed_dictionary,
        )
        indexer.build_index()
        assert len(indexer) == len(dictionary)
