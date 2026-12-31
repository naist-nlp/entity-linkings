import json
import os
import tempfile
from importlib.resources import files
from pathlib import Path

import pytest

import assets as test_data
from entity_linkings import load_dictionary

from .base import CONFIG_NAME, IndexerBase, RetrieverBase

dictionary_path = str(files(test_data).joinpath("dictionary_toy.jsonl"))
dictionary = load_dictionary(dictionary_path)


def test_IndexerBase() -> None:
    indexer = IndexerBase(dictionary=dictionary)
    assert isinstance(indexer, IndexerBase)
    assert indexer.dictionary == dictionary

def test_RetrieverBase() -> None:
    linker = RetrieverBase(dictionary=dictionary)
    assert isinstance(linker, RetrieverBase)
    assert hasattr(linker, 'config')
    assert isinstance(linker.config, RetrieverBase.Config)


def test_load_config_reads_the_saved_config(tmp_path: Path) -> None:
    linker = RetrieverBase(dictionary=dictionary, config=RetrieverBase.Config(model_name_or_path="base"))
    linker.save_config(str(tmp_path))
    saved = json.loads((tmp_path / CONFIG_NAME).read_text())
    assert saved == {"retriever": "RetrieverBase", "model_name_or_path": "base"}

    config = RetrieverBase.load_config(str(tmp_path))
    assert config.model_name_or_path == str(tmp_path)
    # The model path may also come from the config, as without --retriever_model_name_or_path
    assert RetrieverBase.load_config(None, model={"model_name_or_path": str(tmp_path)}).model_name_or_path == str(tmp_path)


def test_a_saved_config_takes_no_other() -> None:
    from .dualencoder import DUALENCODER
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, CONFIG_NAME), "w") as f:
            json.dump({"retriever": "DUALENCODER", "max_context_length": 32}, f)
        assert DUALENCODER.load_config(tmpdir).max_context_length == 32
        # It could differ from what the model was trained with
        with pytest.raises(ValueError):
            DUALENCODER.load_config(tmpdir, model={"max_context_length": 64})


def test_training_from_a_saved_config_changes_only_the_values_given(tmp_path: Path) -> None:
    from .dualencoder import DUALENCODER
    (tmp_path / CONFIG_NAME).write_text(json.dumps({"retriever": "DUALENCODER", "max_context_length": 32, "temperature": 0.5}))
    config = DUALENCODER.load_config(str(tmp_path), model={"temperature": 0.1}, override=True)
    assert (config.max_context_length, config.temperature) == (32, 0.1)
    # Without any, the saved config is kept as it is rather than replaced by the defaults
    assert DUALENCODER.load_config(str(tmp_path), model={}, override=True).max_context_length == 32
    with pytest.raises(TypeError):
        DUALENCODER.load_config(str(tmp_path), model={"no_such_field": 1}, override=True)


def test_load_config_drops_fields_the_config_no_longer_has(tmp_path: Path) -> None:
    # e.g. attn_implementation, which a retriever saved before it moved out of the config holds
    (tmp_path / CONFIG_NAME).write_text(json.dumps({"retriever": "RetrieverBase", "attn_implementation": "eager"}))
    assert RetrieverBase.load_config(str(tmp_path)).model_name_or_path == str(tmp_path)


def test_load_config_without_a_saved_config(tmp_path: Path) -> None:
    config = RetrieverBase.load_config(str(tmp_path), model={})
    assert config.model_name_or_path == str(tmp_path)
    with pytest.raises(TypeError):
        RetrieverBase.load_config(str(tmp_path), model={"no_such_field": 1})


def test_load_config_refuses_another_retriever(tmp_path: Path) -> None:
    (tmp_path / CONFIG_NAME).write_text(json.dumps({"retriever": "BM25", "model_name_or_path": "x"}))
    with pytest.raises(ValueError):
        RetrieverBase.load_config(str(tmp_path))


def test_save_pretrained_is_left_to_retrievers_with_weights(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError):
        RetrieverBase(dictionary=dictionary).save_pretrained(str(tmp_path))


def test_one_indexer_config_serves_every_retriever() -> None:
    from .bm25 import BM25
    from .bm25.indexer import BM25Indexer
    from .dualencoder import DUALENCODER
    from .dualencoder.indexer import FaissIndexer
    values = {"search_batch_size": 8, "index_batch_size": 16, "use_hnsw": True, "n_threads": 2}
    dense = DUALENCODER.make_indexer_config(values)
    assert isinstance(dense, FaissIndexer.Config)
    assert (dense.search_batch_size, dense.index_batch_size, dense.use_hnsw) == (8, 16, True)
    # The fields BM25's indexer does not have are skipped, and those it has are taken
    sparse = BM25.make_indexer_config(values)
    assert isinstance(sparse, BM25Indexer.Config)
    assert (sparse.search_batch_size, sparse.n_threads) == (8, 2)
    # A key no indexer has is most likely misspelt
    with pytest.raises(TypeError):
        DUALENCODER.make_indexer_config({"index_bacth_size": 16})
    # Without one, each indexer keeps its own defaults
    assert BM25.make_indexer_config(None).search_batch_size == 1024


def test_indexer_config_is_not_saved(tmp_path: Path) -> None:
    linker = RetrieverBase(dictionary=dictionary, indexer_config=RetrieverBase.IndexerConfig(search_batch_size=4))
    assert linker.indexer_config.search_batch_size == 4
    linker.save_config(str(tmp_path))
    assert "search_batch_size" not in json.loads((tmp_path / CONFIG_NAME).read_text())
