import json
import shutil
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import MagicMock

import pytest
import torch
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

import assets as test_data
from entity_linkings import get_rerankers, get_retrievers, load_dictionary
from entity_linkings.candidate_reranker import RerankerBase
from entity_linkings.candidate_retriever import RetrieverBase

from . import hub
from .hub import resolve_saved_model

dictionary = load_dictionary(str(files(test_data).joinpath("dictionary_toy.jsonl")))
bm25 = get_retrievers("bm25")(dictionary=dictionary)

# Each model with weights, with a config that differs from the defaults
RETRIEVERS: dict[str, dict[str, Any]] = {
    "dualencoder": {"model_name_or_path": "hf-internal-testing/tiny-random-BertModel", "max_context_length": 32},
    "textembedding": {"model_name_or_path": "hf-internal-testing/tiny-random-BertModel", "max_context_length": 32},
    "e5bm25": {"model_name_or_path": "hf-internal-testing/tiny-random-BertModel", "max_context_length": 32},
}
RERANKERS: dict[str, dict[str, Any]] = {
    "crossencoder": {"model_name_or_path": "hf-internal-testing/tiny-random-BertModel", "max_context_length": 64},
    "fevry": {"model_name_or_path": "hf-internal-testing/tiny-random-BertModel", "max_context_length": 64},
    "extend": {"model_name_or_path": "hf-internal-testing/tiny-random-LongformerModel", "max_context_length": 64},
    "fusioned": {"model_name_or_path": "hf-internal-testing/tiny-random-T5ForConditionalGeneration", "max_context_length": 64},
}


class FakeHub:
    '''The Hub as a directory per repository, in place of what hub.py reaches it with.'''
    def __init__(self, root: Path) -> None:
        self.root = root
        self.repos: dict[str, dict[str, Any]] = {}

    def repo_dir(self, repo_id: str) -> Path:
        if repo_id not in self.repos:
            raise RepositoryNotFoundError(f"{repo_id} not found", response=MagicMock())
        return self.root / repo_id

    def hf_hub_download(self, repo_id: str, filename: str, token: Optional[str] = None) -> str:
        path = self.repo_dir(repo_id) / filename
        if not path.is_file():
            raise EntryNotFoundError(f"{filename} not in {repo_id}")
        return str(path)

    def snapshot_download(self, repo_id: str, token: Optional[str] = None) -> str:
        return str(self.repo_dir(repo_id))

    def api(self, token: Optional[str] = None) -> Any:
        def create_repo(repo_id: str, private: bool = False, exist_ok: bool = False) -> None:
            self.repos.setdefault(repo_id, {"private": private})
            (self.root / repo_id).mkdir(parents=True, exist_ok=True)

        def upload_folder(repo_id: str, folder_path: str, commit_message: str) -> Any:
            shutil.copytree(folder_path, self.repo_dir(repo_id), dirs_exist_ok=True)
            self.repos[repo_id]["commit_message"] = commit_message
            return SimpleNamespace(repo_url=f"https://huggingface.co/{repo_id}")

        return SimpleNamespace(create_repo=create_repo, upload_folder=upload_folder)


@pytest.fixture
def fake_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    fake = FakeHub(tmp_path / "hub")
    monkeypatch.setattr(hub, "hf_hub_download", fake.hf_hub_download)
    monkeypatch.setattr(hub, "snapshot_download", fake.snapshot_download)
    monkeypatch.setattr(hub, "HfApi", fake.api)
    return fake


def assert_same_weights(loaded: torch.nn.Module, model: torch.nn.Module) -> None:
    expected, actual = model.state_dict(), loaded.state_dict()
    assert actual.keys() == expected.keys()
    for name, weights in expected.items():
        torch.testing.assert_close(actual[name], weights, msg=name)


@pytest.mark.parametrize("retriever_id", list(RETRIEVERS))
def test_a_pushed_retriever_loads_by_its_repository_id(fake_hub: FakeHub, retriever_id: str) -> None:
    retriever_cls = get_retrievers(retriever_id)
    model = retriever_cls(dictionary, config=retriever_cls.Config(**RETRIEVERS[retriever_id]))
    assert model.push_to_hub("user/retriever", private=True) == "https://huggingface.co/user/retriever"
    assert fake_hub.repos["user/retriever"] == {"private": True, "commit_message": f"Upload {retriever_cls.__name__}"}

    loaded = retriever_cls.from_pretrained("user/retriever", dictionary)
    assert loaded.config.max_context_length == 32
    assert len(loaded.tokenizer) == len(model.tokenizer)
    assert_same_weights(loaded.encoder, model.encoder)


@pytest.mark.parametrize("reranker_id", list(RERANKERS))
def test_a_pushed_reranker_loads_by_its_repository_id(fake_hub: FakeHub, reranker_id: str) -> None:
    reranker_cls = get_rerankers(reranker_id)
    model = reranker_cls(bm25, config=reranker_cls.Config(**RERANKERS[reranker_id]))
    model.push_to_hub("user/reranker")

    loaded = reranker_cls.from_pretrained("user/reranker", bm25)
    assert loaded.config.max_context_length == 64
    assert len(loaded.tokenizer) == len(model.tokenizer)
    assert_same_weights(loaded.model, model.model)


@pytest.mark.parametrize("retriever_id", list(RETRIEVERS))
def test_a_pushed_retriever_can_be_trained_from(fake_hub: FakeHub, retriever_id: str) -> None:
    # As --retriever_model_name_or_path of the training CLI, which configures it from the YAML
    retriever_cls = get_retrievers(retriever_id)
    model = retriever_cls(dictionary, config=retriever_cls.Config(**RETRIEVERS[retriever_id]))
    model.push_to_hub("user/retriever")

    loaded = retriever_cls(dictionary, config=retriever_cls.Config(model_name_or_path="user/retriever"))
    assert loaded.config.model_name_or_path == str(fake_hub.root / "user/retriever")
    assert_same_weights(loaded.encoder, model.encoder)


@pytest.mark.parametrize("reranker_id", list(RERANKERS))
def test_a_pushed_reranker_can_be_trained_from(fake_hub: FakeHub, reranker_id: str) -> None:
    reranker_cls = get_rerankers(reranker_id)
    model = reranker_cls(bm25, config=reranker_cls.Config(**RERANKERS[reranker_id]))
    model.push_to_hub("user/reranker")

    loaded = reranker_cls(bm25, config=reranker_cls.Config(model_name_or_path="user/reranker"))
    assert loaded.config.model_name_or_path == str(fake_hub.root / "user/reranker")
    assert_same_weights(loaded.model, model.model)


def test_a_pushed_model_takes_no_other_config(fake_hub: FakeHub) -> None:
    fake_hub.api().create_repo("user/retriever")
    (fake_hub.root / "user/retriever" / RetrieverBase.CONFIG_NAME).write_text(json.dumps({"retriever": "RetrieverBase"}))
    with pytest.raises(ValueError):
        RetrieverBase.load_config("user/retriever", model={"no_such_field": 1})


@pytest.mark.parametrize("model", [RetrieverBase(dictionary), bm25, RerankerBase(bm25)], ids=lambda m: type(m).__name__)
def test_a_model_that_cannot_be_saved_leaves_no_repository(fake_hub: FakeHub, model: Any) -> None:
    with pytest.raises(NotImplementedError):
        model.push_to_hub("user/model")
    assert fake_hub.repos == {}


@pytest.mark.parametrize("model_name_or_path", [
    "hf-internal-testing/tiny-random-BertModel",  # a base model, with no retriever_config.json
    "no-such-user-zz/no-such-repo",
    "gpt-4o-mini",  # ChatEL's API model
    "/no/such/path",
])
def test_ids_other_than_a_pushed_model_are_left_as_they_are(model_name_or_path: str) -> None:
    # On the real Hub, as it is what tells these apart
    assert resolve_saved_model(model_name_or_path, RetrieverBase.CONFIG_NAME) == model_name_or_path
