from importlib.resources import files

import pytest
from datasets import load_dataset

import assets as test_data
from entity_linkings import load_dictionary

from .entity_dictionary import EntityDictionary

dictionary_path = str(files(test_data).joinpath("dictionary_toy.jsonl"))


class TestEntityDictionary:
    def test__init__(self) -> None:
        dictionary = load_dataset("json", data_files=dictionary_path, split="train")
        dictionary = EntityDictionary(dictionary)
        assert isinstance(dictionary, EntityDictionary)
        assert dictionary.cache_dir is None
        assert dictionary.nil_id == "-1"
        assert dictionary.nil_name == "[NIL]"
        assert dictionary.nil_description == "[NIL] is an entity that does not exist in this dictionary."
        assert dictionary.id_to_index == {"000011": 0, "000012": 1, "000013": 2, "000014": 3, "000015": 4, "-1": 5}
        assert isinstance(dictionary("000012"), dict) and dictionary("000012")["name"] == "Apple"
        assert isinstance(dictionary[0], dict) and dictionary[0]["name"] == "Google"
        assert len(dictionary) == 6

    def test_get_entity_ids(self) -> None:
        dictionary = load_dictionary(dictionary_path)
        ids = dictionary.get_entity_ids()
        assert isinstance(ids, list)
        assert ids == ["000011", "000012", "000013", "000014", "000015", "-1"]

    def test_get_entity_names(self) -> None:
        dictionary = load_dictionary(dictionary_path)
        names = dictionary.get_entity_names()
        assert isinstance(names, list)
        assert len(names) == len(dictionary)
        assert names[0] == "Google"
        assert names[1] == "Apple"
        assert names[2] == "Meta"
        assert names[3] == "Amazon"
        assert names[4] == "Microsoft"
        assert names[5] == "[NIL]"

    def test_get_entity_descriptions(self) -> None:
        dictionary = load_dictionary(dictionary_path)
        descriptions = dictionary.get_entity_descriptions()
        assert isinstance(descriptions, list)
        assert len(descriptions) == len(dictionary)
        assert descriptions[0] == "Google is a global company"
        assert descriptions[1] == "Apple is a global company"
        assert descriptions[2] == "Meta is a global company"
        assert descriptions[3] == "Amazon is a global company"
        assert descriptions[4] == "Microsoft is a global company"
        assert descriptions[5] == "[NIL] is an entity that does not exist in this dictionary."

    def test_convert_description(self) -> None:
        dictionary = load_dictionary(dictionary_path)
        description = dictionary.convert_description("TestEntity", "This is a test entity.")
        assert description == "This is a test entity."
        description = dictionary.convert_description("TestEntity", None)
        assert description == "TestEntity is an entity in this dictionary."

    def test_iter(self) -> None:
        dictionary = load_dictionary(dictionary_path)
        for i, entity in enumerate(dictionary):
            assert isinstance(entity, dict)



def test_with_encoding_leaves_the_original_alone() -> None:
    # A reranker is built from its retriever's dictionary and encodes entities its own
    # way. Writing that back would hand the retriever the wrong encodings, which only
    # shows up later, when the retriever gets around to building its index.
    dictionary = load_dictionary(dictionary_path)
    assert "encoding" not in dictionary[0]

    encoded = dictionary.with_encoding(lambda names, descriptions: [{"input_ids": [1, 2, 3]} for _ in names])

    assert encoded is not dictionary
    assert "encoding" not in dictionary[0]
    assert encoded[0]["encoding"] == {"input_ids": [1, 2, 3]}
    assert encoded.id_to_index == dictionary.id_to_index


def test_with_encoding_hands_each_entity_its_own_encoding() -> None:
    dictionary = load_dictionary(dictionary_path)

    encoded = dictionary.with_encoding(
        lambda names, descriptions: [{"input_ids": [len(name), len(description)]} for name, description in zip(names, descriptions)]
    )

    for original, entity in zip(dictionary, encoded):
        description = dictionary.convert_description(original["name"], original["description"])
        assert entity["id"] == original["id"]
        assert entity["description"] == description
        assert entity["encoding"] == {"input_ids": [len(original["name"]), len(description)]}


def test_with_encoding_refuses_a_count_that_does_not_line_up() -> None:
    dictionary = load_dictionary(dictionary_path)
    with pytest.raises(ValueError, match="encodings for"):
        dictionary.with_encoding(lambda names, descriptions: [{"input_ids": [1]}])


def test_with_encoding_writes_the_models_nil_entry() -> None:
    dictionary = load_dictionary(dictionary_path)
    original_names = dictionary.get_entity_names()

    encoded = dictionary.with_encoding(
        lambda names, descriptions: [{"text": f"{name}|{description}"} for name, description in zip(names, descriptions)],
        nil_name="<UNK>",
        nil_description="<UNK> は辞書にないエンティティ",
    )

    nil_index = dictionary.id_to_index[dictionary.nil_id]
    assert encoded[nil_index]["name"] == "<UNK>"
    assert encoded[nil_index]["encoding"] == {"text": "<UNK>|<UNK> は辞書にないエンティティ"}
    assert encoded.get_entity_names()[:nil_index] == original_names[:nil_index]
    assert encoded.nil_name == "<UNK>"
    assert encoded.nil_description == "<UNK> は辞書にないエンティティ"
    assert encoded.get_from_title("unknown title")["id"] == dictionary.nil_id
    # The original keeps its own NIL entry.
    assert dictionary(dictionary.nil_id)["name"] == "[NIL]"
    assert dictionary.get_from_title("unknown title")["name"] == "[NIL]"
