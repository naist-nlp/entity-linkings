import abc
import copy
import os
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional, TypedDict

import datasets
from datasets import Dataset
from transformers import TrainingArguments


class Entity(TypedDict):
    id: str
    name: str
    description: str
    label_id: int
    encoding: Optional[dict[str, list[int]]]


@dataclass
class EntityDictionaryConfig(datasets.BuilderConfig):
    """BuilderConfig for EntityDictionary."""
    name: Optional[str] = None
    version: Optional[datasets.Version] = None
    description: Optional[str] = None


class EntityDictionary(abc.ABC):
    '''The entities to link mentions to, with the NIL entity added at the end.

    Usually made with load_dictionary. An entity is looked up by its id with
    ``dictionary(entity_id)``, and by its position with ``dictionary[index]``. Each one is a
    dict with its ``id``, ``name`` and ``description``, and, in the copy a model encodes
    (see with_encoding), its ``encoding``.

    Args:
        dictionary: The entities, with an ``id``, a ``name`` and a ``description`` each.
        nil_id: The id of the NIL entity, which the ids missing from the dictionary
            resolve to.
        nil_name: The name of the NIL entity.
        nil_description: The description of the NIL entity.
        default_description: The description of an entity that has none, formatted with
            its ``name``.
        cache_dir: Where the datasets library caches what it processes.
    '''
    def __init__(
            self,
            dictionary: Dataset,
            nil_id: str = "-1",
            nil_name: str = "[NIL]",
            nil_description: str = "[NIL] is an entity that does not exist in this dictionary.",
            default_description: str = """{name} is an entity in this dictionary.""",
            cache_dir: Optional[str|os.PathLike] = None,
        ) -> None:
        self.entity_dict = dictionary
        self.entity_dict = self.entity_dict.add_item({
            "id": nil_id,
            "name": nil_name,
            "description": nil_description
        })
        self.id_to_index = {id: i for i, id in enumerate(self.entity_dict["id"])}
        self.title_to_index = {title: i for i, title in enumerate(self.entity_dict["name"])}
        self.nil_id = nil_id
        self.nil_name = nil_name
        self.nil_description = nil_description
        self.default_description = default_description
        self.cache_dir = cache_dir

    def __call__(self, entity_id: str) -> Entity:
        '''The entity with the id entity_id, or the NIL entity if there is none.'''
        if entity_id in self.id_to_index:
            index = self.id_to_index[entity_id]
            return self.entity_dict[index]
        else:
            nil_index = self.id_to_index[self.nil_id]
            return self.entity_dict[nil_index]

    def __iter__(self) -> Iterator[Entity]:
        for value in self.entity_dict:
            yield value

    def __getitem__(self, idx: int) -> Entity:
        return self.entity_dict[idx]

    def __len__(self) -> int:
        return len(self.entity_dict)

    def __repr__(self) -> str:
        return self.entity_dict.__repr__()

    def get_label_id(self, entity_id: str) -> int:
        '''The position of the entity with the id entity_id, or of the NIL entity if there is none.'''
        if entity_id in self.id_to_index:
            return self.id_to_index[entity_id]
        else:
            return self.id_to_index[self.nil_id]

    def get_from_title(self, title: str) -> Entity:
        '''The entity named title, or the NIL entity if there is none. With several of that name, the last one.'''
        if title in self.title_to_index:
            index = self.title_to_index[title]
            return self.entity_dict[index]
        else:
            nil_index = self.title_to_index[self.nil_name]
            return self.entity_dict[nil_index]

    def get_entity_ids(self) -> list[str]:
        '''The ids of the entities, in their order, the NIL entity's last.'''
        return list(self.entity_dict["id"])

    def get_entity_names(self) -> list[str]:
        '''The names of the entities, in their order.'''
        return list(self.entity_dict["name"])

    def get_entity_descriptions(self) -> list[str]:
        '''The descriptions of the entities, in their order, as they are stored.'''
        return list(self.entity_dict["description"])

    def convert_description(self, name: str, description: Optional[str] = None) -> str:
        '''description, or default_description formatted with name if it is empty.'''
        if description:
            return description
        else:
            return self.default_description.format(name=name)

    def with_encoding(
            self,
            tokenizer_func: Callable[[list[str], list[str]], list[Any]],
            training_arguments: Optional[TrainingArguments] = None,
            nil_name: Optional[str] = None,
            nil_description: Optional[str] = None,
        ) -> "EntityDictionary":
        '''Return a copy carrying the encodings, leaving this dictionary as it was.

        Args:
            tokenizer_func: Encodes the entities of a batch, from their names and their
                descriptions, and returns one encoding for each.
            training_arguments: Under distributed training, encode on the main process
                first, so that the others read its cache.
            nil_name: The name to give the NIL entity in the copy.
            nil_description: The description to give the NIL entity in the copy.

        Returns:
            The copy, whose entities have an ``encoding``.

        `tokenizer_func` is handed the names and the descriptions of a whole batch and
        returns one encoding for each, so the tokenizer can be called once per batch.
        Called once per entity, most of the time goes into crossing into it, which adds
        up over millions of entities.

        A reranker is built from its retriever's dictionary, and the two encode an
        entity differently. Writing the encodings back here would hand the retriever
        the reranker's, which surfaces much later and far away, when the retriever
        builds its index.

        `nil_name` and `nil_description` replace the NIL entry's in the copy, so that it
        is written with the model's own NIL token.
        '''
        nil_entry = self._nil_entry(nil_name, nil_description)

        def preprocess(documents: Dataset, indices: list[int]) -> dict[str, list[Any]]:
            names = list(documents["name"])
            raw_descriptions = list(documents["description"])
            offset = self._nil_offset(indices) if nil_entry is not None else None
            if nil_entry is not None and offset is not None:
                names[offset], raw_descriptions[offset] = nil_entry
            descriptions = [self.convert_description(name, description) for name, description in zip(names, raw_descriptions)]
            encodings = tokenizer_func(names, descriptions)
            if len(encodings) != len(names):
                raise ValueError(f"tokenizer_func returned {len(encodings)} encodings for {len(names)} entities.")
            return {"id": list(documents["id"]), "name": names, "description": descriptions, "encoding": encodings}

        return self._map_encoding(preprocess, training_arguments, nil_entry)

    def _nil_entry(self, nil_name: Optional[str], nil_description: Optional[str]) -> Optional[tuple[str, str]]:
        '''The name and the description to give the NIL entry, or None to leave it as it is.'''
        if nil_name is None and nil_description is None:
            return None
        name = nil_name if nil_name is not None else self.nil_name
        description = nil_description if nil_description is not None else self.nil_description
        return name, description

    def _nil_offset(self, indices: list[int]) -> Optional[int]:
        '''Where the NIL entry sits in a batch of the map, if it is in it.

        A batched map hands over consecutive rows, so the NIL entry is found from the first
        index alone.
        '''
        offset = self.id_to_index[self.nil_id] - indices[0]
        return offset if 0 <= offset < len(indices) else None

    def _map_encoding(
            self,
            preprocess: Callable[[Dataset, list[int]], dict[str, list[Any]]],
            training_arguments: Optional[TrainingArguments] = None,
            nil_entry: Optional[tuple[str, str]] = None,
        ) -> "EntityDictionary":
        if training_arguments:
            with training_arguments.main_process_first(desc="dataset map pre-processing"):
                column_names = next(iter(self.entity_dict)).column_names
                dictionary = self.entity_dict.map(preprocess, batched=True, with_indices=True, remove_columns=column_names)
        else:
            column_names = self.entity_dict.column_names
            dictionary = self.entity_dict.map(preprocess, batched=True, with_indices=True, remove_columns=column_names)

        # The rows keep their order and their ids, so the index lookups carry over.
        encoded = copy.copy(self)
        encoded.entity_dict = dictionary
        if nil_entry is not None:
            # get_from_title falls back to the NIL entry by its name, so the title lookup
            # follows the new one. It is a fresh dict, as the copy shares this one's.
            nil_index = self.id_to_index[self.nil_id]
            title_to_index = dict(self.title_to_index)
            if title_to_index.get(self.nil_name) == nil_index:
                del title_to_index[self.nil_name]
            title_to_index[nil_entry[0]] = nil_index
            encoded.title_to_index = title_to_index
            encoded.nil_name, encoded.nil_description = nil_entry
        return encoded
