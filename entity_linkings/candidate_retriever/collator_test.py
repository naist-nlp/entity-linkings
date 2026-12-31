from importlib.resources import files

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

import assets as test_data
from entity_linkings import get_retrievers, load_dictionary

from .collator import CollatorForRetrieval

dictionary_path = str(files(test_data).joinpath("dictionary_toy.jsonl"))
dictionary = load_dictionary(dictionary_path)
dataset_path = str(files(test_data).joinpath("dataset_toy.jsonl"))
dataset = load_dataset("json", data_files={"test": dataset_path})['test']
retriever_cls = get_retrievers("dualencoder")
retriever = retriever_cls(dictionary=dictionary)
candidates_ids = retriever.retrieve_candidates(dataset, top_k=3, negative=True)

def test_CollatorForRetrieval() -> None:
    processed_dataset = retriever.preprocessor.dataset_preprocess(dataset, candidates_ids)
    collator = CollatorForRetrieval(retriever.tokenizer, dictionary=retriever.dictionary, num_hard_negatives=2)
    dataloader = DataLoader(processed_dataset, batch_size=2, collate_fn=collator)

    for batch in dataloader:
        assert "input_ids" in batch
        assert "attention_mask" in batch
        assert "token_type_ids" in batch
        assert "candidates_input_ids" in batch
        assert "candidates_attention_mask" in batch
        assert "candidates_token_type_ids" in batch
        assert "labels" in batch
        assert batch["input_ids"].size(0) == batch["attention_mask"].size(0) == batch["labels"].size(0) == 2
        assert batch["candidates_input_ids"].size(0) == batch["candidates_attention_mask"].size(0)
        assert batch["candidates_input_ids"].size(0) >= 2 and batch["candidates_input_ids"].size(0) <= 4
        assert batch['labels'].size() == (2, )


def mask_collator(**flags: bool) -> CollatorForRetrieval:
    return CollatorForRetrieval(retriever.tokenizer, dictionary=dictionary, **flags)


def test_no_masks_at_the_defaults() -> None:
    assert mask_collator().similarity_masks(["000011", "000012"], [[], []], ["000011", "000012"]) == {}


def test_without_inbatch_negatives_a_mention_sees_its_own_candidates_only() -> None:
    collator = mask_collator(inbatch_negatives=False)
    masks = collator.similarity_masks(
        ["000011", "000012"], [["000013"], ["000014", "000011"]], ["000011", "000012", "000013", "000014"]
    )
    assert masks["candidates_mask"].tolist() == [
        [True, False, True, False],
        [True, True, False, True],
    ]
def test_masks_follow_the_batch() -> None:
    processed_dataset = retriever.preprocessor.dataset_preprocess(dataset, candidates_ids)
    collator = CollatorForRetrieval(
        retriever.tokenizer, dictionary=retriever.dictionary, num_hard_negatives=2,
        inbatch_negatives=False,
    )
    for batch in DataLoader(processed_dataset, batch_size=2, collate_fn=collator):
        num_mentions, num_candidates = batch["labels"].size(0), batch["candidates_input_ids"].size(0)
        assert batch["candidates_mask"].shape == (num_mentions, num_candidates)
        # Each mention keeps its gold among its candidates
        assert batch["candidates_mask"][torch.arange(num_mentions), batch["labels"]].all()


def test_ids_resolving_to_nil_share_one_candidate() -> None:
    '''Ids missing from the dictionary all resolve to NIL. Deduplicated as written, they
    put several copies of the NIL entity in a batch, each a negative of the others.'''
    encoded = dictionary.with_encoding(
        lambda names, descriptions: [{"input_ids": [101, len(name), 102], "attention_mask": [1, 1, 1]} for name in names]
    )
    collator = CollatorForRetrieval(AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-BertModel"), dictionary=encoded)

    def feature(label: str) -> dict:
        return {"input_ids": [101, 5, 102], "attention_mask": [1, 1, 1], "labels": [label]}

    batch = collator([feature("missing-1"), feature("missing-2"), feature(dictionary.nil_id), feature("000011")])
    assert batch["candidates_input_ids"].size(0) == 2
    labels = batch["labels"].tolist()
    assert labels[0] == labels[1] == labels[2] != labels[3]
