from importlib.resources import files

import pytest
from datasets import load_dataset
from transformers import AutoTokenizer

import assets as test_data
from entity_linkings import get_retrievers, load_dictionary

from .preprocessor import FusionedPreprocessor

MODELS = ["hf-internal-testing/tiny-random-T5ForConditionalGeneration"]
dictionary_path = str(files(test_data).joinpath("dictionary_toy.jsonl"))
dictionary = load_dictionary(dictionary_path)
dataset_path = str(files(test_data).joinpath("dataset_toy.jsonl"))
dataset = load_dataset("json", data_files={"test": dataset_path})['test']
retriever_cls = get_retrievers("bm25")
retriever = retriever_cls(dictionary=dictionary)
candidates_ids = retriever.retrieve_candidates(dataset, top_k=3, only_negative=True)


class TestFusionedPreprocessor:
    def test_init(self) -> None:
        model_name = MODELS[0]
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        preprocessor = FusionedPreprocessor(
            tokenizer=tokenizer,
            ent_start_token="<extra_id_6>",
            ent_end_token="<extra_id_7>",
            title_token="<extra_id_2>",
            entity_token="<extra_id_4>",
        )
        assert preprocessor.title_token == "<extra_id_2>"
        assert preprocessor.ent_start_token == "<extra_id_6>"
        assert preprocessor.ent_end_token == "<extra_id_7>"
        assert preprocessor.entity_token == "<extra_id_4>"
        assert len(preprocessor.prefix_ids) == 0
        assert len(preprocessor.suffix_ids) == 1
        assert preprocessor.max_context_length == 249 # 250 - len(preprocessor.prefix_ids) - len(preprocessor.suffix_ids)
        assert preprocessor.offset_correction == len(preprocessor.prefix_ids)
        assert preprocessor.max_candidate_length == 100
        assert preprocessor.context_window_chars == 1000

    def test_dictionary_preprocess(self) -> None:
        tokenizer = AutoTokenizer.from_pretrained(MODELS[0])
        preprocessor = FusionedPreprocessor(
            tokenizer=tokenizer,
            ent_start_token="<extra_id_6>",
            ent_end_token="<extra_id_7>",
            title_token="<extra_id_2>",
            entity_token="<extra_id_4>",
        )
        processed_dictionary = preprocessor.dictionary_preprocess(dictionary)
        for entry in processed_dictionary:
            assert "encoding" in entry
            assert isinstance(entry["encoding"], list)
            tokens = tokenizer.convert_ids_to_tokens(entry["encoding"])
            assert tokens[0] == "<extra_id_2>"
            assert tokenizer.decode(entry["encoding"]) == f"<extra_id_2> {entry['name']}<extra_id_4> {entry['description']}"
            assert len(entry["encoding"]) <= 32

    @pytest.mark.parametrize("with_candidates", [False, True])
    def test_dataset_preprocess_matches_one_mention_at_a_time(self, with_candidates: bool) -> None:
        tokenizer = AutoTokenizer.from_pretrained(MODELS[0])
        preprocessor = FusionedPreprocessor(
            tokenizer=tokenizer,
            ent_start_token="<extra_id_6>",
            ent_end_token="<extra_id_7>",
            title_token="<extra_id_2>",
            entity_token="<extra_id_4>",
            max_context_length=16,
        )
        candidates = candidates_ids if with_candidates else None
        expected = [
            dict(preprocessor.process_context(
                row["text"], row["entity"]["start"], row["entity"]["end"],
                candidates[i] if candidates else None, row["entity"]["label"],
            ))
            for i, row in enumerate(preprocessor.data_flatten(dataset))
        ]
        assert list(preprocessor.dataset_preprocess(dataset, candidates)) == expected

    def test_process_context_keeps_the_mention_without_special_tokens(self) -> None:
        # Written out as the encoding was built before the tokenizer was called once per batch
        tokenizer = AutoTokenizer.from_pretrained(MODELS[0])
        preprocessor = FusionedPreprocessor(
            tokenizer=tokenizer,
            ent_start_token="<extra_id_6>",
            ent_end_token="<extra_id_7>",
            title_token="<extra_id_2>",
            entity_token="<extra_id_4>",
            max_context_length=16,
        )
        for row in preprocessor.data_flatten(dataset):
            encodings = preprocessor.process_context(row["text"], row["entity"]["start"], row["entity"]["end"])
            assert encodings["input_ids"].count(preprocessor.start_marker_id) == 1
            assert encodings["input_ids"].count(preprocessor.end_marker_id) == 1
            assert len(encodings["input_ids"]) <= 16
            assert encodings["attention_mask"] == [1] * len(encodings["input_ids"])
            assert set(encodings.keys()) == {"input_ids", "attention_mask"}

    @pytest.mark.parametrize("max_candidate_length", [100, 4])
    def test_dictionary_preprocess_matches_one_candidate_at_a_time(self, max_candidate_length: int) -> None:
        tokenizer = AutoTokenizer.from_pretrained(MODELS[0])
        preprocessor = FusionedPreprocessor(
            tokenizer=tokenizer,
            ent_start_token="<extra_id_6>",
            ent_end_token="<extra_id_7>",
            title_token="<extra_id_2>",
            entity_token="<extra_id_4>",
            max_candidate_length=max_candidate_length,
        )
        for entry in preprocessor.dictionary_preprocess(dictionary):
            # How each candidate was encoded before the tokenizer was called once per batch
            expected = tokenizer.encode(
                "<extra_id_2>" + entry["name"] + "<extra_id_4>" + entry["description"],
                truncation=True,
                add_special_tokens=False,
                max_length=max_candidate_length,
            )
            assert entry["encoding"] == expected


    def test_process_context(self) -> None:
        tokenizer = AutoTokenizer.from_pretrained(MODELS[0])
        preprocessor = FusionedPreprocessor(
            tokenizer=tokenizer,
            ent_start_token="<extra_id_6>",
            ent_end_token="<extra_id_7>",
            title_token="<extra_id_2>",
            entity_token="<extra_id_4>",
        )
        text = dataset['text'][0]
        entity = dataset['entities'][0][0]
        encodings = preprocessor.process_context(text, entity['start'], entity['end'])
        assert "input_ids" in encodings
        assert "attention_mask" in encodings
        assert "start_positions" not in encodings
        assert "end_positions" not in encodings
        start_pos = encodings['input_ids'].index(preprocessor.start_marker_id)
        end_pos = encodings['input_ids'].index(preprocessor.end_marker_id)
        mention_ids = encodings['input_ids'][start_pos: end_pos + 1]
        mention_text = text[entity['start']: entity['end']]
        decoded_mention = tokenizer.decode(mention_ids, skip_special_tokens=False).replace(" ", "")
        expected_mention = f"{preprocessor.ent_start_token}{mention_text}{preprocessor.ent_end_token}".replace(" ", "")
        assert decoded_mention == expected_mention
        assert len(encodings["input_ids"]) == len(encodings["attention_mask"])
        assert len(encodings["input_ids"]) <= preprocessor.max_context_length

