import tempfile
from importlib.resources import files

import pytest
from datasets import Dataset, load_dataset
from transformers import BertTokenizerFast
from transformers.trainer_utils import TrainOutput

import assets as test_data
from entity_linkings import load_dictionary
from entity_linkings.trainer import TrainingArguments
from entity_linkings.utils import BaseSystemOutput

from .dualencoder import DUALENCODER
from .encoder import DualBERTModel

BERT_MODELS = ["hf-internal-testing/tiny-random-BertModel"]

dataset_path = str(files(test_data).joinpath("dataset_toy.jsonl"))
dictionary_path = str(files(test_data).joinpath("dictionary_toy.jsonl"))
dictionary = load_dictionary(dictionary_path)
dataset = load_dataset("json", data_files={"test": dataset_path})['test']


@pytest.mark.retriever_dual_encoder
class TestSpanEntityRetrieverForDualEncoder:
    def test__init__(self) -> None:
        model = DUALENCODER(
            dictionary=dictionary,
            config=DUALENCODER.Config(model_name_or_path=BERT_MODELS[0])
        )
        assert isinstance(model, DUALENCODER)
        assert model.config.ent_start_token in model.tokenizer.all_special_tokens
        assert model.config.ent_start_token in model.tokenizer.all_special_tokens
        assert model.config.entity_token in model.tokenizer.all_special_tokens
        assert model.config.nil_token in model.tokenizer.all_special_tokens
        assert isinstance(model.encoder, DualBERTModel)
        assert isinstance(model.tokenizer, BertTokenizerFast)
        assert model.config.model_name_or_path == BERT_MODELS[0]
        for processed in model.dictionary:
            assert "encoding" in processed
            assert "input_ids" in processed["encoding"]
            assert "attention_mask" in processed["encoding"]

    @pytest.mark.parametrize("max_context_length", [128, 16])
    def test_convert_to_queries_matches_one_query_at_a_time(self, max_context_length: int) -> None:
        model = DUALENCODER(
            dictionary=dictionary,
            config=DUALENCODER.Config(model_name_or_path=BERT_MODELS[0], max_context_length=max_context_length)
        )
        contexts = [(example["text"], ent["start"], ent["end"]) for example in dataset for ent in example["entities"]]
        expected = [dict(model.convert_to_query(*context)) for context in contexts]
        assert [dict(query) for query in model.convert_to_queries(contexts)] == expected
        assert model.convert_to_queries([]) == []

    @pytest.mark.parametrize("with_candidates", [False, True])
    def test_dataset_preprocess_matches_one_mention_at_a_time(self, with_candidates: bool) -> None:
        model = DUALENCODER(dictionary=dictionary, config=DUALENCODER.Config(model_name_or_path=BERT_MODELS[0], max_context_length=16))
        flatten = model.preprocessor.data_flatten(dataset)
        candidates = [[f"id-{i}", "000012"] for i in range(len(flatten))] if with_candidates else None
        expected = [
            dict(model.preprocessor.process_context(
                row["text"], row["entity"]["start"], row["entity"]["end"],
                candidates[i] if candidates else None, row["entity"]["label"],
            ))
            for i, row in enumerate(flatten)
        ]
        assert list(model.preprocessor.dataset_preprocess(dataset, candidates)) == expected

    @pytest.mark.parametrize("max_candidate_length", [50, 4])
    def test_dictionary_encodings_match_one_candidate_at_a_time(self, max_candidate_length: int) -> None:
        model = DUALENCODER(
            dictionary=dictionary,
            config=DUALENCODER.Config(model_name_or_path=BERT_MODELS[0], max_candidate_length=max_candidate_length)
        )
        for entity in model.dictionary:
            expected = dict(model.preprocessor.process_candidate(entity["name"], entity["description"]))
            assert entity["encoding"] == expected

    def test_train(self) -> None:
        model = DUALENCODER(dictionary=dictionary)
        with tempfile.TemporaryDirectory() as tmpdir:
            result = model.train(
                train_dataset=dataset,
                eval_dataset=dataset,
                num_hard_negatives=2,
                training_args=TrainingArguments(
                    output_dir=tmpdir,
                    num_train_epochs=1,
                    per_device_train_batch_size=2,
                    per_device_eval_batch_size=2,
                    logging_strategy="no",
                    save_strategy="no",
                    eval_strategy="no",
                    remove_unused_columns=False,
                    eval_on_start=True
                )
            )
            assert isinstance(result, TrainOutput)
            assert hasattr(result, 'metrics')

    def test_evaluate(self) -> None:
        model = DUALENCODER(dictionary=dictionary)
        metrics = model.evaluate(dataset)
        assert 'recall@1' in metrics
        assert 'recall@10' in metrics
        assert 'recall@50' in metrics
        assert 'recall@100' in metrics
        assert 'mrr@100' in metrics

    def test_predict(self) -> None:
        model = DUALENCODER(dictionary=dictionary)
        sentence = "Steve Jobs was found Apple."
        spans = [(21, 26)]
        top_k = 3
        predictions = model.predict(sentence, spans, top_k)
        assert isinstance(predictions, list)
        assert len(predictions) == len(spans)
        for preds in predictions:
            assert isinstance(preds, list)
            assert len(preds) == min(top_k, len(dictionary))
            for pred in preds:
                assert isinstance(pred, BaseSystemOutput)
                assert pred.id is not None and pred.start is not None and pred.end is not None

    @pytest.mark.parametrize("batch_size", [1, 2, 32])
    def test_retrieve_candidates_advances_the_bar_by_query_count(
        self, monkeypatch: pytest.MonkeyPatch, batch_size: int
    ) -> None:
        # The bar was advanced by len(queries[i]), the length of one query *string*, so
        # it drifted apart from its total as soon as a query was shorter than the batch.
        advanced = []

        class RecordingBar:
            def __init__(self, total: int, desc: str = "") -> None:
                self.total = total

            def update(self, n: int = 1) -> None:
                advanced.append(n)

            def close(self) -> None:
                pass

        bars: list[RecordingBar] = []

        def _tqdm(total: int, desc: str = "") -> RecordingBar:
            bar = RecordingBar(total, desc)
            bars.append(bar)
            return bar

        monkeypatch.setattr("entity_linkings.candidate_retriever.dualencoder.dualencoder.tqdm", _tqdm)
        model = DUALENCODER(dictionary=dictionary)

        model.retrieve_candidates(dataset, top_k=3, batch_size=batch_size)

        assert sum(advanced) == bars[0].total

    def test_retrieve_candidates(self) -> None:
        model = DUALENCODER(dictionary=dictionary)
        top_k = 3
        candidate_lists = model.retrieve_candidates(dataset, top_k=top_k, batch_size=1, negative=True)
        assert isinstance(candidate_lists, list)
        assert len(candidate_lists) == len(dataset)
        for candidates in candidate_lists:
            assert isinstance(candidates, list)
            assert len(candidates) == top_k
            for candidate in candidates:
                assert isinstance(candidate, str)


@pytest.mark.retriever_dual_encoder
class TestDualEncoderLabelsMissingFromTheDictionary:
    '''A gold label missing from the dictionary resolves to NIL, and is compared as NIL.'''

    def test_nil_is_not_a_negative_of_itself(self) -> None:
        model = DUALENCODER(dictionary=dictionary, config=DUALENCODER.Config(model_name_or_path=BERT_MODELS[0]))
        query = Dataset.from_list([{"id": "q", "text": "Something unknown here", "entities": [
            {"start": 0, "end": 9, "label": ["missing-from-the-dictionary"]},
        ]}])
        assert dictionary.nil_id not in model.retrieve_candidates(query, top_k=5, only_negative=True)[0]
