import json
import os
import tempfile
from importlib.resources import files

import pytest
from datasets import load_dataset
from transformers import PreTrainedTokenizerBase
from transformers.trainer_utils import TrainOutput

import assets as test_data
from entity_linkings import load_dictionary
from entity_linkings.trainer import TrainingArguments

from ..base import CONFIG_NAME
from .encoder import TextEmbeddingModel
from .textembedding import TEXTEMBEDDING

TEXT_EMBEDDING_MODELS = ["hf-internal-testing/tiny-random-BertModel"]

dataset_path = str(files(test_data).joinpath("dataset_toy.jsonl"))
dictionary_path = str(files(test_data).joinpath("dictionary_toy.jsonl"))
dictionary = load_dictionary(dictionary_path)
dataset = load_dataset("json", data_files={"test": dataset_path})['test']

@pytest.mark.retriever_text_embedding
class TestSpanEntityRetrieverForTextEmbedding:
    @pytest.mark.parametrize("model_name", TEXT_EMBEDDING_MODELS)
    def test__init__(self, model_name: str) -> None:
        model = TEXTEMBEDDING(
            dictionary=dictionary,
            config=TEXTEMBEDDING.Config(model_name_or_path=model_name)
        )
        assert isinstance(model, TEXTEMBEDDING)
        assert isinstance(model.tokenizer, PreTrainedTokenizerBase)
        assert isinstance(model.encoder, TextEmbeddingModel)
        assert model.config.ent_start_token in model.tokenizer.all_special_tokens
        assert model.config.ent_start_token in model.tokenizer.all_special_tokens
        assert model.config.entity_token in model.tokenizer.all_special_tokens
        assert model.config.nil_token in model.tokenizer.all_special_tokens
        assert model.config.model_name_or_path == model_name
        for processed in model.dictionary:
            assert "encoding" in processed
            assert "input_ids" in processed["encoding"]
            assert "attention_mask" in processed["encoding"]

    @pytest.mark.parametrize("max_context_length", [128, 16])
    def test_convert_to_queries_matches_one_query_at_a_time(self, max_context_length: int) -> None:
        model = TEXTEMBEDDING(
            dictionary=dictionary,
            config=TEXTEMBEDDING.Config(model_name_or_path=TEXT_EMBEDDING_MODELS[0], max_context_length=max_context_length)
        )
        contexts = [(example["text"], ent["start"], ent["end"]) for example in dataset for ent in example["entities"]]
        expected = [dict(model.convert_to_query(*context)) for context in contexts]
        assert [dict(query) for query in model.convert_to_queries(contexts)] == expected
        assert model.convert_to_queries([]) == []

    @pytest.mark.parametrize("with_candidates", [False, True])
    def test_dataset_preprocess_matches_one_mention_at_a_time(self, with_candidates: bool) -> None:
        model = TEXTEMBEDDING(dictionary=dictionary, config=TEXTEMBEDDING.Config(model_name_or_path=TEXT_EMBEDDING_MODELS[0], max_context_length=16))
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

    @pytest.mark.parametrize("max_candidate_length", [128, 4])
    def test_dictionary_encodings_match_one_candidate_at_a_time(self, max_candidate_length: int) -> None:
        model = TEXTEMBEDDING(
            dictionary=dictionary,
            config=TEXTEMBEDDING.Config(model_name_or_path=TEXT_EMBEDDING_MODELS[0], max_candidate_length=max_candidate_length)
        )
        for entity in model.dictionary:
            expected = dict(model.preprocessor.process_candidate(entity["name"], entity["description"]))
            assert entity["encoding"] == expected

    @pytest.mark.parametrize("model_name", TEXT_EMBEDDING_MODELS)
    def test_train(self, model_name: str) -> None:
        model = TEXTEMBEDDING(dictionary=dictionary, config=TEXTEMBEDDING.Config(model_name_or_path=model_name))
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

    def test_save_pretrained_round_trip_without_training(self) -> None:
        # A model set up from the Hub can be saved once, then run without its YAML
        config = TEXTEMBEDDING.Config(model_name_or_path=TEXT_EMBEDDING_MODELS[0], max_context_length=32, prefix_context="q: ")
        model = TEXTEMBEDDING(dictionary=dictionary, config=config)
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            loaded = TEXTEMBEDDING.from_pretrained(tmpdir, dictionary)
            assert loaded.config.max_context_length == 32
            assert loaded.config.prefix_context == "q: "
            assert len(loaded.tokenizer) == len(model.tokenizer)
            for name, param in model.encoder.state_dict().items():
                assert (loaded.encoder.state_dict()[name] == param).all()

    def test_the_saved_retriever_config_sets_the_encoder(self) -> None:
        # The encoder keeps no config of its own, so editing retriever_config.json is enough
        model = TEXTEMBEDDING(dictionary=dictionary, config=TEXTEMBEDDING.Config(model_name_or_path=TEXT_EMBEDDING_MODELS[0]))
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            assert not os.path.exists(os.path.join(tmpdir, "encoder_config.json"))
            config_path = os.path.join(tmpdir, CONFIG_NAME)
            saved = json.load(open(config_path))
            saved.update(pooling="first", distance="cosine", temperature=0.05)
            json.dump(saved, open(config_path, "w"))

            loaded = TEXTEMBEDDING.from_pretrained(tmpdir, dictionary)
            assert loaded.encoder.config["pooling"] == "first"
            assert loaded.encoder.distance == "cosine"
            assert loaded.encoder.temperature == 0.05

    def test_from_pretrained_takes_the_config_trained_with(self) -> None:
        # Evaluating or indexing a trained model must not depend on the YAML it was trained with
        config = TEXTEMBEDDING.Config(model_name_or_path=TEXT_EMBEDDING_MODELS[0], max_context_length=32, prefix_context="q: ")
        model = TEXTEMBEDDING(dictionary=dictionary, config=config)
        with tempfile.TemporaryDirectory() as tmpdir:
            model.train(
                train_dataset=dataset,
                training_args=TrainingArguments(
                    output_dir=tmpdir, num_train_epochs=1, per_device_train_batch_size=2,
                    logging_strategy="no", save_strategy="no", eval_strategy="no", remove_unused_columns=False,
                ),
            )
            loaded = TEXTEMBEDDING.from_pretrained(
                tmpdir, dictionary, indexer_config=TEXTEMBEDDING.IndexerConfig(search_batch_size=3), attn_implementation="eager",
            )
            assert isinstance(loaded, TEXTEMBEDDING)
            assert loaded.config.model_name_or_path == tmpdir
            assert loaded.config.max_context_length == 32
            assert loaded.config.prefix_context == "q: "
            assert loaded.indexer_config.search_batch_size == 3
            assert loaded.encoder.encoder.config._attn_implementation == "eager"

    @pytest.mark.parametrize("model_name", TEXT_EMBEDDING_MODELS)
    def test_train_with_gradient_checkpointing(self, model_name: str) -> None:
        model = TEXTEMBEDDING(dictionary=dictionary, config=TEXTEMBEDDING.Config(model_name_or_path=model_name))
        with tempfile.TemporaryDirectory() as tmpdir:
            result = model.train(
                train_dataset=dataset,
                training_args=TrainingArguments(
                    output_dir=tmpdir,
                    num_train_epochs=1,
                    per_device_train_batch_size=2,
                    logging_strategy="no",
                    save_strategy="no",
                    eval_strategy="no",
                    load_best_model_at_end=False,
                    remove_unused_columns=False,
                    gradient_checkpointing=True,
                )
            )
            assert isinstance(result, TrainOutput)
            assert model.encoder.is_gradient_checkpointing
    def test_train_without_inbatch_negatives(self) -> None:
        model = TEXTEMBEDDING(
            dictionary=dictionary,
            config=TEXTEMBEDDING.Config(model_name_or_path=TEXT_EMBEDDING_MODELS[0], inbatch_negatives=False),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            result = model.train(
                train_dataset=dataset,
                eval_dataset=dataset,
                num_hard_negatives=2,
                training_args=TrainingArguments(
                    output_dir=tmpdir,
                    num_train_epochs=1,
                    per_device_train_batch_size=4,
                    per_device_eval_batch_size=4,
                    logging_strategy="no",
                    save_strategy="no",
                    eval_strategy="no",
                    load_best_model_at_end=False,
                    remove_unused_columns=False,
                    eval_on_start=True,
                )
            )
            assert isinstance(result, TrainOutput)
            assert result.training_loss == result.training_loss  # not NaN

    def test_train_without_inbatch_negatives_needs_hard_negatives(self) -> None:
        model = TEXTEMBEDDING(
            dictionary=dictionary,
            config=TEXTEMBEDDING.Config(model_name_or_path=TEXT_EMBEDDING_MODELS[0], inbatch_negatives=False),
        )
        with tempfile.TemporaryDirectory() as tmpdir, pytest.raises(ValueError, match="num_hard_negatives"):
            model.train(train_dataset=dataset, num_hard_negatives=0, training_args=TrainingArguments(output_dir=tmpdir))

    @pytest.mark.parametrize("model_name", TEXT_EMBEDDING_MODELS)
    def test_evaluate(self, model_name: str) -> None:
        model = TEXTEMBEDDING(dictionary=dictionary, config=TEXTEMBEDDING.Config(model_name_or_path=model_name))
        metrics = model.evaluate(dataset)
        assert 'recall@1' in metrics
        assert 'recall@10' in metrics
        assert 'recall@50' in metrics
        assert 'recall@100' in metrics
        assert 'mrr@100' in metrics

    @pytest.mark.parametrize("model_name", TEXT_EMBEDDING_MODELS)
    def test_predict(self, model_name: str) -> None:
        model = TEXTEMBEDDING(dictionary=dictionary, config=TEXTEMBEDDING.Config(model_name_or_path=model_name))
        sentence = "Steve Jobs was found Apple."
        spans = [(21, 26)]
        top_k = 3
        predictions = model.predict(sentence, spans, top_k)
        assert isinstance(predictions, list)
        assert len(predictions) == len(spans)
        for preds in predictions:
            assert isinstance(preds, list)
            assert len(preds) == min(top_k, len(dictionary))

    @pytest.mark.parametrize("model_name", TEXT_EMBEDDING_MODELS)
    def test_retrieve_candidates(self, model_name: str) -> None:
        model = TEXTEMBEDDING(dictionary=dictionary, config=TEXTEMBEDDING.Config(model_name_or_path=model_name))
        top_k = 3
        candidate_lists = model.retrieve_candidates(dataset, top_k=top_k, batch_size=1, negative=True)
        assert isinstance(candidate_lists, list)
        assert len(candidate_lists) == len(dataset)
        for candidates in candidate_lists:
            assert isinstance(candidates, list)
            assert len(candidates) == top_k
            for candidate in candidates:
                assert isinstance(candidate, str)
