import json
import tempfile
from importlib.resources import files
from pathlib import Path

import pytest
from datasets import load_dataset
from transformers.trainer_utils import TrainOutput

import assets as test_data
from entity_linkings import get_rerankers, get_retrievers, load_dictionary
from entity_linkings.trainer import TrainingArguments
from entity_linkings.utils import BaseSystemOutput

from .fusioned import FUSIONED

MODELS = ["hf-internal-testing/tiny-random-T5ForConditionalGeneration"]
dataset_path = str(files(test_data).joinpath("dataset_toy_wo_candidates.jsonl"))
dictionary_path = str(files(test_data).joinpath("dictionary_toy.jsonl"))
dictionary = load_dictionary(dictionary_path)
dataset = load_dataset("json", data_files={"test": dataset_path})['test']
retriever_cls = get_retrievers("bm25")
retriever = retriever_cls(dictionary=dictionary)


@pytest.mark.reranker_fusioned
class TestFUSIONED:
    @pytest.mark.parametrize("use_checkpoint", [True, False])
    def test__init__(self, use_checkpoint: bool) -> None:
        model_cls = get_rerankers("fusioned")
        model = model_cls(
            retriever=retriever,
            config=FUSIONED.Config(model_name_or_path=MODELS[0], use_checkpoint=use_checkpoint)
        )
        assert isinstance(model, FUSIONED)
        assert hasattr(model, "config") and hasattr(model, "tokenizer") and hasattr(model, "dictionary")
        assert model.config.model_name_or_path == "hf-internal-testing/tiny-random-T5ForConditionalGeneration"
        assert model.config.max_context_length == 128
        assert model.config.max_candidate_length == 50
        assert model.config.context_window_chars == 500
        assert model.config.use_checkpoint == use_checkpoint
        assert model.config.num_beams == 3
        assert model.config.max_new_tokens == 200
        assert model.config.min_length == 1
        assert model.config.title_token == "<extra_id_2>"
        assert model.config.entity_token == "<extra_id_4>"
        assert model.config.ent_start_token == "<extra_id_6>"
        assert model.config.ent_end_token == "<extra_id_7>"
        for d in model.dictionary:
            assert "encoding" in d

    def test_load_config_ignores_the_removed_fields(self, caplog: pytest.LogCaptureFixture) -> None:
        # As a YAML written by entitylinkings-gen-config before 0.5.0 gives them
        removed = {
            "document_token": "<extra_id_0>", "passage_token": "<extra_id_1>",
            "description_token": "<extra_id_3>", "mention_token": "<extra_id_5>",
        }
        with caplog.at_level("WARNING"):
            config = FUSIONED.load_config(MODELS[0], model={**removed, "num_beams": 5})
        assert config.num_beams == 5
        assert not set(removed) & set(vars(config))
        assert "description_token" in caplog.text and "no longer has" in caplog.text

    def test_load_config_of_a_saved_model_with_the_removed_fields(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        # As one saved by 0.4.x holds them in its reranker_config.json
        model = FUSIONED(retriever=retriever, config=FUSIONED.Config(model_name_or_path=MODELS[0]))
        model.save_pretrained(str(tmp_path))
        config_path = tmp_path / FUSIONED.CONFIG_NAME
        saved = json.loads(config_path.read_text())
        config_path.write_text(json.dumps({**saved, "document_token": "<extra_id_0>", "mention_token": "<extra_id_5>"}))
        with caplog.at_level("WARNING"):
            loaded = FUSIONED.from_pretrained(str(tmp_path), retriever)
        assert loaded.config.entity_token == "<extra_id_4>"
        assert "document_token" in caplog.text

    @pytest.mark.parametrize("use_checkpoint", [True, False])
    def test_train(self, use_checkpoint: bool) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = FUSIONED(
                retriever=retriever,
                config=FUSIONED.Config(
                    model_name_or_path=MODELS[0],
                    use_checkpoint=use_checkpoint
                )
            )
            result = model.train(
                train_dataset=dataset,
                eval_dataset=dataset,
                num_candidates=3,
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

    @pytest.mark.parametrize("use_checkpoint", [True, False])
    def test_evaluate(self, use_checkpoint: bool) -> None:
        model = FUSIONED(
            retriever=retriever,
            config=FUSIONED.Config(model_name_or_path=MODELS[0], use_checkpoint=use_checkpoint)
        )
        metrics = model.evaluate(dataset, num_candidates=3, batch_size=1)
        assert 'top1_accuracy' in metrics

    @pytest.mark.parametrize("use_checkpoint", [True, False])
    def test_predict(self, use_checkpoint: bool) -> None:
        sentence = "Apple is looking at buying U.K. startup for $1 billion"
        spans = [(0,5), (27,30), (44,52)]
        model = FUSIONED(
            retriever=retriever,
            config=FUSIONED.Config(model_name_or_path=MODELS[0], use_checkpoint=use_checkpoint)
        )
        predictions = model.predict(sentence, spans=spans, num_candidates=3)
        assert isinstance(predictions, list)
        for preds in predictions:
            assert isinstance(preds, BaseSystemOutput)
            assert preds.id is not None and preds.start is not None and preds.end is not None

