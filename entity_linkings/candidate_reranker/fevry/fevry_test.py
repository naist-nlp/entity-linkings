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

from .fevry import FEVRY

MODELS = ["hf-internal-testing/tiny-random-BertModel"]
dictionary_path = str(files(test_data).joinpath("dictionary_toy.jsonl"))
dictionary = load_dictionary(dictionary_path)
dataset_path = str(files(test_data).joinpath("dataset_toy.jsonl"))
dataset = load_dataset("json", data_files={"test": dataset_path})['test']
retriever_cls = get_retrievers("bm25")
retriever = retriever_cls(dictionary=dictionary)


@pytest.mark.reranker_fevry
class TestFEVRY:
    def test___init__(self) -> None:
        model_cls = get_rerankers("fevry")
        model = model_cls(retriever=retriever, config=FEVRY.Config(model_name_or_path=MODELS[0]))
        assert isinstance(model, FEVRY)
        assert model.config.model_name_or_path == MODELS[0]
        assert "[NIL]" in model.tokenizer.all_special_tokens
        assert model.config.max_context_length == 128
        assert model.config.context_window_chars == 500

    def test_train(self) -> None:
        model = FEVRY(retriever=retriever, config=FEVRY.Config(model_name_or_path=MODELS[0]))
        with tempfile.TemporaryDirectory() as tmpdir:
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

    def test_a_saved_model_refuses_another_dictionary(self, tmp_path: Path) -> None:
        model = FEVRY(retriever=retriever, config=FEVRY.Config(model_name_or_path=MODELS[0]))
        model.save_pretrained(str(tmp_path / "model"))
        FEVRY.from_pretrained(str(tmp_path / "model"), retriever)

        smaller_path = tmp_path / "dictionary.jsonl"
        smaller_path.write_text("".join(open(dictionary_path).readlines()[:3]))
        smaller = load_dictionary(str(smaller_path))
        with pytest.raises(ValueError, match="entities"):
            FEVRY.from_pretrained(str(tmp_path / "model"), retriever_cls(dictionary=smaller))

    def test_evaluate(self) -> None:
        model = FEVRY(retriever=retriever, config=FEVRY.Config(model_name_or_path=MODELS[0]))
        metrics = model.evaluate(dataset, num_candidates=3, batch_size=2)
        assert 'top1_accuracy' in metrics

    def test_predict(self) -> None:
        sentence = "Apple is looking at buying U.K. startup for $1 billion"
        spans = [(0,5), (27,30), (44,52)]
        model = FEVRY(retriever=retriever, config=FEVRY.Config(model_name_or_path=MODELS[0]))
        predictions = model.predict(sentence, spans=spans, num_candidates=3)
        assert isinstance(predictions, list)
        assert len(predictions) == len(spans)
        for preds in predictions:
            assert isinstance(preds, BaseSystemOutput)
            assert preds.id is not None and preds.start is not None and preds.end is not None
