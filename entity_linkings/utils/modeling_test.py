import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel

from .modeling import ModelConfig, from_pretrained

TINY_MODEL = "hf-internal-testing/tiny-random-BertModel"


def test_model_config_to_dict_returns_only_the_mapping() -> None:
    # The Trainer's logging callbacks call model.config.to_dict(); what the Trainer sets
    # as attributes (use_cache) must stay out of it, as it stays out of save_pretrained.
    config = ModelConfig({"pooling": "mean", "temperature": 1.0})
    config.use_cache = False

    assert config.to_dict() == {"pooling": "mean", "temperature": 1.0}
    assert type(config.to_dict()) is dict


class TestFromPretrained:
    def test_asks_for_safetensors_first(self) -> None:
        calls: list[dict[str, Any]] = []

        class Model:
            @classmethod
            def from_pretrained(cls, name: str, **kwargs: Any) -> str:
                calls.append(kwargs)
                return name

        assert from_pretrained(Model, "some/model", config="c") == "some/model"
        assert calls == [{"use_safetensors": True, "config": "c"}]

    def test_reads_a_model_without_safetensors(self, tmp_path: Path) -> None:
        model = AutoModel.from_pretrained(TINY_MODEL)
        # Written by hand: recent transformers save safetensors whatever they are told
        model.config.save_pretrained(tmp_path)
        torch.save(model.state_dict(), tmp_path / "pytorch_model.bin")
        assert sorted(os.listdir(tmp_path)) == ["config.json", "pytorch_model.bin"]

        loaded = from_pretrained(AutoModel, str(tmp_path))
        expected = model.state_dict()
        for name, weights in loaded.state_dict().items():
            torch.testing.assert_close(weights, expected[name], rtol=0, atol=0, msg=name)
