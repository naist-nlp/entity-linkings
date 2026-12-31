import os
import tempfile

import pytest
import torch

from .encoder import DualBERTModel

BERT_MODELS = [
    "hf-internal-testing/tiny-random-BertModel",
    "hf-internal-testing/tiny-random-DebertaV2Model",
    "hf-internal-testing/tiny-random-RobertaModel",
    "hf-internal-testing/tiny-random-ModernBertModel",
]

def mock_model_inputs(
        batch_size: int = 2,
        num_candidates: int = 4,
        seq_length: int = 10,
        vocab_size: int = 100,
    ) -> dict[str, torch.Tensor]:
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_length))
    attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long)
    candidates_input_ids = torch.randint(0, vocab_size, (num_candidates, seq_length))
    candidates_attention_mask = torch.ones((num_candidates, seq_length), dtype=torch.long)
    labels = torch.randint(0, num_candidates, (batch_size,))
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "candidates_input_ids": candidates_input_ids,
        "candidates_attention_mask": candidates_attention_mask,
        "labels": labels
    }


class TestDualBERTModel:
    def test__init__(self) -> None:
        model = DualBERTModel(BERT_MODELS[0])
        assert isinstance(model, DualBERTModel)
        assert model.distance == "inner_product"
        assert model.config == {
            "model_name_or_path": BERT_MODELS[0],
            "pooling": "first",
            "distance": "inner_product",
            "temperature": 1.0
        }

    @pytest.mark.parametrize("model_name", BERT_MODELS)
    def test_encode(self, model_name: str) -> None:
        model = DualBERTModel(model_name)
        model_inputs = mock_model_inputs()
        with torch.no_grad():
            mention_outputs = model.encode_mention(
                model_inputs["input_ids"],
                model_inputs["attention_mask"],
            )
            assert mention_outputs.size() == (2, model.hidden_size)

            candidate_outputs = model.encode_candidate(
                model_inputs["candidates_input_ids"],
                model_inputs["candidates_attention_mask"],
            )
            assert candidate_outputs.size() == (4, model.hidden_size)

    @pytest.mark.parametrize("model_name", BERT_MODELS)
    def test_forward(self, model_name: str) -> None:
        model = DualBERTModel(model_name, pooling="mean", distance="euclidean")
        model_inputs = mock_model_inputs()
        with torch.no_grad():
            loss, logits = model(**model_inputs)
            assert loss.size() == torch.Size([])
            assert logits.size() == (2, 4)

    @pytest.mark.parametrize("model_name", BERT_MODELS)
    def test_gradient_checkpointing(self, model_name: str) -> None:
        model = DualBERTModel(model_name)
        assert not model.is_gradient_checkpointing
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        assert model.mention_encoder.is_gradient_checkpointing
        assert model.candidate_encoder.is_gradient_checkpointing

        model.train()
        loss, _ = model(**mock_model_inputs())
        loss.backward()
        assert any(p.grad is not None for p in model.mention_encoder.parameters())
        assert any(p.grad is not None for p in model.candidate_encoder.parameters())

        model.gradient_checkpointing_disable()
        assert not model.mention_encoder.is_gradient_checkpointing
        assert not model.candidate_encoder.is_gradient_checkpointing

    def test_resize_token_embeddings(self) -> None:
        model = DualBERTModel(BERT_MODELS[0], pooling="mean", distance="cosine")
        model.resize_token_embeddings(100)
        assert model.mention_encoder.config.vocab_size == 100
        assert model.candidate_encoder.config.vocab_size == 100

    def test_save_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = DualBERTModel(BERT_MODELS[0], pooling="mean", distance="cosine")
            model.resize_token_embeddings(100)
            model.save_pretrained(tmpdir)
            assert not os.path.exists(os.path.join(tmpdir, "encoder_config.json"))
            new_model = DualBERTModel.from_pretrained(tmpdir, pooling="mean", distance="cosine")
            assert new_model.distance == "cosine"
            assert new_model.mention_encoder.config.vocab_size == 100
            assert new_model.candidate_encoder.config.vocab_size == 100

    def test_attn_implementation(self) -> None:
        # eager stands in for flash attention, which needs a GPU
        model = DualBERTModel(BERT_MODELS[3], attn_implementation="eager")
        assert model.mention_encoder.config._attn_implementation == "eager"
        assert model.candidate_encoder.config._attn_implementation == "eager"
        assert "attn_implementation" not in model.config
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            new_model = DualBERTModel.from_pretrained(tmpdir, attn_implementation="eager")
            assert new_model.mention_encoder.config._attn_implementation == "eager"
            assert new_model.candidate_encoder.config._attn_implementation == "eager"
            # Not saved with the model, so it comes back with the default
            assert DualBERTModel.from_pretrained(tmpdir).mention_encoder.config._attn_implementation != "eager"
