
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoModelForSeq2SeqLM

from .reader import CheckpointWrapper, EncoderWrapper, FusionDecoder

MODELS = ["hf-internal-testing/tiny-random-T5ForConditionalGeneration"]


def mock_input(
        batch_size: int = 2,
        num_candidates: int = 3,
        seq_length: int = 10,
        vocab_size: int = 100
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_ids = torch.randint(0, vocab_size, (batch_size, num_candidates, seq_length))
    attention_mask = torch.ones((batch_size, num_candidates, seq_length), dtype=torch.long)
    labels = torch.randint(0, vocab_size, (batch_size, seq_length))
    return input_ids, attention_mask, labels


class TestEncoderWrapper:
    @pytest.mark.parametrize("model_name", MODELS)
    @pytest.mark.parametrize("use_checkpoint", [True, False])
    def test__init__(self, model_name: str, use_checkpoint: bool) -> None:
        t5 = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        encoder_wrapper = EncoderWrapper(t5.get_encoder(), use_checkpoint=use_checkpoint)
        assert isinstance(encoder_wrapper, EncoderWrapper)
        assert encoder_wrapper.main_input_name == "input_ids"
        assert hasattr(encoder_wrapper, "encoder")
        for module in encoder_wrapper.encoder.block:
            assert isinstance(module, CheckpointWrapper)
            assert hasattr(module, "forward")
            assert module.use_checkpoint == use_checkpoint

    @pytest.mark.parametrize("model_name", MODELS)
    @pytest.mark.parametrize("use_checkpoint", [True, False])
    def test_forward(self, model_name: str, use_checkpoint: bool) -> None:
        t5 = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        encoder_wrapper = EncoderWrapper(t5.get_encoder(), use_checkpoint=use_checkpoint)
        input_ids, attention_mask, _ = mock_input()
        encoder_wrapper.n_passages = input_ids.size(1)
        input_ids = input_ids.view(input_ids.size(0), -1)
        attention_mask = attention_mask.view(attention_mask.size(0), -1)
        outputs = encoder_wrapper(input_ids=input_ids, attention_mask=attention_mask)
        assert hasattr(outputs, "last_hidden_state")


class TestFusionDecoder:
    @pytest.mark.parametrize("model_name", MODELS)
    def test__init__(self, model_name: str) -> None:
        t5 = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        model = FusionDecoder(t5.config)
        model.load_t5(t5.state_dict())
        assert isinstance(model, FusionDecoder)
        assert isinstance(model.encoder, EncoderWrapper)

    @pytest.mark.parametrize("model_name", MODELS)
    def test_forward(self, model_name: str) -> None:
        t5 = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        model = FusionDecoder(t5.config)
        model.load_t5(t5.state_dict())

        input_ids, attention_mask, labels = mock_input()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        assert hasattr(outputs, "loss")
        assert hasattr(outputs, "logits")

    @pytest.mark.parametrize("model_name", MODELS)
    def test_generate(self, model_name: str) -> None:
        t5 = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        model = FusionDecoder(t5.config)
        model.load_t5(t5.state_dict())
        input_ids, attention_mask, _ = mock_input()
        generated_ids = model.generate(input_ids=input_ids, attention_mask=attention_mask)
        assert generated_ids.size(0) == input_ids.size(0)
        assert 3 <= generated_ids.size(1) <= 201

    @pytest.mark.parametrize("model_name", MODELS)
    def test_save_pretrained(self, model_name: str, tmp_path: pytest.TempPathFactory) -> None:
        t5 = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        model = FusionDecoder(t5.config)
        model.load_t5(t5.state_dict())

        save_dir = tmp_path / "fusioned_model"
        model.save_pretrained(save_dir)
        loaded_model = FusionDecoder.from_pretrained(save_dir)
        assert isinstance(loaded_model, FusionDecoder)
        assert isinstance(loaded_model.encoder, EncoderWrapper)
        for block in loaded_model.encoder.encoder.block:
            assert isinstance(block, CheckpointWrapper)


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.data_ptr() == b.data_ptr()


@pytest.fixture
def flan_like_t5(tmp_path: Path) -> str:
    '''A tiny T5 saved as FLAN-T5 is: its lm_head not the input embeddings, and not scaled.'''
    t5 = AutoModelForSeq2SeqLM.from_pretrained(MODELS[0])
    t5.lm_head.weight = torch.nn.Parameter(torch.randn_like(t5.shared.weight))
    t5.all_tied_weights_keys.pop("lm_head.weight", None)
    t5.config.scale_decoder_outputs = False
    path = str(tmp_path / "flan_like_t5")
    t5.save_pretrained(path)
    return path


class TestFusionDecoderWeights:
    def test_reads_a_saved_model_with_the_encoder_unwrapped(self, tmp_path: Path) -> None:
        t5 = AutoModelForSeq2SeqLM.from_pretrained(MODELS[0])
        model = FusionDecoder(t5.config)
        model.load_t5(t5.state_dict())
        expected = {k: v.clone() for k, v in model.state_dict().items()}
        # As a FusionDecoder was saved before: its encoder as a plain T5's
        model.unwrap_encoder()
        model.save_pretrained(tmp_path / "unwrapped")

        loaded = FusionDecoder.from_pretrained(tmp_path / "unwrapped")
        assert isinstance(loaded.encoder, EncoderWrapper)
        actual = loaded.state_dict()
        assert actual.keys() == expected.keys()
        for name, weights in expected.items():
            torch.testing.assert_close(actual[name], weights, rtol=0, atol=0, msg=name)

    @pytest.mark.parametrize("source", ["unwrapped", "base"])
    def test_saves_the_encoder_wrapped_whatever_it_was_read_from(
        self, tmp_path: Path, flan_like_t5: str, source: str
    ) -> None:
        if source == "unwrapped":
            model = FusionDecoder.from_pretrained(flan_like_t5)
            model.unwrap_encoder()
            model.save_pretrained(tmp_path / "unwrapped")
            path = str(tmp_path / "unwrapped")
        else:
            path = flan_like_t5
        FusionDecoder.from_pretrained(path).save_pretrained(tmp_path / "saved")
        # Versions before key_mapping read only the wrapped names
        keys = load_file(tmp_path / "saved" / "model.safetensors").keys()
        assert "encoder.encoder.block.0.module.layer.0.SelfAttention.q.weight" in keys
        assert not [k for k in keys if k.startswith("encoder.block.")]

    def test_reads_a_base_t5_keeping_its_own_lm_head(self, flan_like_t5: str) -> None:
        saved = AutoModelForSeq2SeqLM.from_pretrained(flan_like_t5).state_dict()
        model = FusionDecoder.from_pretrained(flan_like_t5)
        assert not model.ties_lm_head()
        assert not same(model.lm_head.weight, model.shared.weight)
        assert same(model.encoder.embed_tokens.weight, model.shared.weight)
        torch.testing.assert_close(model.shared.weight, saved["shared.weight"], rtol=0, atol=0)
        torch.testing.assert_close(model.lm_head.weight, saved["lm_head.weight"], rtol=0, atol=0)

    def test_resizing_keeps_the_lm_head(self, flan_like_t5: str) -> None:
        saved = AutoModelForSeq2SeqLM.from_pretrained(flan_like_t5).state_dict()
        model = FusionDecoder.from_pretrained(flan_like_t5)
        rows = model.shared.weight.size(0)
        model.resize_token_embeddings(rows + 3)
        assert model.shared.weight.size(0) == model.lm_head.weight.size(0) == rows + 3
        assert not same(model.lm_head.weight, model.shared.weight)
        assert same(model.encoder.embed_tokens.weight, model.shared.weight)
        torch.testing.assert_close(model.shared.weight[:rows], saved["shared.weight"], rtol=0, atol=0)
        torch.testing.assert_close(model.lm_head.weight[:rows], saved["lm_head.weight"], rtol=0, atol=0)

    def test_load_t5_keeps_the_lm_head(self, flan_like_t5: str) -> None:
        t5 = AutoModelForSeq2SeqLM.from_pretrained(flan_like_t5)
        model = FusionDecoder(t5.config)
        model.load_t5(t5.state_dict())
        assert not same(model.lm_head.weight, model.shared.weight)
        torch.testing.assert_close(model.shared.weight, t5.shared.weight, rtol=0, atol=0)
        torch.testing.assert_close(model.lm_head.weight, t5.lm_head.weight, rtol=0, atol=0)

    def test_save_and_load_keep_the_lm_head(self, flan_like_t5: str, tmp_path: Path) -> None:
        model = FusionDecoder.from_pretrained(flan_like_t5)
        model.resize_token_embeddings(model.shared.weight.size(0) + 3)
        model.save_pretrained(tmp_path / "saved")
        loaded = FusionDecoder.from_pretrained(tmp_path / "saved")
        assert not loaded.ties_lm_head()
        assert not same(loaded.lm_head.weight, loaded.shared.weight)
        expected, actual = model.state_dict(), loaded.state_dict()
        assert actual.keys() == expected.keys()
        for name, weights in expected.items():
            torch.testing.assert_close(actual[name], weights, rtol=0, atol=0, msg=name)

    def test_the_original_t5_keeps_its_lm_head_tied(self) -> None:
        model = FusionDecoder.from_pretrained(MODELS[0])
        assert model.ties_lm_head()
        assert same(model.lm_head.weight, model.shared.weight)
        model.resize_token_embeddings(model.shared.weight.size(0) + 2)
        assert same(model.lm_head.weight, model.shared.weight)
