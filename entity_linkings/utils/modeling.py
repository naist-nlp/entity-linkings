from typing import Any, Optional

from transformers import AutoConfig, AutoModel, PreTrainedModel, T5EncoderModel

ENCODER_DECODER_MODELS = {
    "T5Config": T5EncoderModel,
}


class ModelConfig(dict):
    """A config mapping that also answers to attribute access.

    transformers 5's Trainer sets ``model.config.use_cache`` as it starts up, which a
    plain dict cannot take. Reads fall through to the mapping, so the subscripts the
    models already use keep working.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name: str, value: Any) -> None:
        # Held as an instance attribute rather than an entry, so that what the Trainer
        # writes here stays out of the mapping that save_pretrained dumps.
        object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        # The Trainer's logging callbacks (e.g. MLflow) read the model config through this
        # method, as PretrainedConfig provides it.
        return dict(self)


def from_pretrained(model_cls: Any, model_name_or_path: str, **kwargs: Any) -> Any:
    '''model_cls.from_pretrained, reading safetensors wherever the Hub has them.

    Some models on the Hub, such as allenai/longformer-large-4096, hold only a
    pytorch_model.bin in their main branch, in the format of PyTorch before 1.6, and their
    safetensors in a conversion pull request. Recent transformers read the former with
    ``torch.load(weights_only=True)``, which refuses that format, unless asked for
    safetensors. A model with none anywhere is read as transformers reads it by default.
    '''
    try:
        return model_cls.from_pretrained(model_name_or_path, use_safetensors=True, **kwargs)
    except OSError:
        return model_cls.from_pretrained(model_name_or_path, **kwargs)


def load_model(model_name_or_path: str, attn_implementation: Optional[str] = None) -> PreTrainedModel:
    '''
    Args:
        attn_implementation: Passed on to from_pretrained, e.g. "flash_attention_2" or
            "kernels-community/flash-attn2". None leaves the choice to transformers (SDPA).
    '''
    model_config = AutoConfig.from_pretrained(model_name_or_path)
    # Not part of config.json, so a model saved with one comes back with the default
    kwargs: dict[str, Any] = {"attn_implementation": attn_implementation} if attn_implementation is not None else {}

    if type(model_config).__name__ in ENCODER_DECODER_MODELS:
        model_cls = ENCODER_DECODER_MODELS.get(type(model_config).__name__, None)
        if not model_cls:
            raise NotImplementedError(f"Encoder-decoder models are not supported. {model_config}")
        model = from_pretrained(model_cls, model_name_or_path, config=model_config, **kwargs)
    else:
        if model_config.is_encoder_decoder:
            raise NotImplementedError(f"Encoder-decoder models are not supported. {model_config}")
        model = from_pretrained(AutoModel, model_name_or_path, config=model_config, **kwargs)
    return model


def load_weights_into(model: PreTrainedModel, directory: str) -> None:
    '''Copy the weights saved by model.save_pretrained(directory) into model, in place.

    For a model that wraps an encoder of transformers: the encoder is saved in the layout
    of transformers, whose parameter names lack the wrapper's prefix ("encoder."), so the
    Trainer cannot load such a checkpoint into the wrapper itself.
    '''
    model.load_state_dict(load_model(directory).state_dict())
