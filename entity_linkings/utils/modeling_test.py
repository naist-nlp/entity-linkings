from .modeling import ModelConfig


def test_model_config_to_dict_returns_only_the_mapping() -> None:
    # The Trainer's logging callbacks call model.config.to_dict(); what the Trainer sets
    # as attributes (use_cache) must stay out of it, as it stays out of save_pretrained.
    config = ModelConfig({"pooling": "mean", "temperature": 1.0})
    config.use_cache = False

    assert config.to_dict() == {"pooling": "mean", "temperature": 1.0}
    assert type(config.to_dict()) is dict
