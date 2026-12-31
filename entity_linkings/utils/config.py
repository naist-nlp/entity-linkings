import json
import logging
import os
from dataclasses import asdict, fields
from typing import Any, ClassVar, Optional

import yaml

logger = logging.getLogger(__name__)


class SavedConfigMixin:
    '''Saving a model's Config next to its weights, and reading it back.

    For the retrievers and the rerankers, whose Config dataclass sets how the model reads
    its inputs, so that evaluating a trained model does not depend on the YAML it was
    trained with staying unchanged.
    '''
    Config: ClassVar[type]
    config: Any
    # Set by the class that mixes this in: the file the config is saved to, the key that
    # names the class in it, and the CLI option a config is given with
    CONFIG_NAME: ClassVar[str]
    CONFIG_KIND: ClassVar[str]
    CONFIG_OPTION: ClassVar[str]

    def save_config(self, save_directory: str) -> None:
        '''Write the config for load_config to read back.'''
        os.makedirs(save_directory, exist_ok=True)
        with open(os.path.join(save_directory, self.CONFIG_NAME), "w", encoding="utf-8") as f:
            json.dump({self.CONFIG_KIND: type(self).__name__, **asdict(self.config)}, f, indent=2, ensure_ascii=False)

    @classmethod
    def load_config(cls, model_name_or_path: Optional[str], model: Optional[dict[str, Any]] = None) -> Any:
        '''The config to run the model at model_name_or_path with.

        A model saved by save_pretrained holds its config, which is used as it is, but for
        model_name_or_path, set to where the model is now. Giving a config for it as well
        is an error: to change those values, train again, or edit the saved file.
        Anything else (a model on the Hub, a model saved before the config was, BM25) is
        configured from the config given.
        '''
        model = dict(model or {})
        if model_name_or_path is not None:
            model["model_name_or_path"] = model_name_or_path
        model_name_or_path = model.get("model_name_or_path")
        config_path = os.path.join(model_name_or_path, cls.CONFIG_NAME) if model_name_or_path else None
        if config_path is None or not os.path.isfile(config_path):
            if model_name_or_path is not None and os.path.isdir(model_name_or_path) and set(model) == {"model_name_or_path"}:
                logger.warning(
                    f"{model_name_or_path} holds no {cls.CONFIG_NAME}, and no config was given, so the defaults "
                    f"of {cls.__name__}.Config are used. Pass the one it was trained with as {cls.CONFIG_OPTION}."
                )
            return cls.Config(**model)

        given = sorted(set(model) - {"model_name_or_path"})
        if given:
            raise ValueError(
                f"{model_name_or_path} holds the config it was trained with ({cls.CONFIG_NAME}), "
                f"so it takes no other ({given} given)."
            )
        with open(config_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        saved_cls = saved.pop(cls.CONFIG_KIND, cls.__name__)
        if saved_cls != cls.__name__:
            raise ValueError(f"{model_name_or_path} holds a {saved_cls} model, which cannot be loaded as {cls.__name__}.")
        names = {f.name for f in fields(cls.Config)}
        dropped = sorted(set(saved) - names)
        if dropped:
            logger.warning(f"Ignoring {dropped} of {config_path}, which {cls.__name__}.Config does not have.")
        saved = {k: v for k, v in saved.items() if k in names}
        saved["model_name_or_path"] = model_name_or_path
        return cls.Config(**saved)


def read_yaml(path: str) -> dict[str, Any]:
    with open(path, 'r') as yml:
        config = yaml.safe_load(yml)
    return config


# The key the indexer config sits under, as the training arguments sit under
# "training_arguments" in theirs.
INDEXER_CONFIG_SECTION = "indexer"


def read_yaml_section(path: Optional[str], section: str) -> dict[str, Any]:
    '''The mapping under `section` of the YAML at path, or {} without a path or that section.'''
    if path is None:
        return {}
    return dict(read_yaml(path).get(section) or {})
