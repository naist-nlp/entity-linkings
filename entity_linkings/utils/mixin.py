import json
import logging
import os
from dataclasses import asdict, fields, replace
from typing import Any, ClassVar, Optional

from .hub import resolve_saved_model, upload_saved_model

logger = logging.getLogger(__name__)


class SavedModelMixin:
    '''Saving a model with its Config, locally or to the Hub, and reading the Config back.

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
    # Fields Config once had and no longer has. A config that still gives them (a YAML
    # written by entitylinkings-gen-config before) is read with them left out, and a warning.
    REMOVED_CONFIG_FIELDS: ClassVar[frozenset[str]] = frozenset()

    def save_pretrained(self, save_directory: str) -> None:
        '''Set by the class that mixes this in. push_to_hub uploads what it writes.'''
        raise NotImplementedError

    @classmethod
    def with_local_model(cls, config: Any) -> Any:
        '''config, with the repository id of a pushed model replaced by the directory it is downloaded to.

        The models tell a saved model from a base one by its path existing, so that one
        pushed to the Hub, given as the model to train from, is not taken for a base model.
        '''
        if config.model_name_or_path is None:
            return config
        local = resolve_saved_model(config.model_name_or_path, cls.CONFIG_NAME)
        return config if local == config.model_name_or_path else replace(config, model_name_or_path=local)

    def save_config(self, save_directory: str) -> None:
        '''Write the config for load_config to read back.'''
        os.makedirs(save_directory, exist_ok=True)
        with open(os.path.join(save_directory, self.CONFIG_NAME), "w", encoding="utf-8") as f:
            json.dump({self.CONFIG_KIND: type(self).__name__, **asdict(self.config)}, f, indent=2, ensure_ascii=False)

    def push_to_hub(
            self,
            repo_id: str,
            private: bool = False,
            commit_message: Optional[str] = None,
            token: Optional[str] = None,
        ) -> str:
        '''Upload what save_pretrained writes to the Hub repository repo_id.

        from_pretrained and load_config take repo_id afterwards as they take a directory.
        The dictionary is not uploaded: it is given when loading, as for a local model.

        Args:
            repo_id: The repository, e.g. ``"your-name/e5bm25-zelda"``. Made if it does
                not exist.
            private: Make the repository private.
            commit_message: The message of the commit. ``"Upload <class name>"`` if None.
            token: The Hugging Face token. The one logged in with, or ``HF_TOKEN``, if None.

        Returns:
            The URL of the repository.

        Raises:
            NotImplementedError: For a model with nothing to save (BM25, Prior, ChatEL),
                before any repository is made.
        '''
        return upload_saved_model(
            self.save_pretrained,
            repo_id,
            private=private,
            commit_message=commit_message or f"Upload {type(self).__name__}",
            token=token,
        )

    @classmethod
    def load_config(
            cls,
            model_name_or_path: Optional[str],
            model: Optional[dict[str, Any]] = None,
            override: bool = False,
        ) -> Any:
        '''The config to run the model at model_name_or_path with.

        Args:
            model_name_or_path: A saved model's directory or repository on the Hub, a
                base model, or None to take it from model.
            model: The values of the config given, as in the YAML file of the model.
            override: Let model change the values of a saved config, as training from a
                saved model does.

        Returns:
            The Config.

        Raises:
            ValueError: If a saved config is given values without override, or holds the
                config of another model.

        A model saved by save_pretrained holds its config, which is used as it is, but for
        model_name_or_path, set to where the model is now. Giving a config for it as well
        is an error: to change those values, train again, or edit the saved file. Training
        from it passes override, so that the values given change the saved ones and the
        rest are kept. One pushed to the Hub by push_to_hub is downloaded and read the
        same way. Anything else (a base model on the Hub, a model saved before the config
        was, BM25) is configured from the config given.
        '''
        model = dict(model or {})
        removed = sorted(set(model) & cls.REMOVED_CONFIG_FIELDS)
        if removed:
            logger.warning(f"Ignoring {removed}, which {cls.__name__}.Config no longer has: they had no effect.")
            model = {k: v for k, v in model.items() if k not in cls.REMOVED_CONFIG_FIELDS}
        if model_name_or_path is not None:
            model["model_name_or_path"] = model_name_or_path
        if model.get("model_name_or_path") is not None:
            model["model_name_or_path"] = resolve_saved_model(model["model_name_or_path"], cls.CONFIG_NAME)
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
        if given and not override:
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
        changed = sorted(k for k in given if k not in saved or saved[k] != model[k])
        if changed:
            logger.info(f"Changing {changed} of {config_path} to the values given.")
        saved.update({k: model[k] for k in given})
        saved["model_name_or_path"] = model_name_or_path
        return cls.Config(**saved)
