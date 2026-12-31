import os
import tempfile
from typing import Callable, Optional

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import (
    EntryNotFoundError,
    HFValidationError,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
)


def resolve_saved_model(model_name_or_path: str, config_name: str, token: Optional[str] = None) -> str:
    '''A local directory for a model that save_pretrained wrote and push_to_hub uploaded.

    A Hub repository holding config_name is downloaded, so that it loads as the directory
    it was pushed from. Anything else (a local path, a base model such as
    google-bert/bert-base-uncased, an API model name) is returned as it is.
    '''
    if os.path.exists(model_name_or_path):
        return model_name_or_path
    try:
        hf_hub_download(model_name_or_path, config_name, token=token)
    except (EntryNotFoundError, RemoteEntryNotFoundError, RepositoryNotFoundError, HFValidationError):
        return model_name_or_path
    return snapshot_download(model_name_or_path, token=token)


def upload_saved_model(
        save_pretrained: Callable[[str], None],
        repo_id: str,
        private: bool = False,
        commit_message: Optional[str] = None,
        token: Optional[str] = None,
    ) -> str:
    '''Upload what save_pretrained writes to the Hub repository repo_id, and return its URL.'''
    api = HfApi(token=token)
    with tempfile.TemporaryDirectory() as staging:
        # Saved before the repository is made, so a model that cannot be saved leaves none behind
        save_pretrained(staging)
        api.create_repo(repo_id, private=private, exist_ok=True)
        commit = api.upload_folder(repo_id=repo_id, folder_path=staging, commit_message=commit_message)
    return str(commit.repo_url)
