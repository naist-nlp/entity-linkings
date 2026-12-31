from typing import Any, Optional

import yaml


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
