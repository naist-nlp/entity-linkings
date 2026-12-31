"""Push a retriever converted by convert_legacy_retriever.py to the Hub with push_to_hub.

The retriever is loaded from the directory with from_pretrained, as the config it holds
(retriever_config.json) names it, and pushed with push_to_hub. push_to_hub adds files and
replaces them, but removes none, so a repository holding the old format keeps its old
files (encoder_config.json, vocab.txt, ...). --delete-legacy removes those in a second
commit. It is then loaded back from the Hub, and its weights compared with the local ones.

Usage:
    hf auth login     # or HF_TOKEN
    uv run python appendix/push_converted_retriever.py output/e5-base-zelda naist-nlp/e5-base-zelda --dry-run
    uv run python appendix/push_converted_retriever.py output/e5-base-zelda naist-nlp/e5-base-zelda --delete-legacy
"""
import argparse
import json
import os
from pathlib import Path

import torch
from huggingface_hub import CommitOperationDelete, HfApi
from huggingface_hub.errors import RepositoryNotFoundError

from entity_linkings import get_retrievers, load_dictionary

TOY_DICTIONARY = Path(__file__).resolve().parents[1] / "assets" / "dictionary_toy.jsonl"
CONFIG_NAME = "retriever_config.json"
# Written by save_pretrained before retriever_config.json, and by it no longer
LEGACY_FILES = {"encoder_config.json", "vocab.txt", "added_tokens.json", "special_tokens_map.json"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir", help="The converted model: a directory save_pretrained wrote.")
    parser.add_argument("repo_id", help="The repository to push to, e.g. naist-nlp/e5-base-zelda. Made if it does not exist.")
    parser.add_argument("--delete-legacy", action="store_true", help=f"Remove {sorted(LEGACY_FILES)} from the repository.")
    parser.add_argument("--private", action="store_true", help="Make the repository private, if it is made.")
    parser.add_argument("--commit-message", default="Convert to the format of retriever_config.json")
    parser.add_argument("--no-verify", action="store_true", help="Do not load it back from the Hub to compare the weights.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be pushed and removed, and push nothing.")
    parser.add_argument(
        "--dictionary", default=str(TOY_DICTIONARY),
        help="A dictionary to load the retriever with. It is not pushed, so any will do (default: the toy one).",
    )
    return parser


def local_files(model_dir: str) -> set[str]:
    return {
        os.path.relpath(os.path.join(root, name), model_dir).replace(os.sep, "/")
        for root, _, names in os.walk(model_dir) for name in names
    }


def main() -> None:
    args = build_parser().parse_args()
    config_path = os.path.join(args.model_dir, CONFIG_NAME)
    if not os.path.isfile(config_path):
        raise SystemExit(f"{args.model_dir} holds no {CONFIG_NAME}: convert it with convert_legacy_retriever.py first.")
    with open(config_path, encoding="utf-8") as f:
        kind = json.load(f)["retriever"]
    cls = get_retrievers(kind.lower())

    api = HfApi()
    try:
        remote = set(api.list_repo_files(args.repo_id))
    except RepositoryNotFoundError:
        remote = set()
    pushed = local_files(args.model_dir)
    stale = sorted(remote - pushed - {".gitattributes", "README.md"})
    to_delete = sorted(f for f in stale if f in LEGACY_FILES) if args.delete_legacy else []
    kept = sorted(set(stale) - set(to_delete))

    print(f"{kind} from {args.model_dir} to {args.repo_id}" + (" (new repository)" if not remote else ""))
    print(f"  push:   {sorted(pushed)}")
    print(f"  remove: {to_delete}")
    if kept:
        print(f"  left as they are: {kept}" + ("" if args.delete_legacy else " (--delete-legacy removes the old format's)"))
    if args.dry_run:
        print("Dry run: nothing pushed.")
        return

    dictionary = load_dictionary(args.dictionary)
    model = cls.from_pretrained(args.model_dir, dictionary)
    print("Pushed:", model.push_to_hub(args.repo_id, private=args.private, commit_message=args.commit_message))
    if to_delete:
        api.create_commit(
            args.repo_id,
            operations=[CommitOperationDelete(path_in_repo=f) for f in to_delete],
            commit_message="Remove the files of the old format",
        )
        print("Removed:", to_delete)
    print("Files on the Hub:", sorted(api.list_repo_files(args.repo_id)))

    if not args.no_verify:
        loaded = cls.from_pretrained(args.repo_id, dictionary)
        assert type(loaded.config) is type(model.config)
        # Every retriever with weights to push has an encoder
        expected, actual = model.encoder.state_dict(), loaded.encoder.state_dict()  # type: ignore[attr-defined]
        assert expected.keys() == actual.keys()
        for name, weights in expected.items():
            torch.testing.assert_close(actual[name], weights, rtol=0, atol=0, msg=name)
        assert {k: v for k, v in vars(loaded.config).items() if k != "model_name_or_path"} == \
            {k: v for k, v in vars(model.config).items() if k != "model_name_or_path"}
        print(f"Loaded back from the Hub: {len(expected)} tensors and the config match")


if __name__ == "__main__":
    main()
