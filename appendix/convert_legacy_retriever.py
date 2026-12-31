"""Convert a retriever saved before retriever_config.json to the format save_pretrained writes now.

For DUALENCODER and TEXTEMBEDDING (E5). A model saved then holds the same weights and
tokenizer as one saved now, but its config is encoder_config.json, which holds only
pooling, distance and temperature. This loads it with those and the defaults of the
retriever's Config for the rest, saves it with save_pretrained, and checks that the
weights saved are those of the old model and that from_pretrained reads them back.

The retriever is told from the weights: context_model/ and candidate_model/ for
DUALENCODER, a single model.safetensors for TEXTEMBEDDING. Pass --retriever to choose it.

Usage:
    uv run python appendix/convert_legacy_retriever.py naist-nlp/bibert-base-zelda output/bibert-base-zelda
    uv run python appendix/convert_legacy_retriever.py naist-nlp/e5-base-zelda output/e5-base-zelda

The source is a repository on the Hub or a local directory. The model is not pushed:
push the output with ``hf upload`` or ``<retriever>.from_pretrained(...).push_to_hub(...)``.
"""
import argparse
import json
import os
from dataclasses import fields, replace
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from entity_linkings import get_retrievers, load_dictionary

TOY_DICTIONARY = Path(__file__).resolve().parents[1] / "assets" / "dictionary_toy.jsonl"
LEGACY_CONFIG = "encoder_config.json"
# For each retriever, the attribute of its encoder holding each transformer, and the
# subdirectory its weights are saved to
ENCODERS = {
    "dualencoder": {"mention_encoder": "context_model", "candidate_encoder": "candidate_model"},
    "textembedding": {"encoder": ""},
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="The old model: a repository on the Hub or a local directory.")
    parser.add_argument("output", help="The directory to save the converted model to.")
    parser.add_argument(
        "--retriever", choices=sorted(ENCODERS), default=None,
        help="The retriever the model is. Told from the weights if not given.",
    )
    parser.add_argument(
        "--dictionary", default=str(TOY_DICTIONARY),
        help="A dictionary to build the retriever with. It is not saved, so any will do (default: the toy one).",
    )
    parser.add_argument("--revision", default=None, help="The revision of the Hub repository.")
    return parser


def detect_retriever(source: str) -> str:
    '''The retriever whose weights source holds.'''
    for name, encoders in ENCODERS.items():
        if all(os.path.isfile(os.path.join(source, subdir, "model.safetensors")) for subdir in encoders.values()):
            return name
    raise SystemExit(f"{source} holds the weights of none of {sorted(ENCODERS)}. Pass --retriever.")


def main() -> None:
    args = build_parser().parse_args()
    source = args.source if os.path.isdir(args.source) else snapshot_download(args.source, revision=args.revision)
    legacy_path = os.path.join(source, LEGACY_CONFIG)
    if not os.path.isfile(legacy_path):
        raise SystemExit(f"{source} holds no {LEGACY_CONFIG}: it is not a retriever saved in the old format.")
    with open(legacy_path, encoding="utf-8") as f:
        legacy = json.load(f)
    retriever = args.retriever or detect_retriever(source)
    print(f"{retriever}, {LEGACY_CONFIG}: {legacy}")

    cls = get_retrievers(retriever)
    names = {f.name for f in fields(cls.Config)}
    unknown = sorted(set(legacy) - names)
    if unknown:
        raise SystemExit(f"{LEGACY_CONFIG} holds {unknown}, which {cls.__name__}.Config does not have.")

    dictionary = load_dictionary(args.dictionary)
    # model_name_or_path points at the old model to load it, then back at the base model it was trained from
    model = cls(dictionary, config=cls.Config(**{**legacy, "model_name_or_path": source}))
    model.config = replace(model.config, model_name_or_path=legacy["model_name_or_path"])
    model.save_pretrained(args.output)
    print(f"Saved to {args.output}: {sorted(os.listdir(args.output))}")

    loaded = cls.from_pretrained(args.output, dictionary)
    check(source, loaded, ENCODERS[retriever])
    print("retriever_config.json:")
    print(json.dumps({k: v for k, v in vars(loaded.config).items() if k != "model_name_or_path"}, indent=2, ensure_ascii=False))
    print("Done. The weights and the tokenizer match the old model.")


def check(source: str, loaded, encoders: dict[str, str]) -> None:
    '''That the weights from_pretrained reads from the converted model are those of source.'''
    for attr, subdir in encoders.items():
        label = subdir or "model"
        expected = load_file(os.path.join(source, subdir, "model.safetensors"))
        actual = getattr(loaded.encoder, attr).state_dict()
        if expected.keys() != actual.keys():
            raise AssertionError(f"{label}: keys differ: {sorted(expected.keys() ^ actual.keys())[:10]}")
        for name, weights in expected.items():
            torch.testing.assert_close(actual[name], weights, rtol=0, atol=0, msg=f"{label}/{name}")
        print(f"{label}: {len(expected)} tensors match")
    with open(os.path.join(source, "tokenizer_config.json"), encoding="utf-8") as f:
        old_tokens = {int(i): t["content"] for i, t in json.load(f)["added_tokens_decoder"].items()}
    new_tokens = {i: t.content for i, t in loaded.tokenizer.added_tokens_decoder.items()}
    if old_tokens != new_tokens:
        raise AssertionError(f"The added tokens differ: {old_tokens} != {new_tokens}")
    print(f"tokenizer: {len(loaded.tokenizer)} tokens, added tokens match")


if __name__ == "__main__":
    main()
