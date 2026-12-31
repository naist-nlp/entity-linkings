import json
import logging
import os
from argparse import ArgumentParser, Namespace

import torch
from datasets import load_dataset

from entity_linkings import get_rerankers, get_retrievers, load_dictionary
from entity_linkings.utils import (
    INDEXER_CONFIG_SECTION,
    log_evaluation_to_wandb,
    read_yaml_section,
)

logger = logging.getLogger(__name__)

device = torch.device('cuda') if torch.cuda.is_available() else 'cpu'

def evaluate(args: Namespace) -> None:
    dictionary = load_dictionary(args.dictionary_id_or_path, cache_dir=args.cache_dir)
    dataset_id = args.dataset_id if args.dataset_id else "json"
    if dataset_id != "json":
        dataset_id = dataset_id if dataset_id.startswith("naist-nlp/") else f"naist-nlp/{dataset_id}"
        test_dataset = load_dataset(dataset_id, split='test', cache_dir=args.cache_dir)
    else:
        test_dataset = load_dataset("json", data_files={"test": args.test_file}, cache_dir=args.cache_dir)['test']
    from entity_linkings.data_utils import warn_unknown_labels
    warn_unknown_labels(test_dataset, dictionary, "test")
    if args.remove_nil:
        from entity_linkings.data_utils import filter_nil_entities
        test_dataset = filter_nil_entities(test_dataset, dictionary)

    retriever_cls = get_retrievers(args.retriever_id)
    # A trained retriever brings its config along, so --retriever_config is only for
    # one that has none, such as a model on the Hub (see RetrieverBase.load_config).
    retriever_config = retriever_cls.load_config(
        args.retriever_model_name_or_path,
        model=read_yaml_section(args.retriever_config, args.retriever_id),
    )
    indexer_config = retriever_cls.make_indexer_config(read_yaml_section(args.indexer_config, INDEXER_CONFIG_SECTION))

    retriever = retriever_cls(dictionary, config=retriever_config, indexer_config=indexer_config, attn_implementation=args.attn_implementation, index_path=args.retriever_index_dir)

    reranker_cls = get_rerankers(args.reranker_id)
    # A trained reranker brings its config along, as a trained retriever does
    reranker_config = reranker_cls.load_config(
        args.reranker_model_name_or_path,
        model=read_yaml_section(args.reranker_config, args.reranker_id),
    )
    reranker = reranker_cls(retriever, config=reranker_config)

    metrics = reranker.evaluate(test_dataset, num_candidates=args.num_candidates, batch_size=args.test_batch_size)
    logger.info(f"Evaluation results: {metrics}")
    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        output_path = f"{args.output_dir}/eval_results.json"
        with open(output_path, "w") as f:
            json.dump(metrics, f, indent=4)
        logger.info(f"Saved evaluation results to {output_path}")
    if args.wandb:
        log_evaluation_to_wandb({
            "reranker_id": args.reranker_id,
            "reranker_model_name_or_path": reranker_config.model_name_or_path,
            "retriever_id": args.retriever_id,
            "retriever_model_name_or_path": retriever_config.model_name_or_path,
            "num_candidates": args.num_candidates,
            "dataset_id": dataset_id,
            "test_file": args.test_file,
            "dictionary_id_or_path": args.dictionary_id_or_path,
            "remove_nil": args.remove_nil,
        }, metrics)


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(prog='entitylinkings-eval-reranker', description='Evaluate a reranker over the candidates of a retriever, on mentions given by the dataset.')
    parser.add_argument('--reranker_id', type=str, required=True, help='Id of the reranker, e.g. fevry (see get_reranker_ids()).')
    parser.add_argument('--reranker_model_name_or_path', type=str, default=None, help='The trained reranker: its directory, or its repository on the Hub. Otherwise model_name_or_path of --reranker_config.')
    parser.add_argument('--reranker_config', type=str, default=None, help="YAML file with the reranker's config under its id (see entitylinkings-gen-config). A trained reranker is loaded with the config saved with it, and takes none.")
    parser.add_argument('--retriever_id', type=str, required=True, help='Id of the retriever, e.g. e5bm25 (see get_retriever_ids()).')
    parser.add_argument('--retriever_model_name_or_path', type=str, default=None, help='The trained retriever: its directory, or its repository on the Hub. Otherwise model_name_or_path of --retriever_config (for Prior, its mention counts).')
    parser.add_argument('--retriever_index_dir', type=str, default=None, help='Directory of the index saved by entitylinkings-build-index. Without it, the index is built in memory when it is first needed.')
    parser.add_argument('--retriever_config', type=str, default=None, help="YAML file with the retriever's config under its id (see entitylinkings-gen-config). A trained retriever is loaded with the config saved with it, and takes none.")
    parser.add_argument('--indexer_config', type=str, default=None,
                        help='YAML file with how the index is built and searched, under an indexer: key and shared by all retrievers. Not saved with a trained retriever.')
    parser.add_argument('--attn_implementation', type=str, default=None,
                        help='Attention implementation the retriever encoders are loaded with, e.g. kernels-community/flash-attn2. Not saved with a trained retriever.')
    parser.add_argument('--dictionary_id_or_path', '-d', type=str, default=None, help='Entity dictionary: a JSON Lines file, or the id of a public dictionary such as zelda.')
    parser.add_argument('--dataset_id', '-D', type=str, default=None, help='Id of a public dataset, such as zelda, in place of the dataset files.')
    parser.add_argument('--test_file', type=str, default=None, help='Test dataset, a JSON Lines file.')
    parser.add_argument('--num_candidates', type=int, default=5, help='Candidates per mention, from the retriever, for the reranker to rank.')
    parser.add_argument('--test_batch_size', type=int, default=32, help='Evaluation batch size.')
    parser.add_argument('--remove_nil', action='store_true', default=False, help='Leave out the NIL labels, and the gold labels missing from the dictionary (which count as NIL), and the mentions left with none.')
    parser.add_argument('--output_dir', type=str, default=None, help='Directory to write eval_results.json to. Without it, the results are only logged.')
    parser.add_argument("--cache_dir", type=str, default=None, help='Directory to cache the downloaded datasets and dictionaries in.')
    parser.add_argument('--wandb', action='store_true', default=False, help='Log the results to W&B, configured with WANDB_PROJECT, WANDB_NAME, etc.')
    return parser


def cli_main() -> None:
    args = build_parser().parse_args()
    evaluate(args)

if __name__ == "__main__":
    cli_main()
