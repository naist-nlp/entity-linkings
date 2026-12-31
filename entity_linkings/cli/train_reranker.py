import logging
from argparse import ArgumentParser, Namespace

from datasets import load_dataset

from entity_linkings import get_rerankers, get_retrievers, load_dictionary
from entity_linkings.trainer import TrainingArguments
from entity_linkings.utils import INDEXER_CONFIG_SECTION, read_yaml, read_yaml_section

logger = logging.getLogger(__name__)


def main(args: Namespace) -> None:
    dictionary = load_dictionary(args.dictionary_id_or_path, cache_dir=args.cache_dir)
    dataset_id = args.dataset_id if args.dataset_id else "json"
    if dataset_id != "json":
        dataset_id = dataset_id if dataset_id.startswith("naist-nlp/") else f"naist-nlp/{dataset_id}"
        dataset = load_dataset(dataset_id, cache_dir=args.cache_dir)
    else:
        data_files = {"train": args.train_file}
        if args.validation_file:
            data_files["validation"] = args.validation_file
        dataset = load_dataset("json", data_files=data_files, cache_dir=args.cache_dir)
    from entity_linkings.data_utils import warn_unknown_labels
    for split in ("train", "validation"):
        if split in dataset:
            warn_unknown_labels(dataset[split], dictionary, split)
    if args.remove_nil:
        from entity_linkings.data_utils import filter_nil_entities
        dataset["train"] = filter_nil_entities(dataset["train"], dictionary)
        if "validation" in dataset:
            dataset["validation"] = filter_nil_entities(dataset["validation"], dictionary)

    retriever_cls = get_retrievers(args.retriever_id)
    # A trained retriever brings its config along, so --retriever_config is only for
    # one that has none, such as a model on the Hub (see RetrieverBase.load_config).
    retriever_config = retriever_cls.load_config(
        args.retriever_model_name_or_path,
        model=read_yaml_section(args.retriever_config, args.retriever_id),
    )
    indexer_config = retriever_cls.make_indexer_config(read_yaml_section(args.indexer_config, INDEXER_CONFIG_SECTION))

    model_cls = get_rerankers(args.reranker_id)
    # Training from a trained reranker keeps its config, but for the values given, as for a retriever
    reranker_config = model_cls.load_config(
        args.reranker_model_name_or_path,
        model=read_yaml_section(args.reranker_config, args.reranker_id),
        override=True,
    )
    # The training arguments do not vary by model, so they live in a file of their own.
    if args.training_config is not None:
        training_config = read_yaml(args.training_config).get("training_arguments", {})
    else:
        training_config = {}

    training_config["output_dir"] = args.output_dir
    training_config["num_train_epochs"] = args.num_train_epochs
    training_config["per_device_train_batch_size"] = args.train_batch_size
    training_config["per_device_eval_batch_size"] = args.validation_batch_size
    training_config["gradient_accumulation_steps"] = args.gradient_accumulation_steps

    training_args = TrainingArguments(**training_config)
    if "validation" not in dataset:
        training_args.eval_strategy = 'no'
        training_args.save_strategy = 'no'

    # To log to W&B, set report_to: wandb in the training config. The Trainer then calls
    # wandb.init() itself, which reads WANDB_PROJECT, WANDB_NAME, etc. from the environment.
    retriever = retriever_cls(dictionary, config=retriever_config, indexer_config=indexer_config, attn_implementation=args.attn_implementation, index_path=args.retriever_index_dir)

    model = model_cls(retriever, config=reranker_config)
    _ = model.train(
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"] if "validation" in dataset else None,
        num_candidates=args.num_candidates,
        training_args=training_args,
    )


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(prog='entitylinkings-train-reranker', description='Train a reranker over the candidates of a retriever.')
    parser.add_argument('--retriever_id', type=str, required=True, help='Id of the retriever, e.g. e5bm25 (see get_retriever_ids()).')
    parser.add_argument('--retriever_model_name_or_path', type=str, default=None, help='The trained retriever: its directory, or its repository on the Hub. Otherwise model_name_or_path of --retriever_config (for Prior, its mention counts).')
    parser.add_argument('--retriever_index_dir', type=str, default=None, help='Directory of the index saved by entitylinkings-build-index. Without it, the index is built in memory when it is first needed.')
    parser.add_argument('--retriever_config', type=str, default=None, help="YAML file with the retriever's config under its id (see entitylinkings-gen-config). A trained retriever is loaded with the config saved with it, and takes none.")
    parser.add_argument('--indexer_config', type=str, default=None,
                        help='YAML file with how the index is built and searched, under an indexer: key and shared by all retrievers. Not saved with a trained retriever.')
    parser.add_argument('--attn_implementation', type=str, default=None,
                        help='Attention implementation the retriever encoders are loaded with, e.g. kernels-community/flash-attn2. Not saved with a trained retriever.')
    parser.add_argument('--reranker_id', type=str, required=True, help='Id of the reranker, e.g. fevry (see get_reranker_ids()).')
    parser.add_argument('--reranker_model_name_or_path', type=str, default=None, help='Model to train from: a base model on the Hub such as google-bert/bert-base-uncased, or a trained reranker (its directory, or its repository on the Hub). Otherwise model_name_or_path of --reranker_config.')
    parser.add_argument('--reranker_config', type=str, default=None, help="YAML file with the reranker's config under its id (see entitylinkings-gen-config). Training from a trained reranker keeps the config saved with it, and changes only the values this file sets.")
    parser.add_argument('--training_config', type=str, default=None, help='YAML file with the training arguments under a training_arguments: key: any field of Hugging Face TrainingArguments, e.g. fp16 or gradient_checkpointing (see entitylinkings-gen-config).')
    parser.add_argument('--dictionary_id_or_path', '-d', type=str, default=None, help='Entity dictionary: a JSON Lines file, or the id of a public dictionary such as zelda.')
    parser.add_argument('--dataset_id', '-D', type=str, default=None, help='Id of a public dataset, such as zelda, in place of the dataset files.')
    parser.add_argument('--train_file', type=str, default=None, help='Training dataset, a JSON Lines file.')
    parser.add_argument('--validation_file', type=str, default=None, help='Validation dataset, a JSON Lines file. Without it, training is neither evaluated nor checkpointed.')
    parser.add_argument('--num_candidates', type=int, default=64, help='Candidates per mention, from the retriever, to train the reranker on.')
    parser.add_argument('--num_train_epochs', type=int, default=5, help='Number of training epochs.')
    parser.add_argument('--train_batch_size', type=int, default=8, help='Training batch size per device.')
    parser.add_argument('--validation_batch_size', type=int, default=8, help='Validation batch size per device.')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1, help='Number of batches to accumulate gradients over before each update.' )
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save the trained reranker, and its checkpoints, to.')
    parser.add_argument('--remove_nil', action='store_true', default=False, help='Leave out the NIL labels, and the gold labels missing from the dictionary (which count as NIL), and the mentions left with none.')
    parser.add_argument('--cache_dir', type=str, default=None, help='Directory to cache the downloaded datasets and dictionaries in.')
    return parser


def cli_main() -> None:
    args = build_parser().parse_args()
    main(args)


if __name__ == "__main__":
    cli_main()
