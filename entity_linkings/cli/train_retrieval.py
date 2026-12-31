import logging
from argparse import ArgumentParser, Namespace

from datasets import load_dataset

from entity_linkings import get_retrievers, load_dictionary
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
    # Training from a trained retriever keeps its config, but for the values given, so
    # that a later round changes only what it sets (see SavedModelMixin.load_config).
    retriever_config = retriever_cls.load_config(
        args.retriever_model_name_or_path,
        model=read_yaml_section(args.retriever_config, args.retriever_id),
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
    # train saves the config with the model.
    retriever = retriever_cls(
        dictionary,
        config=retriever_config,
        index_path=args.retriever_index_dir,
        indexer_config=retriever_cls.make_indexer_config(read_yaml_section(args.indexer_config, INDEXER_CONFIG_SECTION)),
        attn_implementation=args.attn_implementation,
    )
    _ = retriever.train(
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"] if "validation" in dataset else None,
        training_args=training_args,
        num_hard_negatives=args.num_hard_negatives
    )


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(prog='entitylinkings-train-retrieval', description='Train a retriever.')
    parser.add_argument('--retriever_id', '-m', type=str, default=None, help='Id of the retriever, e.g. e5bm25 (see get_retriever_ids()).')
    parser.add_argument('--retriever_model_name_or_path', type=str, default=None, help='Model to train from: a base model on the Hub such as intfloat/e5-base, or a trained retriever (its directory, or its repository on the Hub). Otherwise model_name_or_path of --retriever_config.')
    parser.add_argument('--retriever_index_dir', type=str, default=None, help='Index to search for hard negatives in, saved by entitylinkings-build-index from the model trained from. Without it, the index is built before training.')
    parser.add_argument('--retriever_config', type=str, default=None, help="YAML file with the retriever's config under its id (see entitylinkings-gen-config). Training from a trained retriever keeps the config saved with it, and changes only the values this file sets.")
    parser.add_argument('--indexer_config', type=str, default=None,
                        help='YAML file with how the index is built and searched, under an indexer: key and shared by all retrievers. Not saved with a trained retriever.')
    parser.add_argument('--attn_implementation', type=str, default=None,
                        help='Attention implementation the retriever encoders are loaded with, e.g. kernels-community/flash-attn2. Not saved with a trained retriever.')
    parser.add_argument('--training_config', type=str, default=None, help='YAML file with the training arguments under a training_arguments: key: any field of Hugging Face TrainingArguments, e.g. fp16 or gradient_checkpointing (see entitylinkings-gen-config).')
    parser.add_argument('--dictionary_id_or_path', '-d', type=str, default=None, help='Entity dictionary: a JSON Lines file, or the id of a public dictionary such as zelda.')
    parser.add_argument('--dataset_id', '-D', type=str, default=None, help='Id of a public dataset, such as zelda, in place of the dataset files.')
    parser.add_argument('--train_file', type=str, default=None, help='Training dataset, a JSON Lines file.')
    parser.add_argument('--validation_file', type=str, default=None, help='Validation dataset, a JSON Lines file. Without it, training is neither evaluated nor checkpointed.')
    parser.add_argument('--num_hard_negatives', type=int, default=0, help="Hard negatives per mention, searched for in the retriever's index. 0 uses the in-batch negatives only.")
    parser.add_argument('--num_train_epochs', type=int, default=5, help='Number of training epochs.')
    parser.add_argument('--train_batch_size', type=int, default=8, help='Training batch size per device.')
    parser.add_argument('--validation_batch_size', type=int, default=8, help='Validation batch size per device.')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1, help='Number of batches to accumulate gradients over before each update.' )
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save the trained retriever, and its checkpoints, to.')
    parser.add_argument('--remove_nil', action='store_true', default=False, help='Leave out the NIL labels, and the gold labels missing from the dictionary (which count as NIL), and the mentions left with none.')
    parser.add_argument('--cache_dir', type=str, default=None, help='Directory to cache the downloaded datasets and dictionaries in.')
    return parser


def cli_main() -> None:
    args = build_parser().parse_args()
    main(args)


if __name__ == "__main__":
    cli_main()
