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

    model_config = read_yaml_section(args.retriever_config, args.retriever_id)
    # The training arguments do not vary by model, so they live in a file of their own.
    if args.training_config is not None:
        training_config = read_yaml(args.training_config).get("training_arguments", {})
    else:
        training_config = {}
    if args.retriever_model_name_or_path is not None:
        model_config["model_name_or_path"] = args.retriever_model_name_or_path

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
    # Training always takes the model config given, even when it starts from a trained
    # retriever, so that a later stage can change it. train saves it with the model.
    retriever_cls = get_retrievers(args.retriever_id)
    retriever = retriever_cls(
        dictionary,
        config=retriever_cls.Config(**model_config),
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


def cli_main() -> None:
    parser = ArgumentParser()
    parser.add_argument('--retriever_id', '-m', type=str, default=None, help='Name of the model to use.')
    parser.add_argument('--retriever_model_name_or_path', type=str, default=None, help='Name of the model to use.')
    parser.add_argument('--retriever_index_dir', type=str, default=None, help='Path to the retriever index directory.')
    parser.add_argument('--retriever_config', type=str, default=None, help='YAML-based config file.')
    parser.add_argument('--indexer_config', type=str, default=None,
                        help='YAML-based config of how the index is built and searched, shared by all retrievers and not saved with a trained one.')
    parser.add_argument('--attn_implementation', type=str, default=None,
                        help='Attention implementation the retriever encoders are loaded with, e.g. kernels-community/flash-attn2. Not saved with a trained retriever.')
    parser.add_argument('--training_config', type=str, default=None, help='YAML-based training arguments file, shared across models.')
    parser.add_argument('--dictionary_id_or_path', '-d', type=str, default=None, help='Path to the entity dictionary file.')
    parser.add_argument('--dataset_id', '-D', type=str, default=None, help='Name of the dataset to use.')
    parser.add_argument('--train_file', type=str, default=None, help='Path to the training dataset file.')
    parser.add_argument('--validation_file', type=str, default=None, help='Path to the validation dataset file.')
    parser.add_argument('--num_hard_negatives', type=int, default=0, help='Number of hard negatives to use during training.')
    parser.add_argument('--num_train_epochs', type=int, default=5, help='Number of training epochs.')
    parser.add_argument('--train_batch_size', type=int, default=8, help='Training batch size.')
    parser.add_argument('--validation_batch_size', type=int, default=8, help='Validation batch size.')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1, help='Number of gradient accumulation steps.' )
    parser.add_argument('--output_dir', type=str, required=True, help='Path to the output directory.')
    parser.add_argument('--remove_nil', action='store_true', default=False, help='Whether to remove nil entities from the dataset.')
    parser.add_argument('--cache_dir', type=str, default=None, help='Path to the cache directory.')
    args = parser.parse_args()
    main(args)


if __name__ == "__main__":
    cli_main()
