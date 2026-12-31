import logging
import os
from argparse import ArgumentParser, Namespace

from entity_linkings import get_retrievers, load_dictionary
from entity_linkings.utils import INDEXER_CONFIG_SECTION, read_yaml_section

logger = logging.getLogger(__name__)
logger.setLevel("INFO")


def build_index(args: Namespace) -> None:
    # Indexes grow with the size of the dictionary and can take hours to build, so never
    # replace one that is already there without being told to.
    if os.path.isdir(args.output_dir) and os.listdir(args.output_dir) and not args.overwrite:
        raise FileExistsError(f"{args.output_dir} is not empty. Pass --overwrite to rebuild the index in it.")

    dictionary = load_dictionary(args.dictionary_id_or_path, cache_dir=args.cache_dir)
    retriever_cls = get_retrievers(args.retriever_id)
    # A trained retriever brings its config along, so --retriever_config is only for
    # one that has none, such as a model on the Hub (see RetrieverBase.load_config).
    retriever_config = retriever_cls.load_config(
        args.retriever_model_name_or_path,
        model=read_yaml_section(args.retriever_config, args.retriever_id),
    )
    indexer_config = retriever_cls.make_indexer_config(read_yaml_section(args.indexer_config, INDEXER_CONFIG_SECTION))

    model = retriever_cls(dictionary=dictionary, config=retriever_config, indexer_config=indexer_config, attn_implementation=args.attn_implementation)
    indexer = model.create_indexer()
    indexer.save_index(args.output_dir, ensure_ascii=False)


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(prog='entitylinkings-build-index', description='Build the index of a retriever over an entity dictionary, and save it.')
    parser.add_argument('--retriever_id', type=str, required=True, help='Id of the retriever, e.g. e5bm25 (see get_retriever_ids()).')
    parser.add_argument('--retriever_model_name_or_path', type=str, default=None, help='The trained retriever: its directory, or its repository on the Hub. Otherwise model_name_or_path of --retriever_config (for Prior, its mention counts).')
    parser.add_argument('--retriever_config', type=str, default=None, help="YAML file with the retriever's config under its id (see entitylinkings-gen-config). A trained retriever is loaded with the config saved with it, and takes none.")
    parser.add_argument('--indexer_config', type=str, default=None,
                        help='YAML file with how the index is built and searched, under an indexer: key and shared by all retrievers. Not saved with a trained retriever.')
    parser.add_argument('--attn_implementation', type=str, default=None,
                        help='Attention implementation the retriever encoders are loaded with, e.g. kernels-community/flash-attn2. Not saved with a trained retriever.')
    parser.add_argument('--dictionary_id_or_path', type=str, default=None, help='Entity dictionary: a JSON Lines file, or the id of a public dictionary such as zelda.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save the index to. It has to be empty, unless --overwrite is given.')
    parser.add_argument("--cache_dir", type=str, default=None, help='Directory to cache the downloaded datasets and dictionaries in.')
    parser.add_argument('--overwrite', action='store_true', default=False, help='Rebuild the index even if --output_dir is not empty.')
    return parser


def cli_main() -> None:
    args = build_parser().parse_args()
    build_index(args)

if __name__ == "__main__":
    cli_main()
