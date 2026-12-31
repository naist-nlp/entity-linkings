import logging
import re
from argparse import SUPPRESS, ArgumentParser, Namespace

import torch

from entity_linkings import (
    ELPipeline,
    RerankerBase,
    RetrieverBase,
    get_rerankers,
    get_retrievers,
    load_dictionary,
)
from entity_linkings.utils import INDEXER_CONFIG_SECTION, read_yaml_section

logger = logging.getLogger(__name__)

device = torch.device('cuda') if torch.cuda.is_available() else 'cpu'

def main(args: Namespace) -> None:
    if getattr(args, "top_k", None) is not None:
        logger.warning(
            "--top_k has no effect, as the candidates are set by --num_candidates, "
            "and will be removed in the next version."
        )
    dictionary = load_dictionary(args.dictionary_id_or_path, cache_dir=args.cache_dir)
    retriever_cls = get_retrievers(args.retriever_id)
    # A trained retriever brings its config along, so --retriever_config is only for
    # one that has none, such as a model on the Hub (see RetrieverBase.load_config).
    retriever_config = retriever_cls.load_config(
        args.retriever_model_name_or_path,
        model=read_yaml_section(args.retriever_config, args.retriever_id),
    )
    indexer_config = retriever_cls.make_indexer_config(read_yaml_section(args.indexer_config, INDEXER_CONFIG_SECTION))

    retriever = retriever_cls(dictionary=dictionary, config=retriever_config, indexer_config=indexer_config, attn_implementation=args.attn_implementation, index_path=args.retriever_index_dir)

    model: RerankerBase|RetrieverBase = retriever
    if args.reranker_id is not None:
        reranker_cls = get_rerankers(args.reranker_id)
        # A trained reranker brings its config along, as a trained retriever does
        reranker_config = reranker_cls.load_config(
            args.reranker_model_name_or_path,
            model=read_yaml_section(args.reranker_config, args.reranker_id),
        )
        reranker = reranker_cls(retriever, config=reranker_config)
        model = reranker

    pipeline = ELPipeline(model=model)

    while True:
        sentence = input('Enter: ')
        spans = []
        while True:
            match = re.search(r'\[\[(.*?)\]\]', sentence)
            if not match:
                break
            spans.append((match.start(), match.end()-4))
            mention = sentence[match.start()+2:match.end()-2]
            sentence = sentence[:match.start()] + mention + sentence[match.end():]

        predictions = pipeline.predict(sentence, spans=spans, num_candidates=args.num_candidates)

        print('================================')
        if args.reranker_id is None:
            print(f"Model Type: {args.retriever_id}")
        else:
            print(f"Model Type: {args.reranker_id} with {args.retriever_id}")
        print(f'Input Sentence: {sentence}')
        for pred in predictions:
            pred_entity = dictionary(pred.id)
            print(f'Entity Mentions: {pred.query}')
            print(f'Predicted ID: {pred.id}, Prediction: {pred_entity["name"]}')
        print('================================')


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(prog='entitylinkings-run-pipeline', description='Link the mentions of sentences typed in, marked as [[mention]], interactively.')
    parser.add_argument('--retriever_id', type=str, required=True, help='Id of the retriever, e.g. e5bm25 (see get_retriever_ids()).')
    parser.add_argument('--retriever_model_name_or_path', type=str, default=None, help='The trained retriever: its directory, or its repository on the Hub. Otherwise model_name_or_path of --retriever_config (for Prior, its mention counts).')
    parser.add_argument('--retriever_index_dir', type=str, default=None, help='Directory of the index saved by entitylinkings-build-index. Without it, the index is built in memory when it is first needed.')
    parser.add_argument('--retriever_config', type=str, default=None, help="YAML file with the retriever's config under its id (see entitylinkings-gen-config). A trained retriever is loaded with the config saved with it, and takes none.")
    parser.add_argument('--indexer_config', type=str, default=None,
                        help='YAML file with how the index is built and searched, under an indexer: key and shared by all retrievers. Not saved with a trained retriever.')
    parser.add_argument('--attn_implementation', type=str, default=None,
                        help='Attention implementation the retriever encoders are loaded with, e.g. kernels-community/flash-attn2. Not saved with a trained retriever.')
    parser.add_argument('--reranker_id', type=str, default=None, help='Id of the reranker, e.g. fevry (see get_reranker_ids()). Without it, the top candidate of the retriever is taken.')
    parser.add_argument('--reranker_model_name_or_path', type=str, default=None, help='The trained reranker: its directory, or its repository on the Hub. Otherwise model_name_or_path of --reranker_config.')
    parser.add_argument('--reranker_config', type=str, default=None, help="YAML file with the reranker's config under its id (see entitylinkings-gen-config). A trained reranker is loaded with the config saved with it, and takes none.")
    parser.add_argument('--dictionary_id_or_path', type=str, default=None, help='Entity dictionary: a JSON Lines file, or the id of a public dictionary such as zelda.')
    parser.add_argument('--num_candidates', type=int, default=5, help='Candidates per mention, from the retriever, for the reranker to rank. Without a reranker, the top one is taken.')
    parser.add_argument('--cache_dir', type=str, default=None, help='Directory to cache the downloaded datasets and dictionaries in.')
    # Never used, and to be removed in the next version: hidden, and warned about if given
    parser.add_argument('--top_k', type=int, default=None, help=SUPPRESS)
    return parser


def cli_main() -> None:
    args = build_parser().parse_args()
    main(args)

if __name__ == "__main__":
    cli_main()
