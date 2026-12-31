import logging
import os
from dataclasses import dataclass
from typing import Optional

from transformers import AutoTokenizer

from entity_linkings.data_utils import EntityDictionary

from ..base import IndexerBase, RetrieverBase
from ..dualencoder import DUALENCODER
from .encoder import TextEmbeddingModel
from .preprocessor import TextEmbeddingPreprocessor

logger = logging.getLogger(__name__)

class TEXTEMBEDDING(DUALENCODER):
    '''A text embedding model, such as E5, one encoder for the mentions and the entities.

    It is trained and searched as DUALENCODER is, but the texts start with the prefixes
    the model was trained with (e.g. ``"query: "`` and ``"passage: "`` for E5).
    '''

    @dataclass
    class Config(DUALENCODER.Config):
        '''The fields of DUALENCODER.Config, with other defaults, and these.

        Attributes:
            prefix_context: The prefix of a mention's context.
            prefix_candidate: The prefix of an entity.
            task_description: An instruction for instruction-tuned models, added before
                prefix_context as ``"Instruct: <task_description>\\n"``. Left out if empty.
        '''
        model_name_or_path: str = "intfloat/e5-base"
        pooling: str = 'mean'
        prefix_context: str = "query: "
        prefix_candidate: str = "passage: "
        task_description: str = ""

    config: Config

    def __init__(
            self,
            dictionary: EntityDictionary,
            config: Optional[Config] = None,
            index_path: Optional[str] = None,
            indexer_config: Optional[IndexerBase.Config] = None,
            attn_implementation: Optional[str] = None,
        ) -> None:
        RetrieverBase.__init__(self, dictionary, config, indexer_config=indexer_config, attn_implementation=attn_implementation)

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name_or_path)
        if os.path.exists(self.config.model_name_or_path):
            logger.info(f"Loading model from {self.config.model_name_or_path}")
            self.encoder = TextEmbeddingModel.from_pretrained(
                self.config.model_name_or_path,
                pooling=self.config.pooling,
                distance=self.config.distance,
                temperature=self.config.temperature,
                attn_implementation=self.attn_implementation,
            )
        else:
            self.tokenizer.add_special_tokens({"additional_special_tokens": self.special_tokens()})
            self.encoder = TextEmbeddingModel(
                model_name_or_path=self.config.model_name_or_path,
                pooling=self.config.pooling,
                distance=self.config.distance,
                temperature=self.config.temperature,
                attn_implementation=self.attn_implementation,
            )
            self.encoder.resize_token_embeddings(len(self.tokenizer))
        self.preprocessor = self.create_preprocessor()
        self.dictionary = self.preprocessor.dictionary_preprocess(
            self.dictionary, nil_name=self.config.nil_token, nil_description=self.config.nil_description
        )
        # TODO(multi-GPU): under torchrun every process loads the index here (several GB of
        # RAM each for millions of entities), though only the main one mines hard negatives.
        # Loading it on first use instead would need every user of self.indexer to go
        # through that. DUALENCODER.__init__ does the same.
        self.indexer = self.create_indexer(index_path=index_path) if index_path is not None else None

    def special_tokens(self) -> list[str]:
        '''Tokens added to the tokenizer when the model starts from a pre-trained one.'''
        return [self.config.ent_start_token, self.config.ent_end_token, self.config.entity_token, self.config.nil_token]

    def create_preprocessor(self) -> TextEmbeddingPreprocessor:
        return TextEmbeddingPreprocessor(
            self.tokenizer, self.config.ent_start_token, self.config.ent_end_token,
            self.config.entity_token, self.config.max_context_length,
            self.config.max_candidate_length, self.config.context_window_chars,
            self.config.prefix_context, self.config.prefix_candidate, self.config.task_description
        )