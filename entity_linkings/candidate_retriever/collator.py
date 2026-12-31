import logging
import random
from dataclasses import dataclass
from typing import Any, Optional, Union

import torch
from transformers import BatchEncoding
from transformers.data.data_collator import pad_without_fast_tokenizer_warning

from entity_linkings.data_utils import CollatorBase, EntityDictionary

logger = logging.getLogger(__name__)

# The fields of the retriever's Config that choose the negatives, named as in CollatorForRetrieval
NEGATIVE_FLAGS = ("inbatch_negatives",)


def negative_flags(config: Any, num_hard_negatives: int) -> dict[str, bool]:
    '''The negative flags of the retriever's config, to hand on to the collator.'''
    flags = {name: getattr(config, name) for name in NEGATIVE_FLAGS}
    if not flags["inbatch_negatives"] and num_hard_negatives <= 0:
        raise ValueError(
            "inbatch_negatives: false compares each mention with its own hard negatives only, "
            "so num_hard_negatives must be greater than 0."
        )
    return flags


@dataclass
class CollatorForRetrieval(CollatorBase):
    '''Collates mentions with the candidates their contrastive loss compares them with.

    The candidates are the golds of the batch and the hard negatives of each mention, each
    once. Turning inbatch_negatives off (see DUALENCODER.Config) adds the candidates_mask of
    `contrastive_loss`; left on, as it is by default, no mask is added.
    '''
    dictionary: Optional[EntityDictionary] = None
    num_hard_negatives: int = 0
    random_negative_sampling: bool = False
    inbatch_negatives: bool = True

    def sample_hard_negatives(self, candidates: Optional[list[str]]) -> list[str]:
        '''The hard negatives a mention is trained with, out of those mined for it.'''
        if candidates is None or self.num_hard_negatives <= 0:
            return []
        if self.random_negative_sampling:
            return random.sample(candidates, self.num_hard_negatives)
        return candidates[:self.num_hard_negatives]

    def __call__(self, features: list[Union[dict[str, Any], BatchEncoding]]) -> BatchEncoding:
        if self.dictionary is None:
            raise ValueError("this modules needs to dictionary.")

        features = [f.copy() for f in features]
        inbatch_ids, own_negative_ids = [], []
        for f in features:
            labels = f.pop("labels")
            # As the entity it resolves to: ids missing from the dictionary are all NIL, and
            # deduplicated as written they would put several copies of it in the batch.
            inbatch_ids.append(self.dictionary(labels[0])["id"])
            own_negative_ids.append(self.sample_hard_negatives(f.pop("candidates", None)))
        hard_negative_ids = [cid for ids in own_negative_ids for cid in ids]

        batch = pad_without_fast_tokenizer_warning(
            self.tokenizer,
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )

        # TODO(multi-GPU): duplicates are removed within this batch only. Once candidates are
        # shared across processes (see TextEmbeddingModel.score_embeddings), another process
        # may hold a mention's gold entity too, which would count as a negative. Emit the
        # entity ids of the candidates and of the golds so the model can mask those columns.
        candidates_labels = list(set(inbatch_ids + list(set(hard_negative_ids))))
        candidates_encodings = pad_without_fast_tokenizer_warning(
            self.tokenizer,
            [self.dictionary(cid)['encoding'] for cid in candidates_labels],
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )
        batch.update({f'candidates_{k}': v for k, v in candidates_encodings.items()})

        candidates_idx = {cid: idx for idx, cid in enumerate(candidates_labels)}
        inbatch_labels = [candidates_idx[cid] for cid in inbatch_ids]
        batch["labels"] = torch.tensor(inbatch_labels) if self.return_tensors == "pt" else inbatch_labels
        batch.update(self.similarity_masks(inbatch_ids, own_negative_ids, candidates_labels))

        return batch

    def similarity_masks(
            self,
            gold_ids: list[str],
            own_negative_ids: list[list[str]],
            column_ids: list[str],
        ) -> dict[str, torch.Tensor]:
        '''The masks of `contrastive_loss` the negative flags ask for, True where a pair counts.

        `column_ids` gives the entity of each candidate column.
        '''
        masks: dict[str, torch.Tensor] = {}
        if not self.inbatch_negatives:
            # Its own gold and its own hard negatives only
            masks["candidates_mask"] = torch.tensor([
                [cid == gold or cid in own for cid in column_ids]
                for gold, own in zip(gold_ids, map(set, own_negative_ids))
            ], dtype=torch.bool)
        return masks
