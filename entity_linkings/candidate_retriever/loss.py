from typing import Optional

import torch
import torch.nn as nn


def similarity(a: torch.Tensor, b: torch.Tensor, distance: str) -> torch.Tensor:
    '''Every row of a against every row of b, higher for the nearer. Cosine expects both
    normalized already.'''
    if distance == "euclidean":
        return -torch.cdist(a, b, p=2)
    return a @ b.T


def contrastive_loss(
        mention_embeddings: torch.Tensor,
        candidates_embeddings: torch.Tensor,
        labels: Optional[torch.Tensor],
        distance: str,
        temperature: float,
        candidates_mask: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
    '''InfoNCE of each mention against its gold candidate, and the scores of the candidates.

    The candidates are scored against every mention, and `labels` gives the column of each
    mention's gold.

        candidates_mask (mentions, candidates): True for the candidates scored against each
            mention. All of them when left out, which uses the golds and the hard negatives
            of the other mentions as in-batch negatives.

    The scores come back with candidates_mask applied, so that what is measured from them
    ranks only the candidates the loss compares.
    '''
    if distance == "cosine":
        mention_embeddings = nn.functional.normalize(mention_embeddings, p=2, dim=1)
        candidates_embeddings = nn.functional.normalize(candidates_embeddings, p=2, dim=1)
    # Cosine scores stay within [-1, 1], which leaves the softmax nearly flat unless
    # they are scaled up, so InfoNCE needs the temperature.
    scores = similarity(mention_embeddings, candidates_embeddings, distance) / temperature  # (bs, cs)
    if candidates_mask is not None:
        scores = scores.masked_fill(~candidates_mask, float("-inf"))

    if labels is None:
        return (None, scores)

    loss = nn.functional.cross_entropy(scores, labels, reduction="mean")
    return (loss, scores)
