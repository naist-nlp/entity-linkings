
import pytest
import torch

from .loss import contrastive_loss


def embeddings(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(sum(shape)))


@pytest.mark.parametrize("distance", ["inner_product", "cosine", "euclidean"])
def test_without_masks_it_is_infonce_over_the_candidates(distance: str) -> None:
    mentions, candidates = embeddings(3, 8), embeddings(5, 8)
    labels = torch.tensor([0, 2, 4])

    loss, scores = contrastive_loss(mentions, candidates, labels, distance, 0.1)

    if distance == "cosine":
        expected_scores = torch.nn.functional.normalize(mentions, dim=1) @ torch.nn.functional.normalize(candidates, dim=1).T
    elif distance == "euclidean":
        expected_scores = -torch.cdist(mentions, candidates)
    else:
        expected_scores = mentions @ candidates.T
    expected_scores = expected_scores / 0.1
    torch.testing.assert_close(scores, expected_scores)
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(expected_scores, labels))


def test_without_labels_only_the_scores_come_back() -> None:
    loss, scores = contrastive_loss(embeddings(2, 4), embeddings(3, 4), None, "inner_product", 1.0)
    assert loss is None
    assert scores.shape == (2, 3)


def test_candidates_mask_leaves_the_other_candidates_out() -> None:
    mentions, candidates = embeddings(2, 4), embeddings(4, 4)
    labels = torch.tensor([0, 1])
    candidates_mask = torch.tensor([[True, False, True, False], [False, True, False, True]])

    loss, scores = contrastive_loss(mentions, candidates, labels, "inner_product", 1.0, candidates_mask=candidates_mask)

    raw = mentions @ candidates.T
    assert torch.isinf(scores[~candidates_mask]).all()
    expected = -(
        (raw[0, 0] - torch.logsumexp(raw[0, [0, 2]], 0)) + (raw[1, 1] - torch.logsumexp(raw[1, [1, 3]], 0))
    ) / 2
    torch.testing.assert_close(loss, expected)
