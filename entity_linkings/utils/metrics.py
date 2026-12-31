from typing import Any


def calculate_top1_accuracy(num_corrects: int, num_golds: int) -> dict[str, float]:
    return {
        "top1_accuracy": num_corrects / num_golds if num_golds > 0 else 0.
    }


def calculate_recall_mrr(predictions: list[dict[str, Any]]) -> dict[str, int | float]:
    true, tp_1, tp_10, tp_50, tp_100, reciprocal_rank = 0, 0, 0, 0, 0, 0.
    for prediction in predictions:
        true += 1
        best_rank = 0
        indices = [result['id'] for result in prediction['predict']]
        for label in prediction['gold']:
            if label in indices:
                rank = indices.index(label) + 1
                if rank < best_rank or best_rank == 0:
                    best_rank = rank
        if best_rank > 0:
            if best_rank == 1:
                tp_1 += 1
            if best_rank <= 10:
                tp_10 += 1
            if best_rank <= 50:
                tp_50 += 1
            if best_rank <= 100:
                tp_100 += 1
            reciprocal_rank += 1 / best_rank

    return {
        "recall@1": tp_1 / true if true > 0 else 0.,
        "recall@10": tp_10 / true if true > 0 else 0.,
        "recall@50": tp_50 / true if true > 0 else 0.,
        "recall@100": tp_100 / true if true > 0 else 0.,
        "mrr@100": reciprocal_rank / true if true > 0. else 0.
    }


def calculate_inkb_f1(predictions: list[list[dict[str, Any]]], golds: list[list[dict[str, Any]]]) -> dict[str, int | float]:
    tp, t, p = 0, 0, 0
    assert len(predictions) == len(golds)
    for prediction, gold in zip(predictions, golds):
        gold_ids = {(gold['start'], gold['end']): gold['label'] for gold in gold}
        pred_ids = {(result['start'], result['end']): result['label'] for result in prediction}
        for p_span, p_label in pred_ids.items():
            if p_span in gold_ids and len(set(p_label) & set(gold_ids[p_span])) > 0:
                tp += 1
        t += len(gold_ids)
        p += len(pred_ids)

    precision = tp / p if p > 0 else 0.
    recall = tp / t if t > 0 else 0.
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }
