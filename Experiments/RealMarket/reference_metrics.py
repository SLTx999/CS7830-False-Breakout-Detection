"""Reference metrics for verifying binary breakout predictions."""

from itertools import groupby
from operator import itemgetter as _itemgetter


def require_matching_ids(expected, actual):
    missing = expected.keys() - actual.keys()
    extra = actual.keys() - expected.keys()
    if missing or extra:
        raise ValueError(
            f"ID coverage mismatch: {len(missing)} missing and {len(extra)} extra"
        )


def fraction(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def metrics(labels, scores, threshold):
    require_matching_ids(labels, scores)
    if not labels or not all(value in (0, 1) for value in labels.values()):
        raise ValueError("Labels must contain binary outcomes")
    if not 0 <= threshold <= 1 or not all(0 <= score <= 1 for score in scores.values()):
        raise ValueError("Threshold and all probabilities must be finite and in [0, 1]")
    ranked = sorted(
        ((scores[event_id], label) for event_id, label in labels.items()), reverse=True
    )
    positives = sum(labels.values())
    sample_count = len(labels)
    true_positives = false_positives = 0
    rows_seen = positives_seen = 0
    average_precision = 0.0
    for score, group in groupby(ranked, key=_itemgetter(0)):
        outcomes = [label for _, label in group]
        group_positives = sum(outcomes)
        group_size = len(outcomes)
        rows_seen += group_size
        positives_seen += group_positives
        recall_step = fraction(group_positives, positives)
        precision_at_score = fraction(positives_seen, rows_seen)
        average_precision += recall_step * precision_at_score
        if score >= threshold:
            true_positives += group_positives
            false_positives += group_size - group_positives
    false_negatives = positives - true_positives
    true_negatives = sample_count - positives - false_positives
    return {
        "n": sample_count,
        "positives": positives,
        "prevalence": fraction(positives, sample_count),
        "average_precision": average_precision,
        "threshold": threshold,
        "precision": fraction(true_positives, true_positives + false_positives),
        "recall": fraction(true_positives, positives),
        "f1": fraction(
            2 * true_positives, 2 * true_positives + false_positives + false_negatives
        ),
        "confusion_matrix": {
            "tn": true_negatives,
            "fp": false_positives,
            "fn": false_negatives,
            "tp": true_positives,
        },
    }
