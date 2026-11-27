"""Implementation of the average best-match F1 of Yang and Leskovec (2013)."""

from __future__ import annotations

from typing import Any

import numpy as np

from coverchecks.metrics.covers import Cover


def average_f1(
    detected: Cover,
    reference: Cover,
) -> dict[str, Any]:
    """Calculate the symmetric average best-match F1 of Yang and Leskovec (2013) between two covers.

    Each community's best F1 against the other cover is averaged in each direction, and the score
    is the mean of the two averages.

    Returns:
        Dict with 'average_f1', the two directional means, and 'per_detected', a list of
        per-community best matches carrying precision, recall, and F1.

    """

    def best_match(source: set[Any], targets: Cover) -> tuple[int | None, float, float, float]:
        best: tuple[int | None, float, float, float] = (None, 0.0, 0.0, 0.0)
        for target_id, target_members in targets.items():
            target = set(target_members)
            intersection = len(source & target)
            if intersection == 0:
                continue
            precision = intersection / len(source) if source else 0.0
            recall = intersection / len(target) if target else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            if f1 > best[3]:
                best = (target_id, precision, recall, f1)
        return best

    if not detected or not reference:
        return {
            'average_f1': 0.0,
            'detected_to_reference': 0.0,
            'reference_to_detected': 0.0,
            'per_detected': [],
        }

    per_detected = []
    for detected_id, members in detected.items():
        match_id, precision, recall, f1 = best_match(set(members), reference)
        per_detected.append(
            {
                'detected_id': detected_id,
                'size': len(members),
                'best_match_reference': match_id,
                'precision': precision,
                'recall': recall,
                'f1': f1,
            },
        )

    reference_scores = [best_match(set(members), detected)[3] for members in reference.values()]

    detected_to_reference = float(np.mean([entry['f1'] for entry in per_detected]))
    reference_to_detected = float(np.mean(reference_scores))

    return {
        'average_f1': 0.5 * (detected_to_reference + reference_to_detected),
        'detected_to_reference': detected_to_reference,
        'reference_to_detected': reference_to_detected,
        'per_detected': per_detected,
    }
