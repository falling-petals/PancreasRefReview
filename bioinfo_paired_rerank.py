"""Rerank close centroid predictions using within-donor reference contrasts."""

from collections import defaultdict

import numpy as np
from numpy.typing import NDArray


def rank_centroid_predictions(
    reference: NDArray,
    query: NDArray,
    labels: NDArray,
    studies: NDArray,
    donors: NDArray,
    classes: NDArray,
    centers: NDArray,
) -> tuple[NDArray, NDArray, dict[str, int]]:
    """Return baseline labels, reranked labels, and counts of queried cells."""
    reference = np.asarray(reference, dtype=float)
    query = np.asarray(query, dtype=float)
    centers = np.asarray(centers, dtype=float)
    classes = np.asarray(classes, dtype=str)
    labels = np.asarray(labels, dtype=str)
    studies = np.asarray(studies, dtype=str)
    donors = np.asarray(donors, dtype=str)

    if reference.ndim != 2 or query.ndim != 2 or centers.ndim != 2:
        raise ValueError("Reference, query, and centers must be two-dimensional.")
    if centers.shape != (classes.size, reference.shape[1]) or query.shape[1] != reference.shape[1]:
        raise ValueError("Reference, query, and centers must share the same embedding dimensions.")
    if classes.ndim != 1 or classes.size == 0 or np.unique(classes).size != classes.size:
        raise ValueError("Classes must be a nonempty vector of unique labels.")
    if any(values.shape != (len(reference),) for values in (labels, studies, donors)):
        raise ValueError("Labels, studies, and donors must align with reference rows.")

    squared_distances = (
        np.sum(query**2, axis=1)[:, None]
        + np.sum(centers**2, axis=1)[None, :]
        - 2 * (query @ centers.T)
    )
    distances = np.sqrt(np.maximum(squared_distances, 0))
    nearest = np.argsort(distances, axis=1, kind="stable")
    baseline = classes[nearest[:, 0]]
    reranked = baseline.copy()
    diagnostics = {"low_margin": 0, "eligible": 0, "flips": 0}
    if classes.size < 2:
        return baseline, reranked, diagnostics

    distance_first = np.take_along_axis(distances, nearest[:, :1], axis=1)[:, 0]
    distance_second = np.take_along_axis(distances, nearest[:, 1:2], axis=1)[:, 0]
    margin = np.divide(
        distance_second - distance_first,
        distance_second,
        out=np.zeros_like(distance_second),
        where=distance_second > 0,
    )
    query_pairs = defaultdict(list)
    for query_index in np.flatnonzero(margin <= 0.15):
        first, second = nearest[query_index, :2]
        query_pairs[first, second].append(query_index)
    diagnostics["low_margin"] = sum(map(len, query_pairs.values()))

    donor_cells = defaultdict(list)
    for ref_index, (study, donor, label) in enumerate(zip(studies, donors, labels)):
        donor_cells[study, donor, label].append(ref_index)

    donor_means = defaultdict(dict)
    for (study, donor, label), indices in donor_cells.items():
        if len(indices) >= 3:
            donor_means[study, donor][label] = reference[indices].mean(axis=0)

    for (first, second), query_indices in query_pairs.items():
        first_label, second_label = classes[first], classes[second]
        directions_by_study = defaultdict(list)
        for (study, _), means in donor_means.items():
            if first_label not in means or second_label not in means:
                continue
            direction = means[second_label] - means[first_label]
            magnitude = np.linalg.norm(direction)
            if magnitude > 0:
                directions_by_study[study].append(direction / magnitude)

        if len(directions_by_study) < 2:
            continue

        diagnostics["eligible"] += len(query_indices)
        midpoint = (centers[first] + centers[second]) / 2
        centered_query = query[query_indices] - midpoint
        positive_studies = np.zeros(len(query_indices), dtype=int)
        for directions in directions_by_study.values():
            donor_projections = centered_query @ np.asarray(directions).T
            study_projection = np.median(donor_projections, axis=1)
            positive_studies += study_projection > 0

        flips = positive_studies > len(directions_by_study) / 2
        flipped_indices = np.asarray(query_indices)[flips]
        reranked[flipped_indices] = second_label
        diagnostics["flips"] += int(flips.sum())

    return baseline, reranked, diagnostics
