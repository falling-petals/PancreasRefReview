"""Within-study permutation control for the paired-donor centroid reranker."""

import hashlib
import json
from collections import defaultdict

import numpy as np
from numpy.typing import NDArray

from bioinfo_paired_rerank import rank_centroid_predictions


def _candidate_rows(
    query: NDArray, centers: NDArray, classes: NDArray
) -> tuple[NDArray, dict[tuple[int, int], list[int]]]:
    squared_distances = (
        np.sum(query**2, axis=1)[:, None]
        + np.sum(centers**2, axis=1)[None, :]
        - 2 * (query @ centers.T)
    )
    distances = np.sqrt(np.maximum(squared_distances, 0))
    nearest = np.argsort(distances, axis=1, kind="stable")
    pairs = defaultdict(list)
    if len(centers) < 2:
        return nearest, pairs

    first = np.take_along_axis(distances, nearest[:, :1], axis=1)[:, 0]
    second = np.take_along_axis(distances, nearest[:, 1:2], axis=1)[:, 0]
    margin = np.divide(second - first, second, out=np.zeros_like(second), where=second > 0)
    for row in np.flatnonzero(margin <= 0.15):
        lower, upper = sorted(nearest[row, :2], key=lambda index: classes[index])
        pairs[lower, upper].append(row)
    return nearest, pairs


def _donor_centroids(
    reference: NDArray, labels: NDArray, studies: NDArray, donors: NDArray
) -> dict[tuple[str, str], dict[str, NDArray]]:
    groups = defaultdict(list)
    for row, key in enumerate(zip(studies, donors, labels)):
        groups[key].append(row)

    means = defaultdict(dict)
    for (study, donor, label), rows in groups.items():
        if len(rows) >= 3:
            means[study, donor][label] = reference[rows].mean(axis=0)
    return means


def paired_control_predictions(
    reference: NDArray,
    query: NDArray,
    labels: NDArray,
    studies: NDArray,
    donors: NDArray,
    classes: NDArray,
    centers: NDArray,
    n_permutations: int = 128,
    seed: int = 20261125,
) -> tuple[NDArray, NDArray, NDArray, dict]:
    """Return baseline, real, and (permutation, query-cell) predictions.

    For each unordered class pair, the alphabetically first class retains its
    original donors and the second class is permuted within each study.
    An eligible donor must have at least three reference cells of each class.
    The real nonzero contrasts determine which studies can vote in all draws.
    A zero direction is omitted from the study median. An all-zero draw for a
    supporting study counts as an abstention in the fixed majority denominator.
    The same draws serve both candidate orderings by changing direction sign.
    A stable seed keyed by study and class names reuses draws across heldouts.
    """
    if not isinstance(n_permutations, (int, np.integer)) or n_permutations < 1:
        raise ValueError("n_permutations must be a positive integer.")

    reference, query, centers = (np.asarray(array, dtype=float) for array in (reference, query, centers))
    labels, studies, donors, classes = (np.asarray(array, dtype=str) for array in (labels, studies, donors, classes))
    baseline, real, official = rank_centroid_predictions(
        reference, query, labels, studies, donors, classes, centers
    )
    shuffled = np.tile(baseline, (n_permutations, 1))
    diagnostics = {
        **official,
        "low_margin_pairable": 0,
        "eligible_pairable": 0,
        "n_permutations": n_permutations,
        "eligible_pairs": 0,
        "ambiguous_pairs": 0,
        "shuffle_zero_study_draws": 0,
    }

    nearest, query_pairs = _candidate_rows(query, centers, classes)
    if not np.array_equal(baseline, classes[nearest[:, 0]]) or sum(map(len, query_pairs.values())) != official["low_margin"]:
        raise RuntimeError("Permutation candidate gate differs from the authoritative reranker.")
    diagnostics["ambiguous_pairs"] = len(query_pairs)

    donor_means = _donor_centroids(reference, labels, studies, donors)
    eligible_cells = 0

    for (lower, upper), pair_rows in sorted(query_pairs.items()):
        left_label, right_label = classes[[lower, upper]]
        study_means = defaultdict(list)
        for (study, donor), means in sorted(donor_means.items()):
            if left_label in means and right_label in means:
                study_means[study].append((means[left_label], means[right_label]))

        if any(len(means) >= 2 for means in study_means.values()):
            diagnostics["low_margin_pairable"] += len(pair_rows)

        supporting_studies = []
        for study, paired_means in study_means.items():
            paired_means = np.asarray(paired_means)
            left, right = paired_means[:, 0], paired_means[:, 1]
            identity_nonzero = np.linalg.norm(right - left, axis=1) > 0
            if identity_nonzero.any():
                supporting_studies.append((study, left, right))

        if len(supporting_studies) < 2:
            continue
        eligible_cells += len(pair_rows)
        diagnostics["eligible_pairs"] += 1
        if any(len(left) >= 2 for _, left, _ in supporting_studies):
            diagnostics["eligible_pairable"] += len(pair_rows)

        rows = np.asarray(pair_rows)
        midpoint = (centers[lower] + centers[upper]) / 2
        centered_query = query[rows] - midpoint
        orientation = np.where(nearest[rows, 0] == lower, 1.0, -1.0)
        positive_studies = np.zeros((n_permutations, len(rows)), dtype=int)
        joint_identity = np.ones(n_permutations, dtype=bool)

        for study, left, right in supporting_studies:
            seed_key = json.dumps([int(seed), study, left_label, right_label]).encode("utf-8")
            digest = hashlib.sha256(seed_key).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:16], "big"))
            count = len(left)
            identity = np.arange(count)
            assignments = np.asarray([rng.permutation(count) for _ in range(n_permutations)])
            joint_identity &= np.all(assignments == identity, axis=1)

            differences = right[None, :, :] - left[:, None, :]
            magnitudes = np.linalg.norm(differences, axis=2)
            directions = np.divide(
                differences,
                magnitudes[:, :, None],
                out=np.zeros_like(differences),
                where=magnitudes[:, :, None] > 0,
            )
            projections = (centered_query @ directions.reshape(count * count, -1).T)
            projections = projections.reshape(len(rows), count, count)
            for draw, assignment in enumerate(assignments):
                valid = magnitudes[identity, assignment] > 0
                if not valid.any():
                    diagnostics["shuffle_zero_study_draws"] += 1
                    continue
                votes = projections[:, identity[valid], assignment[valid]]
                positive_studies[draw] += orientation * np.median(votes, axis=1) > 0

        flips = positive_studies > len(supporting_studies) / 2
        shuffled[:, rows] = np.where(flips, classes[nearest[rows, 1]], baseline[rows])
        shuffled[np.ix_(joint_identity, rows)] = real[rows]

    if eligible_cells != official["eligible"]:
        raise RuntimeError("Permutation support differs from the authoritative reranker.")
    diagnostics["shuffle_flips"] = np.count_nonzero(shuffled != baseline, axis=1).tolist()
    return baseline, real, shuffled, diagnostics


def study_direction_predictions(
    reference: NDArray,
    query: NDArray,
    labels: NDArray,
    studies: NDArray,
    donors: NDArray,
    classes: NDArray,
    centers: NDArray,
    *,
    shared_midpoint: bool = True,
    average_scores: bool = False,
) -> tuple[NDArray, dict[str, int]]:
    """Use one contrast per study from the same donor support as the paired rule."""
    reference, query, centers = (
        np.asarray(array, dtype=float) for array in (reference, query, centers)
    )
    nearest, query_pairs = _candidate_rows(query, centers, classes)
    predictions = classes[nearest[:, 0]].copy()
    donor_means = _donor_centroids(reference, labels, studies, donors)
    eligible = 0
    for (lower, upper), pair_rows in query_pairs.items():
        left_label, right_label = classes[[lower, upper]]
        by_study = defaultdict(list)
        for (study, _), means in donor_means.items():
            if left_label in means and right_label in means:
                by_study[study].append((means[left_label], means[right_label]))

        study_directions = []
        study_midpoints = []
        for support in by_study.values():
            left, right = np.asarray(support).transpose(1, 0, 2)
            if np.any(np.linalg.norm(right - left, axis=1) > 0):
                left_center = left.mean(axis=0)
                right_center = right.mean(axis=0)
                difference = right_center - left_center
                study_midpoints.append((left_center + right_center) / 2)
                scale = np.linalg.norm(difference)
                study_directions.append(difference / scale if scale > 0 else difference)
        if len(study_directions) < 2:
            continue

        rows = np.asarray(pair_rows)
        eligible += len(rows)
        midpoint = (centers[lower] + centers[upper]) / 2
        orientation = np.where(nearest[rows, 0] == lower, 1.0, -1.0)
        directions = np.asarray(study_directions)
        if shared_midpoint:
            projections = (query[rows] - midpoint) @ directions.T
        else:
            offsets = (np.asarray(study_midpoints) * directions).sum(axis=1)
            projections = query[rows] @ directions.T - offsets
        signed_scores = projections * orientation[:, None]
        if average_scores:
            should_flip = signed_scores.mean(axis=1) > 0
        else:
            should_flip = (signed_scores > 0).sum(axis=1) > len(study_directions) / 2
        flipped = rows[should_flip]
        predictions[flipped] = classes[nearest[flipped, 1]]
    return predictions, {"eligible": eligible}
