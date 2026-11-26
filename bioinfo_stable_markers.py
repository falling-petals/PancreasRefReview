"""Reference-only marker selection for a healthy pancreas annotation pilot."""

import operator

import numpy as np
from scipy import sparse
from scipy.stats import rankdata


MIN_GROUP_CELLS = 5
MIN_POSITIVE_STUDIES = 2
MIN_VARIANCE = 1e-12


def _validate(reference: sparse.csr_matrix, labels: np.ndarray, max_genes: int):
    maximum = operator.index(max_genes)
    if not sparse.issparse(reference) or reference.format != "csr":
        raise TypeError("reference must be a SciPy CSR matrix or array.")
    if len(reference.shape) != 2 or min(reference.shape) == 0:
        raise ValueError("reference must contain at least one cell and one gene.")
    if not np.isfinite(reference.data).all() or (reference.data < 0).any():
        raise ValueError("reference must contain finite, nonnegative log1p(CP10K) values.")
    if maximum <= 0:
        raise ValueError("max_genes must be positive.")
    cell_types = np.asarray(labels)
    if cell_types.shape != (reference.shape[0],):
        raise ValueError("labels must have one entry per reference row.")
    return reference.astype(np.float64, copy=False), cell_types, min(maximum, reference.shape[1])


def _mean_and_variance(reference: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(reference.mean(axis=0)).ravel()
    second_moment = np.asarray(reference.power(2).mean(axis=0)).ravel()
    return mean, np.maximum(second_moment - mean**2, 0.0)


def _standardized_effect(
    reference: sparse.csr_matrix,
    target: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
) -> np.ndarray | None:
    n_target = int(target.sum())
    n_other = reference.shape[0] - n_target
    if min(n_target, n_other) < MIN_GROUP_CELLS:
        return None
    mean_target = np.asarray(reference[target].mean(axis=0)).ravel()
    # E[target] - E[rest] expressed using the whole-cohort mean.
    difference = (mean_target - mean) * (reference.shape[0] / n_other)
    return np.divide(
        difference,
        np.sqrt(variance),
        out=np.zeros_like(difference),
        where=(variance > MIN_VARIANCE) & (np.abs(difference) > MIN_VARIANCE),
    )


def _signed_percentile(effect: np.ndarray) -> np.ndarray:
    active = effect != 0.0
    scores = np.zeros_like(effect)
    if active.any():
        ranks = rankdata(np.abs(effect[active]), method="average")
        scores[active] = np.sign(effect[active]) * ranks / ranks.size
    return scores


def _allocate(
    rankings: list[np.ndarray],
    variance: np.ndarray,
    maximum: int,
) -> np.ndarray:
    quota = maximum // len(rankings)
    selected = np.zeros(variance.size, dtype=bool)
    genes = []
    positions = np.zeros(len(rankings), dtype=np.intp)
    # Cycle through classes so overlapping markers are counted only once.
    for _ in range(quota):
        for index, ranking in enumerate(rankings):
            position = positions[index]
            while position < ranking.size and selected[ranking[position]]:
                position += 1
            if position < ranking.size:
                gene = ranking[position]
                genes.append(gene)
                selected[gene] = True
                position += 1
            positions[index] = position
    remaining = maximum - len(genes)
    if remaining:
        variance_ranking = np.argsort(-variance, kind="stable")
        genes.extend(variance_ranking[~selected[variance_ranking]][:remaining])
    return np.asarray(genes, dtype=np.intp)


def _positive_ranking(scores: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    genes = np.flatnonzero(eligible & (scores > 0.0))
    return genes[np.argsort(-scores[genes], kind="stable")]


def select_stable_genes(
    reference: sparse.csr_matrix,
    labels: np.ndarray,
    studies: np.ndarray,
    max_genes: int,
) -> np.ndarray:
    """Select positive markers that agree across eligible reference studies.

    Each eligible study has at least five target and five remaining cells. Rank
    the absolute standardized shifts within each study while retaining their
    signs. A gene needs a positive shift in at least two studies and in a strict
    majority of eligible studies. Rank by the median signed percentile minus
    a quarter of its across-study range. A class with no cross-study support
    receives no marker picks. Use floor(max_genes / n_classes) draws per class,
    then fill unused slots by pooled reference variance.
    """
    matrix, labels, maximum = _validate(reference, labels, max_genes)
    studies = np.asarray(studies)
    if studies.shape != (matrix.shape[0],):
        raise ValueError("studies must have one entry per reference row.")

    classes, encoded_labels = np.unique(labels, return_inverse=True)
    all_scores = [[] for _ in classes]
    for study in np.unique(studies):
        membership = studies == study
        study_matrix = matrix[membership]
        study_labels = encoded_labels[membership]
        mean, variance = _mean_and_variance(study_matrix)
        for class_index in np.unique(study_labels):
            effect = _standardized_effect(study_matrix, study_labels == class_index, mean, variance)
            if effect is not None:
                all_scores[class_index].append(_signed_percentile(effect))

    rankings = []
    for per_study in all_scores:
        if len(per_study) < MIN_POSITIVE_STUDIES:
            rankings.append(np.empty(0, dtype=np.intp))
            continue
        stacked = np.asarray(per_study)
        positive_count = (stacked > 0.0).sum(axis=0)
        eligible = (positive_count >= MIN_POSITIVE_STUDIES) & (2 * positive_count > len(per_study))
        aggregate = np.median(stacked, axis=0) - 0.25 * np.ptp(stacked, axis=0)
        rankings.append(_positive_ranking(aggregate, eligible))
    _, variance = _mean_and_variance(matrix)
    return _allocate(rankings, variance, maximum)


def select_pooled_genes(
    reference: sparse.csr_matrix,
    labels: np.ndarray,
    max_genes: int,
) -> np.ndarray:
    """Apply the same group minimum, class quotas and variance fill to pooled markers."""
    matrix, labels, maximum = _validate(reference, labels, max_genes)
    mean, variance = _mean_and_variance(matrix)
    rankings = []
    for label in np.unique(labels):
        effect = _standardized_effect(matrix, labels == label, mean, variance)
        if effect is None:
            rankings.append(np.empty(0, dtype=np.intp))
        else:
            rankings.append(_positive_ranking(effect, effect > 0))
    return _allocate(rankings, variance, maximum)
