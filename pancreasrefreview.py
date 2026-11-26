"""Fit and test frozen PancreasRefReview classifiers for one study holdout."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics.pairwise import pairwise_distances_argmin
from sklearn.utils.extmath import safe_sparse_dot

from bioinfo_stable_markers import select_stable_genes


METHODS = (
    "stable_markers",
    "stable_markers_direction",
    "stable_markers_study_vote",
    "stable_markers_rare_corroboration",
)
MODEL_VERSION = 1
TAIL_MAX_FRACTION = 0.05
TAIL_MIN_REFERENCE = 10
TAIL_MIN_QUERY = 5


def load_data(directory: Path) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    raw = sparse.load_npz(directory / "expression.npz")
    if len(raw.shape) != 2 or min(raw.shape) == 0:
        raise ValueError("Expression matrix must be nonempty and two-dimensional.")
    if np.iscomplexobj(raw.data) or not np.isfinite(raw.data).all() or (raw.data < 0).any():
        raise ValueError("Expression values must be finite, real, and nonnegative.")
    counts = sparse.csr_matrix(raw, dtype=np.float64)
    counts.sum_duplicates()
    counts.eliminate_zeros()

    genes = (directory / "genes.txt").read_text(encoding="utf-8-sig").splitlines()
    if len(genes) != counts.shape[1] or "" in genes or len(set(genes)) != len(genes):
        raise ValueError("genes.txt must name every matrix column once, in matrix order.")

    fields = ("study", "donor", "cell_type")
    rows = []
    with (directory / "metadata.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or any(reader.fieldnames.count(field) != 1 for field in fields):
            raise ValueError("CSV requires one column each named study, donor, and cell_type.")
        for row in reader:
            values = tuple((row[field] or "").strip() for field in fields)
            if not all(values):
                raise ValueError(f"Missing study, donor, or cell_type at CSV line {reader.line_num}.")
            rows.append(values)
    if len(rows) != counts.shape[0]:
        raise ValueError(f"CSV has {len(rows)} rows but the matrix has {counts.shape[0]} cells.")
    return counts, np.asarray(rows, dtype=str).T, np.asarray(genes, dtype=str)


def log_normalize(counts: sparse.csr_matrix) -> sparse.csr_matrix:
    totals = np.asarray(counts.sum(axis=1)).ravel()
    if (totals == 0).any() or not np.isfinite(totals).all():
        raise ValueError("Each selected cell must have a finite, nonzero library size.")
    normalized = counts.copy()
    normalized.data = np.log1p(
        10_000 * (normalized.data / np.repeat(totals, np.diff(normalized.indptr)))
    )
    return normalized


def fit_study_directions(
    embedded: np.ndarray, studies: np.ndarray, donors: np.ndarray, labels: np.ndarray,
    classes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    groups = defaultdict(list)
    for row, key in enumerate(zip(studies, donors, labels)):
        groups[key].append(row)
    donor_centers = defaultdict(dict)
    for (study, donor, label), rows in groups.items():
        if len(rows) >= 3:
            donor_centers[study, donor][label] = embedded[rows].mean(axis=0)

    # One direction per supporting study for each unordered class pair.
    bounds = np.zeros((len(classes), len(classes), 2), dtype=np.intp)
    directions = []
    for lower, upper in combinations(range(len(classes)), 2):
        left_label, right_label = classes[[lower, upper]]
        by_study = defaultdict(list)
        for (study, _), centers in donor_centers.items():
            if left_label in centers and right_label in centers:
                by_study[study].append((centers[left_label], centers[right_label]))
        start = len(directions)
        for support in by_study.values():
            left, right = np.asarray(support).transpose(1, 0, 2)
            if np.any(np.linalg.norm(right - left, axis=1) > 0):
                difference = right.mean(axis=0) - left.mean(axis=0)
                scale = np.linalg.norm(difference)
                directions.append(difference / scale if scale > 0 else difference)
        bounds[lower, upper] = (start, len(directions))
    return bounds, np.asarray(directions, dtype=float).reshape(-1, embedded.shape[1])


def train(counts: sparse.csr_matrix, metadata: np.ndarray, genes: np.ndarray,
          holdout: str) -> dict[str, np.ndarray]:
    studies, donors, labels = metadata
    reference = studies != holdout
    if not reference.any() or reference.all():
        raise ValueError(f"Both reference and query cells are required for {holdout}.")
    expression = log_normalize(counts[reference])
    studies, donors, labels = metadata[:, reference]

    markers = select_stable_genes(expression, labels, studies, 1000)
    n_components = min(32, len(markers), len(labels))
    if n_components < 2:
        raise ValueError("At least two reference cells and genes are needed for the projection.")
    model = TruncatedSVD(n_components=n_components, random_state=0)
    embedded = model.fit_transform(expression[:, markers])

    classes, class_counts = np.unique(labels, return_counts=True)
    centers = np.asarray([embedded[labels == label].mean(axis=0) for label in classes])
    study_order = np.unique(studies)
    study_centers = np.zeros((len(study_order), *centers.shape), dtype=embedded.dtype)
    study_support = np.zeros((len(study_order), len(classes)), dtype=bool)
    for index, study in enumerate(study_order):
        selected = studies == study
        study_labels, study_embedding = labels[selected], embedded[selected]
        eligible_classes = np.unique(study_labels)
        study_support[index] = np.isin(classes, eligible_classes)
        study_centers[index, study_support[index]] = [
            study_embedding[study_labels == label].mean(axis=0) for label in eligible_classes
        ]
    bounds, directions = fit_study_directions(embedded, studies, donors, labels, classes)
    return {
        "version": np.asarray(MODEL_VERSION),
        "holdout": np.asarray(holdout),
        "genes": genes,
        "markers": markers,
        "components": model.components_,
        "classes": classes,
        "class_counts": class_counts,
        "centers": centers,
        "study_centers": study_centers,
        "study_support": study_support,
        "direction_bounds": bounds,
        "directions": directions,
    }


def reference_vote(query: np.ndarray, model: dict[str, np.ndarray],
                   pooled: np.ndarray) -> np.ndarray:
    classes = model["classes"]
    votes = np.zeros((len(query), len(classes)), dtype=np.int32)
    rows = np.arange(len(query))
    for centers, support in zip(model["study_centers"], model["study_support"], strict=True):
        winners = np.flatnonzero(support)[pairwise_distances_argmin(query, centers[support])]
        votes[rows, winners] += 1
    highest_votes = votes.max(axis=1, keepdims=True)
    unique_majority = (votes == highest_votes).sum(axis=1) == 1
    return np.where(unique_majority, classes[votes.argmax(axis=1)], pooled)


def review_directions(query: np.ndarray, model: dict[str, np.ndarray]) -> tuple[np.ndarray, int]:
    centers = model["centers"]
    classes = model["classes"]
    squared_distances = (
        np.sum(query**2, axis=1)[:, None]
        + np.sum(centers**2, axis=1)[None, :]
        - 2 * (query @ centers.T)
    )
    distances = np.sqrt(np.maximum(squared_distances, 0))
    nearest = np.argsort(distances, axis=1, kind="stable")
    predictions = classes[nearest[:, 0]].copy()
    if len(centers) < 2:
        return predictions, 0

    first = np.take_along_axis(distances, nearest[:, :1], axis=1)[:, 0]
    second = np.take_along_axis(distances, nearest[:, 1:2], axis=1)[:, 0]
    margin = np.divide(second - first, second, out=np.zeros_like(second), where=second > 0)
    pairs = defaultdict(list)
    for row in np.flatnonzero(margin <= 0.15):
        lower, upper = sorted(nearest[row, :2], key=lambda index: classes[index])
        pairs[lower, upper].append(row)

    eligible = 0
    for (lower, upper), pair_rows in pairs.items():
        start, stop = model["direction_bounds"][lower, upper]
        directions = model["directions"][start:stop]
        if len(directions) < 2:
            continue
        rows = np.asarray(pair_rows)
        eligible += len(rows)
        midpoint = (centers[lower] + centers[upper]) / 2
        orientation = np.where(nearest[rows, 0] == lower, 1.0, -1.0)
        projections = (query[rows] - midpoint) @ directions.T
        signed_scores = projections * orientation[:, None]
        should_flip = (signed_scores > 0).sum(axis=1) > len(directions) / 2
        flipped = rows[should_flip]
        predictions[flipped] = classes[nearest[flipped, 1]]
    return predictions, eligible


def score(truth: np.ndarray, predicted: np.ndarray, tail: list[str]) -> dict:
    classes = np.unique(truth)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=classes, zero_division=0
    )
    tail_mask = np.isin(classes, tail)
    return {
        "accuracy": float(np.mean(truth == predicted)),
        "macro_f1": float(f1.mean()),
        "tail_macro_f1": float(f1[tail_mask].mean()) if tail_mask.any() else None,
        "per_query_class": {
            str(label): {
                "query_cells": int(n),
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
            }
            for label, n, p, r, f in zip(classes, support, precision, recall, f1, strict=True)
        },
    }


def epsilon_counts(truth: np.ndarray, predictions: np.ndarray) -> dict[str, int]:
    true_eps = truth == "epsilon"
    predicted_eps = predictions == "epsilon"
    return {
        "true_positive": int(np.count_nonzero(true_eps & predicted_eps)),
        "false_positive": int(np.count_nonzero(~true_eps & predicted_eps)),
        "false_negative": int(np.count_nonzero(true_eps & ~predicted_eps)),
    }


def flips_breakdown(mask: np.ndarray, baseline: np.ndarray, review: np.ndarray,
                    truth: np.ndarray) -> dict[str, int]:
    return {
        "flips": int(np.count_nonzero(mask)),
        "corrected_by_review": int(np.count_nonzero(mask & (baseline != truth) & (review == truth))),
        "harmed_by_review": int(np.count_nonzero(mask & (baseline == truth) & (review != truth))),
        "wrong_to_wrong": int(np.count_nonzero(mask & (baseline != truth) & (review != truth))),
    }


def test(counts: sparse.csr_matrix, metadata: np.ndarray, genes: np.ndarray,
         model: dict[str, np.ndarray], output: Path) -> None:
    if not np.array_equal(genes, model["genes"]):
        raise ValueError("genes.txt must match the ordered gene axis in the checkpoint.")
    holdout = model["holdout"].item()
    studies, donors, labels = metadata
    classes = model["classes"]
    query_rows = np.flatnonzero((studies == holdout) & np.isin(labels, classes))
    if not query_rows.size:
        raise ValueError(f"No supported query types for {holdout}.")

    normalized = log_normalize(counts[query_rows])
    query = safe_sparse_dot(normalized[:, model["markers"]], model["components"].T)
    baseline = classes[pairwise_distances_argmin(query, model["centers"])]
    review, eligible = review_directions(query, model)
    vote = reference_vote(query, model, baseline)
    ref_counts = model["class_counts"]
    n_reference = int(ref_counts.sum())
    rare = ref_counts <= TAIL_MAX_FRACTION * n_reference
    proposed = (baseline != review) & np.isin(review, classes[rare])
    blocked = proposed & (review != vote)
    predictions = dict(zip(METHODS, (baseline, review, vote, np.where(blocked, baseline, review)),
                           strict=True))

    truth = labels[query_rows]
    query_donors = donors[query_rows]
    query_counts = Counter(truth)
    tail = [
        label for label, count, is_rare in zip(classes, ref_counts, rare, strict=True)
        if is_rare and count >= TAIL_MIN_REFERENCE and query_counts[label] >= TAIL_MIN_QUERY
    ]
    scores = {method: score(truth, predicted, tail) for method, predicted in predictions.items()}
    fold = {
        "held_out_study": holdout,
        "reference_cells": n_reference,
        "query_cells": int(np.count_nonzero(studies == holdout)),
        "query_cells_scored": len(query_rows),
        "query_donors": len(np.unique(query_donors)),
        "low_frequency_types": tail,
        "scores": scores,
        "diagnostics": {
            "eligible": eligible,
            "corrected": int(np.count_nonzero((review == truth) & (baseline != truth))),
            "harmed": int(np.count_nonzero((review != truth) & (baseline == truth))),
            "flips": int(np.count_nonzero(review != baseline)),
        },
        "rare_corroboration": {
            "reference_rare_types": classes[rare].tolist(),
            "proposed_flips": flips_breakdown(proposed, baseline, review, truth),
            "blocked_flips": flips_breakdown(blocked, baseline, review, truth),
            "blocked_by_destination": dict(sorted(Counter(review[blocked]).items())),
            "blocked_from_epsilon": int(np.count_nonzero(blocked & (baseline == "epsilon"))),
            "epsilon": {
                method: epsilon_counts(truth, predicted) for method, predicted in predictions.items()
            },
            "epsilon_by_donor": {},
        },
    }
    for donor in np.unique(query_donors):
        selected = query_donors == donor
        fold["rare_corroboration"]["epsilon_by_donor"][str(donor)] = {
            method: epsilon_counts(truth[selected], predicted[selected])
            for method, predicted in predictions.items()
        }

    output.mkdir(parents=True)
    with (output / "predictions.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("held_out_study", "query_index", "true_cell_type", *METHODS))
        writer.writerows(zip(
            [holdout] * len(query_rows), query_rows + 1, truth, *predictions.values(), strict=True
        ))
    result = {
        "analysis": "loaded checkpoint",
        "maximum_reference_destination_fraction": TAIL_MAX_FRACTION,
        "folds": [fold],
        "summary_equal_study_weight": {
            method: {key: scores[method][key] for key in ("macro_f1", "tail_macro_f1", "accuracy")}
            for method in METHODS
        },
    }
    with (output / "results.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_command = commands.add_parser("train", help="Fit one reference-only fold.")
    test_command = commands.add_parser("test", help="Score the holdout with a saved checkpoint.")
    for command in (train_command, test_command):
        command.add_argument("--data", required=True, type=Path)
        command.add_argument("--model", required=True, type=Path)
    train_command.add_argument("--holdout", required=True)
    test_command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.command == "train":
        if args.model.exists():
            raise FileExistsError(args.model)
        arrays = train(*load_data(args.data), args.holdout)
        args.model.parent.mkdir(parents=True, exist_ok=True)
        with args.model.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        with np.load(args.model, allow_pickle=False) as archive:
            if "version" not in archive or archive["version"].item() != MODEL_VERSION:
                raise ValueError("Unsupported checkpoint format version.")
            model = {name: archive[name] for name in archive.files}
        test(*load_data(args.data), model, args.output)


if __name__ == "__main__":
    main()

