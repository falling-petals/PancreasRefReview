"""Replay frozen predictions and test a reference-only guard on study-level flips."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import pairwise_distances_argmin

from bioinfo_pair_mechanism import study_direction_predictions
from bioinfo_stable_markers import select_stable_genes
from donor_cell_pilot import (
    MAX_GENES,
    TAIL_MAX_FRACTION,
    TAIL_MIN_QUERY,
    TAIL_MIN_REFERENCE,
    build_centroids,
    load_inputs,
    log_normalize,
    score,
)
from pancreas_module_benchmark import project, summarize
from pancreas_paper_benchmark import reference_vote
from score_coralysis import read_csv


BASELINE = "stable_markers"
REVIEW = "stable_markers_direction"
STUDY_VOTE = "stable_markers_study_vote"
GUARDED = "stable_markers_reference_support"
FROZEN_METHODS = (BASELINE, REVIEW, STUDY_VOTE)
MIN_CALIBRATION_CELLS = 10
MIN_CALIBRATION_DONORS = 2
QUANTILE = 0.95


def load_frozen(path, studies, holdouts):
    fields = ("held_out_study", "query_index", *FROZEN_METHODS)
    folds = defaultdict(dict)
    for line, (study, raw_index, *predictions) in read_csv(path, fields):
        if not raw_index.isascii() or not raw_index.isdecimal():
            raise ValueError(f"Invalid one-based query_index at frozen CSV line {line}.")
        index = int(raw_index)
        if not 1 <= index <= len(studies) or studies[index - 1] != study:
            raise ValueError(f"Misaligned study or query_index at frozen CSV line {line}.")
        if study in holdouts:
            if index in folds[study]:
                raise ValueError(f"Duplicate query_index at frozen CSV line {line}.")
            folds[study][index] = predictions
    return folds


def verify_frozen(holdout, rows, predictions, frozen):
    indices = rows + 1
    if set(indices) != frozen.keys():
        missing = sorted(set(indices) - frozen.keys())
        extra = sorted(frozen.keys() - set(indices))
        raise ValueError(f"{holdout}: frozen indices differ (missing {missing[:5]}, extra {extra[:5]}).")
    expected = np.asarray([frozen[row] for row in indices])
    for col, method in enumerate(FROZEN_METHODS):
        mismatches = indices[predictions[method] != expected[:, col]]
        if mismatches.size:
            raise ValueError(f"{holdout}: {method} differs at frozen indices {mismatches[:5].tolist()}.")


def reference_thresholds(reference, labels, studies, donors, classes):
    thresholds = {}
    for label in classes:
        cells = labels == label
        class_reference = reference[cells]
        groups = np.column_stack((studies[cells], donors[cells]))
        unique_donors, donor_indices = np.unique(groups, axis=0, return_inverse=True)
        if len(class_reference) < MIN_CALIBRATION_CELLS or len(unique_donors) < MIN_CALIBRATION_DONORS:
            continue

        distances = np.empty(len(class_reference), dtype=float)
        for donor in range(len(unique_donors)):
            own_cells = donor_indices == donor
            own_excluded_centroid = class_reference[~own_cells].mean(axis=0)
            distances[own_cells] = np.linalg.norm(
                class_reference[own_cells] - own_excluded_centroid, axis=1
            )
        thresholds[str(label)] = {
            "threshold": float(np.quantile(distances, QUANTILE, method="higher")),
            "reference_cells": int(len(class_reference)),
            "reference_donors": int(len(unique_donors)),
        }
    return thresholds


def flips_breakdown(mask, baseline, reviewed, truth):
    return {
        "flips": int(np.count_nonzero(mask)),
        "corrected_by_review": int(np.count_nonzero(mask & (baseline != truth) & (reviewed == truth))),
        "harmed_by_review": int(np.count_nonzero(mask & (baseline == truth) & (reviewed != truth))),
        "wrong_to_wrong": int(np.count_nonzero(mask & (baseline != truth) & (reviewed != truth))),
    }


def evaluate_fold(expression, studies, donors, labels, holdout, frozen):
    is_reference = studies != holdout
    ref_labels = labels[is_reference]
    ref_studies = studies[is_reference]
    ref_donors = donors[is_reference]
    query_rows = np.flatnonzero(~is_reference & np.isin(labels, np.unique(ref_labels)))
    if not query_rows.size:
        raise ValueError(f"{holdout}: no reference-supported query cells.")
    truth = labels[query_rows]
    ref_counts = Counter(ref_labels)
    tail = sorted(
        label for label, count in Counter(truth).items()
        if count >= TAIL_MIN_QUERY
        and TAIL_MIN_REFERENCE <= ref_counts[label] <= len(ref_labels) * TAIL_MAX_FRACTION
    )

    reference = expression[is_reference]
    features = select_stable_genes(reference, ref_labels, ref_studies, MAX_GENES)
    ref_z, query_z = project(reference, expression[query_rows], features)
    classes, (centers, *_) = build_centroids(ref_z, ref_labels, ref_studies, ref_donors)
    baseline = classes[pairwise_distances_argmin(query_z, centers)]
    reviewed, _ = study_direction_predictions(
        ref_z, query_z, ref_labels, ref_studies, ref_donors, classes, centers
    )
    predictions = {
        BASELINE: baseline,
        REVIEW: reviewed,
        STUDY_VOTE: reference_vote(ref_z, query_z, ref_labels, ref_studies, classes, baseline),
    }
    verify_frozen(holdout, query_rows, predictions, frozen)

    thresholds = reference_thresholds(ref_z, ref_labels, ref_studies, ref_donors, classes)
    flipped = baseline != reviewed
    flip_targets = reviewed[flipped]
    pooled_distances = np.linalg.norm(
        query_z[flipped] - centers[np.searchsorted(classes, flip_targets)], axis=1
    )
    limits = np.array([
        thresholds[target]["threshold"] if target in thresholds else -np.inf
        for target in flip_targets
    ])
    keep = np.zeros(len(truth), dtype=bool)
    keep[flipped] = pooled_distances <= limits
    reverted = flipped & ~keep
    predictions[GUARDED] = np.where(keep, reviewed, baseline)

    report = {
        "held_out_study": holdout,
        "reference_cells": int(is_reference.sum()),
        "query_cells": int((~is_reference).sum()),
        "query_cells_scored": int(len(query_rows)),
        "query_donors": len(np.unique(donors[query_rows])),
        "low_frequency_types": tail,
        "scores": {name: score(truth, prediction, tail) for name, prediction in predictions.items()},
        "epsilon_false_positives": {
            name: int(np.count_nonzero((truth != "epsilon") & (prediction == "epsilon")))
            for name, prediction in predictions.items()
        },
        "thresholds": thresholds,
        "review_flips": flips_breakdown(flipped, baseline, reviewed, truth),
        "kept_flips": flips_breakdown(keep, baseline, reviewed, truth),
        "reverted_flips": flips_breakdown(reverted, baseline, reviewed, truth),
        "reverted_missing_threshold": int(np.count_nonzero(~np.isfinite(limits))),
    }
    return report, query_rows, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--holdout-only")
    parser.add_argument("--frozen-predictions", type=Path, required=True)
    args = parser.parse_args()

    for name in ("results.json", "predictions.csv"):
        if (args.output_dir / name).exists():
            raise FileExistsError(args.output_dir / name)
    counts, (studies, donors, labels) = load_inputs(
        args.input_dir / "expression.npz", args.input_dir / "metadata.csv"
    )
    available = np.unique(studies).tolist()
    if len(available) < 2 or (args.holdout_only and args.holdout_only not in available):
        parser.error("Expected at least two studies and a known holdout.")
    holdouts = [args.holdout_only] if args.holdout_only else available
    frozen = load_frozen(args.frozen_predictions, studies, holdouts)
    expression, zero_library = log_normalize(counts)
    if zero_library.any():
        raise ValueError("Zero-library cells are outside the frozen benchmark.")
    records = [
        evaluate_fold(expression, studies, donors, labels, holdout, frozen[holdout])
        for holdout in holdouts
    ]

    args.output_dir.mkdir(exist_ok=True, parents=True)
    with (args.output_dir / "predictions.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("held_out_study", "query_index", "true_cell_type", *FROZEN_METHODS, GUARDED))
        for fold, rows, predictions in records:
            writer.writerows(zip(
                [fold["held_out_study"]] * len(rows), rows + 1, labels[rows], *predictions.values()
            ))

    folds = [fold for fold, _, _ in records]
    with args.frozen_predictions.open("rb") as stream:
        frozen_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "analysis": "exploratory reference support guard, motivated by the Bandesh replay",
        "frozen_predictions_sha256": frozen_digest,
        "config": {
            "minimum_calibration_cells": MIN_CALIBRATION_CELLS,
            "minimum_calibration_donors": MIN_CALIBRATION_DONORS,
            "distance_quantile": QUANTILE,
            "quantile_method": "higher",
        },
        "folds": folds,
        "summary_equal_study_weight": summarize(folds),
    }
    with (args.output_dir / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
