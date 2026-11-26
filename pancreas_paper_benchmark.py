"""Evaluate the frozen marker-and-study-direction models and ensemble controls."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import pairwise_distances_argmin

from bioinfo_pair_mechanism import study_direction_predictions
from bioinfo_stable_markers import select_pooled_genes, select_stable_genes
from donor_cell_pilot import (
    MAX_GENES, TAIL_MAX_FRACTION, TAIL_MIN_QUERY, TAIL_MIN_REFERENCE,
    build_centroids, embed, load_inputs, log_normalize, score,
)
from pancreas_module_benchmark import project, summarize


def population_centers(reference, labels):
    classes = np.unique(labels)
    return classes, np.asarray([reference[labels == name].mean(axis=0) for name in classes])


def reference_vote(reference, query, labels, studies, classes, pooled):
    votes = np.zeros((len(query), len(classes)), dtype=np.int32)
    query_indexes = np.arange(len(query))
    for study in np.unique(studies):
        selected = studies == study
        eligible_classes, centers = population_centers(reference[selected], labels[selected])
        winners = eligible_classes[pairwise_distances_argmin(query, centers)]
        votes[query_indexes, np.searchsorted(classes, winners)] += 1
    highest_votes = votes.max(axis=1, keepdims=True)
    unique_majority = (votes == highest_votes).sum(axis=1) == 1
    return np.where(unique_majority, classes[votes.argmax(axis=1)], pooled)


def evaluate_methods(reference, query, labels, studies, donors):
    variance_ref, variance_query, _, _ = embed(reference, query)
    var_classes, var_centers = population_centers(variance_ref, labels)
    markers = select_pooled_genes(reference, labels, MAX_GENES)
    marker_ref, marker_query = project(reference, query, markers)
    marker_classes, marker_centers = population_centers(marker_ref, labels)
    stable_markers = select_stable_genes(reference, labels, studies, MAX_GENES)
    ref_z, query_z = project(reference, query, stable_markers)
    classes, (centers, *_) = build_centroids(ref_z, labels, studies, donors)

    pooled = classes[pairwise_distances_argmin(query_z, centers)]
    revised, diagnostics = study_direction_predictions(
        ref_z, query_z, labels, studies, donors, classes, centers
    )
    variance_refined, _ = study_direction_predictions(
        variance_ref, variance_query, labels, studies, donors, var_classes, var_centers
    )
    pooled_refined, _ = study_direction_predictions(
        marker_ref, marker_query, labels, studies, donors, marker_classes, marker_centers
    )
    separate_midpoints, _ = study_direction_predictions(
        ref_z, query_z, labels, studies, donors, classes, centers, shared_midpoint=False
    )
    mean_direction_scores, _ = study_direction_predictions(
        ref_z, query_z, labels, studies, donors, classes, centers, average_scores=True
    )
    return {
        "variance_centroid": var_classes[pairwise_distances_argmin(variance_query, var_centers)],
        "pooled_markers": marker_classes[pairwise_distances_argmin(marker_query, marker_centers)],
        "stable_markers": pooled,
        "stable_markers_study_vote": reference_vote(ref_z, query_z, labels, studies, classes, pooled),
        "stable_markers_direction": revised,
        "variance_centroid_direction": variance_refined,
        "pooled_markers_direction": pooled_refined,
        "stable_markers_separate_midpoints": separate_midpoints,
        "stable_markers_score_mean": mean_direction_scores,
    }, diagnostics


def evaluate_fold(expression, studies, donors, labels, holdout):
    query = studies == holdout
    reference = ~query
    if not reference.any() or not query.any():
        raise ValueError(f"Both reference and query cells are required for {holdout}.")
    ref_labels = labels[reference]
    ref_counts = Counter(ref_labels)
    query_rows = np.flatnonzero(query)
    known = np.isin(labels[query_rows], np.unique(ref_labels))
    query_rows = query_rows[known]
    if not query_rows.size:
        raise ValueError(f"No supported query types for {holdout}.")
    tail = sorted(
        label for label, n in Counter(labels[query_rows]).items()
        if n >= TAIL_MIN_QUERY
        and TAIL_MIN_REFERENCE <= ref_counts[label] <= len(ref_labels) * TAIL_MAX_FRACTION
    )
    predictions, diagnostics = evaluate_methods(
        expression[reference], expression[query_rows], ref_labels, studies[reference], donors[reference]
    )
    baseline = predictions["stable_markers"]
    candidate = predictions["stable_markers_direction"]
    actual = labels[query_rows]
    return {
        "held_out_study": holdout,
        "reference_cells": int(reference.sum()),
        "query_cells": int(query.sum()),
        "query_cells_scored": len(query_rows),
        "query_donors": len(np.unique(donors[query_rows])),
        "low_frequency_types": tail,
        "scores": {name: score(actual, prediction, tail) for name, prediction in predictions.items()},
        "diagnostics": {
            **diagnostics,
            "corrected": int(np.count_nonzero((candidate == actual) & (baseline != actual))),
            "harmed": int(np.count_nonzero((candidate != actual) & (baseline == actual))),
            "flips": int(np.count_nonzero(candidate != baseline)),
        },
    }, query_rows, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--holdout-only")
    args = parser.parse_args()
    for file in ("results.json", "predictions.csv"):
        if (args.output_dir / file).exists():
            raise FileExistsError(args.output_dir / file)
    counts, (studies, donors, labels) = load_inputs(
        args.input_dir / "expression.npz", args.input_dir / "metadata.csv"
    )
    expression, zero_library = log_normalize(counts)
    if zero_library.any():
        raise ValueError("Zero-library cells are outside the schema for this benchmark.")
    args.output_dir.mkdir(exist_ok=True, parents=True)
    held_out = [args.holdout_only] if args.holdout_only else np.unique(studies)
    folds = []
    with (args.output_dir / "predictions.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        for holdout in held_out:
            fold, rows, predictions = evaluate_fold(expression, studies, donors, labels, holdout)
            if not folds:
                writer.writerow(("held_out_study", "query_index", *predictions))
            writer.writerows(zip([holdout] * len(rows), rows + 1, *predictions.values()))
            folds.append(fold)
            print(holdout, fold["query_cells_scored"], {k: round(v["macro_f1"], 6) for k,v in fold["scores"].items()}, flush=True)
    with (args.output_dir / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {"folds": folds, "summary_equal_study_weight": summarize(folds)},
            stream, ensure_ascii=False, indent=2, allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
