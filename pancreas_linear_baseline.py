"""Compare linear SVMs with prototypes in the frozen pancreas marker embedding."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import pairwise_distances_argmin
from sklearn.svm import LinearSVC

from bioinfo_stable_markers import select_stable_genes
from donor_cell_pilot import (
    MAX_GENES, TAIL_MAX_FRACTION, TAIL_MIN_QUERY, TAIL_MIN_REFERENCE,
    load_inputs, log_normalize, score,
)
from pancreas_module_benchmark import project, summarize
from pancreas_paper_benchmark import population_centers
from pancreas_rare_corroboration_pilot import epsilon_counts
from score_coralysis import read_csv

SVM_WEIGHTS = {"linear_svm": False, "balanced_linear_svm": True}


def load_frozen_prototypes(path, studies):
    reference = {}
    fields = ("held_out_study", "query_index", "stable_markers")
    for line, (study, text_index, label) in read_csv(path, fields):
        if not text_index.isascii() or not text_index.isdecimal():
            raise ValueError(f"Invalid query index at line {line}.")
        index = int(text_index)
        if not 1 <= index <= len(studies) or studies[index - 1] != study or index in reference:
            raise ValueError(f"Mismatched or duplicate query index at line {line}.")
        reference[index] = label
    return reference


def evaluate(expression, studies, donors, labels, holdout):
    reference = studies != holdout
    reference_labels = labels[reference]
    supported = np.isin(labels, np.unique(reference_labels))
    query_rows = np.flatnonzero(~reference & supported)
    if not reference.any() or not query_rows.size:
        raise ValueError(f"Missing reference or eligible query cells for {holdout}.")

    train = expression[reference]
    query = expression[query_rows]
    genes = select_stable_genes(train, reference_labels, studies[reference], MAX_GENES)
    ref_z, query_z = project(train, query, genes)
    classes, centers = population_centers(ref_z, reference_labels)
    prototype = classes[pairwise_distances_argmin(query_z, centers)]

    ref_counts = Counter(reference_labels)
    cell_weights = np.array([
        len(reference_labels) / (len(classes) * ref_counts[label])
        for label in reference_labels
    ])
    predictions = {}
    iterations = {}
    for method, balanced in SVM_WEIGHTS.items():
        clf = LinearSVC(
            C=1.0, penalty="l2", loss="squared_hinge", dual=False,
            class_weight=None, fit_intercept=True, tol=1e-4,
            random_state=0, max_iter=10000,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            clf.fit(ref_z, reference_labels, sample_weight=cell_weights if balanced else None)
        predictions[method] = clf.predict(query_z)
        iterations[method] = int(np.max(clf.n_iter_))

    true = labels[query_rows]
    query_donors = donors[query_rows]
    low = sorted(label for label, count in Counter(true).items()
                 if count >= TAIL_MIN_QUERY and TAIL_MIN_REFERENCE <= ref_counts[label]
                 <= len(reference_labels) * TAIL_MAX_FRACTION)
    return query_rows, prototype, predictions, {
        "held_out_study": holdout,
        "reference_cells": int(reference.sum()),
        "query_cells_scored": len(query_rows),
        "feature_count": len(genes),
        "svd_components": ref_z.shape[1],
        "iterations": iterations,
        "low_frequency_types": low,
        "scores": {method: score(true, values, low) for method, values in predictions.items()},
        "epsilon": {method: epsilon_counts(true, values) for method, values in predictions.items()},
        "epsilon_by_donor": {
            donor: {method: epsilon_counts(true[query_donors == donor],
                                          values[query_donors == donor])
                    for method, values in predictions.items()}
            for donor in np.unique(query_donors)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("frozen_predictions", type=Path)
    parser.add_argument("--holdout-only")
    args = parser.parse_args()
    counts, (studies, donors, labels) = load_inputs(
        args.input_dir / "expression.npz", args.input_dir / "metadata.csv",
    )
    available = np.unique(studies).tolist()
    if len(available) < 2 or (args.holdout_only and args.holdout_only not in available):
        parser.error("Expected at least two studies and a known holdout.")
    holdouts = [args.holdout_only] if args.holdout_only else available
    frozen = load_frozen_prototypes(args.frozen_predictions, studies)
    expression, zero_library = log_normalize(counts)
    if zero_library.any():
        raise ValueError("A zero-library cell is outside the benchmark schema.")

    records = []
    for holdout in holdouts:
        rows, prototype, predictions, fold = evaluate(expression, studies, donors, labels, holdout)
        indices = rows + 1
        expected_query = {i for i in frozen if studies[i-1] == holdout}
        if set(indices) != expected_query or not np.array_equal(
            prototype, [frozen[i] for i in indices],
        ):
            raise ValueError(f"Frozen marker prototype predictions differ in {holdout}.")
        fold["frozen_prototype_matched"] = len(rows)
        records.append((indices, predictions, fold))
        print(holdout, len(rows),
              {method: round(values["macro_f1"], 6) for method, values in fold["scores"].items()},
              flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "predictions.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("held_out_study", "query_index", "true_cell_type", *SVM_WEIGHTS))
        for indices, predictions, fold in records:
            writer.writerows(zip(
                [fold["held_out_study"]] * len(indices), indices, labels[indices-1],
                *(predictions[method] for method in SVM_WEIGHTS), strict=True,
            ))
    folds = [fold for _, _, fold in records]
    output = {"analysis": "retrospective same-embedding control", "folds": folds,
              "summary_equal_study_weight": summarize(folds)}
    (args.output_dir / "results.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()

