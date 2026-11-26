"""Test corroboration of low-frequency destinations in the frozen review rule."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from donor_cell_pilot import TAIL_MAX_FRACTION, load_inputs, log_normalize, score
from pancreas_module_benchmark import summarize
from pancreas_paper_benchmark import evaluate_fold
from pancreas_reference_support_pilot import (
    BASELINE,
    REVIEW,
    STUDY_VOTE,
    flips_breakdown,
    load_frozen,
    verify_frozen,
)


CORROBORATED = "stable_markers_rare_corroboration"
CORE_METHODS = (BASELINE, REVIEW, STUDY_VOTE, CORROBORATED)


def corroborate(reference_labels, baseline, review, study_vote):
    counts = Counter(reference_labels)
    rare_types = sorted(
        label for label, count in counts.items()
        if count <= TAIL_MAX_FRACTION * len(reference_labels)
    )
    proposed_rare_flips = (baseline != review) & np.isin(review, rare_types)
    blocked = proposed_rare_flips & (review != study_vote)
    return np.where(blocked, baseline, review), rare_types, proposed_rare_flips, blocked


def epsilon_counts(truth, predictions):
    true_eps = truth == "epsilon"
    predicted_eps = predictions == "epsilon"
    return {
        "true_positive": int(np.count_nonzero(true_eps & predicted_eps)),
        "false_positive": int(np.count_nonzero(~true_eps & predicted_eps)),
        "false_negative": int(np.count_nonzero(true_eps & ~predicted_eps)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--holdout-only")
    parser.add_argument("--frozen-predictions", type=Path)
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
    frozen = (
        load_frozen(args.frozen_predictions, studies, holdouts)
        if args.frozen_predictions is not None else None
    )
    expression, zero_library = log_normalize(counts)
    if zero_library.any():
        raise ValueError("Zero-library cells are outside the frozen benchmark.")

    records = []
    for holdout in holdouts:
        fold, rows, predictions = evaluate_fold(expression, studies, donors, labels, holdout)
        if frozen is not None:
            verify_frozen(holdout, rows, predictions, frozen[holdout])
        baseline = predictions[BASELINE]
        review = predictions[REVIEW]
        vote = predictions[STUDY_VOTE]
        guarded, rare_types, proposed, blocked = corroborate(
            labels[studies != holdout], baseline, review, vote
        )
        truth = labels[rows]
        predictions[CORROBORATED] = guarded
        fold["scores"][CORROBORATED] = score(truth, guarded, fold["low_frequency_types"])
        fold["rare_corroboration"] = {
            "reference_rare_types": rare_types,
            "proposed_flips": flips_breakdown(proposed, baseline, review, truth),
            "blocked_flips": flips_breakdown(blocked, baseline, review, truth),
            "blocked_by_destination": dict(sorted(Counter(review[blocked]).items())),
            "blocked_from_epsilon": int(np.count_nonzero(blocked & (baseline == "epsilon"))),
            "epsilon": {
                method: epsilon_counts(truth, predictions[method])
                for method in CORE_METHODS
            },
            "epsilon_by_donor": {},
        }
        query_donors = donors[rows]
        for donor in np.unique(query_donors):
            selection = query_donors == donor
            fold["rare_corroboration"]["epsilon_by_donor"][str(donor)] = {
                method: epsilon_counts(truth[selection], predictions[method][selection])
                for method in CORE_METHODS
            }
        records.append((fold, rows, predictions))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("held_out_study", "query_index", "true_cell_type", *CORE_METHODS))
        for fold, rows, predictions in records:
            writer.writerows(zip(
                [fold["held_out_study"]] * len(rows), rows + 1, labels[rows],
                *(predictions[method] for method in CORE_METHODS), strict=True,
            ))

    folds = [fold for fold, _, _ in records]
    result = {
        "analysis": "retrospective replay" if frozen is not None else "new held-out cohort evaluation",
        "maximum_reference_destination_fraction": TAIL_MAX_FRACTION,
        "folds": folds,
        "summary_equal_study_weight": summarize(folds),
    }
    if args.frozen_predictions is not None:
        with args.frozen_predictions.open("rb") as stream:
            result["frozen_predictions_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    with (args.output_dir / "results.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
