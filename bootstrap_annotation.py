"""Paired bootstrap of fixed LOSO predictions by held-out study and donor.

Only cells with types represented in their fold's reference are scored.
Resample donors with at least one scored cell. A class absent from a draw's
ground truth does not contribute to that draw's macro-F1, matching the pilot.
This interval conditions on the fitted models and the included query studies.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Iterator

import numpy as np


def read_rows(path: Path, fields: tuple[str, ...]) -> Iterator[tuple[int, tuple[str, ...]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames
        if header is None or len(set(header)) != len(header) or not set(fields) <= set(header):
            raise ValueError(f"{path.name} requires unique columns including {', '.join(fields)}.")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name} has a malformed row at line {reader.line_num}.")
            values = tuple(row[field].strip() for field in fields)
            if not all(values):
                raise ValueError(f"{path.name} has an empty required value at line {reader.line_num}.")
            yield reader.line_num, values


def load_predictions(
    path: Path, studies: np.ndarray, target_columns: tuple[str, str], holdouts: list[str]
) -> np.ndarray:
    predicted = [("", "")] * studies.size
    covered = set()
    fields = ("held_out_study", "query_index", *target_columns)
    for line, (study, index_text, candidate, baseline) in read_rows(path, fields):
        if not index_text.isascii() or not index_text.isdecimal():
            raise ValueError(f"Prediction line {line} has an invalid one-based query_index.")
        index = int(index_text)
        if not 1 <= index <= studies.size or studies[index - 1] != study:
            raise ValueError(f"Prediction line {line} assigns query index {index} to an unexpected study.")
        if index in covered or study not in holdouts:
            raise ValueError(f"Duplicate query_index {index} at prediction line {line}.")
        covered.add(index)
        predicted[index - 1] = candidate, baseline
    missing = sorted(set(np.flatnonzero(np.isin(studies, holdouts)) + 1) - covered)
    if missing:
        raise ValueError(f"Missing predictions for {len(missing)} rows, including {missing[:10]}.")
    return np.asarray(predicted, dtype=str)


def macro_f1(
    tables: np.ndarray, evaluated: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    truth = tables.sum(axis=-1)
    predictions = tables.sum(axis=-2)
    common = tables.diagonal(axis1=-2, axis2=-1)
    present = truth > 0
    if evaluated is not None:
        present &= evaluated
    class_f1 = np.divide(2 * common, truth + predictions,
                         out=np.zeros_like(truth, dtype=float), where=present)
    class_count = present.sum(axis=-1)
    total_f1 = class_f1.sum(axis=-1)
    f1 = np.divide(total_f1, class_count, out=np.full_like(total_f1, np.nan),
                   where=class_count > 0)
    return f1, present


def evaluate_fold(
    holdout: str,
    studies: np.ndarray,
    donors: np.ndarray,
    labels: np.ndarray,
    predicted: np.ndarray,
    rng: np.random.Generator,
    replicates: int,
    *,
    low_frequency: bool = False,
) -> tuple[dict, np.ndarray, np.ndarray]:
    is_query = studies == holdout
    query_donors = donors[is_query]
    truth = labels[is_query]
    predictions = predicted[is_query]
    reference_classes, reference_counts = np.unique(labels[~is_query], return_counts=True)
    invalid = np.setdiff1d(predictions, reference_classes)
    if invalid.size:
        raise ValueError(f"{holdout} predictions contain labels absent from reference: {invalid.tolist()}.")
    scored = np.isin(truth, reference_classes)
    if not scored.any():
        raise ValueError(f"{holdout} has no query cells with a reference-supported type.")

    donor_names, donor_index = np.unique(query_donors[scored], return_inverse=True)
    truth_index = np.searchsorted(reference_classes, truth[scored])
    prediction_indices = np.searchsorted(reference_classes, predictions[scored])
    # Rows are true types; columns are predicted types. All reference types are
    # retained so predictions into types without query support count as errors.
    n_donors, n_classes = donor_names.size, reference_classes.size
    tables = np.zeros((2, n_donors, n_classes, n_classes), dtype=np.int64)
    for method, prediction_index in enumerate(prediction_indices.T):
        np.add.at(tables[method], (donor_index, truth_index, prediction_index), 1)

    evaluated = None
    if low_frequency:
        from donor_cell_pilot import TAIL_MAX_FRACTION, TAIL_MIN_QUERY, TAIL_MIN_REFERENCE

        query_counts = np.bincount(truth_index, minlength=n_classes)
        evaluated = (
            (reference_counts >= TAIL_MIN_REFERENCE)
            & (reference_counts <= reference_counts.sum() * TAIL_MAX_FRACTION)
            & (query_counts >= TAIL_MIN_QUERY)
        )
        if not evaluated.any():
            raise ValueError(f"{holdout} has no query types meeting the low-frequency criteria.")

    observed, original_present = macro_f1(tables.sum(axis=1), evaluated)
    original_present = original_present[0]
    resample_counts = rng.multinomial(
        n_donors, np.full(n_donors, 1 / n_donors), size=replicates
    )
    draw_tables = (resample_counts @ tables.reshape(2, n_donors, -1)).reshape(
        2, replicates, n_classes, n_classes
    )
    scores, present = macro_f1(draw_tables, evaluated)
    absent = ~present[0][:, original_present]
    evaluated_classes = reference_classes[original_present].tolist()
    report = {
        "held_out_study": holdout,
        "query_cells_total": int(truth.size),
        "query_cells_scored": int(scored.sum()),
        "query_cells_excluded_unseen_label": int((~scored).sum()),
        "query_donors_total": int(np.unique(query_donors).size),
        "query_donors_resampled": int(n_donors),
        "cells_scored_by_donor": dict(zip(donor_names.tolist(), np.bincount(donor_index).tolist())),
        "evaluated_classes": evaluated_classes,
        "observed_candidate_macro_f1": float(observed[0]),
        "observed_baseline_macro_f1": float(observed[1]),
        "observed_delta": float(observed[0] - observed[1]),
        "draws_with_any_evaluated_class_absent": int(absent.any(axis=1).sum()),
        "draws_absent_by_evaluated_class": dict(zip(evaluated_classes, absent.sum(axis=0).tolist())),
    }
    return report, scores[0] - scores[1], absent.any(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--candidate", required=True, help="Column name for the candidate predictions.")
    parser.add_argument("--baseline", required=True, help="Column name for the baseline predictions.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=20261125, type=int)
    parser.add_argument("--holdout-only")
    parser.add_argument(
        "--low-frequency",
        action="store_true",
        help=(
            "Average F1 only over types with at most 5%% reference prevalence, at least 10 "
            "reference cells and at least 5 query cells. Draws without eligible query support "
            "are omitted. Requires --holdout-only."
        ),
    )
    parser.add_argument("--replicates", default=2000, type=int)
    args = parser.parse_args()
    fields = ("held_out_study", "query_index", args.candidate, args.baseline)
    if len(set(fields)) != len(fields):
        parser.error("Candidate and baseline must be distinct prediction columns.")
    if args.seed < 0 or args.replicates < 2:
        parser.error("Use a nonnegative seed and at least two replicates.")
    if args.low_frequency and not args.holdout_only:
        parser.error("--low-frequency requires --holdout-only.")
    if args.output.resolve() in (args.metadata.resolve(), args.predictions.resolve()):
        parser.error("Output must differ from both input paths.")

    rows = [values for _, values in read_rows(args.metadata, ("study", "donor", "cell_type"))]
    if not rows:
        parser.error("Metadata has no cells.")
    studies, donors, labels = np.asarray(rows, dtype=str).T
    holdouts = np.unique(studies).tolist()
    if len(holdouts) < 2:
        parser.error("Leave-one-study-out evaluation requires at least two studies.")
    if args.holdout_only:
        if args.holdout_only not in holdouts:
            parser.error("Unknown holdout.")
        holdouts = [args.holdout_only]
    predicted = load_predictions(args.predictions, studies, (args.candidate, args.baseline), holdouts)
    rng = np.random.default_rng(args.seed)
    results = [
        evaluate_fold(
            holdout, studies, donors, labels, predicted, rng, args.replicates,
            low_frequency=args.low_frequency,
        )
        for holdout in holdouts
    ]
    folds, deltas, absent_class = zip(*results)
    mean_deltas = np.mean(deltas, axis=0)
    interval_deltas = mean_deltas[np.isfinite(mean_deltas)] if args.low_frequency else mean_deltas
    interval = np.percentile(interval_deltas, [2.5, 97.5]).tolist() if interval_deltas.size else None
    result = {
        "candidate": args.candidate,
        "baseline": args.baseline,
        "seed": args.seed,
        "replicates": args.replicates,
        "n_studies": len(folds),
        "observed_equal_study_delta": float(np.mean([fold["observed_delta"] for fold in folds])),
        "percentile_interval_95": interval,
        "replicates_with_absent_evaluated_class_in_any_study": int(
            np.any(absent_class, axis=0).sum()
        ),
        "interpretation": (
            "The interval conditions on the observed query studies and fixed model predictions. "
            "A draw omits classes with zero true query support from that study's macro-F1."
        ),
        "folds": folds,
    }
    if args.low_frequency:
        result["endpoint"] = "low_frequency_macro_f1"
        result["replicates_used_for_interval"] = int(interval_deltas.size)
        result["replicates_without_eligible_query_support"] = int(args.replicates - interval_deltas.size)
        result["interpretation"] += (
            " Low-frequency eligibility is fixed from the original reference and query. "
            "All scored cells enter the confusion tables. Draws with no eligible true query "
            "cells do not enter the percentile calculation."
        )
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()

