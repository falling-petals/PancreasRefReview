"""Validate and score closed-set, one-based LOSO prediction CSVs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Iterator

import numpy as np

from donor_cell_pilot import (
    TAIL_MAX_FRACTION,
    TAIL_MIN_QUERY,
    TAIL_MIN_REFERENCE,
    score,
)


def read_csv(path: Path, fields: tuple[str, ...]) -> Iterator[tuple[int, tuple[str, ...]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames
        if header is None or len(set(header)) != len(header) or not set(fields) <= set(header):
            raise ValueError(f"{path.name} requires unique CSV columns including {', '.join(fields)}.")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name} has a malformed row at line {reader.line_num}.")
            values = tuple(row[field].strip() for field in fields)
            if not all(values):
                raise ValueError(f"{path.name} has an empty required value at line {reader.line_num}.")
            yield reader.line_num, values


def read_predictions(
    path: Path, studies: np.ndarray, holdouts: list[str]
) -> dict[int, str]:
    expected_indices = set(np.flatnonzero(np.isin(studies, holdouts)) + 1)
    predictions = {}
    for line, (study, index_text, label) in read_csv(
        path, ("held_out_study", "query_index", "predicted")
    ):
        if not index_text.isascii() or not index_text.isdecimal():
            raise ValueError(f"Prediction line {line} has an invalid one-based query_index.")
        index = int(index_text)
        if index not in expected_indices or studies[index - 1] != study:
            raise ValueError(f"Prediction line {line} assigns query index {index} to an unexpected study.")
        if index in predictions:
            raise ValueError(f"Duplicate prediction for query index {index} at line {line}.")
        predictions[index] = label
    missing = expected_indices - predictions.keys()
    if missing:
        examples = ", ".join(map(str, sorted(missing)[:10]))
        raise ValueError(f"Missing predictions for {len(missing)} query rows, including {examples}.")
    return predictions


def evaluate(
    holdout: str,
    studies: np.ndarray,
    donors: np.ndarray,
    labels: np.ndarray,
    predictions: dict[int, str],
) -> dict:
    query_rows = np.flatnonzero(studies == holdout)
    reference = labels[studies != holdout]
    actual = labels[query_rows]
    predicted = np.asarray([predictions[row + 1] for row in query_rows])
    reference_counts = Counter(reference.tolist())
    query_counts = Counter(actual.tolist())
    invalid = sorted(set(predicted.tolist()) - reference_counts.keys())
    if invalid:
        raise ValueError(f"{holdout} predictions include labels absent from reference: {invalid}.")
    known = np.isin(actual, list(reference_counts))
    tail = sorted(
        label for label, count in query_counts.items()
        if count >= TAIL_MIN_QUERY
        and reference_counts[label] >= TAIL_MIN_REFERENCE
        and reference_counts[label] / reference.size <= TAIL_MAX_FRACTION
    )
    actual, predicted = actual[known], predicted[known]
    query_donors = donors[query_rows]
    scored_donors = query_donors[known]
    correct = actual == predicted
    return {
        "held_out_study": holdout,
        "reference_cells": int(reference.size),
        "query_cells_total": int(query_rows.size),
        "query_cells_scored": int(known.sum()),
        "query_cells_correct": int(correct.sum()),
        "query_cells_excluded_unseen_label": int((~known).sum()),
        "query_cells_excluded_unseen_label_by_type": {
            label: query_counts[label] for label in sorted(query_counts.keys() - reference_counts.keys())
        },
        "tail_types": tail,
        "query_cells_in_tail_types": sum(query_counts[label] for label in tail),
        "scores": score(actual, predicted, tail) if actual.size else None,
        "per_query_donor": {
            donor: {
                "query_cells_total": int((query_donors == donor).sum()),
                "query_cells_scored": int((scored_donors == donor).sum()),
                "query_cells_correct": int(((scored_donors == donor) & correct).sum()),
            }
            for donor in sorted(set(query_donors.tolist()))
        },
    }


def summarize(folds: list[dict]) -> dict:
    scores = [fold["scores"] for fold in folds if fold["scores"] is not None]
    summary = {"n_folds": len(scores)}
    for metric in ("accuracy", "macro_f1", "tail_macro_f1"):
        values = [row[metric] for row in scores if row[metric] is not None]
        summary[f"mean_fold_{metric}"] = mean(values) if values else None
        if metric == "tail_macro_f1":
            summary["n_tail_folds"] = len(values)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--holdout-only", help="Require predictions only for the named held-out study.")
    args = parser.parse_args()
    if args.output.resolve() in (args.metadata.resolve(), args.predictions.resolve()):
        parser.error("Output must differ from both input paths.")

    rows = [values for _, values in read_csv(args.metadata, ("study", "donor", "cell_type"))]
    if not rows:
        parser.error("Metadata has no cells.")
    studies, donors, labels = np.asarray(rows, dtype=str).T
    study_names = sorted(set(studies.tolist()))
    if len(study_names) < 2:
        parser.error("Evaluation requires at least two studies.")
    if args.holdout_only is not None and args.holdout_only not in study_names:
        parser.error(f"Unknown held-out study: {args.holdout_only}.")
    holdouts = [args.holdout_only] if args.holdout_only is not None else study_names
    predictions = read_predictions(args.predictions, studies, holdouts)
    folds = [evaluate(holdout, studies, donors, labels, predictions) for holdout in holdouts]
    result = {
        "config": {
            "query_index_base": 1,
            "tail_max_reference_cell_fraction": TAIL_MAX_FRACTION,
            "tail_min_reference_cells": TAIL_MIN_REFERENCE,
            "tail_min_query_cells": TAIL_MIN_QUERY,
        },
        "n_query_predictions_validated": len(predictions),
        "summary_equal_weight_across_scored_studies": summarize(folds),
        "folds": folds,
    }
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
