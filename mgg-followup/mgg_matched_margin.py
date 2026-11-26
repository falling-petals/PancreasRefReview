"""Replay the frozen review and rank equally many rare-destination changes by margin."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import pandas as pd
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
from pancreas_module_benchmark import project
from pancreas_paper_benchmark import reference_vote
from pancreas_rare_corroboration_pilot import (
    BASELINE, CORROBORATED, REVIEW, STUDY_VOTE, corroborate, epsilon_counts,
)
from pancreas_reference_support_pilot import flips_breakdown
from score_fasolino_external import group_counts


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_archive(
    path: Path,
    study: str,
    query_indices: NDArray[np.intp],
    truth: NDArray[np.str_],
    predictions: dict[str, NDArray[np.str_]],
) -> None:
    archived = pd.read_csv(path, keep_default_na=False)
    if (set(archived.held_out_study) != {study} or not archived.query_index.is_unique
            or set(archived.query_index) != set(query_indices)):
        raise ValueError(f"{study}: archived predictions do not cover exactly the expected query indices.")
    archived = archived.set_index("query_index").loc[query_indices]
    for name, prediction in {"true_cell_type": truth, **predictions}.items():
        differences = query_indices[archived[name].to_numpy() != prediction]
        if differences.size:
            raise ValueError(
                f"{study}: {name} differs from the archived values at {differences.size} indices, "
                f"starting with {differences[:5].tolist()}."
            )


def relative_margins(
    query: NDArray[np.float64],
    centers: NDArray[np.float64],
    classes: NDArray[np.str_],
    baseline: NDArray[np.str_],
    review: NDArray[np.str_],
) -> NDArray[np.float64]:
    # Use the same distance calculation and ranking as the frozen review gate.
    query, centers = query.astype(float, copy=False), centers.astype(float, copy=False)
    squared_distances = (
        np.sum(query**2, axis=1)[:, None]
        + np.sum(centers**2, axis=1)[None, :]
        - 2 * (query @ centers.T)
    )
    distances = np.sqrt(np.maximum(squared_distances, 0))
    nearest = np.argsort(distances, axis=1, kind="stable")[:, :2]
    proposed = baseline != review
    if (not np.array_equal(classes[nearest[:, 0]], baseline)
            or not np.array_equal(classes[nearest[proposed, 1]], review[proposed])):
        raise ValueError("The marker and review calls differ from the reconstructed prototype ranking.")
    first, second = np.take_along_axis(distances, nearest, axis=1).T
    return np.divide(second - first, second, out=np.zeros_like(second), where=second > 0)


def match_retention(
    query_indices: NDArray[np.intp],
    gaps: NDArray[np.float64],
    review: NDArray[np.str_],
    proposed: NDArray[np.bool_],
    retained: NDArray[np.bool_],
    destinations: list[str],
) -> NDArray[np.bool_]:
    selected = np.zeros_like(proposed)
    for destination in destinations:
        rows = np.flatnonzero(proposed & (review == destination))
        count = np.count_nonzero(retained[rows])
        order = np.lexsort((query_indices[rows], gaps[rows]))
        selected[rows[order[:count]]] = True
    return selected


def run(input_dir: Path, archived_predictions: Path, holdout: str, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(output_dir)

    matrix = input_dir / "expression.npz"
    metadata = input_dir / "metadata.csv"
    counts, (studies, donors, labels) = load_inputs(matrix, metadata)
    is_reference = studies != holdout
    if not is_reference.any() or is_reference.all():
        raise ValueError(f"{holdout}: reference and query cells are required.")
    query_indices = np.flatnonzero(~is_reference) + 1
    ref_labels, ref_studies, ref_donors = labels[is_reference], studies[is_reference], donors[is_reference]
    truth, query_donors = labels[~is_reference], donors[~is_reference]
    reference_counts = Counter(ref_labels)
    if not set(truth) <= reference_counts.keys():
        raise ValueError(f"{holdout}: aligned query contains a source type outside the frozen label space.")

    expression, zero_library = log_normalize(counts)
    del counts
    if zero_library.any():
        raise ValueError("Zero-library cells are outside the frozen benchmark.")
    genes = select_stable_genes(expression[is_reference], ref_labels, ref_studies, MAX_GENES)
    reference, query = project(expression[is_reference], expression[~is_reference], genes)
    del expression
    classes, (centers, *_) = build_centroids(reference, ref_labels, ref_studies, ref_donors)
    baseline = classes[pairwise_distances_argmin(query, centers)]
    review, _ = study_direction_predictions(
        reference, query, ref_labels, ref_studies, ref_donors, classes, centers,
    )
    vote = reference_vote(reference, query, ref_labels, ref_studies, classes, baseline)
    guarded, destinations, proposed, blocked = corroborate(ref_labels, baseline, review, vote)
    verify_archive(archived_predictions, holdout, query_indices, truth, {
        BASELINE: baseline, REVIEW: review, STUDY_VOTE: vote, CORROBORATED: guarded,
    })

    gaps = relative_margins(query, centers, classes, baseline, review)
    corroboration_kept = proposed & ~blocked
    margin_kept = match_retention(query_indices, gaps, review, proposed, corroboration_kept, destinations)
    matched = np.where(proposed & ~margin_kept, baseline, review)
    selections = {
        "review": proposed,
        "corroborated": corroboration_kept,
        "margin_matched": margin_kept,
    }
    methods = {
        "marker": baseline,
        "study_vote": vote,
        "review": review,
        "corroborated": guarded,
        "margin_matched": matched,
        "veto_all": np.where(proposed, baseline, review),
    }

    tail = sorted(
        label for label, count in Counter(truth).items()
        if count >= TAIL_MIN_QUERY
        and TAIL_MIN_REFERENCE <= reference_counts[label] <= len(ref_labels) * TAIL_MAX_FRACTION
    )
    metrics = {}
    donor_rows = []
    for method, prediction in methods.items():
        evaluation = score(truth, prediction, tail)
        groups = group_counts(truth, prediction, query_donors)
        metrics[method] = {
            "macro_f1": evaluation["macro_f1"],
            "low_frequency_macro_f1": evaluation["tail_macro_f1"],
            "epsilon": epsilon_counts(truth, prediction),
            "mean_donor_absolute_epsilon_difference_pp": float(np.mean([
                abs(group["signed_fraction_difference_pp"]) for group in groups
            ])),
        }
        donor_rows.extend({"study": holdout, "method": method, **group} for group in groups)

    destination_rows = []
    for destination in destinations:
        member = review == destination
        overlap = int(np.count_nonzero(member & corroboration_kept & margin_kept))
        for method, selection in selections.items():
            destination_rows.append({
                "study": holdout,
                "destination": destination,
                "reference_cells": reference_counts[destination],
                "method": method,
                "corroboration_margin_retention_overlap": overlap,
                **flips_breakdown(member & selection, baseline, review, truth),
            })
        if np.count_nonzero(member & margin_kept) != np.count_nonzero(member & corroboration_kept):
            raise RuntimeError(f"{holdout}: retained change counts differ for {destination}.")

    report = {
        "analysis": "retrospective same-count comparison by cohort and low-frequency destination",
        "selection": (
            "Rank unfiltered review changes within each low-frequency destination by ascending "
            "relative original prototype gap, then one-based query index. Use the corresponding "
            "corroboration retention count and leave other review calls as emitted. Source labels "
            "do not enter selection, and the frozen parameter settings are reused."
        ),
        "study": holdout,
        "query_cells": len(query_indices),
        "donor_count": len(np.unique(query_donors)),
        "all_scored_types": sorted(set(truth)),
        "low_frequency_scored_types": tail,
        "reference_low_frequency_destinations": destinations,
        "maximum_reference_destination_fraction": TAIL_MAX_FRACTION,
        "minimum_scored_reference_cells": TAIL_MIN_REFERENCE,
        "minimum_scored_query_cells": TAIL_MIN_QUERY,
        "verified_archive_columns": [BASELINE, REVIEW, STUDY_VOTE, CORROBORATED, "true_cell_type"],
        "expression_sha256": sha256(matrix),
        "metadata_sha256": sha256(metadata),
        "archived_predictions_sha256": sha256(archived_predictions),
        "metrics": metrics,
        "destinations": destination_rows,
        "epsilon_by_donor": donor_rows,
    }
    proposals = pd.DataFrame({
        "study": holdout,
        "query_index": query_indices[proposed],
        "donor": query_donors[proposed],
        "source_label": truth[proposed],
        "marker": baseline[proposed],
        "review": review[proposed],
        "study_vote": vote[proposed],
        "relative_prototype_gap": gaps[proposed],
        "corroboration_kept": corroboration_kept[proposed],
        "margin_kept": margin_kept[proposed],
    })
    output_dir.mkdir(parents=True)
    pd.DataFrame(destination_rows).to_csv(output_dir / "destinations.csv", index=False)
    pd.DataFrame(donor_rows).to_csv(output_dir / "donors.csv", index=False)
    proposals.to_csv(output_dir / "proposals.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("archived_predictions", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--holdout-only", required=True)
    args = parser.parse_args()
    run(args.input_dir, args.archived_predictions, args.holdout_only, args.output_dir)


if __name__ == "__main__":
    main()
