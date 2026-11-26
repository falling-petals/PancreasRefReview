"""Test within-donor pairing against matched-support shuffles on the locked folds."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from bioinfo_pair_mechanism import paired_control_predictions, study_direction_predictions
from bioinfo_paired_rerank import rank_centroid_predictions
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


METRICS = ("macro_f1", "tail_macro_f1", "accuracy")


def measure_flips(actual, base, predicted, tail):
    flips = base != predicted
    correct = actual == predicted
    original_correct = actual == base
    rare = np.isin(actual, tail)
    improved = flips & ~original_correct & correct
    harmed = flips & original_correct & ~correct
    return {
        "flips": int(flips.sum()),
        "corrected": int(improved.sum()),
        "harmed": int(harmed.sum()),
        "wrong_to_wrong": int((flips & ~original_correct & ~correct).sum()),
        "low_frequency_corrected": int((improved & rare).sum()),
        "low_frequency_harmed": int((harmed & rare).sum()),
    }


def compare_to_shuffle(observed, base, shuffles):
    values = np.asarray(shuffles, dtype=float)
    return {
        "base": base,
        "real_pairing": observed,
        "real_gain": observed - base,
        "shuffle_mean": float(values.mean()),
        "shuffle_mean_gain": float(values.mean() - base),
        "shuffle_p025": float(np.quantile(values, 0.025)),
        "shuffle_p975": float(np.quantile(values, 0.975)),
        "real_minus_shuffle_mean": float(observed - values.mean()),
        "shuffles_tied_with_real": int(np.isclose(values, observed, rtol=0, atol=1e-12).sum()),
        "shuffles_above_real": int((values > observed + 1e-12).sum()),
        "shuffle_unique_scores": int(len(np.unique(np.round(values, 12)))),
    }


def metrics_for_predictions(actual, predictions, tail):
    result = score(actual, predictions, tail)
    return {name: result[name] for name in METRICS}


def run_fold(expression, studies, donors, labels, held_out, original, n, seed):
    query_mask = studies == held_out
    ref_mask = ~query_mask
    ref_labels = labels[ref_mask]
    ref_studies = studies[ref_mask]
    ref_donors = donors[ref_mask]
    actual = labels[query_mask]
    if not np.isin(actual, np.unique(ref_labels)).all():
        raise ValueError(f"{held_out}: unexpected query-only labels in the locked dev set.")
    counts_ref = Counter(ref_labels)
    counts_query = Counter(actual)
    tail = sorted(
        label for label, count in counts_query.items()
        if count >= TAIL_MIN_QUERY
        and TAIL_MIN_REFERENCE <= counts_ref[label] <= len(ref_labels) * TAIL_MAX_FRACTION
    )
    if tail != original["low_frequency_types"]:
        raise ValueError(f"{held_out}: low-frequency class set differs from the frozen run.")
    reference, query = expression[ref_mask], expression[query_mask]
    genes = select_stable_genes(reference, ref_labels, ref_studies, MAX_GENES)
    ref_z, query_z = project(reference, query, genes)
    classes, (centers, *_) = build_centroids(ref_z, ref_labels, ref_studies, ref_donors)
    base, paired, shuffled, diagnostics = paired_control_predictions(
        ref_z, query_z, ref_labels, ref_studies, ref_donors, classes, centers,
        n_permutations=n, seed=seed,
    )
    verify_base, verify_real, verify_details = rank_centroid_predictions(
        ref_z, query_z, ref_labels, ref_studies, ref_donors, classes, centers
    )
    if not np.array_equal(base, verify_base) or not np.array_equal(paired, verify_real):
        raise RuntimeError(f"{held_out}: identity output differs from the deployed algorithm.")
    if verify_details != original["diagnostics"]["stable_markers_paired"]:
        raise RuntimeError(f"{held_out}: gate or paired flip counts differ from the prior run.")
    if np.asarray(shuffled).shape != (n, query.shape[0]):
        raise RuntimeError(f"{held_out}: unexpected shuffle prediction shape.")

    study_direction, study_details = study_direction_predictions(
        ref_z, query_z, ref_labels, ref_studies, ref_donors, classes, centers
    )
    if study_details["eligible"] != verify_details["eligible"]:
        raise RuntimeError(f"{held_out}: study direction changed the eligibility gate.")
    base_scores = metrics_for_predictions(actual, base, tail)
    paired_scores = metrics_for_predictions(actual, paired, tail)
    for name in METRICS:
        if (abs(base_scores[name] - original["scores"]["stable_markers"][name]) > 1e-12
                or abs(paired_scores[name] - original["scores"]["stable_markers_paired"][name]) > 1e-12):
            raise RuntimeError(f"{held_out}: original {name} was not reproduced.")
    shuffled_scores = [
        metrics_for_predictions(actual, predictions, tail) for predictions in shuffled
    ]
    distributions = {name: [row[name] for row in shuffled_scores] for name in METRICS}

    return {
        "held_out_study": held_out,
        "query_cells_scored": int(actual.size),
        "low_frequency_types": tail,
        "observed_flips": measure_flips(actual, base, paired, tail),
        "study_direction_flips": measure_flips(actual, base, study_direction, tail),
        "study_direction_scores": metrics_for_predictions(actual, study_direction, tail),
        "shuffles_with_different_labels_from_real": sum(
            not np.array_equal(predictions, paired) for predictions in shuffled
        ),
        "diagnostics": diagnostics,
        "metrics": {
            name: compare_to_shuffle(paired_scores[name], base_scores[name], distributions[name])
            for name in METRICS
        },
        "shuffled_scores": distributions,
    }


def summarize(folds):
    result = {}
    for name in METRICS:
        base = float(np.mean([f["metrics"][name]["base"] for f in folds]))
        observed = float(np.mean([f["metrics"][name]["real_pairing"] for f in folds]))
        draws = np.mean([f["shuffled_scores"][name] for f in folds], axis=0)
        result[name] = {**compare_to_shuffle(observed, base, draws), "shuffled_scores": draws.tolist()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--frozen-results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--permutations", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--holdout-only", help="Use an existing single external fold from frozen results.")
    args = parser.parse_args()
    if args.output.exists() or args.permutations < 1:
        parser.error("Use a new output file and at least one permutation.")
    old = json.loads(args.frozen_results.read_text(encoding="utf-8"))
    original = {fold["held_out_study"]: fold for fold in old["folds"]}
    counts, (studies, donors, labels) = load_inputs(args.matrix, args.metadata)
    expression, zero_library = log_normalize(counts)
    available_studies = set(np.unique(studies))
    if args.holdout_only:
        if set(original) != {args.holdout_only} or args.holdout_only not in available_studies:
            raise ValueError("The frozen external results need to match the named holdout.")
    elif available_studies != set(original):
        raise ValueError("Matrix/metadata differ from the prior development data.")
    if zero_library.any():
        raise ValueError("Unexpected zero-library cells in the evaluation.")
    folds = [
        run_fold(expression, studies, donors, labels, study, previous, args.permutations, args.seed)
        for study, previous in original.items()
    ]
    result = {
        "config": {
            "permutations": args.permutations,
            "seed": args.seed,
            "primary_metric": "equal-study macro F1",
            "frozen_results": str(args.frozen_results),
            "external_cohort_used": args.holdout_only is not None,
        },
        "summary_equal_study_weight": summarize(folds),
        "folds": folds,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()


