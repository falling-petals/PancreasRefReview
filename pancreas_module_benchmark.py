"""Compare reference-only gene selection and donor-paired cell annotation."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import pairwise_distances_argmin

from bioinfo_stable_markers import select_pooled_genes, select_stable_genes
from donor_cell_pilot import (
    MAX_COMPONENTS,
    MAX_GENES,
    SEED,
    TAIL_MAX_FRACTION,
    TAIL_MIN_QUERY,
    TAIL_MIN_REFERENCE,
    build_centroids,
    embed,
    load_inputs,
    log_normalize,
    score,
)


def project(reference, query, genes):
    n_components = min(MAX_COMPONENTS, len(genes), reference.shape[0])
    if n_components < 2:
        raise ValueError("At least two cells and genes are needed for the projection.")
    model = TruncatedSVD(n_components=n_components, random_state=SEED)
    return model.fit_transform(reference[:, genes]), model.transform(query[:, genes])


def prediction_grid(reference, query, labels, studies, donors, methods):
    base_rep = embed(reference, query)[:2]
    marker_genes = select_pooled_genes(reference, labels, MAX_GENES)
    stable_genes = select_stable_genes(reference, labels, studies, MAX_GENES)
    spaces = {
        "variance": base_rep,
        "pooled_markers": project(reference, query, marker_genes),
        "stable_markers": project(reference, query, stable_genes),
    }
    predictions = {}
    diagnostics = {"marker_overlap": int(np.intersect1d(marker_genes, stable_genes).size)}
    for name, (ref_z, query_z) in spaces.items():
        classes, (pooled, study_balanced, donor_balanced, _, _) = build_centroids(
            ref_z, labels, studies, donors
        )
        predictions[name] = classes[pairwise_distances_argmin(query_z, pooled)]
        if name == "variance":
            predictions["study_balanced_control"] = classes[
                pairwise_distances_argmin(query_z, study_balanced)
            ]
            predictions["donor_balanced_control"] = classes[
                pairwise_distances_argmin(query_z, donor_balanced)
            ]
        if methods == "full":
            from bioinfo_paired_rerank import rank_centroid_predictions

            existing, refined, details = rank_centroid_predictions(
                ref_z, query_z, labels, studies, donors, classes, pooled
            )
            if not np.array_equal(existing, predictions[name]):
                raise ValueError(f"Reranking base predictions differ for {name}.")
            predictions[f"{name}_paired"] = refined
            diagnostics[f"{name}_paired"] = details
    return predictions, diagnostics


def evaluate_fold(reference, query, ref_labels, query_labels, ref_studies, ref_donors, methods):
    ref_counts = Counter(ref_labels)
    query_counts = Counter(query_labels)
    included = np.isin(query_labels, list(ref_counts))
    if not included.any():
        raise ValueError("No query cells have a type present in the reference.")
    tail = sorted(
        label for label, n_query in query_counts.items()
        if n_query >= TAIL_MIN_QUERY
        and TAIL_MIN_REFERENCE <= ref_counts[label] <= TAIL_MAX_FRACTION * len(ref_labels)
    )
    predictions, diagnostics = prediction_grid(
        reference, query[included], ref_labels, ref_studies, ref_donors, methods
    )
    return {
        "reference_cells": int(reference.shape[0]),
        "query_cells": int(query.shape[0]),
        "query_cells_scored": int(included.sum()),
        "reference_counts": dict(ref_counts),
        "query_counts": dict(query_counts),
        "low_frequency_types": tail,
        "low_frequency_query_cells": sum(query_counts[label] for label in tail),
        "scores": {
            name: score(query_labels[included], prediction, tail)
            for name, prediction in predictions.items()
        },
        "diagnostics": diagnostics,
    }


def summarize(folds):
    summaries = {}
    for key in folds[0]["scores"]:
        summaries[key] = {}
        for metric in ("macro_f1", "tail_macro_f1", "accuracy"):
            values = [fold["scores"][key][metric] for fold in folds]
            available = [value for value in values if value is not None]
            summaries[key][metric] = float(np.mean(available)) if available else None
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("markers", "full"), required=True)
    parser.add_argument("--holdout-only", help="Evaluate only the given study.")
    args = parser.parse_args()
    counts, (studies, donors, labels) = load_inputs(args.matrix, args.metadata)
    expression, zero_library = log_normalize(counts)
    if zero_library.any():
        raise ValueError("Remove zero-library cells before using the benchmark.")
    held_out_studies = np.unique(studies)
    if args.holdout_only:
        if args.holdout_only not in held_out_studies:
            raise ValueError(f"Unknown held-out study {args.holdout_only}.")
        held_out_studies = [args.holdout_only]
    folds = []
    for held_out in held_out_studies:
        query = studies == held_out
        reference = ~query
        fold = evaluate_fold(
            expression[reference], expression[query], labels[reference], labels[query],
            studies[reference], donors[reference], args.stage,
        )
        folds.append({"held_out_study": held_out, **fold})
    result = {
        "config": {
            "stage": args.stage,
            "features": MAX_GENES,
            "dimensions": MAX_COMPONENTS,
            "seed": SEED,
            "tail_reference_max_fraction": TAIL_MAX_FRACTION,
            "tail_reference_min_cells": TAIL_MIN_REFERENCE,
            "tail_query_min_cells": TAIL_MIN_QUERY,
        },
        "summary_equal_study_weight": summarize(folds),
        "folds": folds,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()

