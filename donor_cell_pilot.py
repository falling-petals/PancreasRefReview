"""Run a fixed leave-one-study-out cell-type annotation pilot on CPU.

The sparse NPZ must contain raw nonnegative expression (cells by shared genes).
The CSV must have one matching row per cell, in matrix row order, and contain
study, donor, cell_type. The input format cannot independently verify alignment,
shared feature identities, or cross-study biological donor identity.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import warnings

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics.pairwise import pairwise_distances_argmin


MAX_GENES = 1000
MAX_COMPONENTS = 32
SHRINKAGE = 10
SEED = 0
TAIL_MAX_FRACTION = 0.05
TAIL_MIN_REFERENCE = 10
TAIL_MIN_QUERY = 5
MODEL_NAMES = (
    "pooled_centroid",
    "study_balanced_centroid",
    "study_donor_balanced_shrunken_centroid",
    "study_support_tempered_centroid",
    "study_support_tempered_donor_centroid",
    "balanced_logistic_regression",
)


def load_inputs(matrix_path: Path, metadata_path: Path):
    raw = sparse.load_npz(matrix_path)
    if len(raw.shape) != 2 or min(raw.shape) == 0:
        raise ValueError("Expression matrix must be nonempty and two-dimensional.")
    if np.iscomplexobj(raw.data) or not np.isfinite(raw.data).all() or (raw.data < 0).any():
        raise ValueError("Expression values must be finite, real, and nonnegative.")
    counts = sparse.csr_matrix(raw, dtype=np.float64)
    counts.sum_duplicates()
    counts.eliminate_zeros()

    fields = ("study", "donor", "cell_type")
    rows = []
    with metadata_path.open(encoding="utf-8-sig", newline="") as metadata_file:
        reader = csv.DictReader(metadata_file)
        if not reader.fieldnames or any(reader.fieldnames.count(field) != 1 for field in fields):
            raise ValueError("CSV requires one column each named study, donor, and cell_type.")
        for row in reader:
            values = tuple((row[field] or "").strip() for field in fields)
            if not all(values):
                raise ValueError(f"Missing study, donor, or cell_type at CSV line {reader.line_num}.")
            rows.append(values)
    if len(rows) != counts.shape[0]:
        raise ValueError(f"CSV has {len(rows)} rows but the matrix has {counts.shape[0]} cells.")
    return counts, np.asarray(rows, dtype=str).T


def log_normalize(counts: sparse.csr_matrix):
    # Each row is normalized by its own total across the entire shared gene set.
    totals = np.asarray(counts.sum(axis=1)).ravel()
    if not np.isfinite(totals).all():
        raise ValueError("Nonfinite library total. Check the input expression scale.")
    # Divide before scaling to avoid overflow when a library total is very small.
    normalized = counts.copy()
    normalized.data = np.log1p(
        10_000 * (normalized.data / np.repeat(totals, np.diff(normalized.indptr)))
    )
    if not np.isfinite(normalized.data).all():
        raise ValueError("Nonfinite values after library normalization.")
    return normalized, totals == 0


def embed(reference: sparse.csr_matrix, query: sparse.csr_matrix):
    mean = np.asarray(reference.mean(axis=0)).ravel()
    second_moment = np.asarray(reference.power(2).mean(axis=0)).ravel()
    variance = second_moment - mean**2
    # Ignore constant genes and numerical noise from cancellation.
    varying = np.flatnonzero(variance > 1e-12)
    genes = varying[np.argsort(-variance[varying], kind="stable")[:MAX_GENES]]
    if genes.size == 0:
        raise ValueError("No varying genes in the reference after normalization.")
    if genes.size == 1:
        return reference[:, genes].toarray(), query[:, genes].toarray(), 1, 1
    components = min(MAX_COMPONENTS, genes.size, reference.shape[0])
    svd = TruncatedSVD(n_components=components, random_state=SEED)
    reference_embedding = svd.fit_transform(reference[:, genes])
    query_embedding = svd.transform(query[:, genes])
    if not all(np.isfinite(x).all() for x in (reference_embedding, query_embedding)):
        raise ValueError("Nonfinite values in the reference-fitted embedding.")
    return reference_embedding, query_embedding, genes.size, components


def build_centroids(embedding: np.ndarray, labels: np.ndarray, studies: np.ndarray, donors: np.ndarray):
    by_type = defaultdict(list)
    by_type_study = defaultdict(list)
    by_type_study_donor = defaultdict(list)
    for index, (label, study, donor) in enumerate(zip(labels, studies, donors)):
        by_type[label].append(index)
        by_type_study[label, study].append(index)
        by_type_study_donor[label, study, donor].append(index)

    study_means = {
        key: embedding[indices].mean(axis=0) for key, indices in by_type_study.items()
    }
    donor_means_by_study = defaultdict(list)
    for (label, study, _), indices in by_type_study_donor.items():
        weight = len(indices) / (len(indices) + SHRINKAGE)
        study_mean = study_means[label, study]
        donor_mean = embedding[indices].mean(axis=0)
        donor_means_by_study[label, study].append(study_mean + weight * (donor_mean - study_mean))

    study_sizes_by_type = defaultdict(list)
    study_means_by_type = defaultdict(list)
    donor_balanced_means_by_type = defaultdict(list)
    for (label, study), study_mean in study_means.items():
        study_sizes_by_type[label].append(len(by_type_study[label, study]))
        study_means_by_type[label].append(study_mean)
        donor_balanced_means_by_type[label].append(
            np.mean(donor_means_by_study[label, study], axis=0)
        )

    classes = np.asarray(sorted(by_type))
    pooled = np.asarray([embedding[by_type[label]].mean(axis=0) for label in classes])
    study_balanced = np.asarray([np.mean(study_means_by_type[label], axis=0) for label in classes])
    donor_balanced = np.asarray(
        [np.mean(donor_balanced_means_by_type[label], axis=0) for label in classes]
    )
    # Intermediate weighting between study-equal (n^0) and cell-pooled (n^1).
    def support_tempered(means_by_type):
        return np.asarray([
            np.average(means_by_type[label], axis=0, weights=np.sqrt(study_sizes_by_type[label]))
            for label in classes
        ])

    return classes, (
        pooled, study_balanced, donor_balanced,
        support_tempered(study_means_by_type),
        support_tempered(donor_balanced_means_by_type),
    )


def score(actual: np.ndarray, predicted: np.ndarray, tail: list[str]) -> dict:
    classes = np.unique(actual)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=classes, zero_division=0
    )
    tail_mask = np.isin(classes, tail)
    return {
        "accuracy": float(np.mean(actual == predicted)),
        "macro_f1": float(f1.mean()),
        "tail_macro_f1": float(f1[tail_mask].mean()) if tail_mask.any() else None,
        "per_query_class": {
            str(label): {
                "query_cells": int(n),
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
            }
            for label, n, p, r, f in zip(classes, support, precision, recall, f1)
        },
    }


def evaluate_fold(expression, studies, donors, labels, zero_library, held_out):
    is_query = studies == held_out
    is_reference = ~is_query
    reference_labels, query_labels = labels[is_reference], labels[is_query]
    reference_counts = Counter(reference_labels)
    query_counts = Counter(query_labels)
    known = np.isin(query_labels, list(reference_counts))
    scored_indices = np.flatnonzero(is_query)[known]
    scored_labels = labels[scored_indices]
    reference_size = int(is_reference.sum())
    tail = sorted(
        label for label, count in query_counts.items()
        if count >= TAIL_MIN_QUERY
        and reference_counts[label] >= TAIL_MIN_REFERENCE
        and reference_counts[label] / reference_size <= TAIL_MAX_FRACTION
    )
    reference_donors = set(zip(studies[is_reference], donors[is_reference]))
    query_donors = set(zip(studies[is_query], donors[is_query]))
    fold = {
        "held_out_study": str(held_out),
        "reference_studies": sorted(set(studies[is_reference])),
        "reference_cells": reference_size,
        "query_cells_total": int(is_query.sum()),
        "query_cells_with_reference_label": int(known.sum()),
        "query_cells_excluded_unseen_label": int((~known).sum()),
        "query_cells_excluded_unseen_label_by_type": {
            label: count for label, count in sorted(query_counts.items()) if label not in reference_counts
        },
        "reference_cells_by_type": dict(sorted(reference_counts.items())),
        "query_cells_by_type": dict(sorted(query_counts.items())),
        "reference_donor_groups": len(reference_donors),
        "query_donor_groups": len(query_donors),
        "donor_ids_reused_across_sides": sorted(
            {donor for _, donor in reference_donors} & {donor for _, donor in query_donors}
        ),
        "reference_zero_library_cells": int(zero_library[is_reference].sum()),
        "query_zero_library_cells": int(zero_library[is_query].sum()),
        "tail_types": tail,
        "query_cells_in_tail_types": sum(query_counts[label] for label in tail),
        "methods": {},
    }
    if reference_donors & query_donors:
        raise RuntimeError("A (study, donor) group appeared in both reference and query.")
    if not scored_labels.size:
        return {**fold, "status": "skipped", "reason": "No query cells have a reference cell type."}
    if len(reference_counts) < 2:
        return {**fold, "status": "skipped", "reason": "Reference has fewer than two cell types."}

    try:
        reference, query, genes, components = embed(expression[is_reference], expression[scored_indices])
    except ValueError as error:
        return {**fold, "status": "skipped", "reason": str(error)}

    classes, centroids = build_centroids(
        reference, reference_labels, studies[is_reference], donors[is_reference]
    )
    for name, centers in zip(MODEL_NAMES, centroids):
        predicted = classes[pairwise_distances_argmin(query, centers)]
        fold["methods"][name] = score(scored_labels, predicted, tail)

    logistic = LogisticRegression(
        C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=SEED
    )
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        logistic.fit(reference, reference_labels)
    if not np.isfinite(logistic.coef_).all() or not np.isfinite(logistic.intercept_).all():
        raise ValueError(f"Nonfinite logistic regression parameters for study {held_out}.")
    logistic_result = score(scored_labels, logistic.predict(query), tail)
    logistic_result["converged"] = not any(
        issubclass(warning.category, ConvergenceWarning) for warning in fit_warnings
    )
    fold["methods"][MODEL_NAMES[-1]] = logistic_result
    fold.update(status="scored", query_cells_scored=int(known.sum()), genes_used=int(genes),
                embedding_components=int(components))
    return fold


def summarize(folds: list[dict]) -> dict:
    scored = [fold for fold in folds if fold["status"] == "scored"]
    summary = {}
    for name in MODEL_NAMES:
        values = [fold["methods"][name] for fold in scored]
        tail_values = [row["tail_macro_f1"] for row in values if row["tail_macro_f1"] is not None]
        summary[name] = {
            "mean_fold_accuracy": float(np.mean([row["accuracy"] for row in values])) if values else None,
            "mean_fold_macro_f1": float(np.mean([row["macro_f1"] for row in values])) if values else None,
            "mean_fold_tail_macro_f1": float(np.mean(tail_values)) if tail_values else None,
            "n_folds": len(values),
            "n_tail_folds": len(tail_values),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True, help="SciPy sparse NPZ, cells by genes")
    parser.add_argument("--metadata", type=Path, required=True, help="CSV aligned with the matrix rows")
    parser.add_argument("--output", type=Path, required=True, help="JSON output file")
    parser.add_argument("--provided-scale", action="store_true", help="Use the deposited expression scale directly")
    args = parser.parse_args()
    if args.output.resolve() in (args.matrix.resolve(), args.metadata.resolve()):
        parser.error("Output must differ from both input paths.")

    counts, (studies, donors, labels) = load_inputs(args.matrix, args.metadata)
    study_names = np.unique(studies)
    if len(study_names) < 2:
        parser.error("Leave-one-study-out requires at least two distinct study values.")
    if args.provided_scale:
        expression = counts
        zero_library = np.diff(counts.indptr) == 0
    else:
        expression, zero_library = log_normalize(counts)
    folds = [
        evaluate_fold(expression, studies, donors, labels, zero_library, held_out)
        for held_out in study_names
    ]
    result = {
        "config": {
            "split": "leave-one-study-out",
            "donor_group": ["study", "donor"],
            "normalization": ("as provided" if args.provided_scale else "per-cell log1p(CP10K)"),
            "embedding": "reference variance-ranked genes and reference-fitted TruncatedSVD; direct values for one varying gene",
            "max_genes": MAX_GENES,
            "max_components": MAX_COMPONENTS,
            "seed": SEED,
            "shrinkage_pseudocount": SHRINKAGE,
            "study_support_tempering": "sqrt(reference study cell count per class)",
            "logistic_regression": {"class_weight": "balanced", "solver": "lbfgs", "C": 1.0, "max_iter": 1000},
            "macro_f1_class_set": "query-supported labels present in reference",
            "tail_max_reference_cell_fraction": TAIL_MAX_FRACTION,
            "tail_min_reference_cells": TAIL_MIN_REFERENCE,
            "tail_min_query_cells": TAIL_MIN_QUERY,
        },
        "input_checks": {
            "matrix_rows_equal_metadata_rows": True,
            "row_alignment_verified_independently": False,
            "cross_study_biological_donor_identity_verified": False,
        },
        "n_cells": int(counts.shape[0]),
        "n_genes": int(counts.shape[1]),
        "n_zero_library_cells": int(zero_library.sum()),
        "n_studies": len(study_names),
        "n_donor_groups": len(set(zip(studies, donors))),
        "n_scored_folds": sum(fold["status"] == "scored" for fold in folds),
        "summary_equal_weight_across_scored_studies": summarize(folds),
        "folds": folds,
    }
    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, ensure_ascii=False, allow_nan=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()


