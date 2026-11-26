"""Trace the frozen Fasolino prototype's missed epsilon labels through review."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import pairwise_distances_argmin

from bioinfo_pair_mechanism import _candidate_rows, _donor_centroids, study_direction_predictions
from bioinfo_stable_markers import select_stable_genes
from donor_cell_pilot import MAX_GENES, build_centroids, load_inputs, log_normalize
from pancreas_module_benchmark import project
from pancreas_paper_benchmark import reference_vote
from pancreas_rare_corroboration_pilot import BASELINE, CORROBORATED, REVIEW, STUDY_VOTE, corroborate


STUDY = "GSE148073"
EPSILON = "epsilon"


def support_counts(reference, labels, studies, donors, classes, pairs):
    donor_means = _donor_centroids(reference, labels, studies, donors)
    counts = {}
    for left, right in pairs:
        supports = {
            study for (study, _), means in donor_means.items()
            if classes[left] in means and classes[right] in means
            and np.linalg.norm(means[classes[right]] - means[classes[left]]) > 0
        }
        counts[left, right] = len(supports)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_directory", type=Path)
    parser.add_argument("archived_predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.input_directory
    counts, (study, donor, labels) = load_inputs(data / "expression.npz", data / "metadata.csv")
    is_ref = study != STUDY
    if not is_ref.any() or is_ref.all():
        raise ValueError(f"Expected reference and {STUDY} query cells.")
    query_rows = np.flatnonzero(~is_ref)
    ref_labels, ref_studies, ref_donors = labels[is_ref], study[is_ref], donor[is_ref]
    truth = labels[query_rows]
    if not set(truth) <= set(ref_labels):
        raise ValueError("The query includes source labels outside the frozen label space.")
    expr, zero = log_normalize(counts)
    if zero.any():
        raise ValueError("Unexpected empty library.")
    genes = select_stable_genes(expr[is_ref], ref_labels, ref_studies, MAX_GENES)
    reference, query = project(expr[is_ref], expr[query_rows], genes)
    classes, (centers, *_) = build_centroids(reference, ref_labels, ref_studies, ref_donors)
    prototype = classes[pairwise_distances_argmin(query, centers)]
    review, diagnostics = study_direction_predictions(
        reference, query, ref_labels, ref_studies, ref_donors, classes, centers,
    )
    vote = reference_vote(reference, query, ref_labels, ref_studies, classes, prototype)
    guarded, *_ = corroborate(ref_labels, prototype, review, vote)
    frozen = pd.read_csv(args.archived_predictions, keep_default_na=False)
    if (set(frozen.held_out_study) != {STUDY} or not frozen.query_index.is_unique
            or set(frozen.query_index) != set(query_rows + 1)):
        raise ValueError("Archived predictions do not cover exactly the Fasolino query.")
    frozen = frozen.set_index("query_index").loc[query_rows + 1]
    for name, values in ((BASELINE, prototype), (REVIEW, review), (STUDY_VOTE, vote), (CORROBORATED, guarded)):
        if not np.array_equal(frozen[name].to_numpy(), values):
            raise ValueError(f"Replayed labels differ from the archive for {name}.")
    if "true_cell_type" in frozen and not np.array_equal(frozen.true_cell_type, truth):
        raise ValueError("Archived source labels differ from the aligned metadata.")

    ranking, pairs = _candidate_rows(query.astype(float), centers.astype(float), classes)
    if not np.array_equal(classes[ranking[:, 0]], prototype):
        raise ValueError("The review and prototype use different initial labels.")
    support = support_counts(reference.astype(float), ref_labels, ref_studies, ref_donors, classes, pairs)
    accepted_margin = {row: pair for pair, rows in pairs.items() for row in rows}
    eligible = {row for row, pair in accepted_margin.items() if support[pair] >= 2}
    if len(eligible) != diagnostics["eligible"]:
        raise ValueError("The reconstructed review eligibility count differs from the model.")

    missed = np.flatnonzero((truth == EPSILON) & (prototype != EPSILON))
    reasons = Counter(dict.fromkeys(("outside_top_two", "failed_margin", "insufficient_study_support",
                                     "failed_study_vote", "recovered_by_review"), 0))
    first_labels = Counter(prototype[missed])
    for row in missed:
        if classes[ranking[row, 1]] != EPSILON:
            reason = "outside_top_two"
        elif row not in accepted_margin:
            reason = "failed_margin"
        elif row not in eligible:
            reason = "insufficient_study_support"
        elif review[row] != EPSILON:
            reason = "failed_study_vote"
        else:
            reason = "recovered_by_review"
        reasons[reason] += 1
    epsilon_tp = {}
    for name, values in ((BASELINE, prototype), (REVIEW, review), (CORROBORATED, guarded)):
        epsilon_tp[name] = np.flatnonzero((truth == EPSILON) & (values == EPSILON)).tolist()
    report = {
        "study": STUDY,
        "aligned_query_cells": len(query_rows),
        "source_epsilon": int(np.count_nonzero(truth == EPSILON)),
        "marker_epsilon_true_positive": len(epsilon_tp[BASELINE]),
        "marker_epsilon_missed": len(missed),
        "same_true_epsilon_calls_after_review_and_corroboration": (
            epsilon_tp[BASELINE] == epsilon_tp[REVIEW] == epsilon_tp[CORROBORATED]
        ),
        "marker_labels_for_missed_epsilon": dict(sorted(first_labels.items())),
        "first_exclusion_among_missed_epsilon": dict(reasons),
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
