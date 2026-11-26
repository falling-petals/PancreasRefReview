"""Summarize frozen reference-mapping rules on the independent Fasolino cohort."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from donor_cell_pilot import score
from pancreas_rare_corroboration_pilot import (
    BASELINE, CORROBORATED, REVIEW, STUDY_VOTE, epsilon_counts,
)
from rare_destination_veto import compare_fold


STUDY = "GSE148073"
KEYS = ["held_out_study", "query_index"]
METHODS = {
    "marker": BASELINE,
    "study_vote": STUDY_VOTE,
    "review": REVIEW,
    "corroborated": CORROBORATED,
    "veto_all": "veto_all",
    "coralysis_500": "coralysis_500",
    "coralysis_1000": "coralysis_1000",
}


def candidate_controls(metadata, candidate):
    fold = compare_fold(
        metadata, candidate.set_index("query_index"), STUDY, (BASELINE, REVIEW, STUDY_VOTE, CORROBORATED),
    )
    veto = (candidate[BASELINE] != candidate[REVIEW]) & candidate[REVIEW].isin(
        fold["reference_low_frequency_destinations"]
    )
    return fold, candidate[REVIEW].where(~veto, candidate[BASELINE])


def add_predictions(candidate, path, column):
    comparator = pd.read_csv(path, keep_default_na=False)
    if set(comparator.held_out_study) != {STUDY} or not comparator.query_index.is_unique:
        raise ValueError(f"Unexpected study or duplicate index in {path}.")
    if set(comparator.query_index) != set(candidate.query_index):
        raise ValueError(f"Comparator rows differ from the candidate cohort: {path}.")
    aligned = comparator.set_index("query_index").loc[candidate.query_index]
    candidate[column] = aligned.predicted.to_numpy()


def group_counts(truth, prediction, donors):
    summary = []
    for donor in sorted(set(donors)):
        members = donors == donor
        counts = epsilon_counts(truth[members], prediction[members])
        size = int(np.count_nonzero(members))
        signed_pp = 100 * (counts["false_positive"] - counts["false_negative"]) / size
        summary.append({"donor": donor, "query_cells": size, **counts, "signed_fraction_difference_pp": signed_pp})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    meta = pd.read_csv(args.metadata, keep_default_na=False)
    candidate = pd.read_csv(args.run / "candidate/predictions.csv", keep_default_na=False)
    if set(candidate.held_out_study) != {STUDY} or not candidate.query_index.is_unique:
        raise ValueError("Unexpected candidate study or repeated query index.")
    fold, candidate["veto_all"] = candidate_controls(meta, candidate)
    ref = set(meta.loc[meta.study != STUDY, "cell_type"])
    query = meta.iloc[candidate.query_index.to_numpy() - 1]
    truth, donors = query.cell_type.to_numpy(), query.donor.to_numpy()
    for gene_budget, levels in ((500, 10), (1000, 50)):
        add_predictions(candidate, args.run / f"coralysis-{gene_budget}-{levels}/predictions.csv",
                        f"coralysis_{gene_budget}")
    groups = []
    report = {**fold, "donor_count": len(set(donors)), "metrics": {}}
    most_epsilon = query.loc[query.cell_type.eq("epsilon"), "donor"].value_counts().idxmax()
    remaining = donors != most_epsilon
    tail = fold["low_frequency_scored_types"]
    report["omit_largest_epsilon_donor"] = {
        "excluded_donor": most_epsilon,
        "retained_cells": int(np.count_nonzero(remaining)),
        "retained_epsilon": int(np.count_nonzero(remaining & (truth == "epsilon"))),
        "metrics": {},
    }
    for name, column in METHODS.items():
        pred = candidate[column].to_numpy()
        if not set(pred) <= ref:
            raise ValueError(f"{name} yielded a label outside the reference.")
        counts = group_counts(truth, pred, donors)
        groups.extend({"method": name, **row} for row in counts)
        evaluation = score(truth, pred, tail)
        report["metrics"][name] = {
            **evaluation,
            "epsilon": epsilon_counts(truth, pred),
            "mean_donor_absolute_epsilon_difference_pp": float(np.mean([
                abs(row["signed_fraction_difference_pp"]) for row in counts
            ])),
        }
        omission = score(truth[remaining], pred[remaining], tail)
        report["omit_largest_epsilon_donor"]["metrics"][name] = {
            "low_frequency_macro_f1": omission["tail_macro_f1"],
            "epsilon": epsilon_counts(truth[remaining], pred[remaining]),
        }
    with (args.run / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    pd.DataFrame(groups).to_csv(args.run / "epsilon-by-donor.csv", mode="x", index=False)
    candidate.to_csv(args.run / "paired-predictions.csv", mode="x", index=False)


if __name__ == "__main__":
    main()
