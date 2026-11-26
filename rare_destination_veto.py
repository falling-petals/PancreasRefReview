"""Compare corroboration with reverting all proposed low-frequency destinations."""

import argparse
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from donor_cell_pilot import TAIL_MAX_FRACTION, TAIL_MIN_QUERY, TAIL_MIN_REFERENCE, score
from epsilon_abundance import inputs
from pancreas_rare_corroboration_pilot import (
    BASELINE, CORROBORATED, REVIEW, STUDY_VOTE, corroborate, epsilon_counts,
)
from pancreas_reference_support_pilot import flips_breakdown


SETTINGS = {
    "development": ("pilot", None),
    "enge": ("enge", "GSE81547"),
    "bandesh": ("bandesh", "GSE221156"),
    "gse150724": ("gse150724", "GSE150724"),
}


def compare_fold(metadata, predictions, study, columns):
    is_query = metadata.study.eq(study)
    reference = metadata.loc[~is_query, "cell_type"]
    reference_counts = reference.value_counts()
    query = metadata.loc[is_query & metadata.cell_type.isin(reference_counts.index)]
    query_index = query.index + 1
    if query.empty or set(predictions.index) != set(query_index):
        raise ValueError(f"{study}: predictions must cover exactly the eligible query rows.")
    predictions = predictions.loc[query_index]
    if "true_cell_type" in predictions and predictions.true_cell_type.tolist() != query.cell_type.tolist():
        raise ValueError(f"{study}: prediction rows do not match the source labels.")
    for column in columns:
        if not predictions[column].isin(reference_counts.index).all():
            raise ValueError(f"{study}: unexpected label in {column}.")

    truth = query.cell_type.to_numpy()
    marker, review, vote, recorded = (predictions[c].to_numpy() for c in columns)
    guarded, rare, proposed, blocked = corroborate(reference.to_numpy(), marker, review, vote)
    if not np.array_equal(guarded, recorded):
        raise ValueError(f"{study}: replay disagrees with the archived corroboration.")
    veto = np.where(proposed, marker, review)
    tail = sorted(
        label for label, count in Counter(truth).items()
        if count >= TAIL_MIN_QUERY
        and TAIL_MIN_REFERENCE <= reference_counts[label] <= len(reference) * TAIL_MAX_FRACTION
    )
    methods = {"marker": marker, "review": review, "corroborated": guarded, "veto_all": veto}
    metrics = {}
    for label, pred in methods.items():
        evaluation = score(truth, pred, tail)
        metrics[label] = {
            "macro_f1": evaluation["macro_f1"],
            "low_frequency_macro_f1": evaluation["tail_macro_f1"],
            "epsilon": epsilon_counts(truth, pred),
        }

    accepted = proposed & ~blocked
    source = {}
    false_epsilon_additions = (marker != "epsilon") & (review == "epsilon") & (truth != "epsilon")
    for label, count in sorted(Counter(truth).items()):
        members = truth == label
        source[label] = {
            "source_cells": count,
            "new_false_epsilon_calls": int(np.count_nonzero(members & false_epsilon_additions)),
            "retained_new_false_epsilon_calls": int(np.count_nonzero(
                members & false_epsilon_additions & (guarded == "epsilon")
            )),
        }
    alpha = truth == "alpha"
    donors = query.donor.to_numpy()
    alpha_by_donor = [
        {
            "source_alpha": int(np.count_nonzero((donors == donor) & alpha)),
            "new_false_epsilon_calls": int(np.count_nonzero((donors == donor) & alpha & false_epsilon_additions)),
        }
        for donor in sorted(set(donors))
    ]
    return {
        "study": study,
        "query_cells": len(query),
        "reference_low_frequency_destinations": rare,
        "low_frequency_scored_types": tail,
        "metrics": metrics,
        "corroboration_retained": flips_breakdown(accepted, marker, review, truth),
        "corroboration_retained_by_destination": dict(sorted(Counter(review[accepted]).items())),
        "new_false_epsilon_by_source_label": source,
        "new_alpha_to_epsilon_by_donor_in_sorted_order": alpha_by_donor,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="New summary JSON file.")
    parser.add_argument("--metadata-root", type=Path)
    args = parser.parse_args()
    results = {}
    columns = (BASELINE, REVIEW, STUDY_VOTE, CORROBORATED)
    with ZipFile(args.archive) as archive:
        for panel, (alias, external_study) in SETTINGS.items():
            metadata = inputs(archive, args.metadata_root, alias)
            part = f"{panel}/candidate" if panel == "gse150724" else panel
            path = f"runs/rare-corroboration/{part}/predictions.csv"
            predictions = pd.read_csv(io.BytesIO(archive.read(path)), keep_default_na=False)
            if predictions.query_index.duplicated().any():
                raise ValueError(f"{panel}: repeated prediction row indices.")
            holdouts = [external_study] if external_study else sorted(metadata.study.unique())
            if set(predictions.held_out_study) != set(holdouts):
                raise ValueError(f"{panel}: unexpected prediction studies.")
            predictions = predictions.set_index("query_index")
            results[panel] = [
                compare_fold(metadata, predictions.loc[predictions.held_out_study.eq(study)], study, columns)
                for study in holdouts
            ]
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
