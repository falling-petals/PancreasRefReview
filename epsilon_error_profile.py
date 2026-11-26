"""Describe epsilon false calls using frozen predictions and observed marker counts."""
import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.sparse import load_npz

MARKERS = ("GHRL", "SST", "GCG", "INS", "PPY")
BASELINE = "stable_markers"
REVIEW = "stable_markers_direction"
CORROBORATION = "stable_markers_rare_corroboration"


def profiles(group, markers, keys):
    result = group.groupby(keys, sort=True, dropna=False)[list(markers)].agg(["size", "sum"])
    rows = []
    for key, row in result.iterrows():
        key = key if isinstance(key, tuple) else (key,)
        rows.append({
            **dict(zip(keys, key)),
            "n_cells": int(row[markers[0], "size"]),
            "n_with_detected_marker": {gene: int(row[gene, "sum"]) for gene in markers},
        })
    return rows


def evaluate(root, group_name, accession):
    data = root / "data" / f"pancreas_{group_name}"
    run = root / "runs" / "rare-corroboration"
    pred_path = run / ("gse150724/candidate/predictions.csv" if group_name == "gse150724"
                       else "bandesh/predictions.csv")
    meta = pd.read_csv(data / "metadata.csv")
    pred = pd.read_csv(pred_path)
    expected = meta.index[meta.study.eq(accession)].to_numpy() + 1
    if sorted(pred.query_index) != expected.tolist() or not pred.held_out_study.eq(accession).all():
        raise ValueError(f"Prediction coverage mismatch: {accession}")
    rows = pred.query_index.to_numpy() - 1
    query = meta.iloc[rows].reset_index(drop=True)
    if "true_cell_type" in pred and not query.cell_type.equals(pred.true_cell_type):
        raise ValueError(f"Prediction labels mismatch: {accession}")
    genes = (data / "genes.txt").read_text().splitlines()
    matrix = load_npz(data / "expression.npz")
    if matrix.shape != (len(meta), len(genes)):
        raise ValueError(f"Invalid aligned count dimensions: {accession}")
    observed_markers = tuple(gene for gene in MARKERS if gene in genes)
    if "GHRL" not in observed_markers:
        raise ValueError(f"GHRL absent from the aligned matrix: {accession}")
    detected = matrix[:, [genes.index(gene) for gene in observed_markers]][rows].toarray() > 0
    pred = pred.join(pd.DataFrame(detected, columns=observed_markers)).assign(donor=query.donor)
    pred["true_cell_type"] = query.cell_type.to_numpy()
    truth = pred.true_cell_type.eq("epsilon")
    groups = {
        "author_epsilon": pred[truth],
        "author_non_epsilon": pred[~truth],
        "baseline_false_epsilon": pred[~truth & pred[BASELINE].eq("epsilon")],
        "review_false_epsilon": pred[~truth & pred[REVIEW].eq("epsilon")],
        "corroboration_false_epsilon": pred[~truth & pred[CORROBORATION].eq("epsilon")],
        "review_added_false_epsilon": pred[~truth & pred[BASELINE].ne("epsilon") & pred[REVIEW].eq("epsilon")],
        "vetoed_false_epsilon": pred[~truth & pred[REVIEW].eq("epsilon") & pred[CORROBORATION].ne("epsilon")],
    }
    records = {}
    for name, subset in groups.items():
        records[name] = {
            "n_cells": len(subset),
            "n_with_detected_marker": {gene: int(subset[gene].sum()) for gene in observed_markers},
            "by_type": profiles(subset, observed_markers, ["true_cell_type"]),
            "by_type_and_donor": profiles(subset, observed_markers, ["donor", "true_cell_type"]),
        }
    return {"study": accession, "markers": observed_markers, "profiles": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = [evaluate(args.root, "bandesh", "GSE221156"),
               evaluate(args.root, "gse150724", "GSE150724")]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for dataset in results:
        print(dataset["study"])
        for name, record in dataset["profiles"].items():
            origins = ", ".join(f"{row['true_cell_type']}={row['n_cells']}" for row in record["by_type"])
            print(name, record["n_cells"], record["n_with_detected_marker"], origins)


if __name__ == "__main__":
    main()

