"""Summarize epsilon fraction errors against the released labels, by donor."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

COHORTS = {"bandesh": "GSE221156", "gse150724": "GSE150724"}
CANDIDATES = {
    "marker": "stable_markers",
    "study_vote": "stable_markers_study_vote",
    "review": "stable_markers_direction",
    "corroborated": "stable_markers_rare_corroboration",
}
LINEAR = {"linear_svm": "linear_svm", "balanced_linear_svm": "balanced_linear_svm"}


def inputs(archive, metadata_root, cohort):
    relative = f"data/pancreas_{cohort}/metadata.csv"
    data = ((metadata_root / relative).read_bytes() if metadata_root else archive.read(relative))
    recorded = archive.read("aligned-benchmark-inputs.sha256").decode().splitlines()
    checksums = {file: digest for digest, file in (line.split(None, 1) for line in recorded)}
    if sha256(data).hexdigest() != checksums[relative]:
        raise ValueError(f"Aligned metadata checksum differs for {relative}.")
    return pd.read_csv(io.BytesIO(data), keep_default_na=False)


def lookup(archive, metadata, cohort, study):
    candidate_dir = "runs/rare-corroboration"
    candidate_path = (
        f"{candidate_dir}/bandesh/predictions.csv" if cohort == "bandesh" else
        f"{candidate_dir}/gse150724/candidate/predictions.csv"
    )
    coralysis_prefix = (
        "runs/bandesh-paper-evaluation" if cohort == "bandesh" else
        f"{candidate_dir}/gse150724"
    )
    paths = [
        (candidate_path, CANDIDATES),
        (f"runs/linear-baseline/{cohort}/predictions.csv", LINEAR),
        (f"{coralysis_prefix}/coralysis-500-10/predictions.csv", {"coralysis_500": "predicted"}),
        (f"{coralysis_prefix}/coralysis-1000-50/predictions.csv", {"coralysis_1000": "predicted"}),
        (f"runs/rankmap-external/{cohort}/predictions.csv", {"rankmap": "predicted"}),
    ]
    is_query = metadata.study.eq(study)
    query = metadata[is_query].copy()
    query.index += 1
    reference_labels = set(metadata.loc[~is_query, "cell_type"])
    if query.empty or query.donor.eq("").any() or not set(query.cell_type) <= reference_labels:
        raise ValueError(f"{study}: missing query cohort or unsupported source label.")
    fields = {}
    for path, names in paths:
        pred = pd.read_csv(io.BytesIO(archive.read(path)), keep_default_na=False)
        if (not pred.held_out_study.eq(study).all() or pred.query_index.duplicated().any()
                or set(pred.query_index) != set(query.index)):
            raise ValueError(f"{path}: predictions do not exactly cover the query cohort.")
        pred = pred.set_index("query_index").loc[query.index]
        if "true_cell_type" in pred and not query.cell_type.equals(pred.true_cell_type):
            raise ValueError(f"{path}: source labels do not match prediction indices.")
        for label, column in names.items():
            if not set(pred[column]) <= reference_labels | {"unknown"}:
                raise ValueError(f"{path}: prediction label outside the reference classes.")
            fields[label] = pred[column].eq("epsilon")
    return query, fields


def summarize(query, fields, study):
    known_epsilon = query.cell_type.eq("epsilon")
    results = {}
    donor_outputs = []
    for method, predicted_epsilon in fields.items():
        paired = pd.DataFrame({
            "donor": query.donor,
            "cells": 1,
            "source_epsilon": known_epsilon.astype(int),
            "predicted_epsilon": predicted_epsilon.astype(int),
            "false_positive": (predicted_epsilon & ~known_epsilon).astype(int),
            "false_negative": (~predicted_epsilon & known_epsilon).astype(int),
        })
        counts = paired.groupby("donor").sum()
        errors = counts.predicted_epsilon - counts.source_epsilon
        if not errors.equals(counts.false_positive - counts.false_negative):
            raise ValueError("Epsilon signed count identity failed.")
        counts["signed_difference_pp"] = 100 * errors / counts.cells
        for donor, row in counts.iterrows():
            donor_outputs.append({
                "study": study,
                "method": method,
                "donor": donor,
                "query_cells": int(row.cells),
                "source_epsilon": int(row.source_epsilon),
                "predicted_epsilon": int(row.predicted_epsilon),
                "false_positive": int(row.false_positive),
                "false_negative": int(row.false_negative),
                "signed_difference_pp": float(row.signed_difference_pp),
            })
        results[method] = {
            "predicted_epsilon": int(counts.predicted_epsilon.sum()),
            "signed_count_difference": int(errors.sum()),
            "pooled_signed_difference_pp": float(100 * errors.sum() / len(query)),
            "mean_donor_absolute_difference_pp": float(counts.signed_difference_pp.abs().mean()),
        }
    record = {
        "study": study, "query_cells": len(query), "donors": int(query.donor.nunique()),
        "source_epsilon": int(known_epsilon.sum()), "methods": results,
    }
    return record, donor_outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metadata-root", type=Path)
    args = parser.parse_args()
    results = []
    donors = []
    with ZipFile(args.archive) as archive:
        for cohort, accession in COHORTS.items():
            metadata = inputs(archive, args.metadata_root, cohort)
            query, fields = lookup(archive, metadata, cohort, accession)
            record, rows = summarize(query, fields, accession)
            results.append(record)
            donors.extend(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    pd.DataFrame(donors).to_csv(args.output / "donors.csv", index=False)
    for record in results:
        print(record["study"],record["query_cells"],record["donors"],record["source_epsilon"])
        for method, value in record["methods"].items():
            print(method, value["predicted_epsilon"], f"{value['pooled_signed_difference_pp']:+.4f}",
                  f"{value['mean_donor_absolute_difference_pp']:.4f}")


if __name__ == "__main__":
    main()

