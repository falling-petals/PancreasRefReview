"""Prepare GSE150724 from GEO counts and the matched author annotations."""

import argparse
import csv
import gzip
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import mmread


STUDY = "GSE150724"
DONORS = tuple(f"{STUDY}_Donor{ordinal}" for ordinal in range(1, 4))
FIELDS = ("study", "donor", "cell_type", "cell_barcode")
ENDOCRINE_TYPES = {"alpha", "beta", "delta", "epsilon", "gamma"}


def read_strings(path):
    with gzip.open(path, "rt", encoding="utf-8-sig") as stream:
        values = stream.read().splitlines()
    if not values or any(not value or any(char.isspace() for char in value) for value in values):
        raise ValueError(f"Expected one nonempty identifier per line in {path}.")
    return values


def read_metadata(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Expected the matched author annotation fields in {path}.")
        rows = list(reader)
    if not rows or any(
        None in row or any(not row[field] or row[field] != row[field].strip() for field in FIELDS)
        or row["study"] != STUDY or row["donor"] not in DONORS
        for row in rows
    ):
        raise ValueError("Malformed study, donor, label or barcode in author annotations.")
    if len({row["cell_barcode"] for row in rows}) != len(rows):
        raise ValueError("Author annotations contain repeated cell barcodes.")
    return rows


def cohort_label_counts(rows):
    by_donor = {donor: Counter() for donor in DONORS}
    for row in rows:
        by_donor[row["donor"]][row["cell_type"]] += 1
    return by_donor


def validate_published_annotations(rows, labels):
    endocrine = sum(counts[label] for counts in labels.values() for label in ENDOCRINE_TYPES)
    epsilon_by_donor = tuple(labels[donor]["epsilon"] for donor in DONORS)
    if (len(rows), endocrine, epsilon_by_donor) != (15487, 12322, (48, 610, 8)):
        raise ValueError("Matched annotation totals differ from the pinned published cohort.")


def read_counts(path, genes, barcodes):
    with gzip.open(path, "rb") as stream:
        coordinate = mmread(stream)
    if not sparse.issparse(coordinate) or coordinate.shape != (genes, barcodes):
        raise ValueError(f"Expected {genes} gene rows and {barcodes} barcode columns in {path}.")
    values = coordinate.data
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"Expected finite, nonnegative counts in {path}.")
    if values.dtype.kind == "f" and (np.any(values % 1) or values.max(initial=0) >= 2**63):
        raise ValueError(f"Expected integer-valued counts within int64 range in {path}.")
    if values.dtype.kind == "u" and values.max(initial=0) > np.iinfo(np.int64).max:
        raise ValueError(f"Expected counts within int64 range in {path}.")
    integer = np.int32 if values.max(initial=0) <= np.iinfo(np.int32).max else np.int64
    cells_by_genes = coordinate.astype(integer, copy=False).transpose().tocsr()
    if cells_by_genes.nnz != coordinate.nnz:
        raise ValueError(f"Unexpected duplicate matrix coordinates in {path}.")
    cells_by_genes.eliminate_zeros()
    return cells_by_genes


def build_cohort(source, rows):
    original_genes = None
    retained = None
    gene_symbols = None
    matrices = []
    offset = 0
    for donor in DONORS:
        donor_genes = read_strings(source / f"{donor}_genes.tsv.gz")
        barcodes = read_strings(source / f"{donor}_barcodes.tsv.gz")
        if len(set(barcodes)) != len(barcodes):
            raise ValueError(f"Repeated source barcodes for {donor}.")
        annotation_rows = rows[offset:offset + len(barcodes)]
        actual = [(row["donor"], row["cell_barcode"]) for row in annotation_rows]
        expected = [(donor, barcode) for barcode in barcodes]
        if actual != expected:
            raise ValueError(f"GEO barcode order differs from the author annotation order for {donor}.")
        offset += len(barcodes)

        if original_genes is None:
            original_genes = donor_genes
            normalized = [gene.upper() for gene in original_genes]
            frequency = Counter(normalized)
            retained = [index for index, symbol in enumerate(normalized) if frequency[symbol] == 1]
            if not retained:
                raise ValueError("No unambiguous source gene symbols.")
            gene_symbols = [normalized[index] for index in retained]
        elif donor_genes != original_genes:
            raise ValueError(f"GEO gene identifiers or row order differ for {donor}.")

        matrix = read_counts(source / f"{donor}_matrix.mtx.gz", len(donor_genes), len(barcodes))
        matrices.append(matrix[:, retained])

    if offset != len(rows):
        raise ValueError("The author annotation contains cells absent from the source barcode files.")
    return sparse.vstack(matrices, format="csr"), gene_symbols, len(original_genes)


def write_outputs(output, rows, matrix, genes):
    if matrix.shape != (len(rows), len(genes)):
        raise ValueError("Output count axes do not match the cell and gene identifiers.")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gse150724-", dir=output) as work:
        temporary = Path(work)
        sparse.save_npz(temporary / "expression.npz", matrix)
        (temporary / "genes.txt").write_text("\n".join(genes) + "\n", encoding="utf-8")
        with (temporary / "metadata.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        for artifact in ("expression.npz", "genes.txt", "metadata.csv"):
            (temporary / artifact).replace(output / artifact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory of GEO files and author-matched metadata.csv")
    parser.add_argument("output", type=Path, help="Output directory for the standalone expression cohort")
    args = parser.parse_args()
    rows = read_metadata(args.source / "metadata.csv")
    labels = cohort_label_counts(rows)
    validate_published_annotations(rows, labels)
    matrix, genes, source_genes = build_cohort(args.source, rows)
    write_outputs(args.output, rows, matrix, genes)
    print(json.dumps({
        "study": STUDY,
        "shape": matrix.shape,
        "nonzero_counts": matrix.nnz,
        "source_gene_rows": source_genes,
        "ambiguous_gene_rows_excluded": source_genes - len(genes),
        "label_counts_by_donor": labels,
        "endocrine_cells": sum(counts[label] for counts in labels.values() for label in ENDOCRINE_TYPES),
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
