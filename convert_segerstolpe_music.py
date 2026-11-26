"""Convert MuSiC's healthy Segerstolpe SingleCellExperiment to pilot inputs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from rdata.parser import RObject, RObjectType, parse_file
from scipy import sparse


def dereference(node: RObject) -> RObject:
    while node.info.type == RObjectType.REF:
        if node.referenced_object is None:
            raise ValueError("Unresolved R object reference.")
        node = node.referenced_object
    return node


def attributes(node: RObject) -> dict[str, RObject]:
    result = {}
    pair = dereference(node).attributes
    while pair is not None and pair.info.type == RObjectType.LIST:
        if pair.tag is None:
            raise ValueError("Unnamed R attribute.")
        key = dereference(pair.tag).value.value.decode("utf-8")
        result[key] = dereference(pair.value[0])
        pair = dereference(pair.value[1])
    return result


def strings(node: RObject) -> list[str]:
    values = dereference(node).value
    if any(not isinstance(value.value, bytes) for value in values):
        raise ValueError("Missing text value in R data.")
    text = [value.value.decode("utf-8") for value in values]
    if any(not value or "\n" in value or "\r" in value for value in text):
        raise ValueError("Empty or multiline identifier in R data.")
    return text


def named_list(node: RObject) -> dict[str, RObject]:
    return dict(zip(strings(attributes(node)["names"]), node.value, strict=True))


def factor_values(node: RObject) -> list[str]:
    node = dereference(node)
    levels = strings(attributes(node)["levels"])
    codes = np.asarray(node.value)
    if (codes < 1).any() or (codes > len(levels)).any():
        raise ValueError("Missing or invalid factor code.")
    return [levels[code - 1] for code in codes]


def convert(rds: Path, output_dir: Path) -> dict:
    slots = attributes(parse_file(rds).object)
    if strings(slots["class"]) != ["SingleCellExperiment"]:
        raise ValueError("Input must be the MuSiC healthy Segerstolpe SingleCellExperiment.")

    assay_list = attributes(attributes(slots["assays"])["data"])["listData"]
    raw_counts = dereference(named_list(assay_list)["counts"])
    assay_attributes = attributes(raw_counts)
    shape = tuple(assay_attributes["dim"].value)
    if shape != (25453, 1097):
        raise ValueError(f"Expected the 25,453-gene, 1,097-cell healthy subset. Got {shape}.")
    genes, cell_ids = [strings(node) for node in assay_attributes["dimnames"].value]

    col_data = attributes(slots["colData"])
    col_fields = named_list(col_data["listData"])
    donors = factor_values(col_fields["SubjectName"])
    cell_types = factor_values(col_fields["cellType"])
    row_ranges = attributes(slots["rowRanges"])
    gene_col = named_list(attributes(row_ranges["elementMetadata"])["listData"])["gene.name"]
    row_names = strings(attributes(row_ranges["partitioning"])["NAMES"])
    if genes != row_names or genes != strings(gene_col):
        raise ValueError("Assay gene names do not match row annotations in order.")
    if cell_ids != strings(col_data["rownames"]):
        raise ValueError("Assay cell IDs do not match metadata row names in order.")
    if len(genes) != shape[0] or len(cell_ids) != shape[1] or len(set(cell_ids)) != shape[1]:
        raise ValueError("Gene/cell identities and expression matrix dimensions disagree.")
    if len(set(donors)) != 6 or len(donors) != shape[1] or len(cell_types) != shape[1]:
        raise ValueError("Expected 1,097 cells with valid donor and type metadata from six donors.")

    values = raw_counts.value
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Assay contains nonfinite or negative values.")
    counts = sparse.csr_matrix(values.reshape(shape, order="F").T)
    output_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output_dir / "matrix.npz", counts)
    (output_dir / "genes.txt").write_text("\n".join(genes) + "\n", encoding="utf-8")
    with (output_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["study", "donor", "cell_type", "cell_id"])
        for donor, cell_type, cell_id in zip(donors, cell_types, cell_ids, strict=True):
            writer.writerow(["E-MTAB-5061", donor, cell_type, cell_id])
    return {
        "output_dir": str(output_dir),
        "cells": counts.shape[0],
        "genes": counts.shape[1],
        "unique_gene_names": len(set(genes)),
        "nonzero_expression_values": counts.nnz,
        "cells_by_donor": dict(sorted(Counter(donors).items())),
        "cells_by_type": dict(sorted(Counter(cell_types).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rds", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.rds, args.out_dir), indent=2))


if __name__ == "__main__":
    main()
