"""Match the authors' GSE150724 cell annotations to GEO matrix column order."""

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import rdata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()

    annotations = rdata.read_rds(args.source / "author-annotations.rds")["vangurp"]
    barcodes = []
    donors = []
    for ordinal in range(1, 4):
        donor = f"GSE150724_Donor{ordinal}"
        path = args.source / f"{donor}_barcodes.tsv.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            identifiers = stream.read().splitlines()
        barcodes.extend(identifiers)
        donors.extend([donor] * len(identifiers))

    positions = annotations["cell"].astype(str).astype(int).to_numpy() - 1
    cell_count = len(barcodes)
    if cell_count != 15487 or len(set(barcodes)) != cell_count:
        raise ValueError("Unexpected number of distinct GEO barcodes")
    if not np.array_equal(np.sort(positions), np.arange(cell_count)):
        raise ValueError("Author cell indices do not cover the concatenated matrices")
    raw_prefix = np.array([barcode.split("_", 1)[0] for barcode in barcodes])
    author_prefix = annotations["cid"].astype(str).str.split("_", n=1).str[0].to_numpy()
    if not np.array_equal(raw_prefix[positions], author_prefix):
        raise ValueError("Author cell barcodes differ from the indexed GEO barcodes")

    labels = np.empty(cell_count, dtype=object)
    labels[positions] = annotations["celltype"].astype(str).str.lower().to_numpy()
    metadata = pd.DataFrame({
        "study": "GSE150724",
        "donor": donors,
        "cell_type": labels,
        "cell_barcode": barcodes,
    })
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(args.output_csv, index=False, lineterminator="\n")
    print(metadata.groupby(["donor", "cell_type"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
