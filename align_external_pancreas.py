"""Align an independent count cohort with the frozen development data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from prepare_pancreas_counts import LABEL_MAP, PANCREAS_TYPES


def load_cohort(directory):
    genes = (directory / "genes.txt").read_text(encoding="utf-8-sig").splitlines()
    genes = pd.Index([gene.strip().upper() for gene in genes])
    matrix = sparse.load_npz(directory / "expression.npz").tocsr()
    metadata = pd.read_csv(directory / "metadata.csv", dtype=str, keep_default_na=False)
    if matrix.shape != (len(metadata), len(genes)) or not genes.is_unique:
        raise ValueError(f"Counts and metadata do not align or genes are duplicated in {directory}.")
    return genes, matrix, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref_genes, reference, ref_meta = load_cohort(args.reference)
    query_genes, query, query_meta = load_cohort(args.external)
    shared = ref_genes.intersection(query_genes, sort=False)
    if len(shared) < 5000:
        raise ValueError(f"Too few common gene symbols ({len(shared)}).")
    if set(ref_meta.study) & set(query_meta.study) or set(ref_meta.donor) & set(query_meta.donor):
        raise ValueError("The external dataset must have independent study and donor identifiers.")
    reference = reference[:, ref_genes.get_indexer(shared)]
    query = query[:, query_genes.get_indexer(shared)]

    query_meta["cell_type"] = (
        query_meta["cell_type"].str.strip().str.lower()
        .replace({"gamma/pp": "gamma", **LABEL_MAP})
    )
    include = query_meta["cell_type"].isin(PANCREAS_TYPES).to_numpy(copy=True)
    include &= np.asarray(query.sum(axis=1)).ravel() > 0
    ref_nonzero = np.asarray(reference.sum(axis=1)).ravel() > 0
    if not ref_nonzero.all():
        raise ValueError("Gene alignment created an empty reference library.")
    metadata = pd.concat([ref_meta, query_meta[include]], ignore_index=True)
    matrix = sparse.vstack([reference, query[include]], format="csr", dtype=np.float32)
    args.output.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(args.output / "expression.npz", matrix)
    metadata.to_csv(args.output / "metadata.csv", index=False)
    (args.output / "genes.txt").write_text("\n".join(shared) + "\n", encoding="utf-8")
    n_query = int(include.sum())
    print(f"Shared genes={len(shared)}, reference cells={len(ref_meta)}, query cells={n_query}, "
          f"query cells excluded={len(query_meta)-n_query}")
    print(query_meta.loc[include].groupby("cell_type").size().to_string())


if __name__ == "__main__":
    main()

