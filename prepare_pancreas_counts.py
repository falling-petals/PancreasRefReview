"""Prepare a healthy-donor pancreas benchmark from source count matrices."""

import argparse
from collections import Counter
import gzip
from pathlib import Path
import tarfile

import h5py
import numpy as np
import pandas as pd
from scipy import sparse


BARON_DONORS = ("GSM2230757", "GSM2230758", "GSM2230759")
PANCREAS_TYPES = {"alpha", "beta", "delta", "gamma", "epsilon", "acinar", "ductal", "endothelial"}
LABEL_MAP = {
    "pancreatic a cell": "alpha",
    "type b pancreatic cell": "beta",
    "pancreatic d cell": "delta",
    "pancreatic pp cell": "gamma",
    "pancreatic epsilon cell": "epsilon",
    "pancreatic acinar cell": "acinar",
    "pancreatic ductal cell": "ductal",
    "endothelial cell": "endothelial",
    "pp": "gamma",
    "duct": "ductal",
}


def h5_strings(node):
    if isinstance(node, h5py.Dataset):
        return node.asstr()[:]
    categories = node["categories"].asstr()[:]
    codes = node["codes"][:]
    if np.any(codes < 0):
        raise ValueError(f"Missing categoricals in {node.name}.")
    return categories[codes]


def h5_csr(node):
    if node.attrs["encoding-type"] != "csr_matrix":
        raise ValueError(f"Expected CSR format in {node.name}.")
    return sparse.csr_matrix(
        (node["data"][:], node["indices"][:], node["indptr"][:]),
        shape=tuple(node.attrs["shape"]),
        dtype=np.float32,
    )


def read_muraro(path):
    with h5py.File(path) as atlas:
        x = h5_csr(atlas["raw/X"])
        genes = h5_strings(atlas["raw/var/feature_name"])
        donor = h5_strings(atlas["obs/donor_id"])
        label = h5_strings(atlas["obs/cell_type"])
        disease = h5_strings(atlas["obs/disease"])
    keep = disease == "normal"
    meta = pd.DataFrame({"study": "GSE85241", "donor": donor, "cell_type": label})
    return x[keep], genes, meta[keep]


def read_baron_tar(path):
    matrices = []
    tables = []
    genes = None
    with tarfile.open(path) as archive:
        for donor in BARON_DONORS:
            files = [member for member in archive if Path(member.name).name.startswith(donor)]
            if len(files) != 1 or not files[0].isfile():
                raise ValueError(f"Expected one count file for {donor}.")
            with archive.extractfile(files[0]) as raw, gzip.GzipFile(fileobj=raw) as table:
                frame = pd.read_csv(table)
            matching = np.asarray(frame.columns[3:])
            if genes is not None and not np.array_equal(genes, matching):
                raise ValueError("Baron donors have inconsistent gene columns.")
            genes = matching
            x = sparse.csr_matrix(frame.iloc[:, 3:].to_numpy(dtype=np.float32))
            meta = pd.DataFrame({
                "study": "GSE84133", "donor": donor, "cell_type": frame.iloc[:, 2].astype(str),
            })
            matrices.append(x)
            tables.append(meta)
    return sparse.vstack(matrices, format="csr"), genes, pd.concat(tables, ignore_index=True)


def read_processed(directory):
    matrix = sparse.load_npz(directory / "expression.npz").tocsr()
    genes = (directory / "genes.txt").read_text(encoding="utf-8-sig").splitlines()
    meta = pd.read_csv(directory / "metadata.csv", dtype=str, keep_default_na=False)
    return matrix, np.asarray(genes), meta


def normalize_labels(metadata):
    metadata = metadata.copy()
    metadata["cell_type"] = metadata["cell_type"].str.strip().str.lower().replace(LABEL_MAP)
    return metadata


def align(datasets, output):
    parts = []
    indices = []
    for matrix, genes, metadata in datasets:
        if matrix.shape != (len(metadata), len(genes)):
            raise ValueError("Counts, labels and gene identities do not align.")
        if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
            raise ValueError("Expected finite, nonnegative counts.")
        genes = [str(gene).strip().upper() for gene in genes]
        frequency = Counter(genes)
        indices.append({gene: i for i, gene in enumerate(genes) if gene and frequency[gene] == 1})
        metadata = normalize_labels(metadata)
        keep = metadata["cell_type"].isin(PANCREAS_TYPES).to_numpy()
        print(f'{metadata.iloc[0]["study"]} excluded {int((~keep).sum())} cells outside common labels', flush=True)
        parts.append((matrix[keep], metadata.loc[keep]))

    shared = sorted(set.intersection(*(set(index) for index in indices)))
    if len(shared) < 5000:
        raise ValueError(f"Implausible gene intersection ({len(shared)}); check identifiers.")
    matrices = []
    tables = []
    for (matrix, metadata), index in zip(parts, indices):
        matrix = matrix[:, [index[gene] for gene in shared]]
        nonzero = np.asarray(matrix.sum(axis=1)).ravel() > 0
        matrices.append(matrix[nonzero])
        tables.append(metadata.loc[nonzero])
    matrix = sparse.vstack(matrices, format="csr", dtype=np.float32)
    metadata = pd.concat(tables, ignore_index=True)
    if metadata.groupby("donor")["study"].nunique().max() != 1:
        raise ValueError("A donor identifier appears in more than one study.")
    output.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output / "expression.npz", matrix)
    safe_fields = ["study", "donor", "cell_type"]
    metadata[safe_fields].to_csv(output / "metadata.csv", index=False)
    (output / "genes.txt").write_text("\n".join(shared) + "\n", encoding="utf-8")
    print(metadata.groupby("study").agg(cells=("cell_type", "size"), donors=("donor", "nunique"), types=("cell_type", "nunique")))
    print(f"Shared genes: {len(shared)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    baron = parser.add_mutually_exclusive_group(required=True)
    baron.add_argument("--baron-tar", type=Path)
    baron.add_argument("--baron-dir", type=Path)
    parser.add_argument("--muraro", type=Path, required=True)
    parser.add_argument("--segerstolpe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baron_data = read_baron_tar(args.baron_tar) if args.baron_tar else read_processed(args.baron_dir)
    align([baron_data, read_muraro(args.muraro), read_processed(args.segerstolpe)], args.output)


if __name__ == "__main__":
    main()
