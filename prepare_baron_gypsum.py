"""Export the healthy donor subset of the official Baron human pancreas dataset."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse


def write_export(
    counts: sparse.spmatrix,
    genes: list[str],
    donors: list[str],
    labels: list[str],
    output_dir: Path,
) -> None:
    if counts.shape != (len(genes), len(donors)) or len(donors) != len(labels):
        raise ValueError("Assay, gene names and cell metadata have inconsistent dimensions.")
    if any(not gene or "\n" in gene or "\r" in gene for gene in genes):
        raise ValueError("Gene names must be nonempty symbols without line breaks.")
    aliases = {
        "GSM2230757": "human1",
        "GSM2230758": "human2",
        "GSM2230759": "human3",
        "GSM2230760": "human4",
    }
    donors = [aliases.get(donor, donor) for donor in donors]
    if set(donors) != {"human1", "human2", "human3", "human4"}:
        raise ValueError(f"Unexpected donor IDs: {sorted(set(donors))}")
    if any(not label for label in labels):
        raise ValueError("Cell type labels must be nonempty.")

    retained = np.fromiter((donor != "human4" for donor in donors), dtype=bool)
    matrix = sparse.csr_matrix(counts.transpose())[retained]
    output_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output_dir / "expression.npz", matrix)
    (output_dir / "genes.txt").write_text("\n".join(genes) + "\n", encoding="utf-8")
    with (output_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["study", "donor", "cell_type"])
        writer.writerows(
            ("GSE84133", donor, label)
            for donor, label, include in zip(donors, labels, retained)
            if include
        )

    donor_counts = Counter(donor for donor, include in zip(donors, retained) if include)
    print(f"Wrote {matrix.shape[0]:,} cells × {matrix.shape[1]:,} genes to {output_dir}")
    print(dict(sorted(donor_counts.items())))


def read_native(
    matrix_file: Path,
    row_file: Path,
    column_file: Path,
) -> tuple[sparse.spmatrix, list[str], list[str], list[str]]:
    import h5py

    with h5py.File(matrix_file, "r") as handle:
        assay = handle["compressed_sparse_matrix"]
        layout = assay.attrs["layout"]
        if isinstance(layout, bytes):
            layout = layout.decode("ascii")
        matrix_type = {"CSC": sparse.csc_matrix, "CSR": sparse.csr_matrix}[layout]
        counts = matrix_type(
            (assay["data"][:], assay["indices"][:], assay["indptr"][:]),
            shape=tuple(assay["shape"][:]),
        )

    with h5py.File(row_file, "r") as handle:
        genes = handle["data_frame/row_names"].asstr(encoding="utf-8")[:].tolist()

    with h5py.File(column_file, "r") as handle:
        frame = handle["data_frame"]
        names = frame["column_names"].asstr(encoding="utf-8")[:].tolist()
        columns = []
        for name in ("donor", "label"):
            item = frame["data"][str(names.index(name))]
            if isinstance(item, h5py.Dataset):
                columns.append(item.asstr(encoding="utf-8")[:].tolist())
            else:
                levels = item["levels"].asstr(encoding="utf-8")[:]
                codes = item["codes"][:]
                if np.any(codes >= len(levels)) or np.any(codes < 0):
                    raise ValueError(f"Missing or invalid values in the {name} factor.")
                columns.append(levels[codes].tolist())
    donors, labels = columns
    return counts, genes, donors, labels

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--matrix-file", type=Path)
    parser.add_argument("--row-file", type=Path)
    parser.add_argument("--column-file", type=Path)
    args = parser.parse_args()

    native_files = (args.matrix_file, args.row_file, args.column_file)
    if any(path is not None for path in native_files):
        if any(path is None for path in native_files):
            parser.error("--matrix-file, --row-file, and --column-file are required together")
        write_export(*read_native(*native_files), args.output_dir)
        return


    from scrnaseq import fetch_dataset

    cache_option = {"cache_dir": str(args.cache_dir)} if args.cache_dir else {}
    experiment = fetch_dataset(
        "baron-pancreas-2016",
        "2023-12-14",
        path="human",
        realize_assays=True,
        **cache_option,
    )
    cell_data = experiment.column_data
    write_export(
        experiment.assay("counts"),
        list(experiment.row_names),
        list(cell_data.get_column("donor")),
        list(cell_data.get_column("label")),
        args.output_dir,
    )


if __name__ == "__main__":
    main()


