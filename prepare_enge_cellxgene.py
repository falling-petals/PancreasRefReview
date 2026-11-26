"""Export primary normal Enge pancreas cells and verify their GEO provenance."""

import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse


def read_string_column(table: h5py.Group, name: str) -> np.ndarray:
    column = table[name]
    if isinstance(column, h5py.Dataset):
        return column.asstr()[:]
    categories = column["categories"].asstr()[:]
    codes = column["codes"][:]
    if np.any(codes < 0) or np.any(codes >= len(categories)):
        raise ValueError(f"Missing or invalid category in {name}.")
    return categories[codes]


def read_geo_metadata(path: Path) -> dict[str, tuple[str, str, str]]:
    fields = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if not row:
                continue
            if row[0] == "!Sample_geo_accession":
                samples = row[1:]
            if row[0] == "!Sample_characteristics_ch1":
                key = row[1].split(": ", 1)[0]
                fields[key] = [value.split(": ", 1)[1] for value in row[1:]]
            if row[0] == "!series_matrix_table_begin":
                break
    return dict(zip(samples, zip(fields["donor_age"], fields["gender"], fields["inferred_cell_type"], strict=True), strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5ad", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--geo-metadata", type=Path)
    parser.add_argument("--geo-counts", type=Path, nargs="+", default=[])
    args = parser.parse_args()

    with h5py.File(args.h5ad, "r") as source:
        var = source["var"]
        genes = read_string_column(var, "feature_name").tolist()
        obs = source["obs"]
        labels = read_string_column(obs, "inferred_cell_type")
        donors = read_string_column(obs, "donor_id")
        sex = read_string_column(obs, "sex")
        ages = obs["donor_age"][:]
        disease = read_string_column(obs, "disease")
        cells = read_string_column(obs, obs.attrs["_index"])
        samples = [cell.split("_", 1)[0] for cell in cells]
        selected = (disease == "normal") & obs["is_primary_data"][:]
        assay = source["X"]
        if assay.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Expected the CELLxGENE CSR count representation.")
        counts = sparse.csr_matrix(
            (assay["data"][:], assay["indices"][:], assay["indptr"][:]),
            shape=tuple(assay.attrs["shape"]),
        )

    if counts.shape != (len(labels), len(genes)) or len(set(samples)) != len(samples):
        raise ValueError("Expression axes do not align with cell and feature metadata.")
    if len(set(genes)) != len(genes) or any(not symbol for symbol in genes):
        raise ValueError("Expected nonempty unique feature symbols.")
    if not np.isfinite(counts.data).all() or np.any(counts.data < 0) or np.any(counts.data % 1):
        raise ValueError("The expected raw read counts are not nonnegative integers.")
    if not selected.any() or np.any(donors[selected] == "") or np.any(labels[selected] == ""):
        raise ValueError("The selected cells are empty or have incomplete donor or label metadata.")

    if args.geo_metadata:
        geo = read_geo_metadata(args.geo_metadata)
        assert set(samples) == set(geo)
        assert all(geo[sample] == (str(age), gender, label) for sample, age, gender, label in zip(samples, ages, sex, labels, strict=True))
        donor_by_demographics = {}
        for donor, age, gender in zip(donors, ages, sex, strict=True):
            assert donor_by_demographics.setdefault((int(age), gender), donor) == donor
        assert len(donor_by_demographics) == len(set(donors))
        print(f"Verified GEO labels and donor metadata for {len(geo):,} cells.")

    feature_to_column = {gene: index for index, gene in enumerate(genes)}
    sample_to_row = {sample: index for index, sample in enumerate(samples)}
    for path in args.geo_counts:
        sample = path.name.split(".", 1)[0]
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            raw = {symbol: int(value) for symbol, value in csv.reader(handle, delimiter="\t")}
        shared = {gene: count for gene, count in raw.items() if gene in feature_to_column}
        verify = counts[sample_to_row[sample], [feature_to_column[gene] for gene in shared]]
        observed = verify.toarray().ravel()
        expected = np.asarray(list(shared.values()))
        mismatch = observed != expected
        examples = [(symbol, int(observed[i]), int(expected[i])) for i, symbol in enumerate(shared) if mismatch[i]]
        print(f"{sample}: {(~mismatch).sum():,}/{len(shared):,} shared named genes match author counts; mismatches {examples[:12]}.")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    retained = counts[selected]
    sparse.save_npz(output / "expression.npz", retained)
    (output / "genes.txt").write_text("\n".join(genes) + "\n", encoding="utf-8")
    with (output / "metadata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["study", "donor", "cell_type"])
        writer.writerows(("GSE81547", donor, label) for donor, label in zip(donors[selected], labels[selected], strict=True))
    print("Assay shape", retained.shape)
    print("Donors", dict(sorted(Counter(donors[selected]).items())))
    print("Cell labels", dict(sorted(Counter(labels[selected]).items())))


if __name__ == "__main__":
    main()

