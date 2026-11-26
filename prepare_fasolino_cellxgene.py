"""Export adult Fasolino control islets with the original cell annotations."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import zlib

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from bandesh_range import RangeReader
from download_fasolino_ranges import ETAG, SIZE, URL, fetch
from download_gse150724_ranges import MIB, read_cache, store_cache
from prepare_bandesh_h5ad import coalesce, make_chunks
from prepare_pancreas_counts import PANCREAS_TYPES, h5_csr, h5_strings


AUTHOR_LABELS = {
    "acinar": "acinar",
    "acinar_minor_mhcclassII": "acinar",
    "alpha": "alpha",
    "beta_major": "beta",
    "beta_minor": "beta",
    "delta": "delta",
    "duct_major": "ductal",
    "endothelial": "endothelial",
    "epsilon": "epsilon",
    "pp": "gamma",
}
EXCLUDED_LABELS = {"hybrid", "duct_acinar_related", "stellates", "immune_stellates"}


def adult(stage: str) -> bool:
    if stage.casefold() == "human adult stage":
        return True
    age = re.fullmatch(r"(\d+)-year-old (?:human )?stage", stage.casefold())
    if age:
        return int(age.group(1)) >= 18
    if re.fullmatch(r"\d+-(?:month|week|day)-old (?:human )?stage", stage.casefold()):
        return False
    raise ValueError(f"Unexpected age category for a control donor: {stage!r}.")


def select_cells(atlas: h5py.File) -> tuple[np.ndarray, pd.DataFrame]:
    obs = atlas["obs"]
    author_labels = h5_strings(obs["cell_label"])
    donors = h5_strings(obs["donor_id"])
    states = np.char.lower(h5_strings(obs["disease_state"]).astype(str))
    disease = h5_strings(obs["disease"])
    stage = h5_strings(obs["development_stage"])
    cell_ids = h5_strings(obs[obs.attrs["_index"]])
    is_primary = obs["is_primary_data"][:]
    valid = np.logical_and(states == "control", is_primary)
    if not valid.any() or set(disease[valid]) != {"normal"} or len(set(cell_ids)) != len(cell_ids):
        raise ValueError("Fasolino controls or unique source cell IDs could not be verified.")
    distinct = set(zip(donors[valid], stage[valid]))
    if len(distinct) != len(set(donors[valid])) or "" in set(donors[valid]):
        raise ValueError("Expected one known development stage per control donor.")
    adults = {donor for donor, age in distinct if adult(age)}
    selected = valid & np.isin(donors, sorted(adults))
    unrecognized = set(author_labels[selected]) - AUTHOR_LABELS.keys() - EXCLUDED_LABELS
    if unrecognized:
        raise ValueError(f"Unexpected Fasolino author labels: {sorted(unrecognized)}.")
    labels = pd.Series(author_labels).map(AUTHOR_LABELS)
    benchmark_label = labels.isin(PANCREAS_TYPES).to_numpy()
    keep = np.flatnonzero(selected & benchmark_label)
    metadata = pd.DataFrame({
        "study": "GSE148073",
        "donor": donors[keep],
        "cell_type": labels.iloc[keep].to_numpy(),
        "cell_barcode": cell_ids[keep],
    })
    if metadata.loc[metadata.cell_type.eq("epsilon"), "donor"].nunique() < 2:
        raise ValueError("Fewer than two eligible donors carry a source epsilon label.")
    print(f"Primary author controls: {valid.sum()} cells, {len(distinct)} donors")
    print(f"Adult primary controls: {selected.sum()} cells, {len(adults)} donors")
    print("Excluded label counts:", dict(sorted(Counter(author_labels[selected & ~benchmark_label]).items())))
    return keep, metadata


def range_field(dataset, positions, cache, workers, pool):
    stride, chunks = make_chunks(dataset, positions)
    batches = coalesce(chunks, max_gap=32 * 1024, max_span=MIB)
    dtype = dataset.dtype
    result = np.empty(len(positions), dtype=dtype)
    planned_bytes = sum(batch[-1].byte_end - batch[0].byte_start for batch in batches)
    print(f"{dataset.name}: {len(batches)} ranges, {planned_bytes} bytes.", flush=True)

    def extract(batch):
        start, stop = batch[0].byte_start, batch[-1].byte_end
        cached = cache / f"{start}-{stop}.chunk"
        payload = read_cache(cached, stop - start)
        if payload is None:
            payload = fetch(start, stop)
            store_cache(cached, payload)
        for chunk in batch:
            offset = chunk.byte_start - start
            decoded = np.frombuffer(zlib.decompress(payload[offset:offset + chunk.byte_size]), dtype=dtype)
            left = np.searchsorted(positions, chunk.logical_start)
            right = np.searchsorted(positions, chunk.logical_start + stride)
            result[left:right] = decoded[positions[left:right] - chunk.logical_start]
        return {"start": start, "stop": stop, "sha256": sha256(payload).hexdigest()}

    pending = [pool.submit(extract, batch) for batch in batches]
    records = []
    for done in as_completed(pending):
        records.append(done.result())
        if len(records) % (workers * 2) == 0 or len(records) == len(batches):
            print(f"{dataset.name}: {len(records)}/{len(batches)} checked ranges.", flush=True)
    return result, sorted(records, key=lambda row: row["start"])


def fetch_row_counts(raw, rows, cache, workers):
    if raw.attrs["encoding-type"] != "csr_matrix":
        raise ValueError("Expected a CSR UMI count matrix.")
    ptr = raw["indptr"][:]
    starts, stops = ptr[rows], ptr[rows + 1]
    if np.any(stops <= starts):
        raise ValueError("The source contains selected rows without a count.")
    positions = np.concatenate([np.arange(i, j) for i, j in zip(starts, stops, strict=True)])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        values, data_ranges = range_field(raw["data"], positions, cache, workers, pool)
        indices, index_ranges = range_field(raw["indices"], positions, cache, workers, pool)
    row_ptr = np.concatenate(([0], np.cumsum(stops - starts)))
    shape = len(rows), int(raw.attrs["shape"][1])
    matrix = sparse.csr_matrix((values.astype(np.float32, copy=False), indices, row_ptr), shape=shape)
    return matrix, {"data": data_ranges, "indices": index_ranges}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5ad", help="Path to a complete file, or 'range' to extract the pinned asset.")
    parser.add_argument("reference_genes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    ranged = args.h5ad == "range"
    if ranged and not args.cache:
        parser.error("--cache is required for byte-range extraction.")
    asset = RangeReader(url=URL, size=SIZE, block_size=MIB) if ranged else args.h5ad
    if ranged:
        asset.session.headers.update({"If-Match": ETAG, "Accept-Encoding": "identity"})
    with h5py.File(asset, "r") as atlas:
        rows, metadata = select_cells(atlas)
        symbols = [gene.strip().upper() for gene in h5_strings(atlas["raw/var/feature_name"])]
        obs = atlas["obs"]
        raw = atlas["raw/X"]
        if tuple(raw.attrs["shape"]) != (len(obs[obs.attrs["_index"]]), len(symbols)):
            raise ValueError("Raw counts and source label axes do not align.")
        occurrences = Counter(symbols)
        unique = {symbol: index for index, symbol in enumerate(symbols) if occurrences[symbol] == 1}
        reference = args.reference_genes.read_text(encoding="utf-8").splitlines()
        shared = [symbol for symbol in reference if symbol in unique]
        if len(shared) < 5000 or len(set(shared)) != len(shared):
            raise ValueError("Invalid gene intersection with the development input.")
        if ranged:
            cache = args.cache / sha256(f"{URL}\n{ETAG}".encode()).hexdigest()
            cache.mkdir(parents=True, exist_ok=True)
            counts, ledger = fetch_row_counts(raw, rows, cache, args.workers)
        else:
            counts = h5_csr(raw)[rows]
        counts.check_format(full_check=True)
        if not np.isfinite(counts.data).all() or np.any(counts.data < 0) or np.any(counts.data % 1):
            raise ValueError("The expected raw count layer must contain nonnegative integers.")
        counts = counts[:, [unique[symbol] for symbol in shared]]
    if ranged:
        asset.close()
    args.output.mkdir(parents=True, exist_ok=False)
    sparse.save_npz(args.output / "expression.npz", counts)
    (args.output / "genes.txt").write_text("\n".join(shared) + "\n", encoding="utf-8")
    metadata.to_csv(args.output / "metadata.csv", index=False)
    if ranged:
        provenance = {"url": URL, "etag": ETAG, "source_size": SIZE,
                      "row_selection_sha256": sha256(rows.astype("<i8").tobytes()).hexdigest(),
                      "checked_ranges": ledger}
        (args.output / "source-ranges.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print("Retained shape:", counts.shape)
    print(metadata.groupby(["donor", "cell_type"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
