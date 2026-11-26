#!/usr/bin/env python3
"""Extract the fixed non-diabetic Bandesh sample via CELLxGENE HTTP byte ranges."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from bandesh_range import RangeReader, SIZE, URL

import h5py
import numpy as np
import requests
from scipy import sparse


CELL_TYPES = {
    "acinar cell": "acinar",
    "endothelial cell": "endothelial",
    "leukocyte": "immune",
    "mast cell": "mast",
    "pancreatic A cell": "alpha",
    "pancreatic D cell": "delta",
    "pancreatic PP cell": "gamma",
    "pancreatic acinar cell": "acinar",
    "pancreatic ductal cell": "ductal",
    "pancreatic epsilon cell": "epsilon",
    "pancreatic stellate cell": "stellate",
    "Schwann cell": "schwann",
    "type B pancreatic cell": "beta",
    "type A enteroendocrine cell": "alpha",
    "type D enteroendocrine cell": "delta",
}

EXPECTED_LABELS = {
    "acinar": 553, "alpha": 2928, "beta": 4418, "delta": 543, "ductal": 923,
    "endothelial": 187, "epsilon": 10, "gamma": 150, "immune": 59, "mast": 13,
    "schwann": 8, "stellate": 408,
}
SEED = 20261125
ETAG = '"a3a9af4e133b406a0f712c72db20493d-699"'
STUDY = "GSE221156"


@dataclass(frozen=True)
class Chunk:
    logical_start: int
    byte_start: int
    byte_size: int

    @property
    def byte_end(self):
        return self.byte_start + self.byte_size


def read_obs_field(field):
    if isinstance(field, h5py.Dataset):
        return field[:]
    categories = field["categories"].asstr()[:]
    codes = field["codes"][:]
    if np.any(codes < 0) or np.any(codes >= len(categories)):
        raise ValueError(f"Unknown category in {field.name}")
    return categories[codes]


def select_observations(file):
    obs = file["obs"]
    donors = read_obs_field(obs["donor_id"])
    types = read_obs_field(obs["cell_type"])
    is_normal = read_obs_field(obs["disease"]) == "normal"
    primary = read_obs_field(obs["is_primary_data"])
    eligible = np.flatnonzero(is_normal & primary)
    selected_donors, donor_sizes = np.unique(donors[eligible], return_counts=True)
    if len(eligible) != 88_521 or len(selected_donors) != 17 or donor_sizes.min() < 600:
        raise ValueError("Pinned H5AD does not match the frozen cohort size")
    rng = np.random.default_rng(SEED)
    rows = np.sort(np.concatenate([
        rng.choice(eligible[donors[eligible] == donor], size=600, replace=False)
        for donor in selected_donors
    ]))
    labels = [CELL_TYPES[label] for label in types[rows]]
    if Counter(labels) != EXPECTED_LABELS:
        raise ValueError("Selected labels differ from the archived Census extraction log")
    return rows, donors[rows], labels


def select_columns(file, reference):
    names = file["raw/var/feature_name"]
    symbols = read_obs_field(names) if isinstance(names, h5py.Group) else names.asstr()[:]
    counts = Counter(symbols)
    unique = {symbol: index for index, symbol in enumerate(symbols) if counts[symbol] == 1}
    genes = [symbol for symbol in reference if symbol in unique]
    return np.array([unique[symbol] for symbol in genes]), genes


def chunk_stride(dataset):
    stride = dataset.chunks[0]
    properties = dataset.id.get_create_plist()
    if (dataset.ndim != 1 or stride < 1 or properties.get_nfilters() != 1
            or properties.get_filter(0)[0] != h5py.h5z.FILTER_DEFLATE):
        raise ValueError(f"Unsupported storage encoding: {dataset.name}")
    return stride


def make_chunks(dataset, positions):
    stride = chunk_stride(dataset)
    chunk_starts = np.unique(positions // stride) * stride
    chunks = []
    for logical_start in chunk_starts:
        info = dataset.id.get_chunk_info_by_coord((int(logical_start),))
        if info.byte_offset is None or info.size <= 0 or info.filter_mask != 0:
            raise ValueError(f"Unexpected chunk encoding at {dataset.name}[{logical_start}]")
        chunks.append(Chunk(int(logical_start), info.byte_offset, info.size))
    return stride, chunks


def coalesce(chunks, max_gap=96 * 1024, max_span=4 * 1024 * 1024):
    sorted_chunks = sorted(chunks, key=lambda chunk: chunk.byte_start)
    batches = [[sorted_chunks[0]]]
    for chunk in sorted_chunks[1:]:
        current = batches[-1]
        if (chunk.byte_start - current[-1].byte_end <= max_gap
                and chunk.byte_end - current[0].byte_start <= max_span):
            current.append(chunk)
        else:
            batches.append([chunk])
    return batches


def fetch_range(session, start, end):
    expected = f"bytes {start}-{end-1}/{SIZE}"
    last_error = None
    for attempt in range(4):
        try:
            headers = {"Range": f"bytes={start}-{end-1}"}
            with session.get(URL, headers=headers, timeout=(12, 100), stream=True) as response:
                if response.status_code != 206:
                    response.raise_for_status()
                    raise IOError(f"Expected partial response, got {response.status_code}")
                if response.headers.get("Content-Range") != expected or response.headers.get("ETag") != ETAG:
                    raise IOError("Archive version or byte range changed")
                payload = response.content
            if len(payload) != end - start:
                raise IOError("Range response was truncated")
            return payload
        except (requests.RequestException, IOError) as error:
            last_error = error
            time.sleep(0.5 * (2 ** attempt))
    raise IOError(f"Could not retrieve {expected}") from last_error


def fetch_cached_range(session, start, end, cache_dir):
    if cache_dir is None:
        return fetch_range(session, start, end)

    cached = cache_dir / f"{start}-{end}.bin"
    digest_size = hashlib.sha256().digest_size
    try:
        stored = cached.read_bytes()
    except FileNotFoundError:
        pass
    else:
        digest, data = stored[:digest_size], stored[digest_size:]
        if len(data) == end - start and hashlib.sha256(data).digest() == digest:
            return data

    data = fetch_range(session, start, end)
    with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(hashlib.sha256(data).digest())
            output.write(data)
        except BaseException:
            output.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(cached)
    finally:
        temporary.unlink(missing_ok=True)
    return data


def read_sparse_field(dataset, positions, workers, plan_only, prepared=None, cache_dir=None):
    dtype = dataset.dtype
    stride, chunks = prepared if prepared is not None else make_chunks(dataset, positions)
    batches = coalesce(chunks)
    requested = sum(batch[-1].byte_end - batch[0].byte_start for batch in batches)
    used = sum(chunk.byte_size for chunk in chunks)
    print(json.dumps({"field": dataset.name, "chunks": len(chunks), "requests": len(batches),
                      "compressed_bytes": used, "requested_bytes": requested}), flush=True)
    if plan_only:
        return None
    result = np.empty(len(positions), dtype=dtype)
    local = threading.local()

    def read_batch(batch):
        if not hasattr(local, "session"):
            local.session = requests.Session()
        first_byte = batch[0].byte_start
        payload = fetch_cached_range(local.session, first_byte, batch[-1].byte_end, cache_dir)
        for chunk in batch:
            start = chunk.byte_start - first_byte
            data = np.frombuffer(zlib.decompress(payload[start:start + chunk.byte_size]), dtype=dtype)
            pos_start = np.searchsorted(positions, chunk.logical_start)
            pos_end = np.searchsorted(positions, chunk.logical_start + stride)
            result[pos_start:pos_end] = data[positions[pos_start:pos_end] - chunk.logical_start]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for completed, _ in enumerate(pool.map(read_batch, batches), start=1):
            if completed % 32 == 0 or completed == len(batches):
                print(f"{dataset.name}: {completed}/{len(batches)} byte ranges", flush=True)
    return result


def prepare_plans(raw, positions, args, sample_hash):
    fields = ("data", "indices")
    if args.use_plan is not None:
        record = json.loads(args.use_plan.read_text(encoding="utf-8"))
        if record.get("asset_url") != URL or record.get("asset_etag") != ETAG:
            raise ValueError("Saved byte plan is for a different asset")
        if record.get("sample_rows_sha256") != sample_hash:
            raise ValueError("Saved byte plan is for a different cell selection")
        plans = {}
        for field in fields:
            stride = chunk_stride(raw[field])
            saved = record["fields"][field]
            if saved["stride"] != stride:
                raise ValueError(f"Saved stride differs for {field}")
            chunks = [Chunk(*entry) for entry in saved["chunks"]]
            expected = np.unique(positions // stride) * stride
            if (not np.array_equal([chunk.logical_start for chunk in chunks], expected)
                    or any(chunk.byte_start <= 0 or chunk.byte_size <= 0 or chunk.byte_end > SIZE for chunk in chunks)):
                raise ValueError(f"Saved byte plan does not match requested {field} chunks")
            physical = sorted(chunks, key=lambda chunk: chunk.byte_start)
            if any(left.byte_end > right.byte_start for left, right in zip(physical, physical[1:])):
                raise ValueError(f"Saved byte ranges overlap for {field}")
            plans[field] = stride, chunks
    else:
        plans = {}
        for field in fields:
            dataset = raw[field]
            if args.fast_tree:
                from bandesh_h5ad_tree import tree_chunks

                plans[field] = tree_chunks(dataset.name, chunk_stride(dataset), positions, args.metadata_workers)
            else:
                plans[field] = make_chunks(dataset, positions)

    if args.plan_json is not None:
        record = {"asset_url": URL, "asset_etag": ETAG, "sample_rows_sha256": sample_hash, "fields": {}}
        for field, (stride, chunks) in plans.items():
            batches = coalesce(chunks)
            record["fields"][field] = {
                "stride": stride,
                "compressed_bytes": sum(chunk.byte_size for chunk in chunks),
                "requested_bytes": sum(batch[-1].byte_end - batch[0].byte_start for batch in batches),
                "requests": len(batches),
                "chunks": [[chunk.logical_start, chunk.byte_start, chunk.byte_size] for chunk in chunks],
            }
        args.plan_json.parent.mkdir(parents=True, exist_ok=True)
        temporary_plan = args.plan_json.with_suffix(args.plan_json.suffix + ".partial")
        temporary_plan.write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8")
        temporary_plan.replace(args.plan_json)
        print(json.dumps({"byte_plan": str(args.plan_json), "sample_rows_sha256": sample_hash}), flush=True)
    return plans


def export(args):
    reference = args.reference_genes.read_text(encoding="utf-8-sig").splitlines()
    if not reference or len(reference) != len(set(reference)):
        raise ValueError("Expected a nonempty unique reference symbol list")
    with RangeReader(block_size=512 * 1024) as source, h5py.File(source, "r") as file:
        rows, donors, labels = select_observations(file)
        columns, genes = select_columns(file, reference)
        sample_hash = hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()
        print(json.dumps({"selected_cells": len(rows), "selected_genes": len(genes),
                          "selected_labels": dict(Counter(labels)), "seed": SEED,
                          "sample_rows_sha256": sample_hash}), flush=True)
        if len(genes) != 13963:
            raise ValueError("Shared gene count differs from the frozen Census extraction log")
        if args.metadata_only:
            return
        raw = file["raw/X"]
        if raw.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Expected raw expression in CSR format")
        indptr = raw["indptr"][:]
        starts = indptr[rows]
        stops = indptr[rows + 1]
        if np.any(stops <= starts):
            raise ValueError("Selected rows include cells with empty count vectors")
        positions = np.concatenate([np.arange(start, stop, dtype=np.int64) for start, stop in zip(starts, stops, strict=True)])
        shape = len(rows), int(raw.attrs["shape"][1])
        plans = (
            prepare_plans(raw, positions, args, sample_hash)
            if args.fast_tree or args.plan_json is not None or args.use_plan is not None
            else {}
        )
        cache_dir = None
        if args.range_cache is not None and not args.plan_only:
            asset_key = hashlib.sha256(f"{URL}\n{ETAG}".encode()).hexdigest()
            cache_dir = args.range_cache / asset_key
            cache_dir.mkdir(parents=True, exist_ok=True)
        data = read_sparse_field(
            raw["data"], positions, args.workers, args.plan_only, plans.get("data"), cache_dir,
        )
        indices = read_sparse_field(
            raw["indices"], positions, args.workers, args.plan_only, plans.get("indices"), cache_dir,
        )
    if args.plan_only:
        return
    if not np.all(np.isfinite(data)) or np.any(data < 0) or np.any(data % 1):
        raise ValueError("Raw expression is not finite nonnegative integer-valued counts")
    if np.any(indices < 0) or np.any(indices >= shape[1]):
        raise ValueError("Raw expression includes out-of-range feature indices")
    ptr = np.concatenate(([0], np.cumsum(stops - starts)))
    matrix = sparse.csr_matrix((data, indices, ptr), shape=shape)[:, columns]
    matrix.eliminate_zeros()
    matrix.sort_indices()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_files = ("expression.npz", "genes.txt", "metadata.csv", "sample_rows.txt")
    staging = args.output_dir / ".staging"
    staging.mkdir(exist_ok=True)
    sparse.save_npz(staging / "expression.npz", matrix)
    (staging / "genes.txt").write_text("\n".join(genes) + "\n", encoding="utf-8")
    np.savetxt(staging / "sample_rows.txt", rows, fmt="%d")
    with (staging / "metadata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["study", "donor", "cell_type"])
        writer.writerows((STUDY, donor, label) for donor, label in zip(donors, labels, strict=True))
    for name in output_files:
        (staging / name).replace(args.output_dir / name)
    staging.rmdir()
    print(json.dumps({"matrix_shape": matrix.shape, "retained_nonzero_counts": matrix.nnz,
                      "asset_url": URL, "asset_etag": ETAG}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_genes", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--metadata-workers", type=int, default=24)
    metadata = parser.add_mutually_exclusive_group()
    metadata.add_argument("--fast-tree", action="store_true", help="Read exact metadata ranges of the pinned asset in parallel")
    metadata.add_argument("--use-plan", type=Path, help="Reuse verified byte ranges from a previous run")
    parser.add_argument("--plan-json", type=Path, help="Write a reusable plan before transferring expression chunks")
    parser.add_argument("--range-cache", type=Path, help="Retain verified expression byte ranges for interrupted transfers")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--metadata-only", action="store_true")
    flags.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.metadata_workers < 1:
        parser.error("Worker counts must be positive")
    export(args)


if __name__ == "__main__":
    main()

