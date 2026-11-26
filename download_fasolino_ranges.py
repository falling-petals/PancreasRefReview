"""Retrieve the immutable Fasolino CELLxGENE H5AD with checked HTTP ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import h5py
import requests
from urllib3.exceptions import HTTPError

from download_gse150724_ranges import MIB, ranges, read_cache, store_cache


URL = "https://datasets.cellxgene.cziscience.com/b984e7ba-cc0f-4fb4-a18d-af7f4aff55a7.h5ad"
SIZE = 818_925_065
ETAG = '"ff0e35a3b8ada28053343b0fcc968aa7-98"'
FILENAME = "fasolino-counts.h5ad"


def fetch(start: int, stop: int) -> bytes:
    expected = f"bytes {start}-{stop - 1}/{SIZE}"
    request = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity", "If-Match": ETAG}
    for attempt in range(4):
        try:
            with requests.get(f"{URL}?fasolino-range={start}-{stop - 1}", headers=request,
                              stream=True, timeout=(12, 40)) as response:
                response.raise_for_status()
                if (response.status_code != 206 or response.headers.get("Content-Range") != expected
                        or response.headers.get("ETag") != ETAG
                        or response.headers.get("Content-Encoding", "identity") != "identity"):
                    raise OSError(f"Source version or range differs: HTTP {response.status_code} "
                                  f"{response.headers.get('Content-Range')}")
                payload = response.raw.read(stop - start + 1)
                if len(payload) != stop - start:
                    raise OSError(f"Expected {stop - start} bytes, got {len(payload)}")
                return payload
        except (OSError, requests.RequestException, HTTPError) as error:
            if attempt == 3:
                raise OSError(f"Could not retrieve {expected}: {error}") from error
            sleep(attempt + 1)
    raise RuntimeError("Unreachable after range retries")


def prefix_matches(path: Path) -> int:
    if not path.exists():
        return 0
    size = path.stat().st_size
    if not 16_384 <= size < SIZE:
        return 0
    probes = (0, (size - 16_384) // 2, size - 16_384)
    with path.open("rb") as stream:
        for offset in probes:
            stream.seek(offset)
            if stream.read(16_384) != fetch(offset, offset + 16_384):
                raise ValueError(f"Saved prefix differs from the source at byte {offset}.")
    if path.stat().st_size != size:
        raise ValueError("The prefix changed during validation.")
    return size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    output = args.directory / FILENAME
    if output.exists():
        raise FileExistsError(output)
    cache = args.directory / "verified-ranges"
    prefix = output.with_suffix(".h5ad.partial")
    start_byte = prefix_matches(prefix)
    segments = list(ranges(SIZE, 8 * MIB, start_byte))
    print(f"Verified prefix: {start_byte} bytes. Queued ranges: {len(segments)}.", flush=True)

    def retrieve(start: int, stop: int) -> Path:
        path = cache / f"{start:09d}-{stop:09d}.chunk"
        if read_cache(path, stop - start) is None:
            store_cache(path, fetch(start, stop))
        return path

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(retrieve, start, stop): (start, stop) for start, stop in segments}
        completed = {}
        for future in as_completed(tasks):
            completed[tasks[future]] = future.result()
            if len(completed) % 4 == 0 or len(completed) == len(tasks):
                print(f"Verified ranges: {len(completed)}/{len(tasks)}.", flush=True)

    with NamedTemporaryFile(dir=args.directory, prefix=FILENAME + ".", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            if start_byte:
                with prefix.open("rb") as saved:
                    remaining = start_byte
                    while remaining:
                        block = saved.read(min(MIB, remaining))
                        if not block:
                            raise ValueError("Saved prefix truncated.")
                        stream.write(block)
                        remaining -= len(block)
            for start, stop in segments:
                payload = read_cache(completed[start, stop], stop - start)
                if payload is None:
                    raise OSError(f"Cached range {start}–{stop} failed its checksum.")
                stream.write(payload)
            stream.close()
            if temporary.stat().st_size != SIZE:
                raise ValueError("Assembled archive size mismatch.")
            with h5py.File(temporary, "r") as atlas:
                if "raw/X" not in atlas or "obs/cell_label" not in atlas:
                    raise ValueError("Expected count and annotation fields unavailable.")
            with temporary.open("rb") as source:
                print(file_digest(source, "sha256").hexdigest(), output, flush=True)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
