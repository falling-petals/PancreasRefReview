"""Download the three pinned GSE150724 matrix files with resumable HTTP ranges."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import requests
from urllib3.exceptions import HTTPError


BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE150nnn/GSE150724/suppl/"
MIB = 1024 * 1024
PROBE_BYTES = 16 * 1024


@dataclass(frozen=True)
class Matrix:
    donor: int
    size: int
    modified: str
    dimensions: tuple[int, int, int]

    @property
    def filename(self):
        return f"GSE150724_Donor{self.donor}_matrix.mtx.gz"


MATRICES = (
    Matrix(1, 76_868_159, "Sun, 17 May 2020 20:20:14 GMT", (33_538, 7_788, 25_010_961)),
    Matrix(2, 59_113_650, "Sun, 17 May 2020 20:20:28 GMT", (33_538, 6_764, 19_088_016)),
    Matrix(3, 11_745_545, "Sun, 17 May 2020 20:20:31 GMT", (33_538, 935, 3_807_701)),
)


@dataclass(frozen=True)
class Prefix:
    path: Path
    size: int
    modified_ns: int

    def verify_unchanged(self):
        state = self.path.stat()
        if (state.st_size, state.st_mtime_ns) != (self.size, self.modified_ns):
            raise ValueError(f"The saved prefix changed during the download: {self.path}")


def fetch_bytes(session, matrix, start, stop, attempts):
    expected = f"bytes {start}-{stop - 1}/{matrix.size}"
    headers = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
    for attempt in range(attempts):
        try:
            with session.get(BASE + matrix.filename, headers=headers, stream=True, timeout=(10, 25)) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError(f"Expected HTTP 206 {expected}, got {response.status_code} "
                                  f"{response.headers.get('Content-Range')}")
                if response.headers.get("Last-Modified") != matrix.modified:
                    raise OSError("Archive Last-Modified differs from the pinned version")
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise OSError("Range response is not identity encoded")
                payload = response.raw.read(stop - start + 1)
                if len(payload) != stop - start:
                    raise OSError(f"Expected {stop - start} bytes, received {len(payload)}")
                return payload
        except (OSError, requests.RequestException, HTTPError) as error:
            if attempt + 1 == attempts:
                raise OSError(f"{matrix.filename} range {start}-{stop - 1} after {attempts} attempts: {error}") from error
            time.sleep(min(2 ** attempt, 8))
    raise AssertionError("Range retry count must be positive")


def verify_prefix(path, matrix, attempts):
    if not path.is_file():
        return None
    state = path.stat()
    if state.st_size < PROBE_BYTES or state.st_size > matrix.size:
        print(f"{matrix.filename}: saved prefix length is outside the usable range", flush=True)
        return None
    prefix = Prefix(path, state.st_size, state.st_mtime_ns)
    boundary = prefix.size - PROBE_BYTES
    offsets = sorted({0, boundary // 2, boundary})
    try:
        with requests.Session() as session, path.open("rb") as stream:
            for offset in offsets:
                stream.seek(offset)
                local = stream.read(PROBE_BYTES)
                remote = fetch_bytes(session, matrix, offset, offset + PROBE_BYTES, attempts)
                if local != remote:
                    raise ValueError(f"Saved prefix does not match the archive at byte {offset}")
        prefix.verify_unchanged()
    except (OSError, ValueError) as error:
        print(f"{matrix.filename}: prefix skipped ({error})", flush=True)
        return None
    print(f"{matrix.filename}: verified saved prefix of {prefix.size} bytes "
          f"at {len(offsets)} source positions", flush=True)
    return prefix


def validate_matrix(path, matrix):
    if path.stat().st_size != matrix.size:
        raise ValueError(f"{path.name}: expected {matrix.size} compressed bytes")
    with gzip.open(path, "rb") as stream:
        fields = stream.readline().split()
        if (len(fields) != 5 or fields[:3] != [b"%%MatrixMarket", b"matrix", b"coordinate"]
                or fields[3] not in (b"integer", b"real") or fields[4] != b"general"):
            raise ValueError(f"{path.name}: invalid MatrixMarket count header")
        row = stream.readline()
        while row.startswith(b"%"):
            row = stream.readline()
        if tuple(map(int, row.split())) != matrix.dimensions:
            raise ValueError(f"{path.name}: MatrixMarket dimensions differ from the pinned source")
        while stream.read(MIB):
            pass
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(MIB), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_file(source, matrix, start, stop):
    directory = source / ".gse150724-ranges" / f"{matrix.filename}-{matrix.size}"
    return directory / f"{start:09}-{stop:09}.chunk"


def read_cache(path, count):
    try:
        if path.stat().st_size != 32 + count:
            return None
        content = path.read_bytes()
    except FileNotFoundError:
        return None
    payload = content[32:]
    if len(payload) != count or hashlib.sha256(payload).digest() != content[:32]:
        return None
    return payload


def store_cache(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(hashlib.sha256(payload).digest())
            stream.write(payload)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def ranges(total, block, start=0):
    while start < total:
        stop = min(total, (start // block + 1) * block)
        yield start, stop
        start = stop


def assemble(source, matrix, prefix, needed):
    destination = source / matrix.filename
    with tempfile.NamedTemporaryFile(dir=source, prefix=matrix.filename + ".", suffix=".assembling", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            if prefix is not None:
                prefix.verify_unchanged()
                with prefix.path.open("rb") as reader:
                    shutil.copyfileobj(reader, stream, MIB)
                prefix.verify_unchanged()
            for start, stop in needed:
                path = cache_file(source, matrix, start, stop)
                payload = read_cache(path, stop - start)
                if payload is None:
                    raise OSError(f"Cached range is missing or corrupt: {path}")
                stream.write(payload)
            stream.close()
            digest = validate_matrix(temporary, matrix)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return digest


def run(args):
    source = args.source
    source.mkdir(parents=True, exist_ok=True)
    outstanding = {}
    result = {}
    local = threading.local()

    def retrieve(matrix, start, stop):
        path = cache_file(source, matrix, start, stop)
        if read_cache(path, stop - start) is not None:
            return "cached"
        if not hasattr(local, "session"):
            local.session = requests.Session()
        payload = fetch_bytes(local.session, matrix, start, stop, args.attempts)
        store_cache(path, payload)
        return "downloaded"

    for matrix in MATRICES:
        destination = source / matrix.filename
        if destination.is_file():
            try:
                result[matrix.filename] = validate_matrix(destination, matrix)
                print(f"{matrix.filename}: verified existing gzip and MatrixMarket header", flush=True)
                continue
            except (OSError, EOFError, ValueError, zlib.error) as error:
                print(f"{matrix.filename}: existing destination could not be reused ({error})", flush=True)
        prefix = None
        if args.reuse_partials:
            prefix = verify_prefix(source / (matrix.filename + ".partial"), matrix, args.attempts)
        start = prefix.size if prefix is not None else 0
        outstanding[matrix] = prefix, list(ranges(matrix.size, args.chunk_mib * MIB, start))

    failures = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(retrieve, matrix, start, stop): (matrix, start, stop)
            for matrix, (_, needed) in outstanding.items() for start, stop in needed
        }
        for completed, future in enumerate(as_completed(futures), 1):
            matrix, start, stop = futures[future]
            try:
                status = future.result()
                if completed % 8 == 0 or completed == len(futures):
                    print(f"Range {completed}/{len(futures)} {matrix.filename} {start}-{stop - 1} {status}", flush=True)
            except OSError as error:
                failures.setdefault(matrix, []).append(error)
                print(f"Range failed: {error}", flush=True)

    for matrix, (prefix, needed) in outstanding.items():
        if matrix in failures:
            continue
        try:
            result[matrix.filename] = assemble(source, matrix, prefix, needed)
            print(f"{matrix.filename}: assembled and verified {matrix.size} bytes", flush=True)
        except (OSError, EOFError, ValueError, zlib.error) as error:
            failures.setdefault(matrix, []).append(error)
            print(f"Assembly failed for {matrix.filename}: {error}", flush=True)

    print(json.dumps({"verified_sha256": result,
                      "failed_files": {matrix.filename: len(errors) for matrix, errors in failures.items()}},
                     sort_keys=True), flush=True)
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory for matrices, optional prefixes and range cache")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--chunk-mib", type=int, choices=(1, 2), default=1)
    parser.add_argument("--attempts", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--reuse-partials", action="store_true",
                        help="Probe and reuse matching .mtx.gz.partial prefixes without changing them")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
