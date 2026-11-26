from __future__ import annotations

import io
import os
import sys
from collections import OrderedDict

import h5py
import requests

URL = "https://datasets.cellxgene.cziscience.com/d45ff50f-90e1-4983-9388-c5b2ca1f2866.h5ad"
SIZE = 5_859_010_653


class RangeReader(io.RawIOBase):
    def __init__(self, url=URL, size=SIZE, block_size=128 * 1024, cache_size=128):
        self.session = requests.Session()
        self.url = url
        self.size = size
        self.block_size = block_size
        self.cache_size = cache_size
        self.blocks = OrderedDict()
        self.position = 0
        self.fetched = 0
        self.requests = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        match whence:
            case os.SEEK_SET:
                self.position = offset
            case os.SEEK_CUR:
                self.position += offset
            case os.SEEK_END:
                self.position = self.size + offset
            case _:
                raise ValueError(f"Unsupported whence: {whence}")
        if self.position < 0:
            raise ValueError("Negative file position")
        return self.position

    def _block(self, block_id):
        if block_id not in self.blocks:
            start = block_id * self.block_size
            end = min(start + self.block_size - 1, self.size - 1)
            content_range = f"bytes {start}-{end}/{self.size}"
            error = None
            for _ in range(3):
                try:
                    with self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=(10, 30), stream=True) as response:
                        if response.status_code != 206 or response.headers.get("Content-Range") != content_range:
                            raise ValueError(f"Unexpected range response: {response.status_code} {response.headers.get('Content-Range')}, wanted {content_range}")
                        block = response.content
                    if len(block) != end - start + 1:
                        raise ValueError("Truncated range response")
                    break
                except requests.RequestException as cause:
                    error = cause
            else:
                raise OSError(f"Range request failed for {content_range}") from error
            self.requests += 1
            self.fetched += len(block)
            self.blocks[block_id] = block
            if len(self.blocks) > self.cache_size:
                self.blocks.popitem(last=False)
        else:
            self.blocks.move_to_end(block_id)
        return self.blocks[block_id]

    def readinto(self, buffer):
        received = 0
        remaining = min(len(buffer), max(0, self.size - self.position))
        while remaining:
            block_id, offset = divmod(self.position, self.block_size)
            block = self._block(block_id)
            amount = min(remaining, len(block) - offset)
            buffer[received:received + amount] = block[offset:offset + amount]
            self.position += amount
            received += amount
            remaining -= amount
        return received

    def close(self):
        self.session.close()
        super().close()


def describe(file, paths):
    for path in paths:
        obj = file.get(path)
        if obj is None:
            print(path, "missing", flush=True)
        elif isinstance(obj, h5py.Group):
            print(path, dict(obj.attrs), tuple(obj.keys()), flush=True)
        else:
            print(path, obj.shape, obj.dtype, obj.compression, obj.chunks, dict(obj.attrs), flush=True)


if __name__ == "__main__":
    with RangeReader() as reader, h5py.File(reader, "r") as file:
        describe(file, sys.argv[1:] or ["/","obs","obs/donor_id","obs/disease","obs/is_primary_data","obs/cell_type","var","raw","raw/var","raw/X","raw/X/data","raw/X/indices","raw/X/indptr","X"])
        print(reader.requests, reader.fetched, flush=True)

