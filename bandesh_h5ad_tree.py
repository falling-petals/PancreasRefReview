"""Read the HDF5 v1 chunk indexes of the immutable Bandesh archive."""

from __future__ import annotations

import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from prepare_bandesh_h5ad import Chunk, SIZE, fetch_range

NODE_BYTES = 2096
ROOTS = {
    "/raw/X/data": (4_011_241_518, 16_402),
    "/raw/X/indices": (4_022_388_601, 8_201),
}
KEY = struct.Struct("<IIQQ")
ADDRESS = struct.Struct("<Q")
HEADER = struct.Struct("<4sBBHQQ")


def node_entries(payload, expected_level):
    if len(payload) != NODE_BYTES:
        raise ValueError("Unexpected Bandesh tree node size")
    signature, kind, level, entries, _, _ = HEADER.unpack_from(payload)
    if signature != b"TREE" or kind != 1 or level != expected_level or not 1 <= entries <= 64:
        raise ValueError("Unexpected Bandesh v1 raw chunk tree node")
    keys = []
    addresses = []
    position = HEADER.size
    for ordinal in range(entries + 1):
        size, mask, logical_start, element_offset = KEY.unpack_from(payload, position)
        if element_offset and (ordinal != entries or size or mask or element_offset not in (4, 8)):
            raise ValueError("Unexpected byte offset in a one-dimensional chunk key")
        # The rightmost sentinel can share the last chunk's row with an offset
        # of one element. The exclusive limit for integer chunk starts is then
        # one higher than the sentinel's row.
        keys.append((logical_start + (element_offset > 0), size, mask))
        position += KEY.size
        if ordinal < entries:
            address, = ADDRESS.unpack_from(payload, position)
            if not 0 < address < SIZE:
                raise ValueError("Bandesh tree contains an out-of-range address")
            addresses.append(address)
            position += ADDRESS.size
    logical_starts = [key[0] for key in keys]
    if any(a >= b for a, b in zip(logical_starts, logical_starts[1:])):
        raise ValueError("Bandesh tree keys are out of order")
    return keys, addresses


def tree_chunks(field, stride, positions, workers=24):
    root, declared_stride = ROOTS[field]
    if stride != declared_stride or not len(positions):
        raise ValueError(f"Unexpected chunk stride or empty selection for {field}")
    wanted = np.unique(positions // stride) * stride
    wanted_set = set(wanted.tolist())
    nodes = [root]
    chunks = {}
    local = threading.local()

    def fetch_node(offset):
        if not hasattr(local, "session"):
            local.session = requests.Session()
        return fetch_range(local.session, offset, offset + NODE_BYTES)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for level in range(2, -1, -1):
            next_nodes = []
            for payload in pool.map(fetch_node, nodes):
                keys, addresses = node_entries(payload, level)
                if level:
                    limits = np.searchsorted(wanted, [key[0] for key in keys])
                    next_nodes.extend(
                        address for index, address in enumerate(addresses) if limits[index] < limits[index + 1]
                    )
                    continue
                for (logical_start, size, mask), address in zip(keys[:-1], addresses, strict=True):
                    if logical_start not in wanted_set:
                        continue
                    if mask or size <= 0 or address + size > SIZE or logical_start in chunks:
                        raise ValueError(f"Invalid chunk at {field}[{logical_start}]")
                    chunks[logical_start] = Chunk(logical_start, address, size)
            nodes = next_nodes

    if set(chunks) != wanted_set:
        raise ValueError(f"Tree did not account for all requested chunks in {field}")
    return stride, [chunks[int(start)] for start in wanted]

