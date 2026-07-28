"""Litematica ``.litematic`` reader/writer.

Litematica is the schematic mod most modern survival builders actually use, so
a large share of contemporary community builds only exist in this format.

Layout::

    Version              int   (4-7 depending on mod version)
    MinecraftDataVersion int
    Metadata             {Name, Author, Description, EnclosingSize, ...}
    Regions              {"<name>": {Position, Size,
                                     BlockStatePalette: [{Name, Properties}],
                                     BlockStates: long[],
                                     TileEntities, Entities, ...}}

``BlockStates`` is a **spanning** bit-packed array: each entry uses
``max(2, ceil(log2(len(palette))))`` bits, packed least-significant-first, and
an entry is allowed to straddle the boundary between two longs.  (This is the
pre-1.16 chunk packing; vanilla itself switched to non-spanning, Litematica did
not.)  Index order is ``y * (sx * sz) + z * sx + x`` -- YZX, matching
:class:`text2mc.structure.Structure`.

Region ``Size`` components may be negative, meaning the region extends in the
negative direction from ``Position``; we normalise to positive extents.

Multi-region schematics are merged into one volume spanning the union of all
region bounding boxes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..blocks.registry import format_state, parse_state
from ..structure import Structure

__all__ = ["read_litematic", "write_litematic", "unpack_bits", "pack_bits"]

_DEFAULT_DATA_VERSION = 4189
_LITEMATIC_VERSION = 6


def _require_nbtlib():
    try:
        import nbtlib
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError("reading/writing .litematic requires `pip install nbtlib`") from exc
    return nbtlib


def _unwrap(file_obj):
    if hasattr(file_obj, "root_name") and file_obj.root_name in file_obj:
        return file_obj[file_obj.root_name]
    return file_obj


# --------------------------------------------------------------------------------------
# Spanning bit-packing codec
# --------------------------------------------------------------------------------------


def unpack_bits(longs: np.ndarray, bits: int, count: int) -> np.ndarray:
    """Unpack ``count`` values of ``bits`` bits from a spanning long array."""
    if bits <= 0 or bits > 32:
        raise ValueError(f"unsupported bit width {bits}")
    u = np.asarray(longs, dtype=np.int64).astype(np.uint64)
    if u.size == 0:
        if count:
            raise ValueError("empty BlockStates but non-zero volume")
        return np.zeros(0, dtype=np.int32)

    idx = np.arange(count, dtype=np.uint64)
    bit_off = idx * np.uint64(bits)
    lo_word = (bit_off >> np.uint64(6)).astype(np.int64)
    lo_bit = (bit_off & np.uint64(63)).astype(np.uint64)
    mask = np.uint64((1 << bits) - 1)

    if int(lo_word.max()) >= u.size:
        raise ValueError(f"BlockStates too short: needs {int(lo_word.max()) + 1} longs, has {u.size}")

    vals = (u[lo_word] >> lo_bit) & mask
    # Entries straddling a long boundary need the low bits of the next long.
    spans = (lo_bit + np.uint64(bits)) > np.uint64(64)
    if spans.any():
        hi_word = lo_word[spans] + 1
        if int(hi_word.max()) >= u.size:
            raise ValueError("BlockStates truncated mid-entry")
        used = np.uint64(64) - lo_bit[spans]
        vals[spans] |= (u[hi_word] << used) & mask
    return vals.astype(np.int32)


def pack_bits(values: np.ndarray, bits: int) -> np.ndarray:
    """Inverse of :func:`unpack_bits`.  Returns an ``int64`` array of longs."""
    v = np.asarray(values, dtype=np.int64).astype(np.uint64).reshape(-1)
    n_longs = (int(v.size) * bits + 63) // 64
    out = np.zeros(max(1, n_longs) + 1, dtype=np.uint64)
    bit_off = np.arange(v.size, dtype=np.uint64) * np.uint64(bits)
    lo_word = (bit_off >> np.uint64(6)).astype(np.int64)
    lo_bit = (bit_off & np.uint64(63)).astype(np.uint64)
    # np.bitwise_or.at handles the (rare) case of several entries per long.
    np.bitwise_or.at(out, lo_word, v << lo_bit)
    spans = (lo_bit + np.uint64(bits)) > np.uint64(64)
    if spans.any():
        used = np.uint64(64) - lo_bit[spans]
        np.bitwise_or.at(out, lo_word[spans] + 1, v[spans] >> used)
    return out[:n_longs].astype(np.int64)


def _bits_for(palette_size: int) -> int:
    return max(2, max(1, int(palette_size - 1)).bit_length())


# --------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------


def read_litematic(path: str | Path, *, region: str | None = None) -> Structure:
    """Read a ``.litematic`` file, merging all regions into one volume."""
    nbtlib = _require_nbtlib()
    root = _unwrap(nbtlib.load(str(path)))
    regions = root["Regions"]
    names = [str(region)] if region is not None else [str(k) for k in regions]

    parsed = []
    for name in names:
        r = regions[name]
        pos = {str(k): int(v) for k, v in r["Position"].items()}
        siz = {str(k): int(v) for k, v in r["Size"].items()}
        # Negative extents grow in the negative direction from Position.
        origin = {ax: pos[ax] + (siz[ax] + 1 if siz[ax] < 0 else 0) for ax in "xyz"}
        extent = {ax: abs(siz[ax]) for ax in "xyz"}
        if min(extent.values()) == 0:
            continue

        palette = []
        for entry in r["BlockStatePalette"]:
            bname = str(entry["Name"])
            props = {str(k): str(v) for k, v in entry.get("Properties", {}).items()}
            palette.append(format_state(bname, props))

        bits = _bits_for(len(palette))
        n = extent["x"] * extent["y"] * extent["z"]
        vals = unpack_bits(np.asarray(r["BlockStates"], dtype=np.int64), bits, n)
        grid = vals.reshape(extent["y"], extent["z"], extent["x"])
        parsed.append((origin, extent, palette, grid))

    if not parsed:
        raise ValueError(f"{path}: no non-empty regions")

    # Union bounding box across regions.
    x0 = min(o["x"] for o, _, _, _ in parsed)
    y0 = min(o["y"] for o, _, _, _ in parsed)
    z0 = min(o["z"] for o, _, _, _ in parsed)
    x1 = max(o["x"] + e["x"] for o, e, _, _ in parsed)
    y1 = max(o["y"] + e["y"] for o, e, _, _ in parsed)
    z1 = max(o["z"] + e["z"] for o, e, _, _ in parsed)

    merged_palette: list[str] = ["minecraft:air"]
    pindex: dict[str, int] = {"minecraft:air": 0}
    blocks = np.zeros((y1 - y0, z1 - z0, x1 - x0), dtype=np.uint16)

    for origin, extent, palette, grid in parsed:
        remap = np.zeros(len(palette), dtype=np.uint16)
        for i, s in enumerate(palette):
            if parse_state(s)[0] == "minecraft:air":
                remap[i] = 0
                continue
            j = pindex.get(s)
            if j is None:
                j = len(merged_palette)
                pindex[s] = j
                merged_palette.append(s)
            remap[i] = j
        sub = remap[grid]
        oy, oz, ox = origin["y"] - y0, origin["z"] - z0, origin["x"] - x0
        dst = blocks[oy : oy + extent["y"], oz : oz + extent["z"], ox : ox + extent["x"]]
        np.copyto(dst, sub, where=sub != 0)

    meta_tag = root.get("Metadata", {})
    metadata = {
        "source_format": "litematic",
        "source_path": str(path),
        "name": str(meta_tag.get("Name", Path(path).stem)),
        "author": str(meta_tag.get("Author", "")),
        "description": str(meta_tag.get("Description", "")),
        "data_version": int(root.get("MinecraftDataVersion", _DEFAULT_DATA_VERSION)),
    }
    return Structure(blocks, merged_palette, (0, 0, 0), {}, metadata)


# --------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------


def write_litematic(
    structure: Structure,
    path: str | Path,
    *,
    name: str | None = None,
    author: str = "text2mc",
    data_version: int = _DEFAULT_DATA_VERSION,
) -> Path:
    """Write a single-region ``.litematic`` file."""
    nbtlib = _require_nbtlib()
    from nbtlib import Compound, Int, List, Long, LongArray, String

    st = structure.compact_palette()
    h, l, w = st.blocks.shape  # noqa: E741

    pal_entries = []
    for state in st.palette:
        bname, props = parse_state(state)
        entry = {"Name": String(bname)}
        if props:
            entry["Properties"] = Compound({k: String(v) for k, v in sorted(props.items())})
        pal_entries.append(Compound(entry))

    bits = _bits_for(len(st.palette))
    packed = pack_bits(st.blocks.reshape(-1), bits)

    def _vec(x, y, z):
        return Compound({"x": Int(x), "y": Int(y), "z": Int(z)})

    region = Compound(
        {
            "Position": _vec(0, 0, 0),
            "Size": _vec(w, h, l),
            "BlockStatePalette": List[Compound](pal_entries),
            "BlockStates": LongArray([int(v) for v in packed]),
            "TileEntities": List[Compound]([]),
            "Entities": List[Compound]([]),
            "PendingBlockTicks": List[Compound]([]),
            "PendingFluidTicks": List[Compound]([]),
        }
    )
    region_name = name or str(st.metadata.get("name", Path(path).stem))
    root = Compound(
        {
            "Version": Int(_LITEMATIC_VERSION),
            "SubVersion": Int(1),
            "MinecraftDataVersion": Int(data_version),
            "Metadata": Compound(
                {
                    "Name": String(region_name),
                    "Author": String(author),
                    "Description": String(str(st.metadata.get("caption", ""))),
                    "EnclosingSize": _vec(w, h, l),
                    "RegionCount": Int(1),
                    "TotalBlocks": Int(st.n_solid),
                    "TotalVolume": Int(st.volume),
                    "TimeCreated": Long(0),
                    "TimeModified": Long(0),
                }
            ),
            "Regions": Compound({region_name: region}),
        }
    )
    f = nbtlib.File(root)
    f.root_name = ""
    f.gzipped = True
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f.save(str(path))
    return path
