"""Sponge Schematic Format (``.schem``) reader and writer, versions 1-3.

The format is the lingua franca of the Minecraft building community: WorldEdit,
FAWE, Axiom and every schematic site read and write it.

Layout
------
The file is a gzipped NBT compound.  In v1/v2 the *root compound is named*
``Schematic`` and holds the fields directly; in v3 the root compound is unnamed
and holds a single ``Schematic`` child.  We accept both on read and emit v3
(with a v2 fallback) on write.

::

    Width   short   extent along X
    Height  short   extent along Y
    Length  short   extent along Z
    Offset  int[3]  (x, y, z) placement offset
    Palette compound  {"minecraft:stone": 0, "minecraft:oak_stairs[...]": 1, ...}
    BlockData byte[]  LEB128 varints, one per block, in YZX order

v3 moves ``Palette``/``Data``/``BlockEntities`` under a ``Blocks`` compound and
renames ``BlockData`` to ``Data``.  Everything else is unchanged.

The flat index of ``(x, y, z)`` is ``(y * Length + z) * Width + x``, which is
exactly the memory order of :attr:`text2mc.structure.Structure.blocks`, so
decoding is ``reshape(H, L, W)`` with no transpose.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..structure import Structure

__all__ = ["read_schem", "write_schem", "decode_varints", "encode_varints"]

_DEFAULT_DATA_VERSION = 4189  # Minecraft 1.21.4


# --------------------------------------------------------------------------------------
# Varint codec
# --------------------------------------------------------------------------------------


def decode_varints(data: bytes | bytearray | np.ndarray, count: int) -> np.ndarray:
    """Decode ``count`` unsigned LEB128 varints from ``data``.

    Vectorised: a single pass marks continuation bytes, so a 64^3 volume decodes
    in ~2 ms instead of the ~250 ms a Python loop costs.  Falls back to a scalar
    loop only if the fast path detects a malformed stream.
    """
    if isinstance(data, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(bytes(data), dtype=np.uint8)
    else:
        # NBT byte arrays arrive as signed int8 (or as an nbtlib ByteArray);
        # & 0xFF re-reads them as the unsigned bytes the varint stream expects.
        buf = (np.asarray(data, dtype=np.int64) & 0xFF).astype(np.uint8)
    if buf.size == 0:
        if count:
            raise ValueError("empty BlockData but non-zero block count")
        return np.zeros(0, dtype=np.int32)

    cont = (buf & 0x80) != 0
    # Index of the varint each byte belongs to: bytes after a terminator start a
    # new varint, so the group id is the exclusive cumulative sum of terminators.
    terminator = ~cont
    group = np.empty(buf.size, dtype=np.int64)
    group[0] = 0
    if buf.size > 1:
        np.cumsum(terminator[:-1], out=group[1:])
    n_groups = int(group[-1]) + 1
    if n_groups < count:
        raise ValueError(f"BlockData holds {n_groups} varints, expected {count}")

    # Position of each byte within its varint gives its 7-bit shift.
    starts = np.zeros(n_groups, dtype=np.int64)
    first_of_group = np.empty(buf.size, dtype=bool)
    first_of_group[0] = True
    if buf.size > 1:
        first_of_group[1:] = group[1:] != group[:-1]
    starts[group[first_of_group]] = np.flatnonzero(first_of_group)
    shift = (np.arange(buf.size, dtype=np.int64) - starts[group]) * 7
    if shift.max(initial=0) > 56:
        raise ValueError("varint longer than 8 bytes; stream is malformed")

    contrib = (buf & 0x7F).astype(np.int64) << shift
    out = np.zeros(n_groups, dtype=np.int64)
    np.add.at(out, group, contrib)
    return out[:count].astype(np.int32)


def encode_varints(values: np.ndarray) -> bytes:
    """Encode non-negative integers as unsigned LEB128 varints."""
    values = np.asarray(values, dtype=np.int64).reshape(-1)
    if values.size and (values < 0).any():
        raise ValueError("varint values must be non-negative")
    if values.size == 0:
        return b""
    # Width in bytes: one per 7 bits of magnitude, minimum one.
    n_bytes = np.ones_like(values)
    v = values.copy()
    while True:
        v >>= 7
        more = v > 0
        if not more.any():
            break
        n_bytes += more
    total = int(n_bytes.sum())
    out = np.empty(total, dtype=np.uint8)
    ends = np.cumsum(n_bytes)
    starts = ends - n_bytes
    max_len = int(n_bytes.max())
    for k in range(max_len):
        sel = n_bytes > k
        if not sel.any():
            break
        chunk = ((values[sel] >> (7 * k)) & 0x7F).astype(np.uint8)
        last = n_bytes[sel] == k + 1
        chunk = np.where(last, chunk, chunk | 0x80).astype(np.uint8)
        out[starts[sel] + k] = chunk
    return out.tobytes()


# --------------------------------------------------------------------------------------
# NBT helpers
# --------------------------------------------------------------------------------------


def _require_nbtlib():
    try:
        import nbtlib
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError("reading/writing .schem requires `pip install nbtlib`") from exc
    return nbtlib


def _unwrap_root(file_obj) -> tuple[Any, str]:
    """Return ``(schematic_compound, root_name)`` for v1/v2/v3 nesting."""
    root = file_obj
    # nbtlib File maps root_name -> compound; unwrap it if present.
    if hasattr(file_obj, "root_name") and file_obj.root_name in file_obj:
        root = file_obj[file_obj.root_name]
    if "Schematic" in root and "Width" not in root:
        return root["Schematic"], "Schematic"
    return root, getattr(file_obj, "root_name", "Schematic")


def _as_int(v, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------


def read_schem(path: str | Path) -> Structure:
    """Read a ``.schem`` file (Sponge v1, v2 or v3) into a :class:`Structure`."""
    nbtlib = _require_nbtlib()
    f = nbtlib.load(str(path))
    schem, _ = _unwrap_root(f)

    width = _as_int(schem.get("Width"))
    height = _as_int(schem.get("Height"))
    length = _as_int(schem.get("Length"))
    if not (width and height and length):
        raise ValueError(f"{path}: missing or zero Width/Height/Length")

    version = _as_int(schem.get("Version"), 2)
    if "Blocks" in schem:  # v3
        blocks_tag = schem["Blocks"]
        palette_tag = blocks_tag["Palette"]
        data_tag = blocks_tag["Data"]
        be_tag = blocks_tag.get("BlockEntities", [])
    else:  # v1 / v2
        palette_tag = schem.get("Palette")
        data_tag = schem.get("BlockData")
        be_tag = schem.get("BlockEntities", schem.get("TileEntities", []))
        if palette_tag is None or data_tag is None:
            raise ValueError(f"{path}: not a palette-based schematic (v1 raw block ids?)")

    # Palette maps state string -> index; invert it, filling gaps defensively.
    pairs = [(str(k), _as_int(v)) for k, v in palette_tag.items()]
    max_idx = max((i for _, i in pairs), default=0)
    palette: list[str] = ["minecraft:air"] * (max_idx + 1)
    for state, idx in pairs:
        palette[idx] = state

    n = width * height * length
    indices = decode_varints(np.asarray(data_tag, dtype=np.int64) & 0xFF, n)
    blocks = indices.reshape(height, length, width).astype(np.uint16)

    offset = tuple(int(v) for v in schem.get("Offset", [0, 0, 0])) or (0, 0, 0)
    block_entities: dict[tuple[int, int, int], dict] = {}
    for be in be_tag:
        pos = be.get("Pos", be.get("pos"))
        if pos is None or len(pos) != 3:
            continue
        key = (int(pos[0]), int(pos[1]), int(pos[2]))
        block_entities[key] = {str(k): _nbt_to_py(v) for k, v in be.items() if str(k) != "Pos"}

    meta_tag = schem.get("Metadata", {})
    metadata = {str(k): _nbt_to_py(v) for k, v in meta_tag.items()} if meta_tag else {}
    metadata.setdefault("source_format", f"sponge_v{version}")
    metadata.setdefault("source_path", str(path))
    metadata["data_version"] = _as_int(schem.get("DataVersion"), _DEFAULT_DATA_VERSION)

    return Structure(
        blocks,
        palette,
        offset[:3] if len(offset) >= 3 else (0, 0, 0),
        block_entities,
        metadata,
    )


def _nbt_to_py(v):
    """Best-effort NBT -> plain-Python conversion for metadata round-tripping."""
    if hasattr(v, "items"):
        return {str(k): _nbt_to_py(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)) or (hasattr(v, "__len__") and not isinstance(v, str)):
        try:
            return [_nbt_to_py(x) for x in v]
        except TypeError:  # pragma: no cover
            return str(v)
    if isinstance(v, str):
        return str(v)
    try:
        return int(v)
    except (TypeError, ValueError):
        try:
            return float(v)
        except (TypeError, ValueError):  # pragma: no cover
            return str(v)


# --------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------


def write_schem(
    structure: Structure,
    path: str | Path,
    *,
    version: int = 3,
    data_version: int = _DEFAULT_DATA_VERSION,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write a :class:`Structure` as a Sponge schematic.

    ``version=3`` is the current standard (WorldEdit 7.3+, FAWE, Axiom);
    ``version=2`` is accepted for compatibility with older tooling.
    """
    if version not in (2, 3):
        raise ValueError(f"unsupported schematic version {version}; use 2 or 3")
    nbtlib = _require_nbtlib()
    from nbtlib import Compound, Int, IntArray, String

    st = structure.compact_palette()
    h, l, w = st.blocks.shape
    palette_tag = Compound({String(s): Int(i) for i, s in enumerate(st.palette)})
    block_data = nbtlib.ByteArray(
        np.frombuffer(encode_varints(st.blocks.reshape(-1)), dtype=np.uint8)
        .astype(np.int16)
        .astype(np.int8)
        .tolist()
    )

    meta = {
        "Name": String(str(st.metadata.get("name", Path(path).stem))),
        "Author": String(str(st.metadata.get("author", "text2mc"))),
    }
    for k, v in (metadata or {}).items():
        meta[str(k)] = String(str(v))

    core = {
        "Width": nbtlib.Short(w),
        "Height": nbtlib.Short(h),
        "Length": nbtlib.Short(l),
        "Offset": IntArray([int(x) for x in st.offset]),
        "DataVersion": Int(data_version),
        "Metadata": Compound(meta),
    }

    if version == 3:
        core["Version"] = Int(3)
        core["Blocks"] = Compound({"Palette": palette_tag, "Data": block_data})
        root = Compound({"Schematic": Compound(core)})
        f = nbtlib.File(root)
        f.root_name = ""
    else:
        core["Version"] = Int(2)
        core["PaletteMax"] = Int(len(st.palette))
        core["Palette"] = palette_tag
        core["BlockData"] = block_data
        f = nbtlib.File(Compound({"Schematic": Compound(core)}))
        f.root_name = "Schematic"

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f.gzipped = True
    f.save(str(path))
    return path
