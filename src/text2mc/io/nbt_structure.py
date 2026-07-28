"""Vanilla structure files (``.nbt``) -- the format written by structure blocks.

This is the format Mojang ships its own content in: every village house, desert
temple, ruined portal, ancient city room and trial chamber piece lives in
``data/minecraft/structure/*.nbt`` inside the server jar.  That is a few hundred
professionally authored, canonically "Minecraft-looking" builds with free
category labels from their filenames -- the highest-quality seed corpus
available without touching a single third-party site.

Schema::

    DataVersion int
    size        [int, int, int]        (X, Y, Z)
    palette     [{Name: str, Properties: {k: str}}]
    blocks      [{state: int, pos: [x, y, z], nbt: {...}}]
    entities    [...]

``blocks`` is a *list*, not a grid: positions holding ``minecraft:structure_void``
are omitted entirely, so a reader must default missing cells to air.  Some files
use ``palettes`` (plural) instead -- a list of alternative palettes for random
variants; we take the first unless told otherwise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..blocks.registry import format_state
from ..structure import Structure

__all__ = ["read_nbt_structure", "write_nbt_structure"]

_DEFAULT_DATA_VERSION = 4189


def _require_nbtlib():
    try:
        import nbtlib
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError("reading/writing .nbt structures requires `pip install nbtlib`") from exc
    return nbtlib


def _unwrap(file_obj):
    if hasattr(file_obj, "root_name") and file_obj.root_name in file_obj:
        return file_obj[file_obj.root_name]
    return file_obj


def read_nbt_structure(path: str | Path, *, palette_variant: int = 0) -> Structure:
    """Read a vanilla ``.nbt`` structure file."""
    nbtlib = _require_nbtlib()
    root = _unwrap(nbtlib.load(str(path)))

    size = [int(v) for v in root["size"]]
    if len(size) != 3:
        raise ValueError(f"{path}: bad size tag {size}")
    w, h, l = size  # noqa: E741 - matches the on-disk (X, Y, Z) naming

    if "palette" in root:
        pal_tag = root["palette"]
    elif "palettes" in root:
        variants = root["palettes"]
        pal_tag = variants[min(palette_variant, len(variants) - 1)]
    else:
        raise ValueError(f"{path}: no palette")

    palette: list[str] = []
    for entry in pal_tag:
        name = str(entry["Name"])
        props = {str(k): str(v) for k, v in entry.get("Properties", {}).items()}
        palette.append(format_state(name, props))

    # Air must be index 0 so that unlisted cells default correctly.
    if not palette or palette[0] != "minecraft:air":
        palette = ["minecraft:air"] + palette
        shift = 1
    else:
        shift = 0

    blocks = np.zeros((h, l, w), dtype=np.uint16)
    block_entities: dict[tuple[int, int, int], dict] = {}
    for entry in root.get("blocks", []):
        px, py, pz = (int(v) for v in entry["pos"])
        if not (0 <= px < w and 0 <= py < h and 0 <= pz < l):
            continue
        blocks[py, pz, px] = int(entry["state"]) + shift
        if "nbt" in entry:
            block_entities[(px, py, pz)] = {str(k): v for k, v in entry["nbt"].items()}

    metadata = {
        "source_format": "vanilla_nbt",
        "source_path": str(path),
        "name": Path(path).stem,
        "data_version": int(root.get("DataVersion", _DEFAULT_DATA_VERSION)),
    }
    return Structure(blocks, palette, (0, 0, 0), block_entities, metadata)


def write_nbt_structure(
    structure: Structure,
    path: str | Path,
    *,
    data_version: int = _DEFAULT_DATA_VERSION,
    include_air: bool = True,
) -> Path:
    """Write a :class:`Structure` as a vanilla ``.nbt`` structure file.

    With ``include_air=False`` air cells are omitted, which produces a much
    smaller file that pastes *over* existing terrain instead of clearing it.
    """
    nbtlib = _require_nbtlib()
    from nbtlib import Compound, Int, IntArray, List, String

    from ..blocks.registry import parse_state

    st = structure.compact_palette()
    h, l, w = st.blocks.shape  # noqa: E741

    pal_entries = []
    for state in st.palette:
        name, props = parse_state(state)
        entry = {"Name": String(name)}
        if props:
            entry["Properties"] = Compound({k: String(v) for k, v in sorted(props.items())})
        pal_entries.append(Compound(entry))

    air_indices = {i for i, s in enumerate(st.palette) if parse_state(s)[0] == "minecraft:air"}
    ys, zs, xs = np.nonzero(np.ones_like(st.blocks, dtype=bool)) if include_air else np.nonzero(
        ~np.isin(st.blocks, list(air_indices) or [-1])
    )
    block_list = [
        Compound(
            {
                "state": Int(int(st.blocks[y, z, x])),
                "pos": IntArray([int(x), int(y), int(z)]),
            }
        )
        for y, z, x in zip(ys, zs, xs)
    ]

    root = Compound(
        {
            "DataVersion": Int(data_version),
            "size": IntArray([w, h, l]),
            "palette": List[Compound](pal_entries),
            "blocks": List[Compound](block_list),
            "entities": List[Compound]([]),
        }
    )
    f = nbtlib.File(root)
    f.root_name = ""
    f.gzipped = True
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f.save(str(path))
    return path
