#!/usr/bin/env python3
"""Derive an average RGB colour for every block from the vanilla texture atlas.

Two things downstream need this:

* **Rendering** (:mod:`text2mc.eval.render`) -- turning a generated build into an
  image so a human, or a VLM, can look at it.  Loss curves do not tell you that
  a model has learned to build grey boxes.
* **Transfer data** -- mapping a voxelised mesh's albedo onto the Minecraft
  palette in CIELAB is the route from Objaverse/Cap3D's ~660K captioned objects
  to paired (text, block grid) samples, which is the only path to 10^5+ real
  training pairs.

Source is the ``atlas`` branch of https://github.com/misode/mcmeta, which packs
every block texture into one PNG plus a JSON index.  A block's colour is the
alpha-weighted mean of its ``block/<name>`` texture; blocks with no matching
texture (or one that is fully transparent) are omitted rather than guessed.

Usage::

    python scripts/derive_block_colors.py --out assets/mc/block_colors.json
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ATLAS_PNG = "https://raw.githubusercontent.com/misode/mcmeta/refs/heads/atlas/all/atlas.png"
ATLAS_JSON = "https://raw.githubusercontent.com/misode/mcmeta/refs/heads/atlas/all/data.json"

#: A block's colour is usually its own texture, but many blocks name their
#: texture differently.  These are the ones that matter for building.
TEXTURE_ALIASES: dict[str, str] = {
    "grass_block": "grass_block_top",
    "podzol": "podzol_top",
    "mycelium": "mycelium_top",
    "dirt_path": "dirt_path_top",
    "farmland": "farmland",
    "oak_log": "oak_log",
    "hay_block": "hay_block_side",
    "bone_block": "bone_block_side",
    "quartz_pillar": "quartz_pillar",
    "purpur_pillar": "purpur_pillar",
    "crafting_table": "crafting_table_top",
    "furnace": "furnace_front",
    "bookshelf": "bookshelf",
    "melon": "melon_side",
    "pumpkin": "pumpkin_side",
    "tnt": "tnt_side",
    "sandstone": "sandstone_top",
    "red_sandstone": "red_sandstone_top",
    "water": "water_still",
    "lava": "lava_still",
    "snow_block": "snow",
    "snow": "snow",
    "grass_path": "dirt_path_top",
    "lily_pad": "lily_pad",
    "cactus": "cactus_side",
    "chest": "oak_planks",
    "trapped_chest": "oak_planks",
    "ender_chest": "obsidian",
    "bamboo": "bamboo_stalk",
}

#: Suffix -> the base block whose texture a derived block reuses.  Stairs, slabs,
#: fences and walls have no texture of their own; without this, 571 of the most
#: commonly *built-with* blocks in the registry end up with no colour at all.
DERIVED_SUFFIXES: list[tuple[str, str]] = [
    ("_stairs", ""), ("_slab", ""), ("_wall", ""), ("_fence_gate", ""), ("_fence", ""),
    ("_button", ""), ("_pressure_plate", ""), ("_trapdoor", "_trapdoor"),
    ("_wall_sign", "_planks"), ("_hanging_sign", "_planks"), ("_sign", "_planks"),
    ("_wall_torch", "torch"), ("_wood", "_log"), ("_hyphae", "_stem"),
]

#: Textures Minecraft renders greyscale and tints by biome.  Without the tint,
#: grass and leaves come out as flat grey, which is both wrong for rendering and
#: actively misleading for colour-matched transfer data.
BIOME_TINTS: dict[str, tuple[float, float, float]] = {
    "grass_block": (0.569, 0.741, 0.349),
    "short_grass": (0.569, 0.741, 0.349),
    "tall_grass": (0.569, 0.741, 0.349),
    "fern": (0.569, 0.741, 0.349),
    "large_fern": (0.569, 0.741, 0.349),
    "sugar_cane": (0.569, 0.741, 0.349),
    "vine": (0.467, 0.671, 0.184),
    "lily_pad": (0.125, 0.502, 0.125),
    "water": (0.247, 0.463, 0.894),
    "water_cauldron": (0.247, 0.463, 0.894),
}
_TINTED_LEAVES = (
    "oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove", "pale_oak",
)
for _sp in _TINTED_LEAVES:
    BIOME_TINTS[f"{_sp}_leaves"] = (0.467, 0.671, 0.184)


def _fetch(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} ...", flush=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as fh:
        fh.write(r.read())
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("assets/mc/block_colors.json"))
    ap.add_argument("--cache", type=Path, default=Path(".cache/mcmeta_atlas"))
    ap.add_argument("--registry", type=Path, default=Path("assets/mc/blocks.json"))
    args = ap.parse_args()

    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        print("needs `pip install 'text2mc[data]'` (pillow, numpy)", file=sys.stderr)
        return 1

    png = _fetch(ATLAS_PNG, args.cache / "atlas.png")
    meta = _fetch(ATLAS_JSON, args.cache / "data.json")
    index = json.loads(meta.read_text(encoding="utf-8"))
    atlas = np.asarray(Image.open(png).convert("RGBA"), dtype=np.float64)

    blocks = list(json.loads(args.registry.read_text(encoding="utf-8")))
    colors: dict[str, list[int]] = {}
    missing: list[str] = []

    def _candidates(name: str):
        yield TEXTURE_ALIASES.get(name, name)
        yield f"{name}_top"
        yield f"{name}_side"
        # Derived blocks reuse their base material's texture.
        for suffix, repl in DERIVED_SUFFIXES:
            if name.endswith(suffix):
                base = name[: -len(suffix)] + repl
                for probe in (base, f"{base}_planks", f"{base}s", f"{base}_top",
                              f"{base}_block", f"{base}_side"):
                    if probe:
                        yield probe
        # `polished_x` / `cut_x` / `chiseled_x` fall back to `x`.
        for prefix in ("polished_", "cut_", "chiseled_", "smooth_", "cracked_", "mossy_",
                       "waxed_", "infested_"):
            if name.startswith(prefix):
                yield name[len(prefix) :]

    for name in blocks:
        entry = None
        for candidate in _candidates(name):
            entry = index.get(f"block/{candidate}")
            if entry is not None:
                break
        if entry is None:
            missing.append(name)
            continue
        x, y, w, h = (int(v) for v in entry[:4])
        # Animated textures are a vertical strip of frames; use the first frame.
        h = min(h, w)
        tile = atlas[y : y + h, x : x + w]
        alpha = tile[..., 3]
        if alpha.sum() <= 0:
            missing.append(name)
            continue
        # Alpha-weighted mean: transparent pixels (leaves, panes, rails) must not
        # drag every colour toward black.
        rgb = (tile[..., :3] * alpha[..., None]).sum(axis=(0, 1)) / alpha.sum()
        tint = BIOME_TINTS.get(name)
        if tint is not None:
            rgb = rgb * np.asarray(tint)
        colors[f"minecraft:{name}"] = [
            int(round(min(255.0, max(0.0, float(c))))) for c in rgb
        ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"format": "text2mc.blockcolors.v1", "colors": colors}, indent=0),
        encoding="utf-8",
    )
    print(f"wrote {len(colors)} block colours to {args.out} ({len(missing)} without a texture)")
    if missing[:10]:
        print("  e.g. missing:", ", ".join(missing[:10]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
