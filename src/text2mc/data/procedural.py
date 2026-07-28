"""A procedural build grammar that emits ``(structure, caption, attributes)`` triples.

Why this exists
===============

Paired *(text, Minecraft build)* data is the binding constraint on this problem.
Community schematic sites hold hundreds of thousands of builds but almost no
usable descriptions, and their terms of service make redistribution
questionable.  Meanwhile a model that has never seen a wall, a roof or a doorway
cannot learn what those words mean from 2,000 captioned examples.

So we generate the pretraining corpus.  A build grammar samples an attribute
dict (family, material, size, roof type, feature flags), renders it with the
primitives in :mod:`text2mc.data.canvas`, and realises a caption from the *same*
attributes.  Text and geometry are therefore aligned by construction: there is
no captioning model in the loop and no alignment noise to fight.

Three properties make this more than a toy:

1. **Compositional coverage.**  16 families x 21 materials x roof types x
   feature flags x sizes is ~10^7 distinct attribute combinations before
   geometric jitter, so the model sees "spruce" and "windmill" in many
   combinations and cannot memorise pairs.
2. **Free ground truth for evaluation.**  Because we know the attributes that
   produced each build, prompt-following can be measured *programmatically*
   (did the model use spruce? did it build a gable roof?) instead of through a
   CLIP-score proxy.  See :mod:`text2mc.eval.attributes`.
3. **A curriculum floor.**  Fine-tuning on real builds starts from a model that
   already knows enclosure, support, symmetry and material coherence, which is
   exactly what a few-thousand-sample real corpus cannot teach from scratch.

The honest limitation: procedural builds are cleaner and more repetitive than
human ones.  This is pretraining, not the destination -- see ``ARCHITECTURE.md``
for the domain-adaptation plan.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..structure import Structure
from .canvas import Canvas
from .captions import realise_caption, size_class_for
from .materials import COLOUR_BLOCKS, MATERIALS, Material, get_material

__all__ = ["Sample", "BuildGenerator", "FAMILIES", "generate_sample"]


@dataclass
class Sample:
    """One generated training example."""

    structure: Structure
    caption: str
    attributes: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Sample({self.structure.size}, {self.caption!r})"


# --------------------------------------------------------------------------------------
# Helpers shared by the families
# --------------------------------------------------------------------------------------

_SIZE_CLASSES = {
    "tiny": (5, 8),
    "small": (8, 12),
    "medium": (12, 18),
    "large": (18, 26),
    "huge": (26, 40),
}


def _pick_size(rng: np.random.Generator, allowed: tuple[str, ...] = ()) -> tuple[str, int]:
    keys = list(allowed or _SIZE_CLASSES)
    k = str(rng.choice(keys))
    lo, hi = _SIZE_CLASSES[k]
    return k, int(rng.integers(lo, hi + 1))


def _door(mat: Material, x: int, y: int, z: int, c: Canvas, facing: str = "north") -> None:
    c.set(x, y, z, f"{mat.door}[facing={facing},half=lower,open=false]")
    c.set(x, y + 1, z, f"{mat.door}[facing={facing},half=upper,open=false]")


def _window_band(
    c: Canvas, mat: Material, x0: int, x1: int, z0: int, z1: int, y: int, rng, spacing: int = 3
) -> bool:
    """Punch a ring of windows into the four walls at height ``y``."""
    placed = False
    for x in range(x0 + 1, x1, spacing):
        for z in (z0, z1):
            if x0 < x < x1:
                c.set(x, y, z, mat.glass)
                placed = True
    for z in range(z0 + 1, z1, spacing):
        for x in (x0, x1):
            if z0 < z < z1:
                c.set(x, y, z, mat.glass)
                placed = True
    return placed


def _torch_ring(c: Canvas, x0: int, x1: int, z0: int, z1: int, y: int, block: str) -> None:
    for x, z, facing in (
        (x0, z0, "north"), (x1, z0, "north"), (x0, z1, "south"), (x1, z1, "south"),
    ):
        if c.get(x, y, z) == "minecraft:air":
            c.set(x, y, z, f"minecraft:wall_torch[facing={facing}]")
        else:
            c.set(x, y + 1, z, block)


# --------------------------------------------------------------------------------------
# Build families
# --------------------------------------------------------------------------------------


def build_house(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    size_class, w = _pick_size(rng, ("tiny", "small", "medium", "large"))
    l = int(w * rng.uniform(0.75, 1.35))  # noqa: E741
    floors = int(rng.integers(1, 4 if size_class in ("medium", "large") else 2))
    floor_h = int(rng.integers(4, 6))
    roof = str(rng.choice(["gable", "hip", "flat", "pyramid"], p=[0.42, 0.28, 0.15, 0.15]))
    body_h = floors * floor_h
    roof_h = 0 if roof == "flat" else max(w, l) // 2 + 2
    c = Canvas(w + 4, body_h + roof_h + 3, l + 4)
    ox, oz = 2, 2
    x0, x1, z0, z1 = ox, ox + w - 1, oz, oz + l - 1

    c.fill(x0 - 1, 0, z0 - 1, x1 + 1, 0, z1 + 1, mat.floor)
    for f in range(floors):
        y0 = 1 + f * floor_h
        c.hollow_box(x0, y0, z0, x1, y0 + floor_h - 1, z1, mat.wall, floor=False, ceiling=False)
        c.fill(x0 + 1, y0, z0 + 1, x1 - 1, y0 + floor_h - 1, z1 - 1, "minecraft:air")
        if f > 0:
            c.fill(x0, y0 - 1, z0, x1, y0 - 1, z1, mat.floor)
        for cx, cz in ((x0, z0), (x1, z0), (x0, z1), (x1, z1)):
            c.fill(cx, y0, cz, cx, y0 + floor_h - 1, cz, mat.pillar)

    has_windows = False
    for f in range(floors):
        wy = 1 + f * floor_h + 1
        has_windows |= _window_band(c, mat, x0, x1, z0, z1, wy, rng, spacing=max(2, w // 3))

    door_x = ox + w // 2
    c.fill(door_x, 1, z0, door_x, 2, z0, "minecraft:air")
    _door(mat, door_x, 1, z0, c, "north")

    top = 1 + body_h
    has_chimney = bool(rng.random() < 0.35)
    if roof == "gable":
        axis = "x" if l >= w else "z"
        c.gable_roof(x0, top, z0, x1, z1, mat.roof_stairs, mat.roof_slab, axis=axis)
    elif roof == "hip":
        c.hip_roof(x0, top, z0, x1, z1, mat.roof_stairs)
    elif roof == "pyramid":
        c.pyramid(x0 - 1, top, z0 - 1, x1 + 1, z1 + 1, mat.roof_slab)
    else:
        c.fill(x0 - 1, top, z0 - 1, x1 + 1, top, z1 + 1, mat.roof_slab)
        if rng.random() < 0.6:
            for x in range(x0 - 1, x1 + 2, 2):
                c.set(x, top + 1, z0 - 1, mat.trim)
                c.set(x, top + 1, z1 + 1, mat.trim)

    if has_chimney:
        chx = x0 + 1 if rng.random() < 0.5 else x1 - 1
        c.fill(chx, 1, z1 - 1, chx, top + roof_h // 2 + 1, z1 - 1, mat.trim)
        c.set(chx, top + roof_h // 2 + 2, z1 - 1, "minecraft:campfire[lit=false]")

    has_porch = bool(rng.random() < 0.3)
    if has_porch:
        for x in range(x0, x1 + 1):
            c.set(x, 1, z0 - 1, mat.slab + "[type=bottom]")
        c.set(x0, 1, z0 - 1, mat.fence)
        c.set(x1, 1, z0 - 1, mat.fence)
        c.set(x0, 2, z0 - 1, mat.fence)
        c.set(x1, 2, z0 - 1, mat.fence)

    return c, {
        "family": "house",
        "size_class": size_class,
        "roof": roof,
        "floors": floors,
        "features": [f for f, on in (
            ("windows", has_windows), ("a door", True), ("a chimney", has_chimney),
            ("a porch", has_porch)) if on],
        "footprint": [w, l],
    }


def build_tower(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    round_ = bool(rng.random() < 0.5)
    size_class, d = _pick_size(rng, ("small", "medium", "large"))
    d = max(5, d // 2 * 2 + 1)
    height = int(d * rng.uniform(2.0, 4.0))
    top_style = str(rng.choice(["battlements", "cone", "dome", "flat"]))
    extra = d if top_style in ("cone", "dome") else 3
    c = Canvas(d + 4, height + extra + 2, d + 4)
    cx = cz = (d + 4) // 2
    r = d / 2

    if round_:
        c.cylinder(cx, 0, cz, r, height, mat.wall, hollow=True, thickness=1.0)
        c.cylinder(cx, 0, cz, r - 1, 1, mat.floor)
    else:
        x0, z0, x1, z1 = 2, 2, 2 + d - 1, 2 + d - 1
        c.hollow_box(x0, 0, z0, x1, height - 1, z1, mat.wall, floor=True, ceiling=False)
        c.fill(x0 + 1, 1, z0 + 1, x1 - 1, height - 1, z1 - 1, "minecraft:air")
        for px, pz in ((x0, z0), (x1, z0), (x0, z1), (x1, z1)):
            c.fill(px, 0, pz, px, height - 1, pz, mat.pillar)

    has_windows = False
    for y in range(4, height - 2, max(3, height // 5)):
        if round_:
            for ang in range(0, 360, 90):
                wx = int(round(cx + (r - 0.5) * math.cos(math.radians(ang))))
                wz = int(round(cz + (r - 0.5) * math.sin(math.radians(ang))))
                c.set(wx, y, wz, mat.glass)
                has_windows = True
        else:
            has_windows |= _window_band(c, mat, 2, 2 + d - 1, 2, 2 + d - 1, y, rng, spacing=2)

    dx = int(cx)
    c.fill(dx, 1, 2 if not round_ else int(cz - r), dx, 2, 2 if not round_ else int(cz - r),
           "minecraft:air")
    _door(mat, dx, 1, int(cz - r) if round_ else 2, c, "north")

    top = height
    if top_style == "battlements":
        if round_:
            c.cylinder(cx, top, cz, r + 0.5, 1, mat.trim, hollow=True)
            c.cylinder(cx, top, cz, r - 0.5, 1, mat.floor)
            for ang in range(0, 360, 45):
                bx = int(round(cx + (r + 0.2) * math.cos(math.radians(ang))))
                bz = int(round(cz + (r + 0.2) * math.sin(math.radians(ang))))
                c.set(bx, top + 1, bz, mat.wall)
        else:
            x0, z0, x1, z1 = 1, 1, 2 + d, 2 + d
            c.rect_outline(x0, z0, x1, z1, top, mat.trim)
            c.fill(x0 + 1, top, z0 + 1, x1 - 1, top, z1 - 1, mat.floor)
            for x in range(x0, x1 + 1, 2):
                c.set(x, top + 1, z0, mat.wall)
                c.set(x, top + 1, z1, mat.wall)
            for z in range(z0, z1 + 1, 2):
                c.set(x0, top + 1, z, mat.wall)
                c.set(x1, top + 1, z, mat.wall)
    elif top_style == "cone":
        c.cone(cx, top, cz, r + 1, d, mat.roof_stairs.replace("_stairs", "") or mat.wall)
        c.cone(cx, top, cz, r + 1, d, mat.trim)
    elif top_style == "dome":
        c.sphere(cx, top, cz, r + 1, mat.trim, hollow=True, half="top")
    else:
        c.cylinder(cx, top, cz, r + 0.5, 1, mat.roof_slab + "[type=bottom]") if round_ else \
            c.fill(1, top, 1, 2 + d, top, 2 + d, mat.roof_slab + "[type=bottom]")

    return c, {
        "family": "tower",
        "size_class": size_class,
        "shape": "round" if round_ else "square",
        "roof": top_style,
        "features": [f for f, on in (("windows", has_windows), ("a door", True)) if on],
        "footprint": [d, d],
        "height": height,
    }


def build_castle(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    size_class, span = _pick_size(rng, ("large", "huge"))
    span = max(20, span)
    wall_h = int(rng.integers(6, 10))
    tower_h = wall_h + int(rng.integers(4, 9))
    tr = int(rng.integers(2, 4))
    c = Canvas(span + 6, tower_h + 8, span + 6)
    x0, z0 = 3, 3
    x1, z1 = x0 + span - 1, z0 + span - 1

    c.fill(x0 - 1, 0, z0 - 1, x1 + 1, 0, z1 + 1, mat.floor)
    for y in range(1, wall_h + 1):
        c.rect_outline(x0, z0, x1, z1, y, mat.wall)
    for x in range(x0, x1 + 1, 2):
        c.set(x, wall_h + 1, z0, mat.wall)
        c.set(x, wall_h + 1, z1, mat.wall)
    for z in range(z0, z1 + 1, 2):
        c.set(x0, wall_h + 1, z, mat.wall)
        c.set(x1, wall_h + 1, z, mat.wall)
    c.rect_outline(x0, z0, x1, z1, wall_h, mat.trim)

    for cx, cz in ((x0, z0), (x1, z0), (x0, z1), (x1, z1)):
        c.cylinder(cx, 0, cz, tr, tower_h, mat.wall, hollow=True)
        c.cylinder(cx, tower_h, cz, tr + 0.5, 1, mat.trim, hollow=True)
        c.cone(cx, tower_h + 1, cz, tr + 0.5, tr + 3, mat.roof_stairs.replace("_stairs", ""))
        for y in range(4, tower_h - 1, 4):
            c.set(int(cx), y, int(cz - tr), mat.glass)

    gate_x = (x0 + x1) // 2
    c.fill(gate_x - 1, 1, z0, gate_x + 1, 4, z0, "minecraft:air")
    c.fill(gate_x - 2, 1, z0, gate_x - 2, wall_h, z0, mat.pillar)
    c.fill(gate_x + 2, 1, z0, gate_x + 2, wall_h, z0, mat.pillar)
    c.fill(gate_x - 1, 5, z0, gate_x + 1, 5, z0, mat.trim)

    keep = span // 3
    kx0, kz0 = (x0 + x1) // 2 - keep // 2, (z0 + z1) // 2 - keep // 2
    kh = wall_h + 4
    c.hollow_box(kx0, 1, kz0, kx0 + keep, kh, kz0 + keep, mat.wall, floor=True, ceiling=True)
    c.fill(kx0 + 1, 2, kz0 + 1, kx0 + keep - 1, kh - 1, kz0 + keep - 1, "minecraft:air")
    c.hip_roof(kx0, kh + 1, kz0, kx0 + keep, kz0 + keep, mat.roof_stairs)
    for y in (3, 6):
        _window_band(c, mat, kx0, kx0 + keep, kz0, kz0 + keep, y, rng, spacing=3)

    return c, {
        "family": "castle",
        "size_class": size_class,
        "features": ["four corner towers", "a gatehouse", "battlements", "a central keep"],
        "footprint": [span, span],
        "height": tower_h,
    }


def build_bridge(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    size_class, span = _pick_size(rng, ("medium", "large", "huge"))
    span = max(14, span * 2)
    width = int(rng.integers(3, 8))
    arched = bool(rng.random() < 0.65)
    rise = span // 5 if arched else 0
    c = Canvas(span + 2, rise + 10, width + 4)
    z0 = 2
    z1 = z0 + width - 1

    for i, x in enumerate(range(1, span + 1)):
        t = i / max(1, span - 1)
        y = 1 + int(round(rise * math.sin(math.pi * t))) if arched else 1
        c.fill(x, y, z0, x, y, z1, mat.floor)
        if arched and y > 1:
            c.fill(x, 0, z0, x, y - 1, z1, "minecraft:air")
        c.set(x, y + 1, z0 - 1, mat.fence)
        c.set(x, y + 1, z1 + 1, mat.fence)
        c.set(x, y, z0 - 1, mat.wall)
        c.set(x, y, z1 + 1, mat.wall)

    n_piers = max(2, span // 10)
    for k in range(n_piers):
        px = 1 + int((k + 0.5) * span / n_piers)
        t = (px - 1) / max(1, span - 1)
        top = 1 + int(round(rise * math.sin(math.pi * t))) if arched else 1
        c.fill(px, 0, z0 - 1, px, top - 1, z1 + 1, mat.pillar)

    lamps = bool(rng.random() < 0.5)
    if lamps:
        for x in range(3, span, max(4, span // 5)):
            t = (x - 1) / max(1, span - 1)
            y = 1 + int(round(rise * math.sin(math.pi * t))) if arched else 1
            c.fill(x, y + 1, z0 - 1, x, y + 3, z0 - 1, mat.fence)
            c.set(x, y + 4, z0 - 1, "minecraft:lantern[hanging=false]")
            c.fill(x, y + 1, z1 + 1, x, y + 3, z1 + 1, mat.fence)
            c.set(x, y + 4, z1 + 1, "minecraft:lantern[hanging=false]")

    return c, {
        "family": "bridge",
        "size_class": size_class,
        "shape": "arched" if arched else "flat",
        "features": ["railings"] + (["lanterns"] if lamps else []) + ["stone piers"],
        "footprint": [span, width],
    }


def build_pyramid(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    size_class, base = _pick_size(rng, ("medium", "large", "huge"))
    base = max(11, base // 2 * 2 + 1)
    stepped = bool(rng.random() < 0.5)
    c = Canvas(base + 2, base // 2 + 4, base + 2)
    c.pyramid(1, 0, 1, base, base, mat.wall, step=2 if stepped else 1)
    ex = (base + 2) // 2
    c.fill(ex - 1, 1, 1, ex + 1, 3, 1, "minecraft:air")
    c.fill(ex - 1, 1, 1, ex - 1, 3, 3, mat.pillar)
    c.fill(ex + 1, 1, 1, ex + 1, 3, 3, mat.pillar)
    c.fill(ex - 1, 4, 1, ex + 1, 4, 1, mat.trim)
    c.fill(ex, 1, 1, ex, 3, 4, "minecraft:air")
    if rng.random() < 0.5:
        c.set(ex, 5, 1, "minecraft:torch")
    return c, {
        "family": "pyramid",
        "size_class": size_class,
        "shape": "stepped" if stepped else "smooth",
        "features": ["an entrance"],
        "footprint": [base, base],
    }


def build_tree(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    wood = str(rng.choice(["oak", "spruce", "birch", "dark_oak", "acacia", "jungle", "cherry"]))
    canopy = str(rng.choice(["round", "conical", "flat_top", "layered"]))
    size_class, h = _pick_size(rng, ("small", "medium", "large"))
    h = max(6, h)
    r = max(2, h // 3)
    c = Canvas(2 * r + 5, h + r + 3, 2 * r + 5)
    cx = cz = (2 * r + 5) // 2
    log = f"minecraft:{wood}_log[axis=y]"
    leaf = f"minecraft:{wood}_leaves"
    c.fill(cx, 0, cz, cx, h, cz, log)
    if canopy == "round":
        c.sphere(cx, h, cz, r + 1, leaf)
    elif canopy == "conical":
        c.cone(cx, h - r, cz, r + 1, r + 3, leaf)
    elif canopy == "flat_top":
        c.cylinder(cx, h - 1, cz, r + 1, 2, leaf)
        c.cylinder(cx, h + 1, cz, r, 1, leaf)
    else:
        for i in range(3):
            c.cylinder(cx, h - 2 * i, cz, r + 1 - i * 0.6, 1, leaf)
    c.set(cx, h, cz, log)
    return c, {
        "family": "tree",
        "size_class": size_class,
        "material_override": wood.replace("_", " "),
        "shape": canopy.replace("_", " "),
        "features": ["a trunk", "a leafy canopy"],
        "footprint": [2 * r + 1, 2 * r + 1],
        "height": h,
    }


def build_well(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    r = int(rng.integers(2, 4))
    roofed = bool(rng.random() < 0.7)
    c = Canvas(2 * r + 5, 9, 2 * r + 5)
    cx = cz = (2 * r + 5) // 2
    c.cylinder(cx, 0, cz, r, 2, mat.wall, hollow=True)
    c.cylinder(cx, 0, cz, r - 0.5, 1, "minecraft:water")
    c.cylinder(cx, 2, cz, r, 1, mat.slab + "[type=bottom]", hollow=True)
    if roofed:
        for dx, dz in ((-r, -r), (r, -r), (-r, r), (r, r)):
            c.fill(cx + dx, 2, cz + dz, cx + dx, 5, cz + dz, mat.fence)
        c.hip_roof(cx - r, 6, cz - r, cx + r, cz + r, mat.roof_stairs, overhang=0)
        c.set(cx, 5, cz, "minecraft:chain")
        c.set(cx, 4, cz, "minecraft:cauldron")
    return c, {
        "family": "well",
        "size_class": "tiny",
        "features": ["a water basin"] + (["a wooden roof"] if roofed else []),
        "footprint": [2 * r + 1, 2 * r + 1],
    }


def build_windmill(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    r = int(rng.integers(3, 6))
    h = int(rng.integers(10, 20))
    blade_len = r + int(rng.integers(3, 7))
    c = Canvas(2 * (r + blade_len) + 5, h + blade_len + 4, 2 * r + 6)
    cx = (2 * (r + blade_len) + 5) // 2
    cz = (2 * r + 6) // 2
    c.cylinder(cx, 0, cz, r, h, mat.wall, hollow=True)
    c.cylinder(cx, 0, cz, r - 1, 1, mat.floor)
    c.cone(cx, h, cz, r + 1, r + 2, mat.roof_stairs.replace("_stairs", ""))
    _door(mat, cx, 1, int(cz - r), c, "north")
    for y in range(3, h - 2, 4):
        c.set(cx, y, int(cz - r), mat.glass)
    hub_y = h - 1
    hub_z = int(cz - r - 1)
    c.set(cx, hub_y, hub_z, mat.pillar)
    for ang in (0, 90, 180, 270):
        for i in range(1, blade_len + 1):
            bx = cx + int(round(i * math.cos(math.radians(ang))))
            by = hub_y + int(round(i * math.sin(math.radians(ang))))
            c.set(bx, by, hub_z, mat.trim)
            if i > 1:
                c.set(bx, by, hub_z - 1, "minecraft:white_wool")
    return c, {
        "family": "windmill",
        "size_class": "medium",
        "features": ["four sails", "a conical roof", "a door"],
        "footprint": [2 * r + 1, 2 * r + 1],
        "height": h,
    }


def build_lighthouse(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    r0 = int(rng.integers(3, 6))
    h = int(rng.integers(14, 28))
    c = Canvas(2 * r0 + 7, h + 9, 2 * r0 + 7)
    cx = cz = (2 * r0 + 7) // 2
    banded = bool(rng.random() < 0.6)
    for y in range(h):
        r = r0 * (1 - 0.35 * y / h)
        blk = mat.wall
        if banded and (y // 3) % 2 == 1:
            blk = "minecraft:red_concrete" if mat.key != "brick" else "minecraft:white_concrete"
        c.cylinder(cx, y, cz, r, 1, blk, hollow=True)
    rt = r0 * 0.65
    c.cylinder(cx, h, cz, rt + 1, 1, mat.trim)
    c.cylinder(cx, h + 1, cz, rt, 3, "minecraft:glass", hollow=True)
    c.cylinder(cx, h + 2, cz, rt - 1, 1, "minecraft:sea_lantern")
    c.cylinder(cx, h + 4, cz, rt + 1, 1, mat.roof_slab + "[type=bottom]")
    c.cone(cx, h + 5, cz, rt, 3, mat.trim)
    for ang in range(0, 360, 45):
        bx = int(round(cx + (rt + 1) * math.cos(math.radians(ang))))
        bz = int(round(cz + (rt + 1) * math.sin(math.radians(ang))))
        c.set(bx, h + 1, bz, mat.fence)
    _door(mat, cx, 1, int(cz - r0), c, "north")
    return c, {
        "family": "lighthouse",
        "size_class": "large",
        "features": ["a glass lamp room", "a railing", "a tapered tower"]
        + (["painted bands"] if banded else []),
        "footprint": [2 * r0 + 1, 2 * r0 + 1],
        "height": h,
    }


def build_temple(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    size_class, w = _pick_size(rng, ("medium", "large"))
    w = max(9, w // 2 * 2 + 1)
    l = int(w * rng.uniform(1.2, 1.8)) // 2 * 2 + 1  # noqa: E741
    col_h = int(rng.integers(5, 8))
    c = Canvas(w + 6, col_h + w // 2 + 6, l + 6)
    x0, z0 = 3, 3
    x1, z1 = x0 + w - 1, z0 + l - 1
    for step in range(3):
        c.fill(x0 - 2 + step, step, z0 - 2 + step, x1 + 2 - step, step, z1 + 2 - step, mat.floor)
    base = 3
    for x in range(x0, x1 + 1, 2):
        for z in (z0, z1):
            c.fill(x, base, z, x, base + col_h - 1, z, mat.pillar)
    for z in range(z0, z1 + 1, 2):
        for x in (x0, x1):
            c.fill(x, base, z, x, base + col_h - 1, z, mat.pillar)
    top = base + col_h
    c.fill(x0 - 1, top, z0 - 1, x1 + 1, top, z1 + 1, mat.trim)
    c.gable_roof(x0 - 1, top + 1, z0 - 1, x1 + 1, z1 + 1, mat.roof_stairs, mat.roof_slab,
                 axis="z", overhang=0)
    inner = bool(rng.random() < 0.6)
    if inner:
        c.hollow_box(x0 + 2, base, z0 + 2, x1 - 2, top - 1, z1 - 2, mat.wall,
                     floor=False, ceiling=False)
        c.fill(x0 + 3, base, z0 + 3, x1 - 3, top - 1, z1 - 3, "minecraft:air")
        dx = (x0 + x1) // 2
        c.fill(dx, base, z0 + 2, dx, base + 1, z0 + 2, "minecraft:air")
    return c, {
        "family": "temple",
        "size_class": size_class,
        "features": ["stone columns", "a stepped platform", "a triangular pediment"]
        + (["an inner chamber"] if inner else []),
        "footprint": [w, l],
    }


def build_dome(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    r = int(rng.integers(5, 12))
    drum = int(rng.integers(3, 9))
    c = Canvas(2 * r + 5, drum + r + 5, 2 * r + 5)
    cx = cz = (2 * r + 5) // 2
    c.cylinder(cx, 0, cz, r, 1, mat.floor)
    c.cylinder(cx, 1, cz, r, drum, mat.wall, hollow=True)
    c.cylinder(cx, 1, cz, r - 1, 1, mat.floor)
    glass_dome = bool(rng.random() < 0.4)
    c.sphere(cx, 1 + drum, cz, r, "minecraft:glass" if glass_dome else mat.trim,
             hollow=True, half="top")
    c.cylinder(cx, 1 + drum, cz, r + 0.5, 1, mat.trim, hollow=True)
    for ang in range(0, 360, 45):
        wx = int(round(cx + (r - 0.5) * math.cos(math.radians(ang))))
        wz = int(round(cz + (r - 0.5) * math.sin(math.radians(ang))))
        c.fill(wx, 3, wz, wx, min(drum, 5), wz, mat.glass)
    _door(mat, cx, 1, int(cz - r), c, "north")
    return c, {
        "family": "observatory" if glass_dome else "domed hall",
        "size_class": "large",
        "features": ["a hemispherical dome", "tall windows"]
        + (["a glass roof"] if glass_dome else []),
        "footprint": [2 * r + 1, 2 * r + 1],
    }


def build_wall_segment(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    length = int(rng.integers(16, 40))
    h = int(rng.integers(5, 10))
    thick = int(rng.integers(2, 4))
    gate = bool(rng.random() < 0.5)
    c = Canvas(length + 2, h + 6, thick + 6)
    z0 = 3
    z1 = z0 + thick - 1
    c.fill(1, 0, z0, length, h - 1, z1, mat.wall)
    c.fill(1, h, z0, length, h, z1, mat.floor)
    for x in range(1, length + 1, 2):
        c.set(x, h + 1, z0, mat.wall)
        c.set(x, h + 1, z1, mat.wall)
    for x in range(1, length + 1, max(6, length // 4)):
        c.fill(x, 0, z0 - 1, x, h, z0 - 1, mat.pillar)
    if gate:
        gx = length // 2
        c.fill(gx - 1, 0, z0, gx + 1, 3, z1, "minecraft:air")
        c.fill(gx - 2, 0, z0, gx - 2, h, z1, mat.pillar)
        c.fill(gx + 2, 0, z0, gx + 2, h, z1, mat.pillar)
        c.fill(gx - 1, 4, z0, gx + 1, 4, z1, mat.trim)
    return c, {
        "family": "wall",
        "size_class": "large",
        "features": ["battlements", "buttresses"] + (["a gateway"] if gate else []),
        "footprint": [length, thick],
        "height": h,
    }


def build_statue(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    h = int(rng.integers(9, 20))
    colour_name = str(rng.choice(list(COLOUR_BLOCKS)))
    body = f"minecraft:{COLOUR_BLOCKS[colour_name]}_concrete"
    w = max(5, h // 3)
    c = Canvas(w * 2 + 5, h + 6, w * 2 + 5)
    cx = cz = (w * 2 + 5) // 2
    for step in range(2):
        c.fill(cx - w + step, step, cz - w + step, cx + w - step, step, cz + w - step, mat.floor)
    base = 2
    legs = w // 2
    c.fill(cx - legs, base, cz, cx - legs, base + h // 3, cz, body)
    c.fill(cx + legs, base, cz, cx + legs, base + h // 3, cz, body)
    torso_y = base + h // 3
    c.fill(cx - legs, torso_y, cz - 1, cx + legs, torso_y + h // 3, cz + 1, body)
    head_y = torso_y + h // 3 + 1
    c.fill(cx - 1, head_y, cz - 1, cx + 1, head_y + 2, cz + 1, body)
    arms_up = bool(rng.random() < 0.5)
    for side in (-1, 1):
        ax = cx + side * (legs + 1)
        if arms_up:
            c.fill(ax, torso_y, cz, ax, head_y + 2, cz, body)
        else:
            c.fill(ax, torso_y + h // 6, cz, ax + side * 2, torso_y + h // 6, cz, body)
    return c, {
        "family": "statue",
        "size_class": "medium",
        "material_override": f"{colour_name} concrete",
        "features": ["a stone plinth"] + (["raised arms"] if arms_up else ["outstretched arms"]),
        "footprint": [2 * w + 1, 2 * w + 1],
        "height": h,
    }


def build_barn(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    w = int(rng.integers(9, 15))
    l = int(w * rng.uniform(1.4, 2.2))  # noqa: E741
    h = int(rng.integers(6, 9))
    c = Canvas(w + 4, h + w // 2 + 4, l + 4)
    x0, z0 = 2, 2
    x1, z1 = x0 + w - 1, z0 + l - 1
    c.fill(x0, 0, z0, x1, 0, z1, mat.floor)
    c.hollow_box(x0, 1, z0, x1, h, z1, mat.wall, floor=False, ceiling=False)
    c.fill(x0 + 1, 1, z0 + 1, x1 - 1, h, z1 - 1, "minecraft:air")
    for x in range(x0, x1 + 1, 3):
        c.fill(x, 1, z0, x, h, z0, mat.pillar)
        c.fill(x, 1, z1, x, h, z1, mat.pillar)
    dx = (x0 + x1) // 2
    c.fill(dx - 1, 1, z0, dx + 1, 4, z0, "minecraft:air")
    c.fill(dx - 1, 1, z0, dx - 1, 4, z0, mat.trim)
    c.fill(dx + 1, 1, z0, dx + 1, 4, z0, mat.trim)
    c.gable_roof(x0, h + 1, z0, x1, z1, mat.roof_stairs, mat.roof_slab, axis="x")
    loft = bool(rng.random() < 0.5)
    if loft:
        c.fill(dx, h + 1, z0 - 1, dx, h + 2, z0 - 1, mat.trim)
    return c, {
        "family": "barn",
        "size_class": "large",
        "features": ["large double doors", "a pitched roof"] + (["a hayloft"] if loft else []),
        "footprint": [w, l],
    }


def build_ship(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    length = int(rng.integers(16, 34))
    beam = int(rng.integers(5, 10))
    mast_h = int(rng.integers(8, 16))
    c = Canvas(beam + 6, mast_h + 8, length + 4)
    cx = (beam + 6) // 2
    hull = mat.wall
    for i, z in enumerate(range(2, 2 + length)):
        t = i / max(1, length - 1)
        half = max(1, int(round((beam / 2) * math.sin(math.pi * min(1.0, t * 1.15 + 0.08)))))
        for y in range(0, 4):
            c.fill(cx - half, y, z, cx + half, y, z, hull)
            if y >= 1:
                c.fill(cx - half + 1, y, z, cx + half - 1, y, z, "minecraft:air")
        c.fill(cx - half + 1, 0, z, cx + half - 1, 0, z, mat.floor)
        c.set(cx - half, 4, z, mat.fence)
        c.set(cx + half, 4, z, mat.fence)
    mz = 2 + length // 2
    c.fill(cx, 4, mz, cx, 4 + mast_h, mz, mat.pillar)
    for sail_y in range(6, 4 + mast_h, 4):
        span = max(2, beam // 2)
        c.fill(cx - span, sail_y, mz, cx + span, sail_y, mz, mat.trim)
        c.fill(cx - span, sail_y + 1, mz, cx + span, sail_y + 3, mz, "minecraft:white_wool")
    c.set(cx, 5 + mast_h, mz, "minecraft:white_banner[rotation=0]")
    return c, {
        "family": "ship",
        "size_class": "large",
        "features": ["a curved hull", "a tall mast", "square sails", "a deck railing"],
        "footprint": [beam, length],
        "height": mast_h + 4,
    }


def build_fountain(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    r = int(rng.integers(4, 9))
    tiers = int(rng.integers(2, 4))
    c = Canvas(2 * r + 5, tiers * 3 + 5, 2 * r + 5)
    cx = cz = (2 * r + 5) // 2
    c.cylinder(cx, 0, cz, r + 1, 1, mat.floor)
    c.cylinder(cx, 1, cz, r, 1, mat.wall, hollow=True)
    c.cylinder(cx, 1, cz, r - 1, 1, "minecraft:water")
    c.cylinder(cx, 1, cz, r, 1, mat.slab + "[type=bottom]", hollow=True)
    for t in range(1, tiers):
        rr = max(1.0, r - t * (r / (tiers + 0.5)))
        y = 1 + t * 2
        c.cylinder(cx, y - 1, cz, rr * 0.5, 2, mat.pillar)
        c.cylinder(cx, y + 1, cz, rr, 1, mat.slab + "[type=bottom]")
        c.cylinder(cx, y + 1, cz, rr - 1, 1, "minecraft:water")
    c.set(cx, 1 + tiers * 2, cz, "minecraft:water")
    for ang in range(0, 360, 90):
        lx = int(round(cx + (r + 1) * math.cos(math.radians(ang))))
        lz = int(round(cz + (r + 1) * math.sin(math.radians(ang))))
        c.fill(lx, 1, lz, lx, 3, lz, mat.fence)
        c.set(lx, 4, lz, "minecraft:lantern[hanging=false]")
    return c, {
        "family": "fountain",
        "size_class": "medium",
        "features": [f"{tiers} tiers", "flowing water", "lanterns"],
        "footprint": [2 * r + 1, 2 * r + 1],
    }


def build_arch(rng: np.random.Generator, mat: Material) -> tuple[Canvas, dict]:
    span = int(rng.integers(7, 18))
    h = int(rng.integers(8, 18))
    thick = int(rng.integers(2, 5))
    c = Canvas(span + 6, h + 6, thick + 4)
    x0 = 3
    x1 = x0 + span - 1
    z0 = 2
    z1 = z0 + thick - 1
    pier = max(2, span // 6)
    c.fill(x0 - pier, 0, z0, x0 - 1, h, z1, mat.wall)
    c.fill(x1 + 1, 0, z0, x1 + pier, h, z1, mat.wall)
    cxm = (x0 + x1) / 2
    rad = span / 2
    for x in range(x0, x1 + 1):
        dy = math.sqrt(max(0.0, rad**2 - (x - cxm) ** 2))
        top = int(round(h - rad + dy))
        c.fill(x, top, z0, x, h, z1, mat.wall)
    c.fill(x0 - pier, h + 1, z0 - 1, x1 + pier, h + 1, z1 + 1, mat.trim)
    for x in range(x0 - pier, x1 + pier + 1, 2):
        c.set(x, h + 2, z0 - 1, mat.wall)
        c.set(x, h + 2, z1 + 1, mat.wall)
    return c, {
        "family": "archway",
        "size_class": "medium",
        "features": ["a semicircular arch", "thick piers", "a cornice"],
        "footprint": [span + 2 * pier, thick],
        "height": h,
    }


FAMILIES: dict[str, Callable[[np.random.Generator, Material], tuple[Canvas, dict]]] = {
    "house": build_house,
    "tower": build_tower,
    "castle": build_castle,
    "bridge": build_bridge,
    "pyramid": build_pyramid,
    "tree": build_tree,
    "well": build_well,
    "windmill": build_windmill,
    "lighthouse": build_lighthouse,
    "temple": build_temple,
    "dome": build_dome,
    "wall": build_wall_segment,
    "statue": build_statue,
    "barn": build_barn,
    "ship": build_ship,
    "fountain": build_fountain,
    "arch": build_arch,
}

#: Relative sampling weight per family.  Houses and towers dominate real builds,
#: so the prior matches; rare families still appear often enough to learn.
FAMILY_WEIGHTS: dict[str, float] = {
    "house": 4.0, "tower": 3.0, "tree": 2.0, "bridge": 1.5, "temple": 1.5,
    "castle": 1.2, "barn": 1.2, "windmill": 1.0, "lighthouse": 1.0, "dome": 1.0,
    "pyramid": 1.0, "well": 1.0, "wall": 1.0, "statue": 1.0, "ship": 1.0,
    "fountain": 1.0, "arch": 1.0,
}


# --------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------


class BuildGenerator:
    """Samples ``(structure, caption, attributes)`` triples deterministically from a seed."""

    def __init__(
        self,
        *,
        families: list[str] | None = None,
        materials: list[str] | None = None,
        max_extent: int = 64,
        caption_style: str = "mixed",
    ) -> None:
        self.families = families or list(FAMILIES)
        unknown = set(self.families) - set(FAMILIES)
        if unknown:
            raise ValueError(f"unknown families: {sorted(unknown)}")
        self.materials = materials or list(MATERIALS)
        self.max_extent = max_extent
        self.caption_style = caption_style
        w = np.asarray([FAMILY_WEIGHTS.get(f, 1.0) for f in self.families], dtype=np.float64)
        self._p = w / w.sum()

    def generate(self, seed: int) -> Sample:
        rng = np.random.default_rng(seed)
        for _attempt in range(8):
            family = str(rng.choice(self.families, p=self._p))
            mat = get_material(str(rng.choice(self.materials)))
            canvas, attrs = FAMILIES[family](rng, mat)
            st = canvas.to_structure().crop_to_content()
            if max(st.size) <= self.max_extent and st.n_solid >= 8:
                break
        else:  # pragma: no cover - the retry loop essentially always succeeds
            st = canvas.to_structure().crop_to_content()

        # The family's own size_class describes the *parameter* it sampled, not
        # the finished build -- a "small" tower is still four times as tall as
        # it is wide.  Relabel from the actual extent so the caption cannot
        # promise a size the geometry does not have.
        attrs["size_class"] = size_class_for(max(st.size))
        attrs.setdefault("family", family)
        override = attrs.get("material_override")
        attrs["material"] = override or str(rng.choice(mat.caption_names))
        attrs["material_key"] = "override" if override else mat.key
        # A build that overrides its material (a coloured statue, a species of
        # tree) must not inherit the base palette's colour word, or the caption
        # contradicts itself.
        attrs["colour"] = "" if override else mat.colour
        attrs["style"] = mat.style
        attrs["size"] = list(st.size)
        attrs["n_solid"] = st.n_solid
        attrs["seed"] = int(seed)
        caption = realise_caption(attrs, rng, style=self.caption_style)
        st.metadata.update({"name": f"{family}_{seed}", "caption": caption, "source": "procedural"})
        return Sample(st, caption, attrs)

    def __iter__(self):  # pragma: no cover - convenience
        i = 0
        while True:
            yield self.generate(i)
            i += 1


def generate_sample(seed: int, **kwargs) -> Sample:
    """Convenience wrapper: one sample from a fresh generator."""
    return BuildGenerator(**kwargs).generate(seed)
