"""Recompute the block-state properties the model deliberately does not predict.

:mod:`text2mc.blocks.registry` strips ``DERIVED_PROPERTIES`` on ingest -- fence
and wall connection flags, glass-pane joins, stair corner ``shape``, ``snowy``,
leaf ``persistent``.  That is the right call for training: those properties are
a deterministic function of the *neighbourhood*, so asking a generative model to
predict them wastes capacity on a problem a rule pass solves exactly.

This module is that rule pass.  It runs once on a sampled volume, immediately
before writing a schematic, and it is the difference between a build that looks
like Minecraft and one where every fence post is a lonely stump and every
staircase corner has a notch missing.

The rules mirror ``net.minecraft.world.level.block`` behaviour closely enough
that a player cannot tell; where vanilla consults world state we cannot see
(light level, biome, fluid ticks) we take the visually neutral choice.

Everything is vectorised over the whole volume -- a 64^3 build fixes up in a few
milliseconds.
"""

from __future__ import annotations

import re

import numpy as np

from ..structure import Structure
from .registry import format_state, parse_state

__all__ = [
    "fix_derived_states",
    "classify",
    "floating_fraction",
    "drop_floating_blocks",
    "settle_gravity_blocks",
]

# --------------------------------------------------------------------------------------
# Block classification
# --------------------------------------------------------------------------------------

_CLASS_CODES = {
    "air": 0, "full": 1, "fence": 2, "wall": 3, "pane": 4,
    "stairs": 5, "slab": 6, "gate": 7, "thin": 8, "other": 9,
}
AIR_C, FULL_C, FENCE_C, WALL_C, PANE_C, STAIRS_C, SLAB_C, GATE_C, THIN_C, OTHER_C = range(10)

_SUFFIX_CLASS: list[tuple[str, str]] = [
    ("_fence_gate", "gate"),
    ("_fence", "fence"),
    ("_wall", "wall"),
    ("_stairs", "stairs"),
    ("_slab", "slab"),
    ("_pane", "pane"),
    ("_bars", "pane"),
    ("_door", "thin"),
    ("_trapdoor", "thin"),
    ("_sign", "thin"),
    ("_button", "thin"),
    ("_pressure_plate", "thin"),
    ("_carpet", "thin"),
    ("_torch", "thin"),
    ("_banner", "thin"),
    ("_candle", "thin"),
    ("_rod", "thin"),
    ("_head", "thin"),
    ("_skull", "thin"),
    ("_sapling", "thin"),
    ("_layer", "thin"),
]

#: Full cubes whose names give no hint.
_EXPLICIT_FULL = frozenset(
    """stone granite diorite andesite deepslate tuff calcite dripstone_block cobblestone bedrock
    dirt coarse_dirt rooted_dirt podzol mycelium grass_block mud packed_mud sand red_sand gravel
    clay sandstone red_sandstone obsidian crying_obsidian netherrack basalt blackstone magma_block
    soul_sand soul_soil glowstone sea_lantern shroomlight ochre_froglight verdant_froglight
    pearlescent_froglight prismarine terracotta glass tinted_glass ice packed_ice blue_ice
    snow_block bricks sponge wet_sponge melon pumpkin carved_pumpkin jack_o_lantern hay_block
    target dried_kelp_block sculk crafting_table furnace blast_furnace smoker bookshelf
    chiseled_bookshelf jukebox note_block dispenser dropper observer piston sticky_piston
    barrel loom smithing_table fletching_table cartography_table beehive bee_nest mushroom_stem
    dirt_path farmland moss_block budding_amethyst""".split()
)

_FULL_SUFFIX_RE = re.compile(
    r"(_planks|_log|_wood|_stem|_hyphae|_block|_bricks|_tiles|_concrete|_wool|_terracotta"
    r"|_ore|_glass|_copper|_shulker_box|_command_block)$"
)

_AIR_NAMES = frozenset({"minecraft:air", "minecraft:cave_air", "minecraft:void_air"})


def classify(state: str) -> str:
    """Map a block state string to a coarse structural class.

    Returns one of ``air``, ``full``, ``fence``, ``wall``, ``pane``, ``stairs``,
    ``slab``, ``gate``, ``thin``, ``other``.
    """
    name, _ = parse_state(state)
    if name in _AIR_NAMES:
        return "air"
    short = name.split(":", 1)[1]
    for suffix, cls in _SUFFIX_CLASS:
        if short.endswith(suffix):
            return cls
    if short in ("iron_bars", "glass_pane"):
        return "pane"
    if short == "redstone_wire":
        return "thin"
    if short in _EXPLICIT_FULL:
        return "full"
    if "leaves" in short:  # transparent: not a connection anchor
        return "other"
    if _FULL_SUFFIX_RE.search(short):
        return "full"
    return "other"


# --------------------------------------------------------------------------------------
# Direction bookkeeping
# --------------------------------------------------------------------------------------

#: Facing codes.  Bit 1 selects the axis (0 = Z/north-south, 1 = X/west-east),
#: so two facings are perpendicular iff ``(a >> 1) != (b >> 1)``.
_FACING_CODE = {"north": 0, "south": 1, "west": 2, "east": 3}
_DIRS: dict[str, tuple[int, int]] = {  # (dz, dx) in [y, z, x] index space
    "north": (-1, 0),
    "south": (1, 0),
    "west": (0, -1),
    "east": (0, 1),
}
_OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}
#: ``facing.rotateYCCW()`` -- counter-clockwise viewed from above.
_CCW = {"north": "west", "west": "south", "south": "east", "east": "north"}


def _shift_h(arr: np.ndarray, direction: str, fill) -> np.ndarray:
    """Neighbour grid in a horizontal direction, edge-padded with ``fill``."""
    dz, dx = _DIRS[direction]
    out = np.full_like(arr, fill)
    _, l, w = arr.shape  # noqa: E741
    zs_src, zs_dst = slice(max(0, dz), l + min(0, dz)), slice(max(0, -dz), l + min(0, -dz))
    xs_src, xs_dst = slice(max(0, dx), w + min(0, dx)), slice(max(0, -dx), w + min(0, -dx))
    out[:, zs_dst, xs_dst] = arr[:, zs_src, xs_src]
    return out


def _shift_y(arr: np.ndarray, dy: int, fill) -> np.ndarray:
    out = np.full_like(arr, fill)
    h = arr.shape[0]
    out[slice(max(0, -dy), h + min(0, -dy))] = arr[slice(max(0, dy), h + min(0, dy))]
    return out


# --------------------------------------------------------------------------------------
# The fixup pass
# --------------------------------------------------------------------------------------


class _PaletteWriter:
    """Applies per-cell property overrides, growing the palette on demand."""

    def __init__(self, palette: list[str], blocks: np.ndarray) -> None:
        self.palette = list(palette)
        self.index = {s: i for i, s in enumerate(self.palette)}
        self.out = blocks.astype(np.int32, copy=True)

    def apply(self, mask: np.ndarray, updates: dict[str, tuple[list[str], np.ndarray]]) -> None:
        """``updates`` maps a property name to ``(value_table, code_grid)``."""
        if not mask.any():
            return
        prop_names = sorted(updates)
        base = self.out[mask].astype(np.int64)
        cols = [updates[p][1][mask].astype(np.int64) for p in prop_names]
        keys = np.stack([base] + cols, axis=1)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        new_ids = np.empty(len(uniq), dtype=np.int32)
        for i, row in enumerate(uniq):
            name, props = parse_state(self.palette[int(row[0])])
            for j, prop in enumerate(prop_names):
                props[prop] = updates[prop][0][int(row[j + 1])]
            state = format_state(name, props)
            got = self.index.get(state)
            if got is None:
                got = len(self.palette)
                self.index[state] = got
                self.palette.append(state)
            new_ids[i] = got
        self.out[mask] = new_ids[inv.reshape(-1)]


_BOOL = ["false", "true"]
_WALL_SIDE = ["none", "low", "tall"]
_STAIR_SHAPE = ["straight", "inner_left", "inner_right", "outer_left", "outer_right"]


def fix_derived_states(
    structure: Structure,
    *,
    connect: bool = True,
    stair_shapes: bool = True,
    snowy: bool = True,
    leaves: bool = True,
) -> Structure:
    """Return a copy of ``structure`` with derived block-state properties filled in.

    The palette expands (one ``oak_fence`` entry can become up to 16), then is
    compacted again on return.
    """
    idx = structure.blocks
    palette = list(structure.palette)
    names = [parse_state(s)[0] for s in palette]

    cls_lut = np.asarray([_CLASS_CODES[classify(s)] for s in palette], dtype=np.int8)
    cls_arr = cls_lut[idx]
    w = _PaletteWriter(palette, idx)

    # -- fences / panes / bars: boolean side flags -------------------------------------
    if connect:
        for target, extra_anchors in ((FENCE_C, (FENCE_C, GATE_C)), (PANE_C, (PANE_C,))):
            sel = cls_arr == target
            if not sel.any():
                continue
            updates = {}
            for d in _DIRS:
                nb = _shift_h(cls_arr, d, np.int8(AIR_C))
                conn = (nb == FULL_C) | (nb == WALL_C)
                for extra in extra_anchors:
                    conn |= nb == extra
                updates[d] = (_BOOL, conn.astype(np.int8))
            w.apply(sel, updates)

    # -- walls: three-valued sides plus the centre post --------------------------------
    if connect:
        sel = cls_arr == WALL_C
        if sel.any():
            above = _shift_y(cls_arr, 1, np.int8(AIR_C))
            sides: dict[str, np.ndarray] = {}
            n_conn = np.zeros(cls_arr.shape, dtype=np.int8)
            for d in _DIRS:
                nb = _shift_h(cls_arr, d, np.int8(AIR_C))
                conn = (nb == FULL_C) | (nb == WALL_C) | (nb == GATE_C)
                # Vanilla raises a wall arm to "tall" when something rests on top.
                tall = conn & (above != AIR_C)
                sides[d] = np.where(conn, np.where(tall, 2, 1), 0).astype(np.int8)
                n_conn += conn.astype(np.int8)
            straight = (
                ((sides["north"] > 0) & (sides["south"] > 0))
                | ((sides["east"] > 0) & (sides["west"] > 0))
            ) & (n_conn == 2)
            up = ~(straight & (above == AIR_C))
            w.apply(
                sel,
                {**{d: (_WALL_SIDE, sides[d]) for d in _DIRS}, "up": (_BOOL, up.astype(np.int8))},
            )

    # -- stairs: inner/outer corner shapes ---------------------------------------------
    if stair_shapes:
        facing_lut = np.asarray(
            [_FACING_CODE.get(parse_state(s)[1].get("facing", ""), -1) for s in palette],
            dtype=np.int8,
        )
        half_lut = np.asarray(
            [1 if parse_state(s)[1].get("half") == "top" else 0 for s in palette], dtype=np.int8
        )
        f_arr, h_arr = facing_lut[idx], half_lut[idx]
        is_stair = cls_arr == STAIRS_C
        if is_stair.any():
            shape = np.zeros(cls_arr.shape, dtype=np.int8)
            for d, code in _FACING_CODE.items():
                mine = is_stair & (f_arr == code)
                if not mine.any():
                    continue
                ccw = _FACING_CODE[_CCW[d]]
                fr_c = _shift_h(cls_arr, d, np.int8(AIR_C))
                fr_f = _shift_h(f_arr, d, np.int8(-1))
                fr_h = _shift_h(h_arr, d, np.int8(-1))
                bk = _OPPOSITE[d]
                bk_c = _shift_h(cls_arr, bk, np.int8(AIR_C))
                bk_f = _shift_h(f_arr, bk, np.int8(-1))
                bk_h = _shift_h(h_arr, bk, np.int8(-1))

                # Outer corner: the stair ahead turns away from us.
                outer = mine & (fr_c == STAIRS_C) & (fr_f >= 0) & ((fr_f >> 1) != (code >> 1))
                outer &= fr_h == h_arr
                shape = np.where(outer, np.where(fr_f == ccw, 3, 4), shape)
                # Inner corner: the stair behind turns into us; takes precedence.
                inner = mine & (bk_c == STAIRS_C) & (bk_f >= 0) & ((bk_f >> 1) != (code >> 1))
                inner &= bk_h == h_arr
                shape = np.where(inner, np.where(bk_f == ccw, 1, 2), shape)
            w.apply(is_stair, {"shape": (_STAIR_SHAPE, shape)})

    # -- snowy grass / podzol ----------------------------------------------------------
    if snowy:
        snowables = [
            i for i, n in enumerate(names)
            if n in {"minecraft:grass_block", "minecraft:podzol", "minecraft:mycelium"}
        ]
        if snowables:
            sel = np.isin(idx, snowables)
            if sel.any():
                snow_ids = [
                    i for i, n in enumerate(names)
                    if n in {"minecraft:snow", "minecraft:snow_block", "minecraft:powder_snow"}
                ]
                is_snow = np.isin(idx, snow_ids) if snow_ids else np.zeros(idx.shape, dtype=bool)
                above = _shift_y(is_snow.astype(np.int8), 1, np.int8(0))
                w.apply(sel, {"snowy": (_BOOL, above)})

    # -- leaves: mark player-placed so they never decay --------------------------------
    if leaves:
        leaf_ids = [i for i, n in enumerate(names) if n.endswith("_leaves")]
        if leaf_ids:
            sel = np.isin(idx, leaf_ids)
            if sel.any():
                w.apply(sel, {"persistent": (_BOOL, np.ones(idx.shape, dtype=np.int8))})

    dtype = np.uint16 if len(w.palette) < 65536 else np.int32
    return Structure(
        w.out.astype(dtype),
        w.palette,
        structure.offset,
        dict(structure.block_entities),
        dict(structure.metadata),
    ).compact_palette()


# --------------------------------------------------------------------------------------
# Structural sanity passes
# --------------------------------------------------------------------------------------


def _connected_to_ground(solid: np.ndarray) -> np.ndarray:
    """6-connected flood fill upward from the bottom layer through solid cells."""
    reach = np.zeros_like(solid, dtype=bool)
    reach[0] = solid[0]
    if not reach.any():
        return reach
    n = int(reach.sum())
    while True:
        grown = reach.copy()
        grown[1:] |= reach[:-1]
        grown[:-1] |= reach[1:]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        grown[:, :, 1:] |= reach[:, :, :-1]
        grown[:, :, :-1] |= reach[:, :, 1:]
        grown &= solid
        m = int(grown.sum())
        if m == n:
            return grown
        reach, n = grown, m


def floating_fraction(structure: Structure) -> float:
    """Fraction of solid blocks not 6-connected to the ground plane.

    A cheap unsupervised quality signal that needs no reference data: authored
    builds sit near 0, and a model that has learned texture but not structure
    drifts upward.  Tracked every eval step in :mod:`text2mc.eval`.
    """
    solid = structure.solid_mask
    n = int(solid.sum())
    if n == 0:
        return 0.0
    return 1.0 - float(_connected_to_ground(solid).sum()) / n


def drop_floating_blocks(structure: Structure) -> Structure:
    """Delete solid blocks not connected to the ground plane.

    A last-resort cleanup for *samples*.  Never apply it to training data: a
    legitimately floating island would be destroyed.
    """
    st = structure.normalize_palette()
    solid = st.solid_mask
    keep = _connected_to_ground(solid)
    out = st.blocks.copy()
    out[solid & ~keep] = 0  # index 0 is air after normalize_palette
    return Structure(out, list(st.palette), st.offset, {}, dict(st.metadata)).compact_palette()


_GRAVITY_RE = re.compile(r"(^|_)(sand|gravel|concrete_powder|anvil|dragon_egg)$")


def settle_gravity_blocks(structure: Structure) -> Structure:
    """Let sand/gravel fall until supported, matching in-game behaviour.

    Without this a generated beach house rains sand the moment a player loads
    the chunk.  Applied to samples, never to training data.
    """
    st = structure.normalize_palette()
    names = [parse_state(s)[0].split(":", 1)[1] for s in st.palette]
    grav = np.asarray([bool(_GRAVITY_RE.search(n)) for n in names], dtype=bool)
    out = st.blocks.copy()
    solid = st.solid_mask.copy()
    # One bottom-up sweep drops each block a single level, so sweep until the
    # column settles.  Bounded by the height, and each sweep is pure numpy.
    for _ in range(out.shape[0]):
        moved = False
        for y in range(1, out.shape[0]):
            falls = grav[out[y]] & solid[y] & ~solid[y - 1]
            if not falls.any():
                continue
            out[y - 1][falls] = out[y][falls]
            out[y][falls] = 0
            solid[y - 1] |= falls
            solid[y] &= ~falls
            moved = True
        if not moved:
            break
    return Structure(out, list(st.palette), st.offset, {}, dict(st.metadata)).compact_palette()
