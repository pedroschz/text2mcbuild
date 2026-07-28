"""Material palettes: coherent block sets that a builder would actually use together.

Each :class:`Material` bundles the blocks needed to build *anything* in a single
visual style -- wall, floor, roof stairs and slabs, pillars, trim, glass, door,
fence, and a light source.  The build grammar in
:mod:`text2mc.data.procedural` then works in terms of roles ("wall", "roof")
and stays completely independent of the style, so adding a palette multiplies
the dataset rather than adding to it.

``caption_names`` gives several natural ways a human would refer to the style,
so the generated text is not a single memorisable string per palette.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["Material", "MATERIALS", "get_material", "material_names"]


@dataclass(frozen=True)
class Material:
    key: str
    caption_names: tuple[str, ...]
    wall: str
    floor: str
    roof_stairs: str
    roof_slab: str
    pillar: str
    trim: str
    stairs: str
    slab: str
    fence: str
    door: str
    glass: str = "minecraft:glass_pane"
    light: str = "minecraft:torch"
    accent: str = "minecraft:oak_planks"
    #: Broad colour word for captions ("grey", "warm brown", "white").
    colour: str = ""
    #: Coarse style tag used for caption adjectives and for stratified eval.
    style: str = "rustic"
    tags: tuple[str, ...] = field(default_factory=tuple)


def _wood(key: str, names: tuple[str, ...], colour: str, *, leaves: str | None = None) -> Material:
    return Material(
        key=key,
        caption_names=names,
        wall=f"minecraft:{key}_planks",
        floor=f"minecraft:{key}_planks",
        roof_stairs=f"minecraft:{key}_stairs",
        roof_slab=f"minecraft:{key}_slab",
        pillar=f"minecraft:{key}_log",
        trim=f"minecraft:stripped_{key}_log",
        stairs=f"minecraft:{key}_stairs",
        slab=f"minecraft:{key}_slab",
        fence=f"minecraft:{key}_fence",
        door=f"minecraft:{key}_door",
        accent=f"minecraft:{key}_log",
        colour=colour,
        style="rustic",
        tags=("wood", leaves or f"{key}_leaves"),
    )


def _stone(
    key: str,
    names: tuple[str, ...],
    colour: str,
    *,
    wall: str,
    stairs: str,
    slab: str,
    pillar: str | None = None,
    trim: str | None = None,
    style: str = "stone",
    fence: str = "minecraft:oak_fence",
    door: str = "minecraft:oak_door",
) -> Material:
    return Material(
        key=key,
        caption_names=names,
        wall=wall,
        floor=slab.replace("_slab", "") if slab.endswith("_slab") else wall,
        roof_stairs=stairs,
        roof_slab=slab,
        pillar=pillar or wall,
        trim=trim or wall,
        stairs=stairs,
        slab=slab,
        fence=fence,
        door=door,
        accent=trim or wall,
        colour=colour,
        style=style,
        tags=("stone",),
    )


MATERIALS: dict[str, Material] = {
    # -- woods -------------------------------------------------------------------------
    "oak": _wood("oak", ("oak", "oak wood", "wooden"), "warm brown"),
    "spruce": _wood("spruce", ("spruce", "spruce wood", "dark timber"), "dark brown"),
    "birch": _wood("birch", ("birch", "birch wood", "pale wood"), "pale cream"),
    "dark_oak": _wood("dark_oak", ("dark oak", "dark oak wood"), "deep brown"),
    "acacia": _wood("acacia", ("acacia", "acacia wood"), "orange"),
    "cherry": _wood("cherry", ("cherry", "cherry wood"), "pink"),
    "mangrove": _wood("mangrove", ("mangrove", "mangrove wood"), "red brown"),
    "warped": _wood("warped", ("warped", "warped fungus wood"), "teal"),
    "crimson": _wood("crimson", ("crimson", "crimson fungus wood"), "crimson"),
    # -- stones ------------------------------------------------------------------------
    "cobblestone": _stone(
        "cobblestone", ("cobblestone", "cobble", "rough stone"), "grey",
        wall="minecraft:cobblestone", stairs="minecraft:cobblestone_stairs",
        slab="minecraft:cobblestone_slab", trim="minecraft:stone_bricks",
    ),
    "stone_brick": _stone(
        "stone_brick", ("stone brick", "stone bricks", "grey brick"), "grey",
        wall="minecraft:stone_bricks", stairs="minecraft:stone_brick_stairs",
        slab="minecraft:stone_brick_slab", pillar="minecraft:chiseled_stone_bricks",
        trim="minecraft:polished_andesite", style="medieval",
    ),
    "deepslate": _stone(
        "deepslate", ("deepslate", "dark stone", "deepslate brick"), "near black",
        wall="minecraft:deepslate_bricks", stairs="minecraft:deepslate_brick_stairs",
        slab="minecraft:deepslate_brick_slab", pillar="minecraft:polished_deepslate",
        trim="minecraft:deepslate_tiles", style="gothic",
    ),
    "sandstone": _stone(
        "sandstone", ("sandstone", "desert sandstone", "sand-coloured stone"), "sandy yellow",
        wall="minecraft:sandstone", stairs="minecraft:sandstone_stairs",
        slab="minecraft:sandstone_slab", pillar="minecraft:chiseled_sandstone",
        trim="minecraft:cut_sandstone", style="desert",
    ),
    "red_sandstone": _stone(
        "red_sandstone", ("red sandstone", "mesa sandstone"), "terracotta red",
        wall="minecraft:red_sandstone", stairs="minecraft:red_sandstone_stairs",
        slab="minecraft:red_sandstone_slab", pillar="minecraft:chiseled_red_sandstone",
        trim="minecraft:cut_red_sandstone", style="desert",
    ),
    "brick": _stone(
        "brick", ("brick", "red brick", "clay brick"), "red",
        wall="minecraft:bricks", stairs="minecraft:brick_stairs",
        slab="minecraft:brick_slab", trim="minecraft:terracotta", style="townhouse",
    ),
    "nether_brick": _stone(
        "nether_brick", ("nether brick", "dark red brick"), "dark red",
        wall="minecraft:nether_bricks", stairs="minecraft:nether_brick_stairs",
        slab="minecraft:nether_brick_slab", pillar="minecraft:chiseled_nether_bricks",
        trim="minecraft:red_nether_bricks", style="nether",
        fence="minecraft:nether_brick_fence",
    ),
    "quartz": _stone(
        "quartz", ("quartz", "white quartz", "polished white stone"), "white",
        wall="minecraft:quartz_block", stairs="minecraft:quartz_stairs",
        slab="minecraft:quartz_slab", pillar="minecraft:quartz_pillar",
        trim="minecraft:chiseled_quartz_block", style="modern",
    ),
    "prismarine": _stone(
        "prismarine", ("prismarine", "ocean stone", "sea-green stone"), "sea green",
        wall="minecraft:prismarine_bricks", stairs="minecraft:prismarine_brick_stairs",
        slab="minecraft:prismarine_brick_slab", pillar="minecraft:dark_prismarine",
        trim="minecraft:sea_lantern", style="ocean",
    ),
    "blackstone": _stone(
        "blackstone", ("blackstone", "black stone", "polished blackstone"), "black",
        wall="minecraft:polished_blackstone_bricks",
        stairs="minecraft:polished_blackstone_brick_stairs",
        slab="minecraft:polished_blackstone_brick_slab",
        pillar="minecraft:chiseled_polished_blackstone",
        trim="minecraft:gilded_blackstone", style="gothic",
    ),
    "mud_brick": _stone(
        "mud_brick", ("mud brick", "adobe", "packed mud"), "tan",
        wall="minecraft:mud_bricks", stairs="minecraft:mud_brick_stairs",
        slab="minecraft:mud_brick_slab", pillar="minecraft:packed_mud",
        trim="minecraft:mud_bricks", style="desert",
    ),
    "copper": _stone(
        "copper", ("copper", "oxidised copper", "weathered copper"), "verdigris green",
        wall="minecraft:oxidized_copper", stairs="minecraft:oxidized_cut_copper_stairs",
        slab="minecraft:oxidized_cut_copper_slab", pillar="minecraft:cut_copper",
        trim="minecraft:copper_block", style="steampunk",
    ),
    "purpur": _stone(
        "purpur", ("purpur", "purple end stone", "purpur block"), "pale purple",
        wall="minecraft:purpur_block", stairs="minecraft:purpur_stairs",
        slab="minecraft:purpur_slab", pillar="minecraft:purpur_pillar",
        trim="minecraft:end_stone_bricks", style="end",
    ),
    "end_stone": _stone(
        "end_stone", ("end stone", "end stone brick", "pale yellow stone"), "pale yellow",
        wall="minecraft:end_stone_bricks", stairs="minecraft:end_stone_brick_stairs",
        slab="minecraft:end_stone_brick_slab", pillar="minecraft:end_stone",
        trim="minecraft:purpur_block", style="end",
    ),
    "snow": _stone(
        "snow", ("snow", "packed ice", "ice and snow"), "white",
        wall="minecraft:snow_block", stairs="minecraft:stone_stairs",
        slab="minecraft:snow_block", pillar="minecraft:packed_ice",
        trim="minecraft:blue_ice", style="arctic",
    ),
}

#: Wool/concrete colours usable as accent material for "colourful" builds.
COLOUR_BLOCKS: dict[str, str] = {
    "white": "white", "orange": "orange", "magenta": "magenta",
    "light blue": "light_blue", "yellow": "yellow", "lime": "lime",
    "pink": "pink", "grey": "gray", "light grey": "light_gray", "cyan": "cyan",
    "purple": "purple", "blue": "blue", "brown": "brown", "green": "green",
    "red": "red", "black": "black",
}


def get_material(key: str) -> Material:
    try:
        return MATERIALS[key]
    except KeyError as exc:  # pragma: no cover - programmer error
        raise KeyError(f"unknown material {key!r}; have {sorted(MATERIALS)}") from exc


def material_names() -> list[str]:
    return sorted(MATERIALS)
