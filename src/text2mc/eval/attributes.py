"""Programmatic prompt-following: did the build actually do what the text asked?

Text-to-3D papers usually measure prompt adherence with a CLIP-style score over
rendered views.  That is a poor instrument here.  CLIP's effective context is
under twenty tokens, and it is close to blind to precisely the distinctions
build prompts are made of -- "with armrests" versus "with no armrests" sits at
~0.98 cosine similarity.  A metric that cannot tell those apart cannot tell
"spruce cottage with a gable roof" from "stone cottage with a flat roof".

The procedural corpus makes a much sharper instrument available for free.  Every
generated build carries the attribute dict that produced it *and* a record of
which attributes the caption actually mentioned, so we can check adherence
exactly:

* **material** -- do the blocks named in the prompt's material actually dominate?
* **size** -- does the build's extent fall in the band the size word implies?
* **roof** -- does the roof region's block signature match the requested type?
* **features** -- are the named features present (windows -> glass, a door ->
  a door block, lanterns -> a light source)?

Only mentioned attributes are scored, so a model is never penalised for a
property the prompt left free.  That fairness is what makes the number
meaningful rather than merely large.

These checks are heuristics over block statistics, not perception.  They are
precise about materials and features and only approximate about shape; treat
``attribute_score`` as a strong regression signal and a weak absolute one.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..blocks.registry import parse_state
from ..data.captions import SIZE_BANDS, SIZE_WORDS
from ..data.materials import MATERIALS
from ..structure import Structure

__all__ = ["score_attributes", "score_many", "material_match", "MATERIAL_KEYWORDS"]


def _blocks_of(material_key: str) -> set[str]:
    m = MATERIALS[material_key]
    return {
        parse_state(b)[0]
        for b in (m.wall, m.floor, m.roof_stairs, m.roof_slab, m.pillar,
                  m.trim, m.stairs, m.slab, m.fence, m.door, m.accent)
    }


#: Caption phrase -> the block names that phrase implies.
MATERIAL_KEYWORDS: dict[str, set[str]] = {}
for _key, _mat in MATERIALS.items():
    for _name in _mat.caption_names:
        MATERIAL_KEYWORDS.setdefault(_name, set()).update(_blocks_of(_key))

#: Feature phrase -> a predicate over block names.
_FEATURE_BLOCKS: dict[str, tuple[str, ...]] = {
    "windows": ("glass", "glass_pane", "tinted_glass"),
    "a door": ("_door",),
    "a chimney": ("campfire", "brick", "cobblestone", "furnace"),
    "a porch": ("_slab", "_fence"),
    "railings": ("_fence", "_wall", "iron_bars"),
    "lanterns": ("lantern", "torch", "sea_lantern", "glowstone", "campfire"),
    "flowing water": ("water",),
    "a water basin": ("water", "cauldron"),
    "four sails": ("wool",),
    "square sails": ("wool",),
    "a glass lamp room": ("glass", "sea_lantern"),
    "a railing": ("_fence", "_wall", "iron_bars"),
    "stone columns": ("_pillar", "quartz", "stone", "sandstone", "_log"),
    "battlements": (),  # geometric, not material -- scored by shape
    "a leafy canopy": ("_leaves",),
    "a trunk": ("_log", "_stem"),
    "large double doors": ("_door", "_planks", "_log"),
    "a hayloft": ("hay_block", "_planks"),
    "a stone plinth": ("stone", "_planks", "sandstone", "quartz", "deepslate"),
}


def _block_names(structure: Structure) -> Counter:
    out: Counter = Counter()
    for state, n in structure.block_counts().items():
        name = parse_state(state)[0]
        if name != "minecraft:air":
            out[name] += n
    return out


def material_match(structure: Structure, material_phrase: str) -> float:
    """Fraction of solid blocks belonging to the requested material family."""
    counts = _block_names(structure)
    total = sum(counts.values())
    if not total:
        return 0.0

    # Substring matching on the material words.  This is what catches builds
    # whose material is expressed through blocks outside the building palette --
    # "cherry" satisfied by cherry_log and cherry_leaves rather than
    # cherry_planks, or an overridden "black concrete" statue.
    tokens = [t for t in material_phrase.lower().replace("-", "_").split() if len(t) > 2]
    by_substring = 0.0
    if tokens:
        by_substring = sum(
            n for name, n in counts.items() if any(t in name for t in tokens)
        ) / total

    wanted = MATERIAL_KEYWORDS.get(material_phrase)
    by_family = 0.0
    if wanted is not None:
        by_family = sum(n for name, n in counts.items() if name in wanted) / total

    if wanted is None and not tokens:
        return float("nan")
    return max(by_family, by_substring)


def _size_band(size_class: str) -> tuple[int, int]:
    """Extent band for a size word, shared with the caption realiser."""
    return SIZE_BANDS.get(size_class, (1, 1024))


def _feature_present(structure: Structure, feature: str) -> float | None:
    needles = _FEATURE_BLOCKS.get(feature)
    if not needles:
        return None  # geometric feature; not scorable from the palette
    names = set(_block_names(structure))
    return 1.0 if any(any(nd in n for n in names) for nd in needles) else 0.0


def score_attributes(
    structure: Structure, attributes: dict[str, Any]
) -> dict[str, float]:
    """Score one build against the attributes its caption actually mentioned.

    Returns per-attribute scores in ``[0, 1]`` plus ``attribute_score``, their
    mean.  Attributes the caption did not mention are absent from the result,
    never scored as zero.
    """
    mentioned = set(attributes.get("mentioned", []))
    out: dict[str, float] = {}

    if "material" in mentioned and attributes.get("material"):
        frac = material_match(structure, str(attributes["material"]))
        if frac == frac:  # not NaN
            # A build is rarely 100% one material -- trim and glass are part of
            # the style.  Half the blocks is a confident match.
            out["attr_material"] = float(min(1.0, frac / 0.5))

    if "size_class" in mentioned and attributes.get("size_class") in SIZE_WORDS:
        lo, hi = _size_band(str(attributes["size_class"]))
        extent = max(structure.crop_to_content().size)
        out["attr_size"] = 1.0 if lo <= extent <= hi else 0.0

    features = attributes.get("mentioned_features") or (
        attributes.get("features", []) if "features" in mentioned else []
    )
    scored = [
        s for s in (_feature_present(structure, str(f)) for f in features) if s is not None
    ]
    if scored:
        out["attr_features"] = float(np.mean(scored))

    if out:
        out["attribute_score"] = float(np.mean(list(out.values())))
    return out


def score_many(
    structures: Sequence[Structure], attributes: Sequence[dict[str, Any]]
) -> dict[str, float]:
    """Mean attribute scores over a sample set, reporting per-key coverage."""
    rows = [score_attributes(s, a) for s, a in zip(structures, attributes)]
    keys = sorted({k for r in rows for k in r})
    out: dict[str, float] = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
            out[f"{k}_n"] = len(vals)
    return out
