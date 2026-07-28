"""Caption realisation for procedurally generated builds.

The generator knows the exact attributes of every build, so captions are
*realised* from those attributes rather than predicted from pixels.  Three
things matter for the model that learns from them:

**Surface variety.**  If every oak house is captioned "a small oak house", the
text encoder learns a lookup table.  We vary template, word order, determiners,
adjective choice, and register (terse tag-style vs. full sentence), and we
paraphrase the same attribute many ways ("oak", "oak wood", "wooden").

**Deliberate underspecification.**  Real prompts do not mention everything.  A
caption names a random subset of the available attributes, so the model learns
that unmentioned properties are free to vary -- which is exactly the behaviour
you want at inference time when a user types "a tower".

**A mention record.**  :func:`realise_caption` writes back ``attrs["mentioned"]``
listing which attributes actually made it into the text.  Evaluation then scores
prompt-following only on what was asked for, instead of penalising the model for
a roof style the prompt never specified.  This is what makes the programmatic
attribute metrics in :mod:`text2mc.eval.attributes` fair.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["realise_caption", "join_natural", "SIZE_WORDS"]

#: Largest extent (in blocks) each size word covers.  Bands are the single
#: source of truth: the generator relabels a build's ``size_class`` from its
#: finished extent using these, and :mod:`text2mc.eval.attributes` scores
#: against the same table -- so a caption can never promise a size the build
#: does not have.
SIZE_BANDS: dict[str, tuple[int, int]] = {
    "tiny": (1, 12),
    "small": (8, 18),
    "medium": (14, 26),
    "large": (20, 40),
    "huge": (32, 1024),
}


def size_class_for(extent: int) -> str:
    """The size word that best describes a build whose largest extent is ``extent``."""
    for name, (_lo, hi) in SIZE_BANDS.items():
        if extent <= hi:
            return name
    return "huge"


SIZE_WORDS: dict[str, tuple[str, ...]] = {
    "tiny": ("tiny", "very small", "little", "compact"),
    "small": ("small", "modest", "little", "cosy"),
    "medium": ("medium-sized", "mid-sized", "average-sized", "moderately sized"),
    "large": ("large", "big", "sizeable", "spacious"),
    "huge": ("huge", "enormous", "massive", "towering"),
}

_STYLE_ADJECTIVES: dict[str, tuple[str, ...]] = {
    "rustic": ("rustic", "cosy", "countryside", "simple"),
    "medieval": ("medieval", "old", "fortified", "classic"),
    "gothic": ("gothic", "dark", "imposing", "brooding"),
    "desert": ("desert", "sun-bleached", "arid-climate"),
    "modern": ("modern", "clean", "minimalist", "sleek"),
    "ocean": ("oceanic", "underwater-themed", "sea-themed"),
    "nether": ("hellish", "nether-themed", "infernal"),
    "end": ("otherworldly", "end-themed", "alien"),
    "townhouse": ("townhouse-style", "urban", "traditional"),
    "arctic": ("snowy", "wintry", "frozen"),
    "steampunk": ("weathered", "industrial", "steampunk"),
    "stone": ("sturdy", "solid", "plain"),
}

_FAMILY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "house": ("house", "cottage", "home", "dwelling", "cabin"),
    "tower": ("tower", "watchtower", "turret", "spire"),
    "castle": ("castle", "fortress", "stronghold", "keep"),
    "bridge": ("bridge", "crossing", "viaduct"),
    "pyramid": ("pyramid", "ziggurat", "stepped monument"),
    "tree": ("tree", "large tree"),
    "well": ("well", "village well", "water well"),
    "windmill": ("windmill", "mill"),
    "lighthouse": ("lighthouse", "beacon tower"),
    "temple": ("temple", "shrine", "colonnaded hall"),
    "observatory": ("observatory", "glass-domed hall"),
    "domed hall": ("domed hall", "rotunda", "dome"),
    "wall": ("wall", "fortification wall", "rampart", "curtain wall"),
    "statue": ("statue", "monument", "figure"),
    "barn": ("barn", "stable", "farm building"),
    "ship": ("ship", "sailing ship", "galleon", "boat"),
    "fountain": ("fountain", "water feature"),
    "archway": ("archway", "arch", "gateway", "monumental arch"),
}

#: ``{a}`` is filled with the correct indefinite article for the description
#: that follows, so "a average-sized tower" can never be emitted.
_LEADS = (
    "{a} {desc}",
    "{a} {desc}",
    "{desc}",
    "build {a} {desc}",
    "generate {a} {desc}",
    "make me {a} {desc}",
    "I want {a} {desc}",
    "create {a} {desc}",
)

_WITH_JOINERS = ("with", "featuring", "that has", "including", "complete with")

#: Roof attribute values do not all read as "a <value> roof" -- "a battlements
#: roof" is not English.  Map each to a phrase a person would actually type.
_ROOF_PHRASES: dict[str, str] = {
    "gable": "a gable roof",
    "hip": "a hipped roof",
    "flat": "a flat roof",
    "pyramid": "a pyramid roof",
    "battlements": "a battlemented top",
    "cone": "a conical roof",
    "dome": "a domed roof",
}


def join_natural(items: list[str], conj: str = "and") -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} {conj} {items[1]}"
    return ", ".join(items[:-1]) + f", {conj} {items[-1]}"


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def realise_caption(
    attrs: dict[str, Any], rng: np.random.Generator, *, style: str = "mixed"
) -> str:
    """Turn an attribute dict into a natural-language prompt.

    ``style`` is ``"mixed"`` (default), ``"terse"`` (tag-like) or ``"verbose"``.
    Writes ``attrs["mentioned"]`` as a side effect.
    """
    mentioned: list[str] = []
    family_key = str(attrs.get("family", "structure"))
    family = str(rng.choice(_FAMILY_SYNONYMS.get(family_key, (family_key,))))
    mentioned.append("family")

    if style == "mixed":
        style = str(rng.choice(["terse", "normal", "normal", "verbose"]))

    # English adjective order: size, opinion/style, shape, material, head noun.
    size_word = style_word = shape_word = material_word = None

    p_size = 0.35 if style == "terse" else 0.7
    size_class = attrs.get("size_class")
    if size_class in SIZE_WORDS and rng.random() < p_size:
        size_word = str(rng.choice(SIZE_WORDS[size_class]))
        mentioned.append("size_class")

    if style == "verbose" and rng.random() < 0.45:
        adjs = _STYLE_ADJECTIVES.get(str(attrs.get("style", "")), ())
        if adjs:
            style_word = str(rng.choice(adjs))
            mentioned.append("style")

    shape = attrs.get("shape")
    if shape and rng.random() < 0.6:
        shape_word = str(shape)
        mentioned.append("shape")

    p_mat = 0.75 if style == "terse" else 0.9
    material = attrs.get("material")
    if material and rng.random() < p_mat:
        material_word = str(material)
        mentioned.append("material")

    parts = [w for w in (size_word, style_word, shape_word, material_word) if w]
    desc = " ".join(parts + [family]).strip()

    roof = attrs.get("roof")
    roof_phrase = _ROOF_PHRASES.get(str(roof), f"a {roof} roof" if roof else "")

    if style == "terse":
        caption = desc
        if roof_phrase and roof != "flat" and rng.random() < 0.35:
            caption += f", {roof_phrase.removeprefix('a ')}"
            mentioned.append("roof")
        attrs["mentioned"] = mentioned
        return caption

    # Full sentence.
    lead = str(rng.choice(_LEADS))
    caption = lead.format(desc=desc, a=_article(desc))

    clauses: list[str] = []

    if roof_phrase and rng.random() < (0.7 if style == "verbose" else 0.45):
        clauses.append(roof_phrase)
        mentioned.append("roof")

    floors = attrs.get("floors")
    if floors and floors > 1 and rng.random() < 0.55:
        clauses.append(f"{floors} floors")
        mentioned.append("floors")

    features = list(attrs.get("features", []))
    if features:
        keep = int(rng.integers(0, len(features) + 1)) if style != "verbose" else len(features)
        if keep:
            picked = [str(p) for p in rng.permutation(features)[:keep]]
            clauses.extend(picked)
            mentioned.append("features")
            attrs["mentioned_features"] = picked

    if clauses:
        rng.shuffle(clauses)
        caption += f" {rng.choice(_WITH_JOINERS)} {join_natural(clauses)}"

    if style == "verbose" and rng.random() < 0.25:
        colour = attrs.get("colour")
        if colour:
            caption += f", mostly {colour} in colour"
            mentioned.append("colour")

    attrs["mentioned"] = mentioned
    return caption
