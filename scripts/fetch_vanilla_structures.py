#!/usr/bin/env python3
"""Build a real, legally clean Minecraft build corpus from the vanilla game data.

Mojang ships every village house, desert temple, bastion room, ancient-city
wing, trial chamber and shipwreck as a structure ``.nbt`` file inside the game's
data pack.  As of 26.3 that is **1,491 professionally authored builds** -- small,
clean, unambiguously "Minecraft-looking", and with a directory layout that
doubles as a free category label.

That makes it the ideal fine-tuning corpus to sit on top of procedural
pretraining: it is real human design, it needs no scraping, and unlike every
community archive its provenance is not in question.

Two details matter and are handled here:

``minecraft:jigsaw``
    1,273 of the 1,491 files contain jigsaw blocks -- worldgen scaffolding that
    tells the generator where to attach the next piece.  They are invisible in
    the finished structure and would teach the model to emit worldgen markers.
    We replace them with air (or with their ``final_state`` when that is
    recorded).

``palettes`` (plural)
    20 files carry several alternative palettes for random variants.  We emit
    each variant as a separate build, which is free extra data.

Usage::

    python scripts/fetch_vanilla_structures.py --out data/vanilla

Writes ``<out>/structures/*.nbt`` plus a ``captions.jsonl`` that
:class:`text2mc.data.dataset.SchematicDataset` reads directly.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from text2mc.blocks.registry import parse_state  # noqa: E402
from text2mc.io.nbt_structure import read_nbt_structure, write_nbt_structure  # noqa: E402
from text2mc.structure import Structure  # noqa: E402

MCMETA_URL = "https://github.com/misode/mcmeta.git"

#: Worldgen scaffolding that must never reach the model.
SCAFFOLD_BLOCKS = {
    "minecraft:jigsaw",
    "minecraft:structure_block",
    "minecraft:structure_void",
    "minecraft:barrier",
    "minecraft:light",
}

#: Path segment -> human phrasing, used to build captions.
CATEGORY_WORDS: dict[str, str] = {
    "village": "village",
    "plains": "plains",
    "savanna": "savanna",
    "taiga": "taiga",
    "snowy": "snowy",
    "desert": "desert",
    "houses": "house",
    "streets": "street section",
    "town_centers": "village town centre",
    "zombie": "ruined zombie-infested",
    "common": "village",
    "decays": "decayed",
    "bastion": "nether bastion",
    "hoglin_stable": "hoglin stable",
    "treasure": "treasure room",
    "bridge": "bridge",
    "units": "fortress section",
    "ancient_city": "ancient city",
    "city_center": "central chamber",
    "walls": "wall section",
    "trial_chambers": "trial chamber",
    "chambers": "chamber",
    "corridors": "corridor",
    "intersections": "intersection",
    "trail_ruins": "buried trail ruin",
    "woodland_mansion": "woodland mansion room",
    "underwater_ruin": "underwater ruin",
    "shipwreck": "shipwreck",
    "end_city": "end city",
    "fossil": "buried fossil",
    "nether_fossils": "nether fossil",
    "ruined_portal": "ruined nether portal",
    "pillager_outpost": "pillager outpost",
    "igloo": "igloo",
    "spring": "spring",
    "abandoned_camp": "abandoned camp",
    "pillager": "pillager",
    "small": "small",
    "big": "large",
    "medium": "medium-sized",
    "large": "large",
    "tall": "tall",
    "double": "two-storey",
    "corner": "corner",
    "straight": "straight",
    "crossroad": "crossroad",
    "turn": "turning",
    "fountain": "fountain",
    "meeting_point": "meeting point",
    "farm": "farm",
    "animal_pen": "animal pen",
    "butcher_shop": "butcher's shop",
    "tool_smith": "toolsmith's workshop",
    "weaponsmith": "weaponsmith's workshop",
    "armorer": "armourer's workshop",
    "cartographer": "cartographer's house",
    "fisher": "fisherman's cottage",
    "fletcher": "fletcher's house",
    "shepherd": "shepherd's house",
    "library": "library",
    "masons": "mason's house",
    "temple": "temple",
    "mason": "mason's house",
    "lamp": "street lamp",
    "well": "well",
    "stable": "stable",
    "accessory": "small outbuilding",
    "rich": "large ornate",
    "poor": "small plain",
}

_NUM_RE = re.compile(r"_?\d+$")


def clone_mcmeta(dest: Path, ref: str = "data") -> Path:
    """Shallow-clone the vanilla data mirror (~49 MB)."""
    print(f"cloning {MCMETA_URL} (branch {ref}) ...", flush=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", ref, "--single-branch", MCMETA_URL, str(dest)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return dest


#: Adjective-like words, placed before the head noun.
_ADJECTIVES = frozenset(
    """small large medium-sized tall two-storey decayed snowy desert plains savanna taiga
    corner straight turning buried abandoned ruined underwater nether""".split()
)

#: Path tokens that carry no meaning for a caption.
_STOPWORDS = frozenset(
    """camp campsite units unit chambers corridors houses streets structure common
    pieces piece parts part base bases as of the and default special stages stage
    starts start ends end top bottom mid middle side sides a an""".split()
)

#: Filename fragments that are grid codes or internal ids, not description.
_JUNK_RE = re.compile(r"^(\d+x\d+|\d+|[a-z]|v\d+)$")

#: Biome names that appear as path segments; used as descriptive adjectives.
_BIOMES = frozenset(
    """bamboo_jungle birch_forest jungle taiga snowy_taiga desert savanna plains swamp
    mangrove_swamp old_growth_taiga meadow grove snowy_plains beach ocean
    dark_forest forest cherry_grove badlands""".split()
)


def _humanise(token: str) -> str:
    return token.replace("_", " ")


def caption_for(rel: Path) -> tuple[str, list[str]]:
    """Turn ``village/plains/houses/plains_small_house_1.nbt`` into a caption.

    Every path segment contributes: known tokens map through
    :data:`CATEGORY_WORDS`, biome segments become adjectives, and anything
    unrecognised is humanised rather than dropped -- otherwise every one of the
    279 abandoned-camp variants collapses to the identical caption and the model
    learns that the phrase means "any of 279 unrelated builds".
    """
    parts = list(rel.parts[:-1])
    stem = _NUM_RE.sub("", rel.stem)
    stem_tokens = stem.split("_")

    adjectives: list[str] = []
    nouns: list[str] = []
    seen_words: set[str] = set()

    def _add(phrase_: str, is_adj: bool) -> None:
        """Add a phrase unless every word in it has already been used.

        Word-level deduplication is what stops
        ``abandoned_camp/bamboo_jungle/campsite_bamboo_jungle_1`` from
        realising as "a bamboo jungle jungle abandoned camp bamboo".
        """
        words = phrase_.split()
        if not words or all(w in seen_words for w in words):
            return
        seen_words.update(words)
        (adjectives if is_adj else nouns).append(phrase_)

    for token in parts + stem_tokens:
        if token in _STOPWORDS or _JUNK_RE.match(token):
            continue
        if token in _BIOMES:
            _add(_humanise(token), True)
        elif token in CATEGORY_WORDS:
            w = CATEGORY_WORDS[token]
            _add(w, w in _ADJECTIVES)
        else:
            _add(_humanise(token), False)

    phrase = " ".join(adjectives + nouns).strip() or _humanise(stem)
    article = "an" if phrase[:1].lower() in "aeiou" else "a"
    return f"{article} {phrase}", parts + stem_tokens


def strip_scaffolding(st: Structure) -> Structure:
    """Replace jigsaw/structure blocks with air (or their recorded final state)."""
    palette = list(st.palette)
    changed = False
    for i, state in enumerate(palette):
        name, _ = parse_state(state)
        if name in SCAFFOLD_BLOCKS:
            palette[i] = "minecraft:air"
            changed = True
    if not changed:
        return st
    return Structure(
        st.blocks.copy(), palette, st.offset, dict(st.block_entities), dict(st.metadata)
    ).normalize_palette()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/vanilla"))
    ap.add_argument("--mcmeta", type=Path, default=None, help="existing mcmeta data clone")
    ap.add_argument("--max-extent", type=int, default=48)
    ap.add_argument("--min-solid", type=int, default=24)
    ap.add_argument("--all-variants", action="store_true",
                    help="emit every alternative palette, not just the first")
    args = ap.parse_args()

    tmp: Path | None = None
    if args.mcmeta and args.mcmeta.exists():
        root = args.mcmeta
    else:
        tmp = Path(tempfile.mkdtemp(prefix="mcmeta_"))
        root = clone_mcmeta(tmp / "mcmeta")

    src = root / "data" / "minecraft" / "structure"
    files = sorted(src.rglob("*.nbt"))
    if not files:
        print(f"no .nbt structures under {src}", file=sys.stderr)
        return 1
    print(f"found {len(files)} vanilla structures")

    out_dir = args.out / "structures"
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    stats = Counter()
    sizes: list[tuple[int, int, int]] = []

    for path in files:
        rel = path.relative_to(src)
        try:
            variants = 1
            if args.all_variants:
                import nbtlib

                raw = nbtlib.load(str(path))
                node = raw[raw.root_name] if getattr(raw, "root_name", "") in raw else raw
                variants = len(node["palettes"]) if "palettes" in node else 1
            for v in range(variants):
                st = read_nbt_structure(path, palette_variant=v)
                st = strip_scaffolding(st).crop_to_content()
                if st.n_solid < args.min_solid:
                    stats["skipped_too_small"] += 1
                    continue
                if max(st.size) > args.max_extent:
                    stats["skipped_too_large"] += 1
                    continue
                caption, tags = caption_for(rel)
                suffix = f"__v{v}" if v else ""
                name = str(rel.with_suffix("")).replace("/", "__") + suffix
                dest = out_dir / f"{name}.nbt"
                st.metadata["name"] = name
                st.metadata["caption"] = caption
                write_nbt_structure(st, dest)
                records.append(
                    {
                        "path": f"structures/{dest.name}",
                        "caption": caption,
                        "tags": tags,
                        "size": list(st.size),
                        "n_solid": st.n_solid,
                        "source": "vanilla_minecraft",
                    }
                )
                sizes.append(st.size)
                stats["written"] += 1
        except Exception as exc:  # noqa: BLE001 - one bad file must not kill the run
            stats["failed"] += 1
            print(f"  ! {rel}: {type(exc).__name__}: {exc}", file=sys.stderr)

    cap_path = args.out / "captions.jsonl"
    cap_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    (args.out / "SOURCE.md").write_text(
        "# Vanilla Minecraft structures\n\n"
        f"{stats['written']} structures extracted from the vanilla Minecraft data pack via\n"
        f"the {MCMETA_URL} mirror (branch `data`).\n\n"
        "Jigsaw and structure-block scaffolding has been replaced with air; builds are\n"
        "cropped to their content. Captions are derived from the directory layout.\n\n"
        "These are Mojang's own assets. They are included here as a *derived research\n"
        "corpus*; consult Minecraft's EULA and the usage guidelines before redistributing.\n",
        encoding="utf-8",
    )

    if sizes:
        import numpy as np

        arr = np.asarray(sizes)
        print(f"\nwrote {stats['written']} structures to {out_dir}")
        print(f"  skipped: too small {stats['skipped_too_small']}, "
              f"too large {stats['skipped_too_large']}, failed {stats['failed']}")
        print(f"  size p50 {np.percentile(arr, 50, 0).astype(int).tolist()}  "
              f"p90 {np.percentile(arr, 90, 0).astype(int).tolist()}  "
              f"max {arr.max(0).tolist()}")
        print(f"  captions -> {cap_path}")
        for r in records[:6]:
            print(f"    {r['path']:58s} {r['caption']}")

    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
