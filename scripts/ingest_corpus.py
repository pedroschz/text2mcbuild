#!/usr/bin/env python3
"""Turn a directory of schematics into a training corpus.

Point this at any collection of ``.schem`` / ``.litematic`` / ``.nbt`` files you
have the rights to use.  It normalises every build, filters the ones that cannot
train (empty, oversized, mostly terrain), writes a ``captions.jsonl`` sidecar
that :class:`text2mc.data.dataset.SchematicDataset` reads directly, and reports
the block-frequency curve you need before freezing a vocabulary size.

Captions come from, in order of preference:

1. an existing ``captions.jsonl`` or a ``<name>.txt`` beside the file,
2. metadata already inside the schematic (Litematica stores a name and a
   description; Sponge stores a name),
3. the filename, humanised.

``--render`` additionally writes an isometric PNG per build, which is the input
a VLM needs to caption an unlabelled archive -- the only route to real captions
at scale.  This script deliberately does **not** call any captioning API: which
model you use, and whether the corpus may be sent to it, are your decisions.

**Licensing is your responsibility.** Most community schematic archives are
copyright their authors and several prohibit redistribution outright. This
project ships no scraped data and includes no scraper.

Usage::

    python scripts/ingest_corpus.py --src ~/my_schematics --out data/mine --render
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from text2mc.blocks.registry import parse_state  # noqa: E402
from text2mc.data.dataset import load_structure  # noqa: E402
from text2mc.io.nbt_structure import write_nbt_structure  # noqa: E402

#: Blocks that mean "this is a chunk of world, not a build".  A schematic that is
#: mostly these is terrain someone selected around a build, and training on it
#: teaches the model to generate dirt.
TERRAIN = re.compile(
    r"(dirt|grass_block|stone|deepslate|gravel|sand|water|lava|granite|diorite|andesite"
    r"|netherrack|end_stone|tuff|basalt|_ore|bedrock|snow|ice|clay|mud|moss_block)$"
)

_WORD_SPLIT = re.compile(r"[_\-.]+")


def humanise(stem: str) -> str:
    words = [w for w in _WORD_SPLIT.split(stem) if w and not w.isdigit()]
    return " ".join(words).strip().lower() or stem


def terrain_fraction(structure) -> float:
    counts = structure.block_counts()
    total = sum(n for s, n in counts.items() if parse_state(s)[0] != "minecraft:air")
    if not total:
        return 1.0
    terrain = sum(
        n for s, n in counts.items()
        if TERRAIN.search(parse_state(s)[0].split(":", 1)[1])
    )
    return terrain / total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-extent", type=int, default=48)
    ap.add_argument("--min-solid", type=int, default=32)
    ap.add_argument("--max-terrain", type=float, default=0.9,
                    help="reject builds whose solid blocks are this fraction terrain")
    ap.add_argument("--render", action="store_true", help="write an isometric PNG per build")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    files: list[Path] = []
    for ext in (".schem", ".schematic", ".litematic", ".nbt"):
        files.extend(sorted(args.src.rglob(f"*{ext}")))
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"no schematics under {args.src}", file=sys.stderr)
        return 1
    print(f"found {len(files)} candidate files")

    # Pre-existing captions, if the archive shipped any.
    existing: dict[str, str] = {}
    cap_in = args.src / "captions.jsonl"
    if cap_in.exists():
        for line in cap_in.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[str(rec["path"])] = str(rec.get("caption", ""))

    out_struct = args.out / "structures"
    out_struct.mkdir(parents=True, exist_ok=True)
    render_dir = args.out / "renders"
    if args.render:
        render_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    stats: Counter = Counter()
    block_counts: Counter = Counter()
    sizes: list[tuple[int, int, int]] = []

    for path in files:
        rel = str(path.relative_to(args.src))
        try:
            st = load_structure(path).normalize_palette().crop_to_content()
        except Exception as exc:  # noqa: BLE001 - a corrupt file must not stop the run
            stats["unreadable"] += 1
            print(f"  ! {rel}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue

        if st.n_solid < args.min_solid:
            stats["too_small"] += 1
            continue
        if max(st.size) > args.max_extent:
            stats["too_large"] += 1
            continue
        tf = terrain_fraction(st)
        if tf > args.max_terrain:
            stats["mostly_terrain"] += 1
            continue

        caption = (
            existing.get(rel)
            or (path.with_suffix(".txt").read_text(encoding="utf-8").strip()
                if path.with_suffix(".txt").exists() else "")
            or str(st.metadata.get("description") or "").strip()
            or str(st.metadata.get("name") or "").strip()
            or humanise(path.stem)
        )

        name = rel.replace("/", "__").rsplit(".", 1)[0]
        dest = out_struct / f"{name}.nbt"
        st.metadata.update(name=name, caption=caption)
        write_nbt_structure(st, dest)

        if args.render:
            try:
                from text2mc.eval.render import render_isometric

                render_isometric(st, tile=6).save(render_dir / f"{name}.png")
            except ImportError:
                args.render = False
                print("  (rendering disabled: pillow not installed)", file=sys.stderr)

        for state, n in st.block_counts().items():
            block_counts[state] += n
        sizes.append(st.size)
        records.append(
            {
                "path": f"structures/{dest.name}",
                "caption": caption,
                "size": list(st.size),
                "n_solid": st.n_solid,
                "terrain_fraction": round(tf, 3),
                "source_file": rel,
            }
        )
        stats["kept"] += 1

    (args.out / "captions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )

    print(f"\nkept {stats['kept']} / {len(files)}")
    for k in ("too_small", "too_large", "mostly_terrain", "unreadable"):
        if stats[k]:
            print(f"  rejected {k}: {stats[k]}")
    if not records:
        return 1

    arr = np.asarray(sizes)
    print(f"  size p50 {np.percentile(arr, 50, 0).astype(int).tolist()}  "
          f"p90 {np.percentile(arr, 90, 0).astype(int).tolist()}  max {arr.max(0).tolist()}")

    # The coverage curve: where to set the vocabulary size for this corpus.
    total = sum(block_counts.values())
    ranked = block_counts.most_common()
    cum = 0
    print("\n  block-state coverage (choose vocab_size where the curve flattens):")
    for n in (128, 256, 512, 1024, 2048, 4096):
        if n > len(ranked):
            break
        cum = sum(c for _, c in ranked[:n])
        print(f"    top {n:5d} states -> {100 * cum / total:.3f}% of all blocks")
    print(f"    {len(ranked)} distinct states in total")
    print(f"\n  wrote {args.out / 'captions.jsonl'}")
    print("  NOTE: licensing of the source builds is your responsibility.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
