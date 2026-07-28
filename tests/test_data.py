"""Procedural generation, the fixup pass, and the dataset/collate pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from text2mc.blocks.fixup import (
    classify,
    drop_floating_blocks,
    fix_derived_states,
    floating_fraction,
    settle_gravity_blocks,
)
from text2mc.blocks.vocab import AIR_ID, MASK_ID, BlockVocab
from text2mc.data.captions import SIZE_BANDS, size_class_for
from text2mc.data.dataset import (
    CanvasSpec,
    MixtureDataset,
    ProceduralDataset,
    ShapeBatchSampler,
    build_vocab_from_procedural,
    collate,
    structure_to_example,
)
from text2mc.data.procedural import FAMILIES, BuildGenerator
from text2mc.structure import Structure

# -- classification --------------------------------------------------------------------


@pytest.mark.parametrize(
    "state,expected",
    [
        ("minecraft:oak_fence", "fence"),
        ("minecraft:cobblestone_wall", "wall"),
        ("minecraft:glass_pane", "pane"),
        ("minecraft:iron_bars", "pane"),
        ("minecraft:oak_stairs[facing=north]", "stairs"),
        ("minecraft:oak_slab", "slab"),
        ("minecraft:stone", "full"),
        ("minecraft:oak_planks", "full"),
        ("minecraft:air", "air"),
        ("minecraft:oak_leaves", "other"),
    ],
)
def test_classify(state, expected):
    assert classify(state) == expected


# -- fixup -----------------------------------------------------------------------------


def test_fence_connects_to_neighbours():
    b = np.zeros((1, 1, 5), dtype=np.uint16)
    b[0, 0, 0] = 2
    b[0, 0, 1:4] = 1
    b[0, 0, 4] = 2
    out = fix_derived_states(
        Structure(b, ["minecraft:air", "minecraft:oak_fence", "minecraft:stone"])
    )
    mid = out.palette[out.blocks[0, 0, 2]]
    assert "east=true" in mid and "west=true" in mid
    assert "north=false" in mid and "south=false" in mid


def test_stair_corner_shape_is_recomputed():
    palette = [
        "minecraft:air",
        "minecraft:oak_stairs[facing=north,half=bottom]",
        "minecraft:oak_stairs[facing=east,half=bottom]",
    ]
    b = np.zeros((1, 2, 2), dtype=np.uint16)
    b[0, 1, 0] = 1
    b[0, 0, 0] = 2  # directly north of the first stair
    out = fix_derived_states(Structure(b, palette))
    state = out.palette[out.blocks[0, 1, 0]]
    assert "shape=" in state and "shape=straight" not in state


def test_wall_side_heights_and_post():
    b = np.zeros((1, 1, 3), dtype=np.uint16)
    b[0, 0, 0] = 2
    b[0, 0, 1] = 1
    b[0, 0, 2] = 2
    out = fix_derived_states(
        Structure(b, ["minecraft:air", "minecraft:cobblestone_wall", "minecraft:stone"])
    )
    mid = out.palette[out.blocks[0, 0, 1]]
    assert "east=low" in mid and "west=low" in mid
    assert "up=false" in mid, "a straight run with nothing above drops the post"


def test_leaves_are_marked_persistent():
    out = fix_derived_states(
        Structure(np.array([[[1]]], dtype=np.uint16), ["minecraft:air", "minecraft:oak_leaves"])
    )
    assert "persistent=true" in out.palette[out.blocks[0, 0, 0]]


def test_fixup_is_idempotent():
    b = np.zeros((1, 1, 5), dtype=np.uint16)
    b[0, 0, 1:4] = 1
    st = Structure(b, ["minecraft:air", "minecraft:oak_fence"])
    once = fix_derived_states(st)
    twice = fix_derived_states(once)
    a = np.array(once.palette, dtype=object)[once.blocks]
    c = np.array(twice.palette, dtype=object)[twice.blocks]
    assert (a == c).all()


# -- structural passes -----------------------------------------------------------------


def test_floating_fraction():
    b = np.zeros((4, 3, 3), dtype=np.uint16)
    b[0] = 1  # 9 grounded blocks
    b[3, 1, 1] = 1  # 1 floating
    st = Structure(b, ["minecraft:air", "minecraft:stone"])
    assert floating_fraction(st) == pytest.approx(0.1)
    assert floating_fraction(drop_floating_blocks(st)) == 0.0


def test_gravity_settles_to_the_floor():
    b = np.zeros((6, 1, 2), dtype=np.uint16)
    b[5, 0, 0] = 1  # unsupported sand
    b[4, 0, 1] = 1  # sand above stone
    b[0, 0, 1] = 2
    out = settle_gravity_blocks(
        Structure(b, ["minecraft:air", "minecraft:sand", "minecraft:stone"])
    )
    assert "sand" in out.palette[out.blocks[0, 0, 0]], "free sand falls to the floor"
    assert "sand" in out.palette[out.blocks[1, 0, 1]], "sand rests on the stone"


# -- procedural grammar ----------------------------------------------------------------


def test_every_family_produces_a_non_empty_build():
    for name in FAMILIES:
        gen = BuildGenerator(families=[name], max_extent=64)
        s = gen.generate(0)
        assert s.structure.n_solid >= 8, f"{name} produced an empty build"
        assert s.caption.strip(), f"{name} produced an empty caption"


def test_generation_is_deterministic():
    a = BuildGenerator().generate(42)
    b = BuildGenerator().generate(42)
    assert a.caption == b.caption
    assert (a.structure.blocks == b.structure.blocks).all()


def test_captions_are_varied():
    gen = BuildGenerator()
    caps = [gen.generate(i).caption for i in range(600)]
    assert len(set(caps)) / len(caps) > 0.8, "captions must not be a lookup table"


def test_captions_never_emit_a_broken_article():
    gen = BuildGenerator()
    for i in range(500):
        c = gen.generate(i).caption
        for vowel in "aeiou":
            assert f" a {vowel}" not in c, f"bad article in {c!r}"


def test_size_class_matches_the_finished_build():
    gen = BuildGenerator()
    for i in range(200):
        s = gen.generate(i)
        lo, hi = SIZE_BANDS[s.attributes["size_class"]]
        assert lo <= max(s.structure.size) <= hi


def test_size_class_for_is_monotone():
    assert size_class_for(5) == "tiny"
    assert size_class_for(60) == "huge"


def test_max_extent_is_respected():
    gen = BuildGenerator(max_extent=32)
    for i in range(120):
        assert max(gen.generate(i).structure.size) <= 32


# -- dataset ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_vocab() -> BlockVocab:
    return build_vocab_from_procedural(300, max_size=512, min_count=2)


def test_vocab_covers_held_out_builds(small_vocab):
    gen = BuildGenerator()
    total = miss = 0
    for i in range(5000, 5100):
        for state, n in gen.generate(i).structure.block_counts().items():
            total += n
            if small_vocab.get(state, -1) < 0:
                miss += n
    assert 1 - miss / total > 0.95


def test_structure_to_example_shapes(small_vocab):
    st = BuildGenerator().generate(0).structure
    ex = structure_to_example(st, small_vocab, CanvasSpec((32, 32, 32)), caption="x", augment=False)
    assert ex is not None
    assert ex["tokens"].ndim == 3
    assert (ex["tokens"] != MASK_ID).all(), "control tokens must never appear in data"


def test_oversized_builds_are_rejected(small_vocab):
    st = Structure(np.ones((40, 40, 40), dtype=np.uint16), ["minecraft:air", "minecraft:stone"])
    assert structure_to_example(st, small_vocab, CanvasSpec((16, 16, 16))) is None


def test_collate_pads_to_the_batch_maximum(small_vocab):
    canvas = CanvasSpec((32, 32, 32), granularity=2)
    ds = ProceduralDataset(small_vocab, canvas, length=32, augment=False)
    batch = collate([ds[i] for i in range(4)], canvas)
    ch, cl, cw = batch["canvas"]
    assert batch["tokens"].shape == (4, ch, cl, cw)
    assert all(v % 2 == 0 for v in (ch, cl, cw)), "canvas must stay patch-divisible"
    assert (batch["tokens"] != MASK_ID).all()


def test_dataset_is_deterministic(small_vocab):
    canvas = CanvasSpec((32, 32, 32))
    a = ProceduralDataset(small_vocab, canvas, length=16, seed=3)[5]
    b = ProceduralDataset(small_vocab, canvas, length=16, seed=3)[5]
    assert (a["tokens"] == b["tokens"]).all()
    assert a["caption"] == b["caption"]


def test_shape_sampler_groups_similar_shapes():
    extents = np.array([[8, 8, 8]] * 20 + [[30, 6, 6]] * 20)
    sampler = ShapeBatchSampler(extents, 4, granularity=2, shuffle=False, window=64)
    for batch in sampler:
        shapes = {tuple(extents[i]) for i in batch}
        assert len(shapes) == 1, "a batch must not mix wildly different shapes"


def test_shape_bucketing_beats_a_fixed_canvas(small_vocab):
    """The measured claim in ARCHITECTURE.md, pinned as a regression test."""
    canvas = CanvasSpec((32, 32, 32), granularity=2)
    ds = ProceduralDataset(small_vocab, canvas, length=256, augment=True, seed=1)
    sampler = ShapeBatchSampler(ds.extents, 8, granularity=2, seed=0, drop_last=True)
    airs, cells = [], []
    for k, idxs in enumerate(sampler):
        if k >= 8:
            break
        b = collate([ds[i] for i in idxs], canvas)
        airs.append(float((b["tokens"] == AIR_ID).float().mean()))
        cells.append(b["tokens"][0].numel())
    assert np.mean(airs) < 0.93, "shape bucketing must beat the ~0.97 of a fixed canvas"
    assert np.mean(cells) < 32**3 / 2, "and must more than halve the token count"


# -- mixture and curriculum ------------------------------------------------------------


def test_mixture_extents_match_its_items(small_vocab):
    """A mixture must report shapes, or stage-2 loses shape bucketing silently."""
    canvas = CanvasSpec((32, 32, 32), granularity=2)
    a = ProceduralDataset(small_vocab, canvas, length=48, seed=1)
    b = ProceduralDataset(small_vocab, canvas, length=32, seed=7)
    m = MixtureDataset([a, b], [1.0, 0.0], final_weights=[0.25, 0.75], length=64, seed=0)
    ext = m.extents
    assert ext is not None and ext.shape == (64, 3)
    for i in (0, 7, 31, 63):
        assert tuple(m[i]["tokens"].shape) == tuple(ext[i])


def test_curriculum_changes_the_mixture(small_vocab):
    canvas = CanvasSpec((32, 32, 32))
    a = ProceduralDataset(small_vocab, canvas, length=48, seed=1)
    b = ProceduralDataset(small_vocab, canvas, length=32, seed=7)
    m = MixtureDataset([a, b], [1.0, 0.0], final_weights=[0.0, 1.0], length=64, seed=0)
    assert m.weights[0] == pytest.approx(1.0)
    assert (m._assign[:, 0] == 0).all(), "weight 0 must draw nothing from the second set"
    m.set_progress(1.0)
    assert m.weights[1] == pytest.approx(1.0)
    assert (m._assign[:, 0] == 1).all()
    # extents must stay consistent with the new assignment
    ext = m.extents
    assert tuple(m[3]["tokens"].shape) == tuple(ext[3])
