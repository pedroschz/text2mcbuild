"""Block registry, vocabulary and the symmetry permutations."""

from __future__ import annotations

import numpy as np
import pytest

from text2mc.blocks.registry import BlockRegistry, default_registry, format_state, parse_state
from text2mc.blocks.vocab import (
    AIR_ID,
    MASK_ID,
    N_SPECIAL,
    SPECIAL_TOKENS,
    BlockVocab,
    mirror_props_x,
    rotate_props_y,
)


@pytest.fixture(scope="module")
def registry() -> BlockRegistry:
    return default_registry()


@pytest.fixture(scope="module")
def vocab(registry) -> BlockVocab:
    return BlockVocab.full(registry)


# -- parsing ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,name,props",
    [
        ("stone", "minecraft:stone", {}),
        ("minecraft:stone", "minecraft:stone", {}),
        ("oak_stairs[facing=north]", "minecraft:oak_stairs", {"facing": "north"}),
        (
            "minecraft:oak_stairs[facing=north,half=bottom]",
            "minecraft:oak_stairs",
            {"facing": "north", "half": "bottom"},
        ),
    ],
)
def test_parse_state(text, name, props):
    assert parse_state(text) == (name, props)


def test_format_state_is_deterministic():
    a = format_state("oak_stairs", {"half": "bottom", "facing": "north"})
    b = format_state("minecraft:oak_stairs", {"facing": "north", "half": "bottom"})
    assert a == b == "minecraft:oak_stairs[facing=north,half=bottom]"


# -- canonicalisation ------------------------------------------------------------------


def test_registry_has_the_expected_scale(registry):
    assert len(registry) > 1000
    assert "minecraft:oak_stairs" in registry


def test_derived_properties_are_dropped(registry):
    # Stair `shape` and `waterlogged` are recomputed by the game.
    got = registry.canonicalize(
        "minecraft:oak_stairs[facing=north,half=bottom,shape=inner_left,waterlogged=true]"
    )
    assert str(got) == "minecraft:oak_stairs[facing=north,half=bottom]"


def test_connection_flags_are_dropped(registry):
    assert str(registry.canonicalize("oak_fence[north=true,east=true]")) == "minecraft:oak_fence"
    assert (
        str(registry.canonicalize("redstone_wire[east=side,north=up,power=7]"))
        == "minecraft:redstone_wire"
    )


def test_air_variants_collapse(registry):
    for name in ("minecraft:air", "minecraft:cave_air", "minecraft:void_air"):
        assert str(registry.canonicalize(name)) == "minecraft:air"


def test_unknown_blocks_do_not_raise(registry):
    assert str(registry.canonicalize("create:cogwheel[axis=x]")) == "create:cogwheel"


def test_canonicalisation_collapses_the_state_space(registry):
    n = registry.n_canonical_states()
    assert 3000 < n < 8000, f"expected ~5.3k canonical states, got {n}"


# -- vocabulary ------------------------------------------------------------------------


def test_special_tokens_come_first(vocab):
    assert vocab.states[:N_SPECIAL] == SPECIAL_TOKENS
    assert vocab.get("minecraft:air") == AIR_ID


def test_vocab_round_trips_every_token(vocab):
    for i in range(0, vocab.size, 37):
        assert vocab.get(vocab.decode(i), -1) == i


def test_factorisation_is_a_bijection(vocab):
    pairs = set(zip(vocab.type_ids.tolist(), vocab.orient_ids.tolist()))
    assert len(pairs) == vocab.size, "(type, orientation) must uniquely identify a token"


def test_rotation_is_an_order_four_permutation(vocab):
    perm = vocab.rot_y_perm
    ident = np.arange(vocab.size)
    assert sorted(perm.tolist()) == ident.tolist(), "rotation must be a permutation"
    assert (perm[perm[perm[perm]]] == ident).all(), "rot^4 must be the identity"


def test_mirror_is_an_involution(vocab):
    perm = vocab.mirror_x_perm
    assert (perm[perm] == np.arange(vocab.size)).all()


@pytest.mark.parametrize(
    "state,expected",
    [
        ("minecraft:oak_stairs[facing=north,half=bottom]",
         "minecraft:oak_stairs[facing=east,half=bottom]"),
        ("minecraft:oak_log[axis=x]", "minecraft:oak_log[axis=z]"),
        ("minecraft:oak_sign[rotation=0]", "minecraft:oak_sign[rotation=4]"),
        ("minecraft:rail[shape=north_east]", "minecraft:rail[shape=south_east]"),
    ],
)
def test_rotation_maps_orientations_correctly(vocab, state, expected):
    assert vocab.decode(int(vocab.rot_y_perm[vocab.get(state)])) == expected


def test_rotate_props_matches_the_permutation():
    props = {"facing": "north", "half": "bottom"}
    assert rotate_props_y(props, 1)["facing"] == "east"
    assert rotate_props_y(props, 4) == props
    assert mirror_props_x({"facing": "east"})["facing"] == "west"
    assert mirror_props_x({"rotation": "4"})["rotation"] == "12"


def test_rot_y_perm_k_composes(vocab):
    twice = vocab.rot_y_perm[vocab.rot_y_perm]
    assert (vocab.rot_y_perm_k(2) == twice).all()
    assert (vocab.rot_y_perm_k(0) == np.arange(vocab.size)).all()


# -- fallbacks and pruning -------------------------------------------------------------


def test_unknown_block_falls_back_to_a_real_block(vocab):
    tok = vocab.encode_state("create:cogwheel")
    assert tok != MASK_ID
    assert not vocab.decode(tok).startswith("<")


def test_pruned_vocab_routes_the_tail_through_fallbacks():
    counts = {"minecraft:stone": 100, "minecraft:oak_planks": 50, "minecraft:diamond_block": 1}
    v = BlockVocab.from_counts(counts, max_size=16, min_count=5)
    assert v.get("minecraft:stone", -1) >= 0
    assert v.get("minecraft:diamond_block", -1) == -1  # pruned
    assert not v.decode(v.encode_state("minecraft:diamond_block")).startswith("<")


def test_vocab_save_load_round_trip(tmp_path, vocab):
    p = tmp_path / "v.json"
    vocab.save(p)
    back = BlockVocab.load(p)
    assert back.states == vocab.states
    assert (back.rot_y_perm == vocab.rot_y_perm).all()


def test_duplicate_states_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        BlockVocab([*SPECIAL_TOKENS, "minecraft:stone", "minecraft:stone"])
