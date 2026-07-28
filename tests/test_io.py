"""Schematic I/O: varint and bit-packing codecs, and format round-trips.

Getting these wrong produces builds that are mirrored, axis-swapped or subtly
corrupted -- failures no loss curve will ever surface, so they are pinned here.
"""

from __future__ import annotations

import numpy as np
import pytest

from text2mc.io.litematic import pack_bits, read_litematic, unpack_bits, write_litematic
from text2mc.io.nbt_structure import read_nbt_structure, write_nbt_structure
from text2mc.io.schem import decode_varints, encode_varints, read_schem, write_schem
from text2mc.structure import Structure


@pytest.fixture
def hut() -> Structure:
    """A small building with a directional block, a window and a roof."""
    palette = [
        "minecraft:air",
        "minecraft:oak_planks",
        "minecraft:oak_stairs[facing=north,half=bottom]",
        "minecraft:glass",
        "minecraft:oak_door[facing=north,half=lower,open=false]",
    ]
    b = np.zeros((5, 7, 6), dtype=np.uint16)
    b[0, :, :] = 1
    b[1:4, 0, :] = 1
    b[1:4, -1, :] = 1
    b[1:4, :, 0] = 1
    b[1:4, :, -1] = 1
    b[2, 3, 0] = 3
    b[1, 3, 0] = 4
    b[4, :, :] = 2
    return Structure(b, palette, metadata={"name": "hut"})


def _resolved(st: Structure) -> np.ndarray:
    """Block-state string at every cell, for exact comparison."""
    return np.array(st.palette, dtype=object)[st.blocks]


# -- varints ---------------------------------------------------------------------------


@pytest.mark.parametrize("hi", [1, 2, 127, 128, 300, 16383, 16384, 70000])
def test_varint_round_trip(hi):
    v = np.random.default_rng(hi).integers(0, hi, size=2000)
    assert (decode_varints(encode_varints(v), len(v)) == v).all()


def test_varint_edge_cases():
    assert decode_varints(encode_varints(np.array([0])), 1).tolist() == [0]
    r = np.arange(1000)
    assert (decode_varints(encode_varints(r), 1000) == r).all()


def test_varint_accepts_signed_nbt_bytes():
    """NBT byte arrays are int8; the decoder must reinterpret them as unsigned."""
    raw = np.frombuffer(encode_varints(np.array([200, 300])), dtype=np.uint8)
    signed = raw.astype(np.int16).astype(np.int8)  # what nbtlib hands back
    assert decode_varints(signed, 2).tolist() == [200, 300]


def test_varint_rejects_a_short_stream():
    with pytest.raises(ValueError):
        decode_varints(encode_varints(np.array([1, 2])), 5)


# -- litematic bit packing -------------------------------------------------------------


@pytest.mark.parametrize("bits", [2, 3, 5, 7, 11, 13])
def test_spanning_bitpack_round_trip(bits):
    v = np.random.default_rng(bits).integers(0, 1 << bits, size=2000)
    assert (unpack_bits(pack_bits(v, bits), bits, len(v)) == v).all()


# -- format round trips ----------------------------------------------------------------


@pytest.mark.parametrize("version", [2, 3])
def test_schem_round_trip(tmp_path, hut, version):
    p = tmp_path / f"h_v{version}.schem"
    write_schem(hut, p, version=version)
    back = read_schem(p)
    assert back.size == hut.size
    assert (_resolved(back) == _resolved(hut)).all()
    assert back.metadata["source_format"] == f"sponge_v{version}"


def test_nbt_structure_round_trip(tmp_path, hut):
    p = tmp_path / "h.nbt"
    write_nbt_structure(hut, p)
    back = read_nbt_structure(p)
    assert back.size == hut.size
    assert (_resolved(back) == _resolved(hut)).all()


def test_litematic_round_trip(tmp_path, hut):
    p = tmp_path / "h.litematic"
    write_litematic(hut, p)
    back = read_litematic(p)
    assert back.size == hut.size
    assert (_resolved(back) == _resolved(hut)).all()


def test_formats_agree_with_each_other(tmp_path, hut):
    write_schem(hut, tmp_path / "a.schem")
    write_nbt_structure(hut, tmp_path / "a.nbt")
    write_litematic(hut, tmp_path / "a.litematic")
    a = _resolved(read_schem(tmp_path / "a.schem"))
    b = _resolved(read_nbt_structure(tmp_path / "a.nbt"))
    c = _resolved(read_litematic(tmp_path / "a.litematic"))
    assert (a == b).all() and (b == c).all()


# -- geometry --------------------------------------------------------------------------


def test_rotation_is_order_four(hut):
    st = hut
    for _ in range(4):
        st = st.rotate_y(1)
    assert (_resolved(st) == _resolved(hut)).all()


def test_mirror_is_an_involution(hut):
    assert (_resolved(hut.mirror_x().mirror_x()) == _resolved(hut)).all()


def test_rotation_swaps_the_horizontal_extent(hut):
    w, h, l = hut.size
    assert hut.rotate_y(1).size == (l, h, w)


def test_north_edge_rotates_to_the_east_edge():
    """The single most load-bearing convention in the whole pipeline.

    A 90-degree clockwise turn viewed from above must move a block on the north
    edge to the east edge *and* turn a north-facing stair into an east-facing
    one.  If the array transform and the palette remap disagree, every build
    comes out subtly wrong and nothing else in the stack notices.
    """
    b = np.zeros((1, 5, 3), dtype=np.uint16)
    b[0, 0, 1] = 1  # north edge (z = 0)
    st = Structure(b, ["minecraft:air", "minecraft:oak_stairs[facing=north,half=bottom]"])
    r = st.rotate_y(1)
    _, _, xs = np.nonzero(r.blocks)
    assert xs[0] == r.width - 1, "north edge must become the east edge"
    assert "facing=east" in r.palette[1]


def test_crop_to_content():
    b = np.zeros((6, 6, 6), dtype=np.uint16)
    b[2:4, 1:3, 3:5] = 1
    st = Structure(b, ["minecraft:air", "minecraft:stone"]).crop_to_content()
    assert st.blocks.shape == (2, 2, 2)
    assert st.n_solid == 8


def test_normalize_palette_merges_equivalent_states():
    palette = [
        "minecraft:air",
        "minecraft:oak_fence[north=true,east=false]",
        "minecraft:oak_fence[north=false,east=true]",
    ]
    b = np.array([[[1, 2]]], dtype=np.uint16)
    st = Structure(b, palette).normalize_palette().compact_palette()
    assert len(st.palette) == 1, "both fences canonicalise to the same state"


def test_from_tokens_inverts_to_tokens():
    from text2mc.blocks.vocab import BlockVocab

    v = BlockVocab.full()
    b = np.zeros((3, 3, 3), dtype=np.uint16)
    b[0] = 1
    st = Structure(b, ["minecraft:air", "minecraft:stone"])
    tokens = st.to_tokens(v)
    back = Structure.from_tokens(tokens, v)
    assert (_resolved(back) == _resolved(st)).all()
