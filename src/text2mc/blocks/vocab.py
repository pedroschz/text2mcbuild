"""The token vocabulary: canonical block states <-> integer ids.

Design decisions, and why
=========================

**Joint (type, orientation) tokens, not a flat state vocabulary.**
:mod:`text2mc.blocks.registry` collapses ~34,300 raw block states into ~5,300
canonical ``(type, orientation)`` pairs.  We tokenise those pairs directly.  A
5k-way softmax over a 32x32x32 grid is cheap; a 34k-way one is not, and most of
the extra 29k symbols are states the game overwrites anyway.

**Factorised side-channels, joint output head.**
Each token carries a ``type_id`` (which of the ~1250 blocks) and an
``orient_id`` (which of the ~550 orientation codes).  The model embeds
``type_emb[type_id] + orient_emb[orient_id]`` so that "oak_stairs facing north"
and "brick_stairs facing north" share the orientation direction in embedding
space, while the output head stays a single joint linear layer -- simple,
numerically stable, and it makes constrained decoding trivial because every
logit corresponds to a legal state.  (The alternative, two independent heads,
needs a legality mask at every step and cannot express type/orientation
correlations in one shot.)

**Data-driven pruning.**
Real builds use a heavy-tailed slice of the registry.  :meth:`BlockVocab.from_counts`
keeps the head of the distribution and remaps the tail through
:data:`FALLBACK_BLOCKS`, so a rare modded block becomes ``stone`` rather than an
``<unk>`` the model must learn to avoid emitting.

**Symmetry as a token permutation.**
Rotating a build 90 degrees about Y is *not* just a numpy transpose: every
``facing``/``axis``/``rotation``/rail-``shape`` property has to be remapped too.
:attr:`BlockVocab.rot_y_perm` and :attr:`BlockVocab.mirror_x_perm` precompute
those remaps as int arrays, so augmentation is one gather.  This is the single
most bug-prone part of a Minecraft data pipeline and it is unit-tested to round
trip (``rot^4 == identity``, ``mirror^2 == identity``).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .registry import BlockRegistry, default_registry, format_state, parse_state

__all__ = [
    "PAD_ID",
    "MASK_ID",
    "UNK_ID",
    "AIR_ID",
    "N_SPECIAL",
    "SPECIAL_TOKENS",
    "BlockVocab",
    "rotate_props_y",
    "mirror_props_x",
]

# --------------------------------------------------------------------------------------
# Special tokens
# --------------------------------------------------------------------------------------

PAD_ID = 0  # outside the structure's bounding box; never a prediction target
MASK_ID = 1  # the absorbing state for masked-diffusion training
UNK_ID = 2  # block not in vocabulary and with no fallback (should be ~0% of data)
AIR_ID = 3  # minecraft:air (and cave_air / void_air, which canonicalise to it)
N_SPECIAL = 4
SPECIAL_TOKENS = ["<pad>", "<mask>", "<unk>", "minecraft:air"]

#: Substring -> replacement used when a block is outside the pruned vocabulary.
#: Ordered; first match wins.  Keeps the *material family* wherever possible so
#: that a pruned ``deepslate_tile_wall`` degrades to ``deepslate_tiles`` rather
#: than to something visually unrelated.
FALLBACK_RULES: list[tuple[str, str]] = [
    ("_wall_torch", "torch"),
    ("_shulker_box", "chest"),
    ("_glazed_terracotta", "terracotta"),
    ("_concrete_powder", "concrete"),
    ("infested_", ""),  # infested_stone -> stone
    ("waxed_", ""),
    ("_stairs", ""),
    ("_slab", ""),
    ("_wall", ""),
    ("_fence_gate", "_fence"),
    ("_button", ""),
    ("_pressure_plate", ""),
    ("_trapdoor", "_planks"),
    ("_door", "_planks"),
    ("_sign", "_planks"),
    ("_log", "_planks"),
    ("_wood", "_planks"),
    ("_stem", "_planks"),
    ("_hyphae", "_planks"),
    ("_bricks", "bricks"),
    ("_tiles", "stone"),
]

#: Absolute last resort, in priority order.
FALLBACK_BLOCKS: list[str] = ["minecraft:stone", "minecraft:air"]


# --------------------------------------------------------------------------------------
# Symmetry operations on block state properties
# --------------------------------------------------------------------------------------

# Minecraft axes: +X = east, +Y = up, +Z = south.  "Rotate 90 CW" means clockwise
# when viewed from above with north (-Z) pointing up on the map, i.e.
# north -> east -> south -> west -> north.

_FACING_ROT_Y = {"north": "east", "east": "south", "south": "west", "west": "north"}
_AXIS_ROT_Y = {"x": "z", "z": "x", "y": "y"}
_RAIL_SHAPE_ROT_Y = {
    "north_south": "east_west",
    "east_west": "north_south",
    "ascending_north": "ascending_east",
    "ascending_east": "ascending_south",
    "ascending_south": "ascending_west",
    "ascending_west": "ascending_north",
    "north_east": "south_east",
    "south_east": "south_west",
    "south_west": "north_west",
    "north_west": "north_east",
}
# Stair/other corner shapes survive only if a caller opted them back in; the
# default registry marks them derived, but the map is kept for completeness.
_CORNER_SHAPE_ROT_Y = {
    "straight": "straight",
    "inner_left": "inner_left",
    "inner_right": "inner_right",
    "outer_left": "outer_left",
    "outer_right": "outer_right",
}

_FACING_MIRROR_X = {"north": "north", "south": "south", "east": "west", "west": "east"}
_RAIL_SHAPE_MIRROR_X = {
    "north_south": "north_south",
    "east_west": "east_west",
    "ascending_north": "ascending_north",
    "ascending_south": "ascending_south",
    "ascending_east": "ascending_west",
    "ascending_west": "ascending_east",
    "north_east": "north_west",
    "north_west": "north_east",
    "south_east": "south_west",
    "south_west": "south_east",
}
_CORNER_SHAPE_MIRROR_X = {
    "straight": "straight",
    "inner_left": "inner_right",
    "inner_right": "inner_left",
    "outer_left": "outer_right",
    "outer_right": "outer_left",
}


def rotate_props_y(props: dict[str, str], quarter_turns: int = 1) -> dict[str, str]:
    """Remap orientation properties for a rotation about the Y axis.

    ``quarter_turns`` counts 90-degree clockwise steps viewed from above.
    """
    out = dict(props)
    for _ in range(quarter_turns % 4):
        nxt = dict(out)
        if "facing" in out:
            nxt["facing"] = _FACING_ROT_Y.get(out["facing"], out["facing"])
        if "axis" in out:
            nxt["axis"] = _AXIS_ROT_Y.get(out["axis"], out["axis"])
        if "rotation" in out:
            # 16-step sign rotation; 0 = south, increasing clockwise from above.
            nxt["rotation"] = str((int(out["rotation"]) + 4) % 16)
        if "shape" in out:
            s = out["shape"]
            nxt["shape"] = _RAIL_SHAPE_ROT_Y.get(s, _CORNER_SHAPE_ROT_Y.get(s, s))
        out = nxt
    return out


def mirror_props_x(props: dict[str, str]) -> dict[str, str]:
    """Remap orientation properties for a mirror across the X axis (east <-> west)."""
    out = dict(props)
    if "facing" in out:
        out["facing"] = _FACING_MIRROR_X.get(out["facing"], out["facing"])
    if "rotation" in out:
        out["rotation"] = str((16 - int(out["rotation"])) % 16)
    if "shape" in out:
        s = out["shape"]
        out["shape"] = _RAIL_SHAPE_MIRROR_X.get(s, _CORNER_SHAPE_MIRROR_X.get(s, s))
    if "hinge" in out:
        out["hinge"] = {"left": "right", "right": "left"}.get(out["hinge"], out["hinge"])
    return out


# --------------------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------------------


@dataclass
class BlockVocab:
    """A bijection between canonical block states and contiguous integer ids.

    Ids ``0..N_SPECIAL-1`` are special tokens (see module constants); ids from
    ``N_SPECIAL`` onwards are real block states in a deterministic order.
    """

    states: list[str]  # index -> canonical state string (specials included)
    mc_version: str = "unknown"
    _index: dict[str, int] = field(default_factory=dict, repr=False)
    _type_ids: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]
    _orient_ids: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]
    _type_names: list[str] = field(default_factory=list, repr=False)
    _orient_codes: list[str] = field(default_factory=list, repr=False)
    _rot_y: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]
    _mirror_x: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]
    _fallback_cache: dict[str, int] = field(default_factory=dict, repr=False)

    # -- construction ------------------------------------------------------------------

    def __post_init__(self) -> None:
        if self.states[:N_SPECIAL] != SPECIAL_TOKENS:
            raise ValueError(
                f"vocabulary must start with the {N_SPECIAL} special tokens {SPECIAL_TOKENS}"
            )
        self._index = {s: i for i, s in enumerate(self.states)}
        if len(self._index) != len(self.states):
            dupes = [s for s, c in Counter(self.states).items() if c > 1]
            raise ValueError(f"duplicate states in vocabulary: {dupes[:5]}")
        self._build_factors()
        self._build_symmetries()

    @classmethod
    def full(cls, registry: BlockRegistry | None = None) -> BlockVocab:
        """Every canonical state in the registry (~5,300 tokens)."""
        reg = registry or default_registry()
        states = list(SPECIAL_TOKENS)
        seen = set(states)
        for st in reg.iter_states():
            s = str(st)
            if s in seen:
                continue
            seen.add(s)
            states.append(s)
        return cls(states, mc_version=reg.mc_version)

    @classmethod
    def from_counts(
        cls,
        counts: Counter | dict[str, int],
        *,
        registry: BlockRegistry | None = None,
        max_size: int | None = 4096,
        min_count: int = 8,
    ) -> BlockVocab:
        """Build a vocabulary from observed block-state frequencies.

        States are canonicalised first, then kept if they clear ``min_count``,
        then truncated to ``max_size`` by descending frequency.  Anything
        dropped is routed through :data:`FALLBACK_RULES` at encode time.
        """
        reg = registry or default_registry()
        canon: Counter = Counter()
        for state, n in counts.items():
            canon[str(reg.canonicalize(state))] += n
        for s in SPECIAL_TOKENS:
            canon.pop(s, None)
        ranked = [s for s, n in canon.most_common() if n >= min_count]
        if max_size is not None:
            ranked = ranked[: max(0, max_size - N_SPECIAL)]
        return cls(list(SPECIAL_TOKENS) + ranked, mc_version=reg.mc_version)

    # -- factorisation -----------------------------------------------------------------

    def _build_factors(self) -> None:
        type_ids, orient_ids = [], []
        type_index: dict[str, int] = {}
        orient_index: dict[str, int] = {}
        for i, s in enumerate(self.states):
            if i < N_SPECIAL and s.startswith("<"):
                tname, ocode = s, "<none>"
            else:
                name, props = parse_state(s)
                tname = name
                ocode = ",".join(f"{k}={props[k]}" for k in sorted(props)) or "<none>"
            type_ids.append(type_index.setdefault(tname, len(type_index)))
            orient_ids.append(orient_index.setdefault(ocode, len(orient_index)))
        self._type_ids = np.asarray(type_ids, dtype=np.int32)
        self._orient_ids = np.asarray(orient_ids, dtype=np.int32)
        self._type_names = [k for k, _ in sorted(type_index.items(), key=lambda kv: kv[1])]
        self._orient_codes = [k for k, _ in sorted(orient_index.items(), key=lambda kv: kv[1])]

    def _build_symmetries(self) -> None:
        rot = np.arange(len(self.states), dtype=np.int32)
        mir = np.arange(len(self.states), dtype=np.int32)
        for i, s in enumerate(self.states):
            if i < N_SPECIAL:
                continue
            name, props = parse_state(s)
            if props:
                rot[i] = self._index.get(format_state(name, rotate_props_y(props, 1)), i)
                mir[i] = self._index.get(format_state(name, mirror_props_x(props)), i)
        self._rot_y, self._mirror_x = rot, mir

    # -- properties --------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.states)

    @property
    def size(self) -> int:
        return len(self.states)

    @property
    def n_types(self) -> int:
        return len(self._type_names)

    @property
    def n_orients(self) -> int:
        return len(self._orient_codes)

    @property
    def type_ids(self) -> np.ndarray:
        """``(V,) int32`` -- block-type index of each token, for factorised embeddings."""
        return self._type_ids

    @property
    def orient_ids(self) -> np.ndarray:
        """``(V,) int32`` -- orientation-code index of each token."""
        return self._orient_ids

    @property
    def rot_y_perm(self) -> np.ndarray:
        """``(V,) int32`` -- token id after one 90-degree clockwise turn about Y."""
        return self._rot_y

    @property
    def mirror_x_perm(self) -> np.ndarray:
        """``(V,) int32`` -- token id after mirroring across the X axis."""
        return self._mirror_x

    def rot_y_perm_k(self, quarter_turns: int) -> np.ndarray:
        """Composition of :attr:`rot_y_perm` applied ``quarter_turns`` times."""
        perm = np.arange(self.size, dtype=np.int32)
        for _ in range(quarter_turns % 4):
            perm = self._rot_y[perm]
        return perm

    # -- encoding ----------------------------------------------------------------------

    def get(self, state: str, default: int = UNK_ID) -> int:
        return self._index.get(state, default)

    def encode_state(
        self, state: str, *, registry: BlockRegistry | None = None, use_fallback: bool = True
    ) -> int:
        """Map an arbitrary block state string to a token id.

        Canonicalises first, then tries the exact state, then the block's
        default orientation, then :data:`FALLBACK_RULES`, then
        :data:`FALLBACK_BLOCKS`.
        """
        reg = registry or default_registry()
        canon = str(reg.canonicalize(state))
        hit = self._index.get(canon)
        if hit is not None:
            return hit
        if not use_fallback:
            return UNK_ID
        cached = self._fallback_cache.get(canon)
        if cached is not None:
            return cached
        resolved = self._resolve_fallback(canon, reg)
        self._fallback_cache[canon] = resolved
        return resolved

    def _resolve_fallback(self, canon: str, reg: BlockRegistry) -> int:
        name, _ = parse_state(canon)
        # 1. Same block, default orientation.
        bare = self._index.get(format_state(name, reg.default_props(name)))
        if bare is None:
            bare = self._index.get(name)
        if bare is not None:
            return bare
        # 2. Material-family rewrite rules.
        short = name.split(":", 1)[1]
        for needle, repl in FALLBACK_RULES:
            if needle and needle in short:
                cand = short.replace(needle, repl).strip("_")
                if not cand:
                    continue
                for probe in (f"minecraft:{cand}", f"minecraft:{cand}s", f"minecraft:{cand}_block"):
                    got = self._index.get(probe)
                    if got is not None:
                        return got
        # 3. Global fallbacks.
        for fb in FALLBACK_BLOCKS:
            got = self._index.get(fb)
            if got is not None:
                return got
        return UNK_ID

    def encode_palette(
        self, palette: list[str], *, registry: BlockRegistry | None = None
    ) -> np.ndarray:
        """Vectorised :meth:`encode_state` over a structure's local palette.

        Returns ``(len(palette),) int32`` suitable for ``lut[block_indices]``.
        """
        reg = registry or default_registry()
        return np.asarray(
            [self.encode_state(s, registry=reg) for s in palette], dtype=np.int32
        )

    def decode(self, token: int) -> str:
        if token < 0 or token >= len(self.states):
            raise IndexError(f"token {token} out of range for vocab of size {len(self.states)}")
        return self.states[token]

    def decode_array(self, tokens: np.ndarray) -> list[str]:
        return [self.states[int(t)] for t in np.asarray(tokens).reshape(-1)]

    def is_special(self, token: int) -> bool:
        return token < N_SPECIAL

    # -- serialisation -----------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "text2mc.blockvocab.v1",
            "mc_version": self.mc_version,
            "size": self.size,
            "n_types": self.n_types,
            "n_orients": self.n_orients,
            "states": self.states,
        }
        path.write_text(json.dumps(payload, indent=0), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BlockVocab:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "text2mc.blockvocab.v1":
            raise ValueError(f"unexpected vocab format: {payload.get('format')!r}")
        return cls(list(payload["states"]), mc_version=payload.get("mc_version", "unknown"))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"BlockVocab(size={self.size}, types={self.n_types}, "
            f"orients={self.n_orients}, mc={self.mc_version})"
        )
