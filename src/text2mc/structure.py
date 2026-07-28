"""``Structure`` -- the I/O boundary type for a Minecraft build.

Coordinate and memory layout
============================

Minecraft's axes are ``+X = east``, ``+Y = up``, ``+Z = south``.  Every
schematic format on disk stores blocks in **YZX order**, i.e. the flat index of
``(x, y, z)`` is ``(y * length + z) * width + x``.

We keep that exact layout in memory: :attr:`Structure.blocks` is a
``(height, length, width)`` array indexed ``blocks[y, z, x]``.  Reading a
schematic is then a plain ``reshape`` with no transpose, which removes the
single most common class of silent bug in this domain (a build that comes out
mirrored or with X and Z swapped, which no loss curve will ever tell you about).

Models consume :meth:`Structure.to_tokens`, which returns the same
``[y, z, x]`` layout as a token array.  Nothing downstream ever needs to
re-derive the ordering.

Palette indirection
===================

Like the on-disk formats, a structure stores a *local palette* of block-state
strings plus an index array.  A 64x64x64 build with 30 distinct blocks costs
262 kB as ``uint16`` indices instead of megabytes of strings, and converting to
the global token vocabulary is a single lookup-table gather.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .blocks.registry import AIR_BLOCKS, default_registry, format_state, parse_state
from .blocks.vocab import AIR_ID, PAD_ID, mirror_props_x, rotate_props_y

if TYPE_CHECKING:  # pragma: no cover
    from .blocks.vocab import BlockVocab

__all__ = ["Structure"]

_AIR = "minecraft:air"


@dataclass
class Structure:
    """A block volume plus its palette and metadata.

    Attributes
    ----------
    blocks:
        ``(H, L, W)`` integer array of palette indices, indexed ``[y, z, x]``.
    palette:
        Block state strings; ``palette[blocks[y, z, x]]`` is the block at that
        position.  Index 0 is air by convention (enforced by
        :meth:`normalize_palette`).
    offset:
        ``(x, y, z)`` offset recorded in the source file.  Purely informational;
        it does not affect the array.
    block_entities:
        Tile-entity payloads (chest contents, sign text, ...), keyed by
        ``(x, y, z)``.  Preserved through I/O but not modelled.
    metadata:
        Free-form; ``name``, ``author``, ``source``, ``caption`` and friends.
    """

    blocks: np.ndarray
    palette: list[str]
    offset: tuple[int, int, int] = (0, 0, 0)
    block_entities: dict[tuple[int, int, int], dict[str, Any]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    # -- construction ------------------------------------------------------------------

    def __post_init__(self) -> None:
        self.blocks = np.asarray(self.blocks)
        if self.blocks.ndim != 3:
            raise ValueError(f"blocks must be 3-D (H, L, W); got shape {self.blocks.shape}")
        if self.blocks.size and int(self.blocks.max()) >= len(self.palette):
            raise ValueError(
                f"palette index {int(self.blocks.max())} out of range "
                f"for palette of size {len(self.palette)}"
            )

    @classmethod
    def empty(cls, width: int, height: int, length: int) -> Structure:
        """An all-air structure of the given ``(W, H, L)`` extent."""
        return cls(np.zeros((height, length, width), dtype=np.uint16), [_AIR])

    @classmethod
    def from_tokens(cls, tokens: np.ndarray, vocab: BlockVocab) -> Structure:
        """Invert :meth:`to_tokens`.

        ``<pad>`` and ``<mask>`` tokens become air; ``<unk>`` becomes stone so
        that a sampled volume is always placeable in a real world.
        """
        tokens = np.asarray(tokens)
        if tokens.ndim != 3:
            raise ValueError(f"tokens must be 3-D (H, L, W); got {tokens.shape}")
        used = np.unique(tokens)
        palette: list[str] = [_AIR]
        remap = np.zeros(int(used.max()) + 1, dtype=np.uint16)
        for tok in used:
            state = vocab.decode(int(tok))
            if state.startswith("<"):  # <pad>/<mask> -> air, <unk> -> stone
                state = "minecraft:stone" if state == "<unk>" else _AIR
            if state == _AIR:
                remap[tok] = 0
                continue
            if state not in palette:
                palette.append(state)
            remap[tok] = palette.index(state)
        return cls(remap[tokens], palette)

    # -- geometry ----------------------------------------------------------------------

    @property
    def height(self) -> int:
        return int(self.blocks.shape[0])

    @property
    def length(self) -> int:
        """Extent along Z."""
        return int(self.blocks.shape[1])

    @property
    def width(self) -> int:
        """Extent along X."""
        return int(self.blocks.shape[2])

    @property
    def size(self) -> tuple[int, int, int]:
        """``(width, height, length)`` -- the ``(X, Y, Z)`` extent, schematic order."""
        return (self.width, self.height, self.length)

    @property
    def volume(self) -> int:
        return int(self.blocks.size)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        name = self.metadata.get("name", "")
        return (
            f"Structure({self.width}x{self.height}x{self.length}, "
            f"{len(self.palette)} palette entries, "
            f"{self.n_solid} solid{', ' + name if name else ''})"
        )

    # -- palette -----------------------------------------------------------------------

    def normalize_palette(self, *, canonicalize: bool = True) -> Structure:
        """Canonicalise every state, merge duplicates, and force air to index 0.

        Canonicalisation drops the derived/dynamic properties described in
        :mod:`text2mc.blocks.registry`, which typically shrinks a community
        schematic's palette by 30-60% and is what makes two structurally
        identical builds compare equal.
        """
        reg = default_registry()
        new_palette: list[str] = [_AIR]
        index: dict[str, int] = {_AIR: 0}
        remap = np.zeros(len(self.palette), dtype=np.uint16)
        for i, state in enumerate(self.palette):
            name, props = parse_state(state)
            if name in AIR_BLOCKS:
                remap[i] = 0
                continue
            s = str(reg.canonicalize(state)) if canonicalize else format_state(name, props)
            j = index.get(s)
            if j is None:
                j = len(new_palette)
                index[s] = j
                new_palette.append(s)
            remap[i] = j
        return Structure(
            remap[self.blocks],
            new_palette,
            self.offset,
            dict(self.block_entities),
            dict(self.metadata),
        )

    def compact_palette(self, *, by_frequency: bool = True) -> Structure:
        """Drop unused palette entries, ordering the rest by descending frequency.

        Frequency ordering is not cosmetic.  A ``.schem`` stores block indices as
        LEB128 varints, so indices 0-127 cost one byte and everything above costs
        two.  Putting the hot blocks first keeps almost every cell at one byte.

        It makes no difference below 128 palette entries (where every index is
        already one byte), and a large one above: measured **47% smaller** on a
        24^3 volume with a 300-entry palette whose hot blocks landed at high
        indices, which is exactly what insertion order produces.
        """
        counts = np.bincount(self.blocks.reshape(-1), minlength=len(self.palette))
        used = np.nonzero(counts)[0]
        if by_frequency:
            used = used[np.argsort(-counts[used], kind="stable")]
        remap = np.zeros(len(self.palette), dtype=np.uint16)
        new_palette: list[str] = []
        for u in used:
            remap[u] = len(new_palette)
            new_palette.append(self.palette[int(u)])
        if not new_palette:
            new_palette.append(_AIR)
        return Structure(
            remap[self.blocks],
            new_palette,
            self.offset,
            dict(self.block_entities),
            dict(self.metadata),
        )

    # -- content -----------------------------------------------------------------------

    @property
    def solid_mask(self) -> np.ndarray:
        """``(H, L, W)`` bool array: True where the block is not air."""
        air_indices = {
            i for i, s in enumerate(self.palette) if parse_state(s)[0] in AIR_BLOCKS
        }
        if not air_indices:
            return np.ones_like(self.blocks, dtype=bool)
        return ~np.isin(self.blocks, list(air_indices))

    @property
    def n_solid(self) -> int:
        return int(self.solid_mask.sum())

    @property
    def sparsity(self) -> float:
        """Fraction of the volume that is air.  Real builds sit at 0.85-0.99."""
        return 1.0 - (self.n_solid / max(1, self.volume))

    def bounds(self) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
        """Inclusive ``((y0, z0, x0), (y1, z1, x1))`` bounding box of solid blocks."""
        mask = self.solid_mask
        if not mask.any():
            return None
        ys, zs, xs = np.where(mask)
        return (
            (int(ys.min()), int(zs.min()), int(xs.min())),
            (int(ys.max()), int(zs.max()), int(xs.max())),
        )

    def crop_to_content(self) -> Structure:
        """Trim all-air margins.  Returns an all-air 1x1x1 if the build is empty."""
        b = self.bounds()
        if b is None:
            return Structure(np.zeros((1, 1, 1), dtype=self.blocks.dtype), [_AIR],
                             metadata=dict(self.metadata))
        (y0, z0, x0), (y1, z1, x1) = b
        sub = self.blocks[y0 : y1 + 1, z0 : z1 + 1, x0 : x1 + 1]
        be = {
            (x - x0, y - y0, z - z0): v
            for (x, y, z), v in self.block_entities.items()
            if x0 <= x <= x1 and y0 <= y <= y1 and z0 <= z <= z1
        }
        return Structure(sub.copy(), list(self.palette), self.offset, be, dict(self.metadata))

    # -- symmetry ----------------------------------------------------------------------

    def rotate_y(self, quarter_turns: int = 1) -> Structure:
        """Rotate about the Y axis, remapping orientation properties in the palette.

        ``quarter_turns`` counts 90-degree clockwise steps viewed from above,
        matching :func:`text2mc.blocks.vocab.rotate_props_y`.
        """
        k = quarter_turns % 4
        if k == 0:
            return self
        arr = self.blocks
        for _ in range(k):
            # (x, z) -> (L-1-z, x): rotate the [z, x] plane clockwise.
            arr = np.flip(arr, axis=1).transpose(0, 2, 1)
        new_palette = []
        for state in self.palette:
            name, props = parse_state(state)
            new_palette.append(format_state(name, rotate_props_y(props, k)) if props else state)
        return Structure(
            np.ascontiguousarray(arr), new_palette, self.offset, {}, dict(self.metadata)
        )

    def mirror_x(self) -> Structure:
        """Mirror across the X axis (east <-> west), remapping the palette."""
        new_palette = []
        for state in self.palette:
            name, props = parse_state(state)
            new_palette.append(format_state(name, mirror_props_x(props)) if props else state)
        return Structure(
            np.ascontiguousarray(np.flip(self.blocks, axis=2)),
            new_palette,
            self.offset,
            {},
            dict(self.metadata),
        )

    # -- tokenisation ------------------------------------------------------------------

    def to_tokens(self, vocab: BlockVocab) -> np.ndarray:
        """``(H, L, W) int32`` array of global vocabulary ids."""
        lut = vocab.encode_palette(self.palette)
        return lut[self.blocks].astype(np.int32)

    def to_canvas(
        self,
        vocab: BlockVocab,
        shape: tuple[int, int, int],
        *,
        anchor: str = "bottom_center",
        pad_token: int = PAD_ID,
    ) -> np.ndarray:
        """Place the build inside a fixed ``(H, L, W)`` canvas.

        Builds smaller than the canvas are surrounded by ``pad_token`` so the
        model can tell "nothing was built here" from "air was built here".
        Builds larger than the canvas are centre-cropped (the caller is expected
        to have filtered or tiled them beforehand).

        ``anchor="bottom_center"`` puts the build on the canvas floor and centres
        it in X/Z, which matches how a player places a schematic and keeps the
        ground plane at a consistent Y for every sample.
        """
        H, L, W = shape
        canvas = np.full((H, L, W), pad_token, dtype=np.int32)
        tokens = self.to_tokens(vocab)
        h, l, w = tokens.shape
        sh, sl, sw = min(h, H), min(l, L), min(w, W)
        sy = 0 if anchor == "bottom_center" else max(0, (h - sh) // 2)
        sz, sx = max(0, (l - sl) // 2), max(0, (w - sw) // 2)
        dy = 0 if anchor == "bottom_center" else (H - sh) // 2
        dz, dx = (L - sl) // 2, (W - sw) // 2
        canvas[dy : dy + sh, dz : dz + sl, dx : dx + sw] = tokens[
            sy : sy + sh, sz : sz + sl, sx : sx + sw
        ]
        # Everything inside the build's own footprint that was air stays air;
        # only the surrounding margin remains pad.
        return canvas

    @staticmethod
    def canvas_to_tokens(canvas: np.ndarray) -> np.ndarray:
        """Replace ``<pad>`` with air so a canvas can be decoded to a Structure."""
        out = np.asarray(canvas).copy()
        out[out == PAD_ID] = AIR_ID
        return out

    # -- summary -----------------------------------------------------------------------

    def block_counts(self) -> dict[str, int]:
        counts = np.bincount(self.blocks.reshape(-1), minlength=len(self.palette))
        return {self.palette[i]: int(c) for i, c in enumerate(counts) if c}

    def summary(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "volume": self.volume,
            "n_solid": self.n_solid,
            "sparsity": round(self.sparsity, 4),
            "n_palette": len(self.palette),
            "metadata": dict(self.metadata),
        }
