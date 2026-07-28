"""A small voxel drawing library, used by the procedural build grammar.

The API takes ``(x, y, z)`` arguments because that is how a builder thinks
(east, up, south), while the backing array stays in ``[y, z, x]`` order to match
:class:`text2mc.structure.Structure` and every schematic format on disk.  All
the index juggling lives here so that no other module has to think about it.

Every primitive is clipped to the canvas, so a build grammar can place a chimney
that pokes out of the top without special-casing bounds.
"""

from __future__ import annotations

import numpy as np

from ..structure import Structure

__all__ = ["Canvas"]

_AIR = "minecraft:air"


class Canvas:
    """A mutable block volume with a string palette that grows on demand."""

    def __init__(self, width: int, height: int, length: int) -> None:
        if min(width, height, length) < 1:
            raise ValueError(f"canvas dims must be >= 1, got {(width, height, length)}")
        self.width, self.height, self.length = int(width), int(height), int(length)
        self.blocks = np.zeros((self.height, self.length, self.width), dtype=np.uint16)
        self.palette: list[str] = [_AIR]
        self._index: dict[str, int] = {_AIR: 0}

    # -- palette -----------------------------------------------------------------------

    def id_of(self, state: str | None) -> int:
        if state is None or state == _AIR:
            return 0
        got = self._index.get(state)
        if got is None:
            got = len(self.palette)
            self._index[state] = got
            self.palette.append(state)
        return got

    # -- bounds ------------------------------------------------------------------------

    def _slices(self, x0, y0, z0, x1, y1, z1):
        """Inclusive box -> clipped ``[y, z, x]`` slices, or ``None`` if empty."""
        x0, x1 = sorted((int(x0), int(x1)))
        y0, y1 = sorted((int(y0), int(y1)))
        z0, z1 = sorted((int(z0), int(z1)))
        x0, x1 = max(0, x0), min(self.width - 1, x1)
        y0, y1 = max(0, y0), min(self.height - 1, y1)
        z0, z1 = max(0, z0), min(self.length - 1, z1)
        if x0 > x1 or y0 > y1 or z0 > z1:
            return None
        return slice(y0, y1 + 1), slice(z0, z1 + 1), slice(x0, x1 + 1)

    def in_bounds(self, x: int, y: int, z: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height and 0 <= z < self.length

    # -- primitives --------------------------------------------------------------------

    def set(self, x: int, y: int, z: int, block: str | None) -> None:
        """Set a single block.  Out-of-bounds writes are ignored."""
        if self.in_bounds(x, y, z):
            self.blocks[y, z, x] = self.id_of(block)

    def get(self, x: int, y: int, z: int) -> str:
        if not self.in_bounds(x, y, z):
            return _AIR
        return self.palette[int(self.blocks[y, z, x])]

    def fill(self, x0, y0, z0, x1, y1, z1, block: str | None) -> None:
        """Fill a solid inclusive box."""
        sl = self._slices(x0, y0, z0, x1, y1, z1)
        if sl is not None:
            self.blocks[sl] = self.id_of(block)

    def hollow_box(
        self, x0, y0, z0, x1, y1, z1, block: str | None, *, floor=True, ceiling=True
    ) -> None:
        """Fill only the shell of a box (the four walls, plus optional lid/base)."""
        x0, x1 = sorted((int(x0), int(x1)))
        y0, y1 = sorted((int(y0), int(y1)))
        z0, z1 = sorted((int(z0), int(z1)))
        self.fill(x0, y0, z0, x1, y1, z0, block)  # north wall
        self.fill(x0, y0, z1, x1, y1, z1, block)  # south wall
        self.fill(x0, y0, z0, x0, y1, z1, block)  # west wall
        self.fill(x1, y0, z0, x1, y1, z1, block)  # east wall
        if floor:
            self.fill(x0, y0, z0, x1, y0, z1, block)
        if ceiling:
            self.fill(x0, y1, z0, x1, y1, z1, block)

    def rect_outline(self, x0, z0, x1, z1, y: int, block: str | None) -> None:
        """A single-height rectangular ring at height ``y``."""
        self.fill(x0, y, z0, x1, y, z0, block)
        self.fill(x0, y, z1, x1, y, z1, block)
        self.fill(x0, y, z0, x0, y, z1, block)
        self.fill(x1, y, z0, x1, y, z1, block)

    def cylinder(
        self, cx: float, y0: int, cz: float, radius: float, height: int,
        block: str | None, *, hollow: bool = False, thickness: float = 1.0,
    ) -> None:
        """A Y-axis cylinder centred on ``(cx, cz)``."""
        xs = np.arange(self.width) - cx
        zs = np.arange(self.length) - cz
        d2 = zs[:, None] ** 2 + xs[None, :] ** 2
        mask = d2 <= (radius + 0.5) ** 2
        if hollow:
            inner = max(0.0, radius - thickness)
            mask &= d2 >= (inner + 0.5) ** 2
        y1 = min(self.height, y0 + height)
        if y1 <= max(0, y0):
            return
        bid = self.id_of(block)
        for y in range(max(0, y0), y1):
            self.blocks[y][mask] = bid

    def sphere(
        self, cx: float, cy: float, cz: float, radius: float, block: str | None,
        *, hollow: bool = False, thickness: float = 1.0, half: str = "full",
    ) -> None:
        """A sphere or hemisphere.  ``half`` is ``full``, ``top`` or ``bottom``."""
        ys = np.arange(self.height) - cy
        zs = np.arange(self.length) - cz
        xs = np.arange(self.width) - cx
        d2 = ys[:, None, None] ** 2 + zs[None, :, None] ** 2 + xs[None, None, :] ** 2
        mask = d2 <= (radius + 0.5) ** 2
        if hollow:
            inner = max(0.0, radius - thickness)
            mask &= d2 >= (inner + 0.5) ** 2
        if half == "top":
            mask &= (np.arange(self.height) >= cy)[:, None, None]
        elif half == "bottom":
            mask &= (np.arange(self.height) <= cy)[:, None, None]
        self.blocks[mask] = self.id_of(block)

    def cone(
        self, cx: float, y0: int, cz: float, radius: float, height: int,
        block: str | None, *, hollow: bool = False,
    ) -> None:
        """A cone tapering to a point at ``y0 + height - 1``."""
        for i in range(height):
            y = y0 + i
            if not (0 <= y < self.height):
                continue
            r = radius * (1.0 - i / max(1, height - 1)) if height > 1 else radius
            self.cylinder(cx, y, cz, r, 1, block, hollow=hollow, thickness=1.0)

    def pyramid(
        self, x0, y0, z0, x1, z1, block: str | None, *, step: int = 1, hollow: bool = False
    ) -> None:
        """A stepped rectangular pyramid rising from the given footprint."""
        x0, x1 = sorted((int(x0), int(x1)))
        z0, z1 = sorted((int(z0), int(z1)))
        y = int(y0)
        while x0 <= x1 and z0 <= z1 and y < self.height:
            if hollow:
                self.rect_outline(x0, z0, x1, z1, y, block)
            else:
                self.fill(x0, y, z0, x1, y, z1, block)
            x0 += step
            x1 -= step
            z0 += step
            z1 -= step
            y += 1

    def gable_roof(
        self, x0, y0, z0, x1, z1, stairs: str, slab: str | None = None,
        *, axis: str = "x", overhang: int = 1,
    ) -> int:
        """A pitched roof of stairs, ridged along ``axis``.  Returns the ridge height.

        Stair ``facing`` points *downhill*, which is how a player places them:
        the visible step then faces out from the roof.
        """
        x0, x1 = sorted((int(x0), int(x1)))
        z0, z1 = sorted((int(z0), int(z1)))
        x0 -= overhang
        x1 += overhang
        z0 -= overhang
        z1 += overhang
        y = int(y0)
        if axis == "x":  # ridge runs east-west, roof slopes along Z
            a, b = z0, z1
            while a <= b:
                self.fill(x0, y, a, x1, y, a, f"{stairs}[facing=north,half=bottom]")
                if b != a:
                    self.fill(x0, y, b, x1, y, b, f"{stairs}[facing=south,half=bottom]")
                a += 1
                b -= 1
                y += 1
                if y >= self.height:
                    break
            if a > b and slab and y - 1 < self.height:
                self.fill(x0, y - 1, b + 1, x1, y - 1, a - 1, f"{slab}[type=bottom]")
        else:  # ridge runs north-south, roof slopes along X
            a, b = x0, x1
            while a <= b:
                self.fill(a, y, z0, a, y, z1, f"{stairs}[facing=west,half=bottom]")
                if b != a:
                    self.fill(b, y, z0, b, y, z1, f"{stairs}[facing=east,half=bottom]")
                a += 1
                b -= 1
                y += 1
                if y >= self.height:
                    break
            if a > b and slab and y - 1 < self.height:
                self.fill(b + 1, y - 1, z0, a - 1, y - 1, z1, f"{slab}[type=bottom]")
        return y

    def hip_roof(self, x0, y0, z0, x1, z1, stairs: str, *, overhang: int = 1) -> int:
        """A four-sided sloping roof: each ring steps inward and up."""
        x0, x1 = sorted((int(x0), int(x1)))
        z0, z1 = sorted((int(z0), int(z1)))
        x0 -= overhang
        x1 += overhang
        z0 -= overhang
        z1 += overhang
        y = int(y0)
        while x0 <= x1 and z0 <= z1 and y < self.height:
            self.fill(x0, y, z0, x1, y, z0, f"{stairs}[facing=north,half=bottom]")
            self.fill(x0, y, z1, x1, y, z1, f"{stairs}[facing=south,half=bottom]")
            self.fill(x0, y, z0, x0, y, z1, f"{stairs}[facing=west,half=bottom]")
            self.fill(x1, y, z0, x1, y, z1, f"{stairs}[facing=east,half=bottom]")
            x0 += 1
            x1 -= 1
            z0 += 1
            z1 -= 1
            y += 1
        return y

    # -- composition -------------------------------------------------------------------

    def paste(self, other: Canvas, ox: int, oy: int, oz: int, *, skip_air: bool = True) -> None:
        """Stamp another canvas in at ``(ox, oy, oz)``."""
        sl = self._slices(ox, oy, oz, ox + other.width - 1, oy + other.height - 1,
                          oz + other.length - 1)
        if sl is None:
            return
        ys, zs, xs = sl
        sub = other.blocks[
            max(0, -oy) : max(0, -oy) + (ys.stop - ys.start),
            max(0, -oz) : max(0, -oz) + (zs.stop - zs.start),
            max(0, -ox) : max(0, -ox) + (xs.stop - xs.start),
        ]
        remap = np.asarray([self.id_of(s) for s in other.palette], dtype=np.uint16)
        mapped = remap[sub]
        if skip_air:
            np.copyto(self.blocks[sl], mapped, where=sub != 0)
        else:
            self.blocks[sl] = mapped

    def mirror_into_x(self) -> None:
        """Mirror the western half onto the eastern half, for exact bilateral symmetry.

        Orientation properties are *not* remapped -- callers that place
        directional blocks should mirror before placing them, or use
        :meth:`text2mc.structure.Structure.mirror_x` on the finished build.
        """
        half = self.width // 2
        self.blocks[:, :, self.width - half :] = self.blocks[:, :, :half][:, :, ::-1]

    # -- output ------------------------------------------------------------------------

    def to_structure(self, metadata: dict | None = None) -> Structure:
        return Structure(
            self.blocks.copy(), list(self.palette), (0, 0, 0), {}, dict(metadata or {})
        )

    @property
    def n_solid(self) -> int:
        return int((self.blocks != 0).sum())
