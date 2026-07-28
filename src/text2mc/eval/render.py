"""Render a build to an image.

You cannot debug a generative model you cannot look at.  A loss curve will not
tell you that the model has learned to make grey boxes, that every roof is
inside-out, or that the "spruce cottage" is made of stone -- but one glance at
an isometric view will.

This is deliberately a small painter's-algorithm rasteriser rather than a real
renderer: no dependency beyond Pillow, no GPU, no Minecraft install, ~20 ms for
a 32^3 build.  It is good enough for three jobs:

1. eyeballing samples during training,
2. contact sheets in an evaluation report,
3. feeding a VLM for automatic captioning of unlabelled corpora -- tier 5 of the
   data plan, and the thing that unlocks any large archive you have rights to.

Colours come from ``assets/mc/block_colors.json``, derived from the vanilla
texture atlas by ``scripts/derive_block_colors.py``.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np

from ..blocks.registry import parse_state
from ..structure import Structure

__all__ = ["load_block_colors", "render_isometric", "render_orthographic", "contact_sheet"]

_COLORS_PATH = Path(__file__).resolve().parents[3] / "assets" / "mc" / "block_colors.json"
_FALLBACK = (150, 150, 150)


@functools.lru_cache(maxsize=2)
def load_block_colors(path: str | None = None) -> dict[str, tuple[int, int, int]]:
    """``block name -> RGB``.  Returns an empty dict if the table is absent."""
    p = Path(path) if path else _COLORS_PATH
    if not p.exists():
        return {}
    payload = json.loads(p.read_text(encoding="utf-8"))
    return {k: tuple(v) for k, v in payload.get("colors", {}).items()}


def _palette_rgb(structure: Structure) -> np.ndarray:
    """``(n_palette, 3) uint8`` colour for each palette entry."""
    colors = load_block_colors()
    out = np.zeros((len(structure.palette), 3), dtype=np.uint8)
    for i, state in enumerate(structure.palette):
        name = parse_state(state)[0]
        rgb = colors.get(name)
        if rgb is None:
            # Unknown block: hash the name to a stable, distinguishable colour so
            # that two different unknowns do not look identical.
            h = abs(hash(name))
            rgb = (100 + h % 120, 100 + (h // 7) % 120, 100 + (h // 53) % 120)
        out[i] = rgb
    return out


def _shade(rgb: np.ndarray, factor: float) -> tuple[int, int, int]:
    return tuple(int(min(255, max(0, c * factor))) for c in rgb)


def render_isometric(
    structure: Structure,
    *,
    tile: int = 8,
    background: tuple[int, int, int] = (245, 245, 248),
    margin: int = 8,
    depth_fade: float = 0.25,
):
    """Isometric view from the +X/+Y/+Z corner.

    Voxels are drawn back-to-front in ascending ``x + y + z``, which is a valid
    occlusion order for axis-aligned cubes under this projection.  Only the
    surface is drawn: interior voxels are skipped, which typically removes 80%+
    of the work on a solid build.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError("rendering needs `pip install 'text2mc[data]'` (pillow)") from exc

    st = structure.crop_to_content()
    solid = st.solid_mask
    if not solid.any():
        return Image.new("RGB", (64, 64), background)

    # Skip fully enclosed voxels -- they can never be visible.
    interior = solid.copy()
    for axis in range(3):
        for shift in (1, -1):
            interior &= np.roll(solid, shift, axis=axis)
    for axis, sl in ((0, 0), (1, 0), (2, 0)):
        idx = [slice(None)] * 3
        idx[axis] = sl
        interior[tuple(idx)] = False
        idx[axis] = -1
        interior[tuple(idx)] = False
    visible = solid & ~interior

    ys, zs, xs = np.nonzero(visible)
    rgb = _palette_rgb(st)[st.blocks[ys, zs, xs]]

    hw, hh = tile, tile // 2
    vy = tile
    sx = (xs.astype(np.int64) - zs.astype(np.int64)) * hw
    sy = (xs.astype(np.int64) + zs.astype(np.int64)) * hh - ys.astype(np.int64) * vy

    x0, x1 = sx.min() - hw, sx.max() + hw
    y0, y1 = sy.min() - hh, sy.max() + tile + hh
    w = int(x1 - x0) + 2 * margin
    h = int(y1 - y0) + 2 * margin

    img = Image.new("RGB", (max(1, w), max(1, h)), background)
    draw = ImageDraw.Draw(img)

    order = np.argsort(xs.astype(np.int64) + ys.astype(np.int64) + zs.astype(np.int64))
    span = float(max(1, (xs + ys + zs).max() - (xs + ys + zs).min()))

    for i in order:
        px = int(sx[i] - x0) + margin
        py = int(sy[i] - y0) + margin
        c = rgb[i].astype(np.float64)
        # Fade distant voxels slightly so depth reads without a real shader.
        d = 1.0 - depth_fade * (1.0 - (xs[i] + ys[i] + zs[i]) / span)
        top = _shade(c, 1.0 * d)
        left = _shade(c, 0.72 * d)
        right = _shade(c, 0.55 * d)
        # Top face (rhombus), then the two visible side faces.
        draw.polygon(
            [(px, py - hh), (px + hw, py), (px, py + hh), (px - hw, py)],
            fill=top,
        )
        draw.polygon(
            [(px - hw, py), (px, py + hh), (px, py + hh + vy), (px - hw, py + vy)],
            fill=left,
        )
        draw.polygon(
            [(px + hw, py), (px, py + hh), (px, py + hh + vy), (px + hw, py + vy)],
            fill=right,
        )
    return img


def render_orthographic(structure: Structure, axis: str = "z", *, scale: int = 8):
    """Flat front (``z``), side (``x``) or top (``y``) view.

    Cheaper than the isometric view and far easier to compare across samples,
    because the same wall always lands in the same place.
    """
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError("rendering needs `pip install 'text2mc[data]'` (pillow)") from exc

    st = structure.crop_to_content()
    solid = st.solid_mask
    rgb = _palette_rgb(st)
    idx = st.blocks

    if axis == "z":  # look along +Z: first solid cell per (y, x)
        order, out_shape = 1, (st.height, st.width)
    elif axis == "x":
        order, out_shape = 2, (st.height, st.length)
    elif axis == "y":
        order, out_shape = 0, (st.length, st.width)
    else:
        raise ValueError(f"axis must be x, y or z; got {axis!r}")

    first = np.argmax(solid, axis=order)
    any_solid = solid.any(axis=order)
    picked = np.take_along_axis(idx, np.expand_dims(first, order), axis=order).squeeze(order)
    img_arr = np.full((*out_shape, 3), 245, dtype=np.uint8)
    img_arr[any_solid] = rgb[picked[any_solid]]
    if axis != "y":
        img_arr = img_arr[::-1]  # +Y is up on screen

    img = Image.fromarray(img_arr, mode="RGB")
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def contact_sheet(structures, captions=None, *, cols: int = 4, tile: int = 6, pad: int = 10):
    """A grid of isometric renders -- the fastest way to judge a sample batch."""
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError("rendering needs `pip install 'text2mc[data]'` (pillow)") from exc

    imgs = [render_isometric(s, tile=tile) for s in structures]
    if not imgs:
        return Image.new("RGB", (64, 64), (245, 245, 248))
    cw = max(i.width for i in imgs) + pad
    ch = max(i.height for i in imgs) + pad + (16 if captions else 0)
    rows = (len(imgs) + cols - 1) // cols
    sheet = Image.new("RGB", (cw * min(cols, len(imgs)), ch * rows), (245, 245, 248))
    draw = ImageDraw.Draw(sheet)
    label_h = 16 if captions else 0
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        ox = c * cw + (cw - im.width) // 2
        # Bottom-align: builds sit on a common ground line and each caption ends
        # up under its own build rather than floating below a short one.
        oy = r * ch + (ch - label_h - im.height) - pad // 2
        sheet.paste(im, (ox, oy))
        if captions and i < len(captions):
            draw.text((c * cw + 4, r * ch + ch - 13), str(captions[i])[:52], fill=(40, 40, 40))
    return sheet
