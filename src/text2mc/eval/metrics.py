"""Metrics for generated Minecraft builds.

Three families, in descending order of how much they should be trusted:

**Structural validity** (:func:`structural_metrics`) -- reference-free checks
that a build is physically sensible: are its blocks connected to the ground, is
there an enclosed interior, would sand fall, is it symmetric.  These need no
ground truth, run in milliseconds, and catch the failure mode a loss curve
hides: a model that has learned "mostly air" scores a fine NELBO and a terrible
``solid_fraction``.

**Distributional** (:func:`palette_divergence`, :func:`size_stats`) -- does the
sampled block-usage distribution match the training distribution?  A model that
collapses onto stone and oak planks shows up here long before a human notices.

**Prompt following** (:mod:`text2mc.eval.attributes`) -- because the procedural
corpus knows the attributes that produced each build, prompt adherence is
measured *programmatically* (did asking for spruce produce spruce?) rather than
through a CLIP-score proxy that is known to be near-blind to exactly the
part-level and material distinctions that dominate build prompts.

Everything here operates on :class:`~text2mc.structure.Structure`, so the same
code scores model samples, procedural builds and real schematics.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

from ..blocks.fixup import _connected_to_ground
from ..blocks.registry import parse_state
from ..structure import Structure

__all__ = [
    "structural_metrics",
    "palette_divergence",
    "size_stats",
    "diversity",
    "aggregate",
]


# --------------------------------------------------------------------------------------
# Structural validity
# --------------------------------------------------------------------------------------


def _interior_mask(solid: np.ndarray) -> np.ndarray:
    """Air cells not reachable from outside the volume -- i.e. enclosed interior.

    Flood-fills air inward from the padded boundary; whatever air is left is
    sealed off by blocks.  A house has interior; a solid lump and a scattering
    of blocks both have none, which is what makes this a useful signal that the
    model has learned *enclosure* rather than mass.
    """
    air = ~solid
    padded = np.pad(air, 1, constant_values=True)
    reach = np.zeros_like(padded)
    reach[0, :, :] = padded[0, :, :]
    reach[-1, :, :] = padded[-1, :, :]
    reach[:, 0, :] |= padded[:, 0, :]
    reach[:, -1, :] |= padded[:, -1, :]
    reach[:, :, 0] |= padded[:, :, 0]
    reach[:, :, -1] |= padded[:, :, -1]
    reach &= padded
    n = int(reach.sum())
    while True:
        g = reach.copy()
        g[1:] |= reach[:-1]
        g[:-1] |= reach[1:]
        g[:, 1:] |= reach[:, :-1]
        g[:, :-1] |= reach[:, 1:]
        g[:, :, 1:] |= reach[:, :, :-1]
        g[:, :, :-1] |= reach[:, :, 1:]
        g &= padded
        m = int(g.sum())
        if m == n:
            break
        reach, n = g, m
    return (~reach & padded)[1:-1, 1:-1, 1:-1]


def structural_metrics(structure: Structure) -> dict[str, float]:
    """Reference-free structural quality signals for one build.

    The build is cropped to its content first, so its own lowest layer is the
    ground plane.  That matches how a schematic is actually pasted, and it means
    ``floating_fraction`` and ``gravity_violations`` measure suspension *within*
    the build rather than penalising every build for not starting at y=0.
    """
    st = structure.crop_to_content()
    solid = st.solid_mask
    n_solid = int(solid.sum())
    if n_solid == 0:
        return {
            "solid_fraction": 0.0, "floating_fraction": 0.0, "interior_fraction": 0.0,
            "n_components": 0.0, "symmetry_x": 0.0, "symmetry_z": 0.0,
            "gravity_violations": 0.0, "palette_entropy": 0.0, "n_block_types": 0.0,
            "height": 0.0, "footprint": 0.0, "empty": 1.0,
        }

    grounded = _connected_to_ground(solid)
    interior = _interior_mask(solid)

    # Bilateral symmetry: fraction of solid cells matched by their mirror image.
    sym_x = float((solid == solid[:, :, ::-1]).mean())
    sym_z = float((solid == solid[:, ::-1, :]).mean())

    # Gravity blocks with nothing beneath them will fall on chunk load.
    names = [parse_state(s)[0].split(":", 1)[1] for s in st.palette]
    grav_ids = [
        i for i, n in enumerate(names)
        if n.endswith(("sand", "gravel", "concrete_powder")) or n == "anvil"
    ]
    if grav_ids:
        grav = np.isin(st.blocks, grav_ids) & solid
        support = np.zeros_like(solid)
        support[1:] = solid[:-1]
        support[0] = True  # the ground plane holds
        gravity_violations = float((grav & ~support).sum()) / max(1, n_solid)
    else:
        gravity_violations = 0.0

    counts = np.bincount(st.blocks[solid].reshape(-1), minlength=len(st.palette)).astype(float)
    p = counts[counts > 0] / counts.sum()
    entropy = float(-(p * np.log(p)).sum())

    return {
        "solid_fraction": n_solid / st.volume,
        "floating_fraction": 1.0 - float(grounded.sum()) / n_solid,
        "interior_fraction": float(interior.sum()) / st.volume,
        "n_components": float(_count_components(solid)),
        "symmetry_x": sym_x,
        "symmetry_z": sym_z,
        "gravity_violations": gravity_violations,
        "palette_entropy": entropy,
        "n_block_types": float(len({names[i] for i in np.unique(st.blocks[solid])})),
        "height": float(st.height),
        "footprint": float(st.width * st.length),
        "empty": 0.0,
    }


def _count_components(solid: np.ndarray, max_components: int = 64) -> int:
    """Number of 6-connected components, saturating at ``max_components``.

    A coherent build is one or two components; a model emitting confetti shows
    dozens.  Saturating keeps the cost bounded on pathological samples.
    """
    remaining = solid.copy()
    count = 0
    while remaining.any() and count < max_components:
        ys, zs, xs = np.nonzero(remaining)
        seed = np.zeros_like(remaining)
        seed[ys[0], zs[0], xs[0]] = True
        n = 1
        while True:
            g = seed.copy()
            g[1:] |= seed[:-1]
            g[:-1] |= seed[1:]
            g[:, 1:] |= seed[:, :-1]
            g[:, :-1] |= seed[:, 1:]
            g[:, :, 1:] |= seed[:, :, :-1]
            g[:, :, :-1] |= seed[:, :, 1:]
            g &= remaining
            m = int(g.sum())
            if m == n:
                break
            seed, n = g, m
        remaining &= ~seed
        count += 1
    return count


# --------------------------------------------------------------------------------------
# Distributional
# --------------------------------------------------------------------------------------


def _block_histogram(structures: Iterable[Structure], *, by_type: bool = True) -> Counter:
    hist: Counter = Counter()
    for st in structures:
        for state, n in st.block_counts().items():
            name = parse_state(state)[0]
            if name == "minecraft:air":
                continue
            hist[name if by_type else state] += n
    return hist


def palette_divergence(
    generated: Sequence[Structure], reference: Sequence[Structure]
) -> dict[str, float]:
    """Jensen-Shannon divergence between block-usage distributions.

    Symmetric and bounded in ``[0, log 2]``, so a value is interpretable without
    a baseline: 0 means the sampled palette matches the reference exactly,
    ``log 2 ~= 0.693`` means they share no blocks.  Sensitive to the mode
    collapse that reference-free metrics miss entirely.
    """
    hg = _block_histogram(generated)
    hr = _block_histogram(reference)
    keys = sorted(set(hg) | set(hr))
    if not keys:
        return {"palette_js": 0.0, "palette_coverage": 0.0}
    g = np.asarray([hg.get(k, 0) for k in keys], dtype=float)
    r = np.asarray([hr.get(k, 0) for k in keys], dtype=float)
    g = g / max(g.sum(), 1e-9)
    r = r / max(r.sum(), 1e-9)
    m = 0.5 * (g + r)

    def _kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log(a[mask] / np.maximum(b[mask], 1e-12))).sum())

    js = 0.5 * _kl(g, m) + 0.5 * _kl(r, m)
    return {
        "palette_js": js,
        "palette_coverage": len(set(hg)) / max(1, len(set(hr))),
        "n_types_generated": float(len(hg)),
        "n_types_reference": float(len(hr)),
    }


def size_stats(structures: Sequence[Structure]) -> dict[str, float]:
    if not structures:
        return {}
    sizes = np.asarray([st.crop_to_content().size for st in structures], dtype=float)
    solids = np.asarray([st.n_solid for st in structures], dtype=float)
    return {
        "size_mean_w": float(sizes[:, 0].mean()),
        "size_mean_h": float(sizes[:, 1].mean()),
        "size_mean_l": float(sizes[:, 2].mean()),
        "n_solid_mean": float(solids.mean()),
        "n_solid_median": float(np.median(solids)),
    }


def diversity(structures: Sequence[Structure], *, max_pairs: int = 200) -> dict[str, float]:
    """Mean pairwise disagreement between samples, as a mode-collapse detector.

    Builds are compared on a common canvas by occupancy IoU.  A model that emits
    the same build for every prompt scores near 1.0 on ``mean_iou``; healthy
    diversity sits well below that.
    """
    if len(structures) < 2:
        return {"mean_iou": 0.0, "n_pairs": 0.0}
    masks = []
    h = max(st.crop_to_content().height for st in structures)
    l = max(st.crop_to_content().length for st in structures)  # noqa: E741
    w = max(st.crop_to_content().width for st in structures)
    for st in structures:
        c = st.crop_to_content()
        m = np.zeros((h, l, w), dtype=bool)
        sm = c.solid_mask
        m[: sm.shape[0], : sm.shape[1], : sm.shape[2]] = sm
        masks.append(m)
    ious, pairs = [], 0
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            inter = np.logical_and(masks[i], masks[j]).sum()
            union = np.logical_or(masks[i], masks[j]).sum()
            ious.append(inter / max(1, union))
            pairs += 1
            if pairs >= max_pairs:
                break
        if pairs >= max_pairs:
            break
    return {"mean_iou": float(np.mean(ious)), "n_pairs": float(pairs)}


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------


def aggregate(
    generated: Sequence[Structure], reference: Sequence[Structure] | None = None
) -> dict[str, float]:
    """One dict of every metric, averaged over the sample set."""
    if not generated:
        return {}
    per = [structural_metrics(st) for st in generated]
    out = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    out.update(size_stats(generated))
    out.update(diversity(generated))
    if reference:
        out.update(palette_divergence(generated, reference))
    out = {k: (round(v, 5) if isinstance(v, float) and math.isfinite(v) else v)
           for k, v in out.items()}
    out["n_samples"] = len(generated)
    return out
