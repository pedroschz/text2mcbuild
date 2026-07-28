"""Evaluation metrics.

The point of these tests is not that the numbers are right in the abstract, but
that the metrics **separate** a real build from the specific ways a generative
model fails: scattered confetti, a solid lump, an empty volume, and mode
collapse.  A metric that cannot do that is worse than none, because it will read
as progress.
"""

from __future__ import annotations

import numpy as np
import pytest

from text2mc.data.procedural import BuildGenerator
from text2mc.eval.attributes import material_match, score_attributes, score_many
from text2mc.eval.metrics import (
    aggregate,
    diversity,
    palette_divergence,
    size_stats,
    structural_metrics,
)
from text2mc.structure import Structure


@pytest.fixture(scope="module")
def real_builds() -> list[Structure]:
    gen = BuildGenerator()
    return [gen.generate(i).structure for i in range(40)]


@pytest.fixture(scope="module")
def real_samples():
    gen = BuildGenerator()
    return [gen.generate(i) for i in range(60)]


def _noise(n: int = 12) -> list[Structure]:
    return [
        Structure(
            (np.random.default_rng(i).random((16, 16, 16)) < 0.1).astype(np.uint16),
            ["minecraft:air", "minecraft:stone"],
        )
        for i in range(n)
    ]


def _blob(n: int = 6) -> list[Structure]:
    return [
        Structure(np.ones((10, 10, 10), dtype=np.uint16), ["minecraft:air", "minecraft:stone"])
        for _ in range(n)
    ]


# -- structural ------------------------------------------------------------------------


def test_empty_structure_is_flagged():
    m = structural_metrics(Structure(np.zeros((8, 8, 8), dtype=np.uint16), ["minecraft:air"]))
    assert m["empty"] == 1.0
    assert m["solid_fraction"] == 0.0


def test_floating_fraction_separates_noise_from_builds(real_builds):
    real = np.mean([structural_metrics(s)["floating_fraction"] for s in real_builds])
    noise = np.mean([structural_metrics(s)["floating_fraction"] for s in _noise()])
    assert real < 0.3 < noise, f"real={real:.3f} noise={noise:.3f}"


def test_component_count_separates_noise_from_builds(real_builds):
    real = np.mean([structural_metrics(s)["n_components"] for s in real_builds])
    noise = np.mean([structural_metrics(s)["n_components"] for s in _noise()])
    assert real < noise


def test_interior_fraction_detects_enclosure():
    """A hollow box has interior; a solid lump and scattered blocks do not."""
    b = np.zeros((6, 6, 6), dtype=np.uint16)
    b[:] = 1
    b[1:5, 1:5, 1:5] = 0
    hollow = structural_metrics(Structure(b, ["minecraft:air", "minecraft:stone"]))
    solid = structural_metrics(_blob(1)[0])
    assert hollow["interior_fraction"] > 0.2
    assert solid["interior_fraction"] == 0.0


def test_gravity_violations_are_detected():
    """Sand suspended over air *inside* a build will fall on chunk load.

    Metrics are computed after cropping to content, so the build's own base is
    the ground plane -- which is also how a schematic is pasted.  A lone block
    therefore counts as supported; only a block with air beneath it inside the
    build is a violation.
    """
    palette = ["minecraft:air", "minecraft:sand", "minecraft:stone"]
    b = np.zeros((4, 2, 2), dtype=np.uint16)
    b[0, 0, 0] = 2  # a floor, so cropping keeps the full height
    b[3, 0, 0] = 1  # sand suspended two blocks above it
    assert structural_metrics(Structure(b, palette))["gravity_violations"] > 0

    b2 = np.zeros((4, 2, 2), dtype=np.uint16)
    b2[0, 0, 0] = 2
    b2[1, 0, 0] = 1  # sand resting directly on the floor
    assert structural_metrics(Structure(b2, palette))["gravity_violations"] == 0.0


def test_symmetry_is_high_for_a_symmetric_build():
    b = np.zeros((4, 6, 6), dtype=np.uint16)
    b[0:3, 1:5, 1:5] = 1
    m = structural_metrics(Structure(b, ["minecraft:air", "minecraft:stone"]))
    assert m["symmetry_x"] > 0.99 and m["symmetry_z"] > 0.99


# -- distributional --------------------------------------------------------------------


def test_palette_divergence_is_zero_for_identical_sets(real_builds):
    d = palette_divergence(real_builds, real_builds)
    assert d["palette_js"] == pytest.approx(0.0, abs=1e-9)


def test_palette_divergence_is_maximal_for_disjoint_palettes(real_builds):
    d = palette_divergence(_noise(), real_builds)
    assert d["palette_js"] > 0.5, "an all-stone sample must diverge from a varied corpus"


def test_diversity_detects_mode_collapse(real_builds):
    assert diversity(_blob())["mean_iou"] == pytest.approx(1.0)
    assert diversity(real_builds)["mean_iou"] < 0.5


def test_size_stats_are_populated(real_builds):
    s = size_stats(real_builds)
    assert s["n_solid_mean"] > 0 and s["size_mean_h"] > 0


def test_aggregate_returns_a_flat_numeric_report(real_builds):
    rep = aggregate(real_builds, reference=real_builds)
    assert rep["n_samples"] == len(real_builds)
    assert all(isinstance(v, (int, float)) for v in rep.values())


def test_aggregate_handles_an_empty_sample_set():
    assert aggregate([]) == {}


# -- attribute scoring -----------------------------------------------------------------


def test_material_match_is_high_for_the_right_material():
    b = np.ones((4, 4, 4), dtype=np.uint16)
    st = Structure(b, ["minecraft:air", "minecraft:spruce_planks"])
    assert material_match(st, "spruce") > 0.9
    assert material_match(st, "quartz") < 0.1


def test_material_match_accepts_logs_and_leaves():
    """"cherry" must be satisfied by cherry_log, not only by cherry_planks."""
    b = np.ones((3, 3, 3), dtype=np.uint16)
    st = Structure(b, ["minecraft:air", "minecraft:cherry_log[axis=y]"])
    assert material_match(st, "cherry") > 0.9


def test_ground_truth_scores_near_the_ceiling(real_samples):
    """The metric must be fair to a perfect model, or it measures nothing."""
    res = score_many([s.structure for s in real_samples], [s.attributes for s in real_samples])
    assert res["attribute_score"] > 0.9, res


def test_unmentioned_attributes_are_not_scored():
    gen = BuildGenerator()
    s = gen.generate(1)
    attrs = dict(s.attributes)
    attrs["mentioned"] = []
    attrs.pop("mentioned_features", None)
    assert score_attributes(s.structure, attrs) == {}


def test_wrong_material_scores_low(real_samples):
    """Swapping the requested material must actually move the number."""
    wrong = 0.0
    n = 0
    for s in real_samples:
        if "material" not in set(s.attributes.get("mentioned", [])):
            continue
        attrs = dict(s.attributes)
        attrs["material"] = "quartz" if "quartz" not in str(attrs["material"]) else "nether brick"
        attrs["mentioned"] = ["material"]
        attrs.pop("mentioned_features", None)
        got = score_attributes(s.structure, attrs)
        if got:
            wrong += got["attribute_score"]
            n += 1
    assert n > 5
    assert wrong / n < 0.4, "a mismatched material must score well below the ceiling"
