"""Datasets: procedural builds, real schematics, and weighted mixtures of both.

Everything a model sees goes through :func:`structure_to_example`, so the
procedural corpus and a scraped ``.schem`` archive are pre-processed
identically and can be mixed freely in a single batch.

Canvas policy
=============

A build is cropped to its content, then placed **bottom-centre** in a canvas
sized to that batch, whose remaining cells are *air*, not a padding token.
Three consequences worth stating:

* Sizing the canvas per batch rather than globally keeps the air fraction near a
  build's intrinsic ~0.75 instead of the ~0.95 a single 32^3 canvas forces,
  which is the difference between a model that learns structure and one that
  learns emptiness.  It also cuts tokens per step by 2-3x.
* Bottom-centre anchoring puts the ground plane at ``y = 0`` for every sample,
  so "the floor" is a fixed position the model can rely on rather than a
  concept it has to infer.
* The true content bounding box is passed as *micro-conditioning*, and dropped
  at random during training, so at inference a user may specify a size or leave
  it free.

Augmentation
============

The dihedral group of the square (4 rotations x 2 mirrors = 8) applied about
the vertical axis, implemented as an array transform plus a token permutation
so that stairs, logs and signs keep pointing the right way.  Vertical flips are
*not* applied: gravity is not symmetric in Minecraft and an upside-down build is
off-distribution.  Optional material re-palettisation swaps one material family
for another consistently across the build, multiplying the effective corpus.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..blocks.vocab import AIR_ID, BlockVocab
from ..structure import Structure
from .procedural import BuildGenerator, Sample

__all__ = [
    "CanvasSpec",
    "structure_to_example",
    "ProceduralDataset",
    "SchematicDataset",
    "MixtureDataset",
    "collate",
    "ShapeBatchSampler",
    "VolumeBatchSampler",
    "build_vocab_from_procedural",
]


@dataclass
class CanvasSpec:
    """The volume a model generates into.

    A single fixed canvas is a trap.  Cropped builds are 70-85% air *inside
    their own bounding box*, but the median build is far smaller than the
    largest one, so padding everything to one canvas pushes the air fraction to
    ~0.97 -- and a masked-diffusion objective that spends 97% of its gradient on
    predicting emptiness learns emptiness.

    So a build is padded only to its *own* extent, rounded up to
    :attr:`granularity`, and :func:`collate` pads a batch to that batch's
    maximum.  The backbone encodes position with rotary embeddings rather than a
    learned table, so a single set of weights runs on every resulting shape.
    With :class:`VolumeBatchSampler` grouping similar-sized builds together, the
    air fraction lands near a build's intrinsic ~0.75 instead of 0.97.
    """

    #: The largest canvas the model will be asked for.  Builds bigger than this
    #: are rejected by the generator rather than cropped.
    shape: tuple[int, int, int] = (32, 32, 32)  # (H, L, W)
    anchor: str = "bottom_center"
    #: Canvases are rounded up to a multiple of this.  It must be a multiple of
    #: the model's patch size: 2 for the default patch=2, 4 if you use patch=4.
    #: Smaller means less padding waste and a lower air fraction.
    granularity: int = 2

    @property
    def volume(self) -> int:
        h, l, w = self.shape
        return h * l * w

    def round_up(self, h: int, l: int, w: int) -> tuple[int, int, int]:
        """Round a size up to the canvas granularity, clamped to :attr:`shape`."""
        g = self.granularity
        return tuple(
            min(cap, max(g, ((v + g - 1) // g) * g))
            for v, cap in zip((h, l, w), self.shape)
        )  # type: ignore[return-value]


# --------------------------------------------------------------------------------------
# Structure -> training example
# --------------------------------------------------------------------------------------


def structure_to_example(
    structure: Structure,
    vocab: BlockVocab,
    canvas: CanvasSpec,
    *,
    caption: str = "",
    rng: random.Random | None = None,
    augment: bool = False,
    bbox_dropout: float = 0.5,
    attributes: dict | None = None,
) -> dict[str, Any] | None:
    """Crop, augment, place in the canvas and tokenise.

    Returns ``None`` if the build is empty or does not fit -- callers skip those
    rather than silently training on a truncated build.
    """
    rng = rng or random.Random()
    st = structure.crop_to_content()
    if st.n_solid == 0:
        return None

    if augment:
        k = rng.randrange(4)
        if k:
            st = st.rotate_y(k)
        if rng.random() < 0.5:
            st = st.mirror_x()

    h, l, w = st.blocks.shape
    ch, cl, cw = canvas.shape
    if h > ch or l > cl or w > cw:
        return None

    # Keep the build at its natural size here; `collate` pads a whole batch to
    # one shape.  Emitting the full canvas per example would reintroduce the
    # very air imbalance the bucketing exists to avoid.
    tokens = st.to_tokens(vocab)
    solid = float((tokens != AIR_ID).mean())

    bbox = np.asarray([h, l, w], dtype=np.float32)
    # Dropping the box teaches the model to work without it, which is what
    # happens at inference when the user only gives a prompt.
    if rng.random() < bbox_dropout:
        bbox = np.zeros(3, dtype=np.float32)

    return {
        "tokens": tokens.astype(np.int64),
        "caption": caption or str(st.metadata.get("caption", "")),
        "bbox": bbox,
        "solid_frac": np.float32(solid),
        "attributes": attributes or {},
    }


# --------------------------------------------------------------------------------------
# Procedural
# --------------------------------------------------------------------------------------


class ProceduralDataset:
    """An effectively infinite stream of generated builds.

    Deterministic in the sample index, so a run is exactly reproducible and two
    dataloader workers never produce the same build.

    Builds are emitted at their natural cropped size; :func:`collate` pads each
    batch to that batch's own maximum.  Pair with :class:`VolumeBatchSampler`
    (via :attr:`volumes`) so a batch contains builds of similar size and the
    padding waste stays small.
    """

    def __init__(
        self,
        vocab: BlockVocab,
        canvas: CanvasSpec | None = None,
        *,
        length: int = 100_000,
        seed: int = 0,
        augment: bool = True,
        bbox_dropout: float = 0.5,
        generator: BuildGenerator | None = None,
        size_cache: str | Path | None = None,
        **gen_kwargs,
    ) -> None:
        self.vocab = vocab
        self.canvas = canvas or CanvasSpec()
        self.length = length
        self.seed = seed
        self.augment = augment
        self.bbox_dropout = bbox_dropout
        self.gen = generator or BuildGenerator(max_extent=max(self.canvas.shape), **gen_kwargs)

        self.gen.max_extent = min(self.gen.max_extent, max(self.canvas.shape))
        self._sizes: np.ndarray | None = None
        self._size_cache = Path(size_cache) if size_cache else None

    def __len__(self) -> int:
        return self.length

    def _seed_for(self, i: int) -> int:
        return self.seed * 1_000_003 + i

    @property
    def extents(self) -> np.ndarray:
        """``(N, 3)`` cropped ``(H, L, W)`` extent of every build.

        Feeds :class:`ShapeBatchSampler`.

        Sizes are not known without running the grammar, so the first access
        generates every build once (~1.4 ms each) and records only its extent.
        The result is cached in memory and, if ``size_cache`` was given, on disk,
        so the cost is paid once per corpus rather than once per epoch.
        """
        if self._sizes is not None:
            return self._sizes
        if self._size_cache and self._size_cache.exists():
            cached = np.load(self._size_cache)
            if cached.ndim == 2 and len(cached) >= self.length:
                self._sizes = cached[: self.length]
                return self._sizes
        sizes = np.empty((self.length, 3), dtype=np.int64)
        for i in range(self.length):
            seed = self._seed_for(i)
            st = self.gen.generate(seed).structure
            h, l, w = st.crop_to_content().blocks.shape
            # Mirror the augmentation ``__getitem__`` will apply, or the sampler
            # groups by the *pre-rotation* shape and a quarter of every batch
            # arrives with L and W swapped -- which silently reintroduces the
            # padding waste this index exists to remove.
            if self.augment and random.Random(seed).randrange(4) % 2 == 1:
                l, w = w, l  # noqa: E741
            sizes[i] = (h, l, w)
        self._sizes = sizes
        if self._size_cache:
            self._size_cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(self._size_cache, sizes)
        return sizes

    def __getitem__(self, i: int) -> dict[str, Any]:
        seed = self._seed_for(i % self.length)
        sample: Sample = self.gen.generate(seed)
        ex = structure_to_example(
            sample.structure, self.vocab, self.canvas, caption=sample.caption,
            rng=random.Random(seed), augment=self.augment,
            bbox_dropout=self.bbox_dropout, attributes=sample.attributes,
        )
        if ex is None:  # generator guarantees a fitting build, but be safe
            ex = {
                "tokens": np.full((4, 4, 4), AIR_ID, dtype=np.int64),
                "caption": sample.caption, "bbox": np.zeros(3, dtype=np.float32),
                "solid_frac": np.float32(0.0), "attributes": sample.attributes,
            }
        return ex


# --------------------------------------------------------------------------------------
# Real schematics
# --------------------------------------------------------------------------------------

_READERS = {
    ".schem": "schem",
    ".schematic": "schem",
    ".nbt": "nbt",
    ".litematic": "litematic",
}


def load_structure(path: Path) -> Structure:
    """Read any supported schematic format by extension."""
    suffix = path.suffix.lower()
    kind = _READERS.get(suffix)
    if kind == "schem":
        from ..io.schem import read_schem

        return read_schem(path)
    if kind == "nbt":
        from ..io.nbt_structure import read_nbt_structure

        return read_nbt_structure(path)
    if kind == "litematic":
        from ..io.litematic import read_litematic

        return read_litematic(path)
    raise ValueError(f"unsupported schematic extension {suffix!r} for {path}")


class SchematicDataset:
    """Real builds from a directory tree, with captions from a sidecar file.

    ``captions.jsonl`` maps a path (relative to ``root``) to a caption::

        {"path": "houses/cottage.schem", "caption": "a small oak cottage"}

    Files with no caption entry fall back to the schematic's own metadata name,
    then to the filename with separators turned into spaces -- weak supervision,
    but better than dropping the build, and the mixture weighting lets you keep
    those examples at low weight.
    """

    def __init__(
        self,
        root: str | Path,
        vocab: BlockVocab,
        canvas: CanvasSpec | None = None,
        *,
        captions: str | Path | None = None,
        augment: bool = True,
        bbox_dropout: float = 0.5,
        max_files: int | None = None,
        require_caption: bool = False,
        cache: bool = True,
        size_cache: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.vocab = vocab
        self.canvas = canvas or CanvasSpec()
        self.augment = augment
        self.bbox_dropout = bbox_dropout
        self.cache_enabled = cache
        self._cache: dict[int, Structure] = {}
        self._extents: np.ndarray | None = None
        self._size_cache = Path(size_cache) if size_cache else None

        self.captions: dict[str, str] = {}
        cap_path = Path(captions) if captions else self.root / "captions.jsonl"
        if cap_path.exists():
            for line in cap_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                self.captions[str(rec["path"])] = str(rec.get("caption", ""))

        files: list[Path] = []
        for ext in _READERS:
            files.extend(sorted(self.root.rglob(f"*{ext}")))
        if require_caption:
            files = [f for f in files if str(f.relative_to(self.root)) in self.captions]
        if max_files:
            files = files[:max_files]
        self.files = files
        if not files:
            raise FileNotFoundError(f"no schematics found under {self.root}")

    def __len__(self) -> int:
        return len(self.files)

    def caption_for(self, path: Path) -> str:
        rel = str(path.relative_to(self.root))
        if rel in self.captions:
            return self.captions[rel]
        return path.stem.replace("_", " ").replace("-", " ")

    @property
    def extents(self) -> np.ndarray:
        """``(N, 3)`` cropped extent of every build, for :class:`ShapeBatchSampler`.

        Computed once by reading each file; cached in memory (and on disk when
        ``size_cache`` is given) so the cost is paid once per corpus.
        """
        if self._extents is not None:
            return self._extents
        if self._size_cache and self._size_cache.exists():
            cached = np.load(self._size_cache)
            if cached.ndim == 2 and len(cached) == len(self.files):
                self._extents = cached
                return self._extents
        sizes = np.empty((len(self.files), 3), dtype=np.int64)
        for i in range(len(self.files)):
            h, l, w = self._structure(i).crop_to_content().blocks.shape
            # Mirror the augmentation `__getitem__` applies, exactly as
            # ProceduralDataset does, or a quarter of every batch arrives with
            # L and W swapped and the padding waste comes straight back.
            if self.augment and random.Random(i).randrange(4) % 2 == 1:
                l, w = w, l
            sizes[i] = (h, l, w)
        self._extents = sizes
        if self._size_cache:
            self._size_cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(self._size_cache, sizes)
        return self._extents

    def _structure(self, i: int) -> Structure:
        got = self._cache.get(i)
        if got is None:
            got = load_structure(self.files[i]).normalize_palette()
            if self.cache_enabled:
                self._cache[i] = got
        return got

    def __getitem__(self, i: int) -> dict[str, Any]:
        path = self.files[i]
        st = self._structure(i)
        ex = structure_to_example(
            st, self.vocab, self.canvas, caption=self.caption_for(path),
            rng=random.Random(i), augment=self.augment, bbox_dropout=self.bbox_dropout,
        )
        if ex is None:
            # Oversized or empty: fall back to a centre crop so the index stays valid.
            ex = self._center_crop_example(st, path, i)
        return ex

    def _center_crop_example(self, st: Structure, path: Path, i: int) -> dict[str, Any]:
        ch, cl, cw = self.canvas.shape
        h, l, w = st.blocks.shape
        y0 = 0
        z0 = max(0, (l - cl) // 2)
        x0 = max(0, (w - cw) // 2)
        sub = st.blocks[y0 : y0 + ch, z0 : z0 + cl, x0 : x0 + cw]
        cropped = Structure(sub.copy(), list(st.palette), metadata=dict(st.metadata))
        ex = structure_to_example(
            cropped, self.vocab, self.canvas, caption=self.caption_for(path),
            rng=random.Random(i), augment=False, bbox_dropout=self.bbox_dropout,
        )
        if ex is None:  # genuinely empty build
            tokens = np.full(self.canvas.shape, AIR_ID, dtype=np.int64)
            ex = {
                "tokens": tokens, "caption": self.caption_for(path),
                "bbox": np.zeros(3, dtype=np.float32),
                "solid_frac": np.float32(0.0), "attributes": {},
            }
        return ex

    def block_counts(self, limit: int | None = None) -> Counter:
        """Frequency of every block state, for data-driven vocabulary pruning."""
        counts: Counter = Counter()
        for i in range(min(len(self), limit or len(self))):
            st = load_structure(self.files[i]).normalize_palette()
            for state, n in st.block_counts().items():
                counts[state] += n
        return counts


# --------------------------------------------------------------------------------------
# Mixture
# --------------------------------------------------------------------------------------


class MixtureDataset:
    """Weighted mixture of datasets, with an optional linear weight schedule.

    Curriculum matters here: the model should start almost entirely on
    procedural data (which teaches enclosure, support and material coherence
    from an unlimited stream) and shift toward the small real corpus as training
    proceeds.  Call :meth:`set_progress` each epoch to move along the schedule.
    """

    def __init__(
        self,
        datasets: Sequence[Any],
        weights: Sequence[float],
        *,
        final_weights: Sequence[float] | None = None,
        length: int | None = None,
        seed: int = 0,
    ) -> None:
        if len(datasets) != len(weights):
            raise ValueError("datasets and weights must be the same length")
        self.datasets = list(datasets)
        self.w0 = np.asarray(weights, dtype=np.float64)
        self.w1 = np.asarray(final_weights if final_weights is not None else weights, dtype=np.float64)
        self.length = length or sum(len(d) for d in datasets)
        self.seed = seed
        self._progress = 0.0
        self._assign: np.ndarray | None = None
        self._resolve()

    def _resolve(self) -> None:
        """Freeze which (dataset, index) each position draws from.

        Resolving up front rather than inside ``__getitem__`` is what lets
        :attr:`extents` know each item's shape without touching the data, so
        :class:`ShapeBatchSampler` works on a mixture too.  Without it, stage-2
        fine-tuning silently falls back to unbucketed batches and the air
        fraction climbs straight back to ~0.97.
        """
        rng = np.random.default_rng(self.seed * 7919 + int(self._progress * 10_000))
        ks = rng.choice(len(self.datasets), size=self.length, p=self.weights)
        idxs = np.empty(self.length, dtype=np.int64)
        for k, ds in enumerate(self.datasets):
            sel = ks == k
            n = int(sel.sum())
            if n:
                idxs[sel] = rng.integers(0, len(ds), size=n)
        self._assign = np.stack([ks.astype(np.int64), idxs], axis=1)

    def set_progress(self, p: float) -> None:
        """``p`` in ``[0, 1]`` -- 0 uses the initial weights, 1 the final ones.

        Re-resolves the assignment, so the caller must rebuild any sampler built
        from :attr:`extents` afterwards.
        """
        new = float(np.clip(p, 0.0, 1.0))
        if new != self._progress:
            self._progress = new
            self._resolve()

    @property
    def weights(self) -> np.ndarray:
        w = (1 - self._progress) * self.w0 + self._progress * self.w1
        return w / w.sum()

    @property
    def extents(self) -> np.ndarray | None:
        """``(N, 3)`` extent of each item, or ``None`` if a source cannot report it."""
        per_ds = []
        for ds in self.datasets:
            e = getattr(ds, "extents", None)
            if e is None:
                return None
            per_ds.append(np.asarray(e))
        out = np.empty((self.length, 3), dtype=np.int64)
        for k, e in enumerate(per_ds):
            sel = self._assign[:, 0] == k
            if sel.any():
                out[sel] = e[self._assign[sel, 1] % len(e)]
        return out

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> dict[str, Any]:
        k, j = self._assign[i % self.length]
        return self.datasets[int(k)][int(j)]

    def __iter__(self) -> Iterator[dict[str, Any]]:  # pragma: no cover - convenience
        for i in range(len(self)):
            yield self[i]


# --------------------------------------------------------------------------------------
# Collation
# --------------------------------------------------------------------------------------


def collate(
    batch: list[dict[str, Any]], canvas: CanvasSpec | None = None
) -> dict[str, Any]:
    """Pad a batch of variable-size builds to one canvas and stack them.

    The canvas is the batch's own maximum extent rounded up to the granularity,
    not the global maximum, so a batch of cottages is processed at 16x16x16 and
    only a batch containing a castle pays for 32x32x32.  Combined with
    :class:`VolumeBatchSampler` this keeps both the air fraction and the token
    count near their minimum.

    Text is encoded in the training loop rather than here, so a frozen encoder
    runs once per batch on the accelerator instead of once per worker on CPU.
    """
    import torch

    canvas = canvas or CanvasSpec()
    hs = max(b["tokens"].shape[0] for b in batch)
    ls = max(b["tokens"].shape[1] for b in batch)
    ws = max(b["tokens"].shape[2] for b in batch)
    ch, cl, cw = canvas.round_up(hs, ls, ws)

    out = np.full((len(batch), ch, cl, cw), AIR_ID, dtype=np.int64)
    for i, b in enumerate(batch):
        h, l, w = b["tokens"].shape
        h, l, w = min(h, ch), min(l, cl), min(w, cw)
        dz, dx = (cl - l) // 2, (cw - w) // 2
        dy = 0 if canvas.anchor == "bottom_center" else (ch - h) // 2
        out[i, dy : dy + h, dz : dz + l, dx : dx + w] = b["tokens"][:h, :l, :w]

    return {
        "tokens": torch.from_numpy(out).long(),
        "caption": [b["caption"] for b in batch],
        "bbox": torch.from_numpy(np.stack([b["bbox"] for b in batch])).float(),
        "solid_frac": torch.tensor([float(b["solid_frac"]) for b in batch], dtype=torch.float32),
        "attributes": [b.get("attributes", {}) for b in batch],
        "canvas": (ch, cl, cw),
    }


class ShapeBatchSampler:
    """Batch builds that share a *shape*, not merely a volume.

    Grouping by volume alone is not enough: a 40x4x8 bridge and a 12x12x12
    cottage have similar volumes but padding them together produces a 40x12x12
    canvas that is mostly empty.  Sorting by the rounded ``(H, L, W)`` tuple
    within a shuffled window puts near-identically-shaped builds in the same
    batch, so the padded canvas is barely larger than the builds themselves.

    The shuffled window keeps batch composition random across epochs while
    preserving locality inside each window -- the standard length-bucketing
    trade-off from sequence modelling, in three dimensions.
    """

    def __init__(
        self,
        extents: np.ndarray,
        batch_size: int,
        *,
        granularity: int = 2,
        shuffle: bool = True,
        window: int = 64,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        self.extents = np.asarray(extents).reshape(-1, 3)
        self.batch_size = batch_size
        self.granularity = max(1, granularity)
        self.shuffle = shuffle
        self.window = max(1, window) * batch_size
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0
        g = self.granularity
        self._keys = ((self.extents + g - 1) // g) * g

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        n = len(self.extents)
        return n // self.batch_size if self.drop_last else (
            n + self.batch_size - 1
        ) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        idx = np.arange(len(self.extents))
        if self.shuffle:
            np.random.default_rng(self.seed + self.epoch).shuffle(idx)
        batches: list[list[int]] = []
        for start in range(0, len(idx), self.window):
            chunk = idx[start : start + self.window]
            k = self._keys[chunk]
            # Lexicographic sort on (H, L, W); np.lexsort takes keys last-major.
            chunk = chunk[np.lexsort((k[:, 2], k[:, 1], k[:, 0]))]
            for b0 in range(0, len(chunk), self.batch_size):
                batch = chunk[b0 : b0 + self.batch_size].tolist()
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)
        if self.shuffle:
            order = np.random.default_rng(self.seed + self.epoch + 1).permutation(len(batches))
            batches = [batches[i] for i in order]
        yield from batches


#: Backwards-compatible alias; the sampler now groups by shape, not volume.
VolumeBatchSampler = ShapeBatchSampler


# --------------------------------------------------------------------------------------
# Vocabulary construction
# --------------------------------------------------------------------------------------


def build_vocab_from_procedural(
    n_samples: int = 4000,
    *,
    max_size: int = 2048,
    min_count: int = 4,
    extra_counts: Counter | None = None,
    **gen_kwargs,
) -> BlockVocab:
    """Build a pruned vocabulary from the block frequencies the grammar produces.

    Sizing the vocabulary to the data rather than to the registry cuts the
    softmax from 5,057 to ~1,000 entries with no loss of coverage, and every
    remaining token is one the model will actually see enough times to learn.
    """
    gen = BuildGenerator(**gen_kwargs)
    counts: Counter = Counter(extra_counts or {})
    for i in range(n_samples):
        st = gen.generate(i).structure
        for state, n in st.block_counts().items():
            counts[state] += n
    return BlockVocab.from_counts(counts, max_size=max_size, min_count=min_count)
