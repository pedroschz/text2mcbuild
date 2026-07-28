"""Text encoders for the conditioning tower.

Two implementations, chosen by config:

``HashingTextEncoder`` (default, zero dependencies)
    Hashes word unigrams and bigrams into a learned embedding table and runs a
    small trainable transformer over them.  It downloads nothing, adds ~5M
    parameters, and is entirely sufficient for the procedural corpus, whose
    caption vocabulary is a few hundred words.  This is what makes the whole
    repository trainable and testable offline, and it is a legitimate ablation:
    if a frozen T5 does not beat it on real prompts, the bottleneck is data, not
    the encoder.

``HFTextEncoder`` (recommended for real prompts)
    A frozen encoder from ``transformers``.  Prefer a T5-family encoder over
    CLIP: CLIP's positional table caps at 77 tokens with an *effective* length
    under 20, and it is close to blind to the negations and part-level
    distinctions that dominate build prompts -- "chair with armrests" and "chair
    with no armrests" sit at ~0.98 cosine similarity.  Build descriptions are
    exactly that kind of text.

Both return ``(B, M, d_ctx)`` token states plus a ``(B, M)`` validity mask, which
is what :class:`text2mc.models.dit3d.VoxelDiT` cross-attends over.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import torch
from torch import Tensor, nn

__all__ = [
    "TextEncoderConfig",
    "pad_ctx",
    "HashingTextEncoder",
    "HFTextEncoder",
    "build_text_encoder",
    "TextEmbeddingCache",
]

_WORD_RE = re.compile(r"[a-z0-9']+")


@dataclass
class TextEncoderConfig:
    kind: str = "hashing"  # "hashing" | "hf"
    d_ctx: int = 768
    max_len: int = 64
    # hashing-specific
    n_buckets: int = 32768
    depth: int = 4
    n_heads: int = 8
    use_bigrams: bool = True
    # hf-specific
    model_name: str = "google/flan-t5-base"
    trainable: bool = False


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _hash(token: str, n_buckets: int) -> int:
    """Stable across processes and Python runs -- ``hash()`` is not."""
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "little") % n_buckets


class HashingTextEncoder(nn.Module):
    """Word/bigram hashing plus a small trainable transformer.

    Hashing avoids shipping a vocabulary file and degrades gracefully on unseen
    words (they land in some bucket rather than becoming ``<unk>``).  Collisions
    are harmless at 32k buckets for a few-hundred-word caption vocabulary.
    """

    def __init__(self, cfg: TextEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_ctx
        self.emb = nn.Embedding(cfg.n_buckets, d)
        self.pos = nn.Parameter(torch.randn(1, cfg.max_len, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.n_heads, dim_feedforward=4 * d,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        # Nested tensors are incompatible with pre-norm layers and torch emits a
        # warning on every construction; we always use pre-norm, so disable it.
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=cfg.depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d)
        nn.init.normal_(self.emb.weight, std=0.02)

    @property
    def d_ctx(self) -> int:
        return self.cfg.d_ctx

    def token_ids(self, texts: list[str]) -> tuple[Tensor, Tensor]:
        """``(B, M)`` hashed bucket ids and a ``(B, M)`` validity mask."""
        cfg = self.cfg
        rows: list[list[int]] = []
        for text in texts:
            words = _tokenize(text)
            ids = [_hash(w, cfg.n_buckets) for w in words]
            if cfg.use_bigrams:
                ids += [
                    _hash(f"{a}_{b}", cfg.n_buckets) for a, b in zip(words, words[1:])
                ]
            rows.append(ids[: cfg.max_len])
        m = max(1, max((len(r) for r in rows), default=1))
        ids = torch.zeros(len(rows), m, dtype=torch.long)
        mask = torch.zeros(len(rows), m, dtype=torch.bool)
        for i, r in enumerate(rows):
            if r:
                ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
                mask[i, : len(r)] = True
            else:
                mask[i, 0] = True  # never leave a row fully masked
        return ids, mask

    def forward(self, texts: list[str] | tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        if isinstance(texts, tuple):
            ids, mask = texts
        else:
            ids, mask = self.token_ids(texts)
        device = self.emb.weight.device
        ids, mask = ids.to(device), mask.to(device)
        x = self.emb(ids) + self.pos[:, : ids.shape[1]]
        x = self.encoder(x, src_key_padding_mask=~mask)
        return self.norm(x), mask


class HFTextEncoder(nn.Module):
    """A frozen ``transformers`` encoder, projected to ``d_ctx``."""

    def __init__(self, cfg: TextEncoderConfig) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "HFTextEncoder needs `pip install 'text2mc[text]'` (transformers)"
            ) from exc
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        model = AutoModel.from_pretrained(cfg.model_name)
        # T5 checkpoints load as encoder-decoder; we only want the encoder.
        self.model = getattr(model, "encoder", model)
        if not cfg.trainable:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
        d_in = getattr(self.model.config, "d_model", None) or self.model.config.hidden_size
        self.proj = nn.Identity() if d_in == cfg.d_ctx else nn.Linear(d_in, cfg.d_ctx)

    @property
    def d_ctx(self) -> int:
        return self.cfg.d_ctx

    def forward(self, texts: list[str]) -> tuple[Tensor, Tensor]:
        device = next(self.parameters()).device
        batch = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=self.cfg.max_len, return_tensors="pt",
        ).to(device)
        ctx_flag = torch.no_grad() if not self.cfg.trainable else torch.enable_grad()
        with ctx_flag:
            out = self.model(**batch).last_hidden_state
        return self.proj(out), batch["attention_mask"].bool()


def build_text_encoder(cfg: TextEncoderConfig) -> nn.Module:
    if cfg.kind == "hashing":
        return HashingTextEncoder(cfg)
    if cfg.kind == "hf":
        return HFTextEncoder(cfg)
    raise ValueError(f"unknown text encoder kind {cfg.kind!r}; use 'hashing' or 'hf'")


class TextEmbeddingCache:
    """Precompute and memoise text states, keyed by the caption string.

    A frozen encoder recomputes identical embeddings every epoch, which for a
    large frozen T5 can dominate step time.  Caching turns that into one
    dictionary lookup.  The cache is bounded; on overflow it drops the oldest
    entries, so it stays useful for a repeating procedural caption distribution
    without growing without bound.
    """

    def __init__(self, encoder: nn.Module, max_entries: int = 200_000) -> None:
        self.encoder = encoder
        self.max_entries = max_entries
        self._store: dict[str, tuple[Tensor, Tensor]] = {}

    def __len__(self) -> int:
        return len(self._store)

    def encode(self, texts: list[str]) -> tuple[Tensor, Tensor]:
        missing = [t for t in dict.fromkeys(texts) if t not in self._store]
        if missing:
            with torch.no_grad():
                states, mask = self.encoder(missing)
            for i, text in enumerate(missing):
                n = int(mask[i].sum())
                self._store[text] = (states[i, :n].cpu().clone(), mask[i, :n].cpu().clone())
            while len(self._store) > self.max_entries:
                self._store.pop(next(iter(self._store)))
        rows = [self._store[t] for t in texts]
        m = max(r[0].shape[0] for r in rows)
        d = rows[0][0].shape[-1]
        states = torch.zeros(len(rows), m, d)
        mask = torch.zeros(len(rows), m, dtype=torch.bool)
        for i, (s, mk) in enumerate(rows):
            states[i, : s.shape[0]] = s
            mask[i, : mk.shape[0]] = mk
        return states, mask


def pad_ctx(states: list[Tensor], masks: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Right-pad a list of variable-length text states into one batch."""
    m = max(s.shape[0] for s in states)
    d = states[0].shape[-1]
    out = torch.zeros(len(states), m, d)
    msk = torch.zeros(len(states), m, dtype=torch.bool)
    for i, (s, k) in enumerate(zip(states, masks)):
        out[i, : s.shape[0]] = s
        msk[i, : k.shape[0]] = k
    return out, msk
