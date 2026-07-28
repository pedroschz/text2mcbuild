"""``VoxelDiT`` -- the 3D diffusion transformer that predicts block tokens.

Shape of the model
==================

A ``(H, L, W)`` grid of block tokens is embedded, cut into ``p x p x p`` patches,
and processed as a flat sequence of ``N = H*L*W / p^3`` tokens.  At the default
32x32x32 canvas with ``patch=2`` that is 4,096 tokens -- ordinary transformer
territory, so full attention is affordable (~30% of FLOPs) and no sparse or
windowed attention machinery is needed.

Conditioning follows the PixArt-alpha layout rather than DiT's, for two
documented reasons:

* **Per-block cross-attention for text.**  adaLN modulates every spatial
  position identically, which is fine for a class label and provably weak for
  free-form text -- it cannot route "a chimney on the left" to the left of the
  build.  Cross-attention gives each voxel patch its own attention map over the
  prompt.
* **adaLN-*single* for scalars.**  One shared MLP maps the conditioning vector
  to six modulation parameters, and each block owns only a small learned
  ``(6, d)`` offset table.  Per-block adaLN would be ~27% of all parameters.

Scalar conditioning is SDXL-style micro-conditioning: the diffusion time, the
target bounding box, and the intended solid-block fraction are each Fourier
embedded and summed.  Conditioning on the bounding box is what lets one model
serve several canvas shapes and lets a user ask for "a *tall* tower".

Token embedding is factorised as ``type_emb[type_id] + orient_emb[orient_id]``
(see :mod:`text2mc.blocks.vocab`), so "oak stairs facing north" and "brick
stairs facing north" share their orientation direction in embedding space
instead of being unrelated symbols.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .rope import apply_rope, build_3d_rope_cache

__all__ = ["VoxelDiTConfig", "VoxelDiT"]


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------


@dataclass
class VoxelDiTConfig:
    vocab_size: int = 2048
    n_types: int = 1300
    n_orients: int = 300

    #: The *default* canvas.  Because position comes from rotary embeddings, the
    #: model runs on any grid divisible by ``patch``; this value only sets the
    #: default for sampling and the reference numbers in :meth:`n_tokens`.
    grid: tuple[int, int, int] = (32, 32, 32)  # (H, L, W) = (Y, Z, X)
    patch: int = 2

    d_model: int = 768
    depth: int = 12
    n_heads: int = 12
    mlp_ratio: float = 4.0
    d_emb: int = 256  # per-voxel embedding width before patch packing
    d_out: int = 256  # per-voxel width after patch unpacking

    # Text conditioning.
    d_ctx: int = 768  # width of the frozen text encoder's token states
    cross_attn_every: int = 1  # 1 = every block (PixArt); 2 = every other block
    max_ctx_len: int = 128

    dropout: float = 0.0
    rope_base: float = 10_000.0
    #: Condition adaLN on the diffusion time.  MDLM reports time conditioning is
    #: unnecessary for absorbing-state diffusion (the mask ratio is observable),
    #: but it is nearly free and stabilises the micro-conditioning MLP.
    time_conditioning: bool = True
    micro_conditioning: bool = True

    def __post_init__(self) -> None:
        h, l, w = self.grid
        for name, v in (("H", h), ("L", l), ("W", w)):
            if v % self.patch:
                raise ValueError(f"grid {name}={v} not divisible by patch={self.patch}")
        if self.d_model % self.n_heads:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head_dim must be even for rotary embeddings")

    @property
    def patch_grid(self) -> tuple[int, int, int]:
        p = self.patch
        h, l, w = self.grid
        return (h // p, l // p, w // p)

    @property
    def n_tokens(self) -> int:
        gy, gz, gx = self.patch_grid
        return gy * gz * gx

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        d = asdict(self)
        d["grid"] = list(self.grid)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> VoxelDiTConfig:
        d = dict(d)
        if "grid" in d:
            d["grid"] = tuple(d["grid"])
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------


def fourier_embed(x: Tensor, dim: int, max_period: float = 10_000.0) -> Tensor:
    """Sinusoidal embedding of a ``(B,)`` or ``(B, k)`` scalar tensor -> ``(B, k*dim)``."""
    if x.ndim == 1:
        x = x[:, None]
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=x.device, dtype=torch.float32)
        / max(1, half)
    )
    ang = x.float()[..., None] * freqs  # (B, k, half)
    emb = torch.cat([ang.cos(), ang.sin()], dim=-1)  # (B, k, 2*half)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb.flatten(1)


class SelfAttention3D(nn.Module):
    """Multi-head self-attention with 3D axial rotary embeddings."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        b, n, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(o.transpose(1, 2).reshape(b, n, -1))


class CrossAttention(nn.Module):
    """Voxel queries attending over frozen text token states."""

    def __init__(self, d_model: int, d_ctx: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.kv = nn.Linear(d_ctx, 2 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: Tensor, ctx: Tensor, ctx_mask: Tensor | None) -> Tensor:
        b, n, _ = x.shape
        m = ctx.shape[1]
        q = self.q(x).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(ctx).chunk(2, dim=-1)
        k = k.view(b, m, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, m, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if ctx_mask is not None:
            # (B, 1, 1, M) additive mask; rows that are fully masked would produce
            # NaNs, so guarantee at least one visible key per sample.
            keep = ctx_mask.bool()
            keep = keep | (~keep.any(dim=-1, keepdim=True))
            attn_mask = keep[:, None, None, :]
        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(o.transpose(1, 2).reshape(b, n, -1))


class DiTBlock(nn.Module):
    """Self-attention -> cross-attention -> MLP, all gated by adaLN-single."""

    def __init__(self, cfg: VoxelDiTConfig, *, use_cross: bool) -> None:
        super().__init__()
        d = cfg.d_model
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = SelfAttention3D(d, cfg.n_heads, cfg.dropout)
        self.use_cross = use_cross
        if use_cross:
            self.norm_ctx = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
            self.cross = CrossAttention(d, cfg.d_ctx, cfg.n_heads, cfg.dropout)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        hidden = int(d * cfg.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, d)
        )
        # PixArt-alpha adaLN-single: the six modulation vectors come from a
        # shared global MLP; each block owns only this small learned offset.
        self.scale_shift_table = nn.Parameter(torch.randn(6, d) / d**0.5)

    def forward(
        self, x: Tensor, mod: Tensor, cos: Tensor, sin: Tensor,
        ctx: Tensor | None, ctx_mask: Tensor | None,
    ) -> Tensor:
        # mod: (B, 6, d) from the global conditioning MLP.
        shift1, scale1, gate1, shift2, scale2, gate2 = (
            self.scale_shift_table[None] + mod
        ).unbind(1)
        h = self.norm1(x) * (1 + scale1[:, None]) + shift1[:, None]
        x = x + gate1[:, None] * self.attn(h, cos, sin)
        if self.use_cross and ctx is not None:
            x = x + self.cross(self.norm_ctx(x), ctx, ctx_mask)
        h = self.norm2(x) * (1 + scale2[:, None]) + shift2[:, None]
        x = x + gate2[:, None] * self.mlp(h)
        return x


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------


class VoxelDiT(nn.Module):
    """Predicts clean block-token logits from a partially masked block grid."""

    def __init__(
        self,
        cfg: VoxelDiTConfig,
        *,
        type_of_token: Tensor | None = None,
        orient_of_token: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        p3 = cfg.patch**3
        d = cfg.d_model

        # Factorised token embedding.  The lookup tables mapping token id ->
        # (type, orientation) come from the vocabulary and are buffers, not
        # parameters, so a checkpoint always carries the vocabulary it was
        # trained against.
        if type_of_token is None:
            type_of_token = torch.zeros(cfg.vocab_size, dtype=torch.long)
        if orient_of_token is None:
            orient_of_token = torch.zeros(cfg.vocab_size, dtype=torch.long)
        self.register_buffer("type_of_token", type_of_token.long(), persistent=True)
        self.register_buffer("orient_of_token", orient_of_token.long(), persistent=True)
        self.type_emb = nn.Embedding(cfg.n_types, cfg.d_emb)
        self.orient_emb = nn.Embedding(cfg.n_orients, cfg.d_emb)

        self.patch_proj = nn.Linear(p3 * cfg.d_emb, d)

        # Global conditioning -> six adaLN modulation vectors, shared by all blocks.
        cond_in = 0
        if cfg.time_conditioning:
            cond_in += 256
        if cfg.micro_conditioning:
            cond_in += 3 * 64 + 64  # bbox (H, L, W) + solid fraction
        self.cond_in = cond_in
        if cond_in:
            self.cond_mlp = nn.Sequential(
                nn.Linear(cond_in, d), nn.SiLU(), nn.Linear(d, 6 * d)
            )
        self.null_cond = nn.Parameter(torch.zeros(6 * d))

        # A learned null context, used for the unconditional branch of CFG.
        self.null_ctx = nn.Parameter(torch.randn(1, 1, cfg.d_ctx) * 0.02)

        self.blocks = nn.ModuleList(
            [
                DiTBlock(cfg, use_cross=(i % max(1, cfg.cross_attn_every) == 0))
                for i in range(cfg.depth)
            ]
        )
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.out_shift_scale = nn.Parameter(torch.randn(2, d) / d**0.5)
        self.unpatch = nn.Linear(d, p3 * cfg.d_out)
        self.head = nn.Linear(cfg.d_out, cfg.vocab_size)

        self._rope_cache: dict[tuple, tuple[Tensor, Tensor]] = {}
        self.apply(self._init_weights)
        # Zero-init the output projection and the modulation MLP's last layer so
        # every block starts as the identity (DiT's adaLN-Zero trick), which is
        # what makes deep diffusion transformers trainable from scratch.
        nn.init.zeros_(self.unpatch.weight)
        nn.init.zeros_(self.unpatch.bias)
        if cond_in:
            nn.init.zeros_(self.cond_mlp[-1].weight)
            nn.init.zeros_(self.cond_mlp[-1].bias)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    # -- helpers -----------------------------------------------------------------------

    def n_params(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    def _rope(
        self, patch_grid: tuple[int, int, int], device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        key = (patch_grid, self.cfg.head_dim, str(device), str(dtype))
        got = self._rope_cache.get(key)
        if got is None:
            got = build_3d_rope_cache(
                patch_grid, self.cfg.head_dim,
                base=self.cfg.rope_base, device=device, dtype=dtype,
            )
            self._rope_cache[key] = got
        return got

    def embed_tokens(self, tokens: Tensor) -> Tensor:
        """``(B, H, L, W)`` int tokens -> ``(B, N, d_model)`` patch tokens."""
        cfg = self.cfg
        b, h, l, w = tokens.shape
        p = cfg.patch
        e = self.type_emb(self.type_of_token[tokens]) + self.orient_emb(
            self.orient_of_token[tokens]
        )  # (B, H, L, W, d_emb)
        e = e.view(b, h // p, p, l // p, p, w // p, p, cfg.d_emb)
        # -> (B, gy, gz, gx, p, p, p, d_emb) -> flatten patch content
        e = e.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(b, -1, p**3 * cfg.d_emb)
        return self.patch_proj(e)

    def unpatchify(self, x: Tensor, patch_grid: tuple[int, int, int]) -> Tensor:
        """``(B, N, d_model)`` -> ``(B, H, L, W, d_out)`` for the given patch grid."""
        cfg = self.cfg
        p = cfg.patch
        gy, gz, gx = patch_grid
        b = x.shape[0]
        u = self.unpatch(x).view(b, gy, gz, gx, p, p, p, cfg.d_out)
        u = u.permute(0, 1, 4, 2, 5, 3, 6, 7)
        return u.reshape(b, gy * p, gz * p, gx * p, cfg.d_out)

    def _conditioning(
        self, b: int, device: torch.device, dtype: torch.dtype,
        t: Tensor | None, bbox: Tensor | None, solid_frac: Tensor | None,
    ) -> Tensor:
        cfg = self.cfg
        if not self.cond_in:
            return self.null_cond.view(1, 6, cfg.d_model).expand(b, -1, -1)
        feats = []
        if cfg.time_conditioning:
            tt = t if t is not None else torch.zeros(b, device=device)
            feats.append(fourier_embed(tt.reshape(b) * 1000.0, 256))
        if cfg.micro_conditioning:
            if bbox is None:
                bbox = torch.tensor(cfg.grid, device=device, dtype=torch.float32)
                bbox = bbox[None].expand(b, 3)
            feats.append(fourier_embed(bbox.float().reshape(b, 3), 64))
            sf = solid_frac if solid_frac is not None else torch.full((b,), 0.25, device=device)
            feats.append(fourier_embed(sf.reshape(b) * 100.0, 64))
        c = torch.cat(feats, dim=-1).to(dtype)
        return self.cond_mlp(c).view(b, 6, cfg.d_model)

    # -- forward -----------------------------------------------------------------------

    def forward(
        self,
        tokens: Tensor,
        *,
        ctx: Tensor | None = None,
        ctx_mask: Tensor | None = None,
        t: Tensor | None = None,
        bbox: Tensor | None = None,
        solid_frac: Tensor | None = None,
    ) -> Tensor:
        """Return ``(B, H, L, W, vocab_size)`` logits over clean block tokens.

        The grid size is taken from ``tokens``, not from the config: because
        position is injected by rotary embeddings rather than a learned table,
        one set of weights serves every canvas whose dimensions are divisible by
        ``patch``.  That is what makes size-bucketed training possible, which in
        turn is what keeps the air fraction near 0.8 instead of the 0.97 a single
        fixed canvas would force.

        Parameters
        ----------
        tokens: ``(B, H, L, W)`` int64 -- the partially masked grid.
        ctx: ``(B, M, d_ctx)`` frozen text token states, or ``None`` for the
            unconditional branch (a learned null context is substituted).
        ctx_mask: ``(B, M)`` bool -- True on real text tokens.
        t: ``(B,)`` diffusion time in ``[0, 1]``.
        bbox: ``(B, 3)`` target ``(H, L, W)`` extent of the build.
        solid_frac: ``(B,)`` intended fraction of non-air cells.
        """
        b, h, l, w = tokens.shape
        p = self.cfg.patch
        if h % p or l % p or w % p:
            raise ValueError(f"grid {(h, l, w)} not divisible by patch={p}")
        patch_grid = (h // p, l // p, w // p)
        x = self.embed_tokens(tokens)
        dtype = x.dtype
        cos, sin = self._rope(patch_grid, x.device, dtype)
        mod = self._conditioning(b, x.device, dtype, t, bbox, solid_frac)

        if ctx is None:
            ctx = self.null_ctx.expand(b, 1, -1).to(dtype)
            ctx_mask = None
        else:
            ctx = ctx.to(dtype)

        for blk in self.blocks:
            x = blk(x, mod, cos, sin, ctx, ctx_mask)

        shift, scale = (self.out_shift_scale[None] + mod[:, :2]).unbind(1)
        x = self.norm_out(x) * (1 + scale[:, None]) + shift[:, None]
        return self.head(self.unpatchify(x, patch_grid))

    # -- persistence -------------------------------------------------------------------

    def save_pretrained(self, path) -> None:
        import json
        from pathlib import Path

        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), p / "model.pt")
        (p / "config.json").write_text(json.dumps(self.cfg.to_dict(), indent=2))

    @classmethod
    def from_pretrained(cls, path, map_location="cpu") -> VoxelDiT:
        import json
        from pathlib import Path

        p = Path(path)
        cfg = VoxelDiTConfig.from_dict(json.loads((p / "config.json").read_text()))
        model = cls(cfg)
        state = torch.load(p / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(state)
        return model
