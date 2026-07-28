"""3D axial rotary position embeddings.

Each attention head's channels are split into three contiguous groups and given
an independent 1D rotary phase for the Y, Z and X axes.  Compared with a learned
absolute position table this has no parameters, encodes only *relative*
position (so a wall looks the same wherever it sits in the canvas), and
extrapolates to canvas sizes never seen in training -- which matters here
because builds are bucketed into several canvas shapes and we want one model to
serve all of them.

Channel split
-------------
For ``head_dim = 64`` the default allocation is 22/22/20 over ``(X, Z, Y)``:
the two horizontal axes get slightly more resolution than the vertical because
Minecraft builds are wider than they are tall and horizontal structure carries
more of the signal.  Each group must be even (rotary pairs channels), so the
allocator rounds and gives any remainder to X.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["axial_channel_split", "build_3d_rope_cache", "apply_rope"]


def axial_channel_split(head_dim: int) -> tuple[int, int, int]:
    """Split ``head_dim`` into even ``(n_x, n_z, n_y)`` groups, roughly 22/22/20."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for rotary embeddings, got {head_dim}")
    pairs = head_dim // 2
    p_y = pairs // 3
    p_z = pairs // 3
    p_x = pairs - p_y - p_z
    return 2 * p_x, 2 * p_z, 2 * p_y


def build_3d_rope_cache(
    grid: tuple[int, int, int],
    head_dim: int,
    *,
    base: float = 10_000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    """Precompute ``(cos, sin)`` of shape ``(N, head_dim)`` for a ``(gy, gz, gx)`` grid.

    ``N = gy * gz * gx`` in the same flattening order the model uses for patch
    tokens, so the caller can index straight into it.
    """
    gy, gz, gx = grid
    n_x, n_z, n_y = axial_channel_split(head_dim)

    def _phase(pos: Tensor, n_ch: int) -> Tensor:
        """``(P,) -> (P, n_ch)`` rotary angles, each frequency repeated for its pair."""
        if n_ch == 0:
            return pos.new_zeros(pos.shape[0], 0)
        half = n_ch // 2
        inv_freq = base ** (-torch.arange(half, device=pos.device, dtype=torch.float32) / half)
        ang = pos[:, None].float() * inv_freq[None, :]  # (P, half)
        return torch.repeat_interleave(ang, 2, dim=-1)  # (P, n_ch)

    dev = device or torch.device("cpu")
    ys = torch.arange(gy, device=dev)
    zs = torch.arange(gz, device=dev)
    xs = torch.arange(gx, device=dev)
    # Flatten order must match the model: y-major, then z, then x.
    yy = ys[:, None, None].expand(gy, gz, gx).reshape(-1)
    zz = zs[None, :, None].expand(gy, gz, gx).reshape(-1)
    xx = xs[None, None, :].expand(gy, gz, gx).reshape(-1)

    angles = torch.cat([_phase(xx, n_x), _phase(zz, n_z), _phase(yy, n_y)], dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _rotate_half(x: Tensor) -> Tensor:
    """Pairwise ``(a, b) -> (-b, a)`` over the last dimension."""
    x = x.unflatten(-1, (-1, 2))
    a, b = x.unbind(-1)
    return torch.stack((-b, a), dim=-1).flatten(-2)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary embeddings to ``(B, heads, N, head_dim)`` queries or keys."""
    cos = cos.to(x.dtype)[None, None]
    sin = sin.to(x.dtype)[None, None]
    return x * cos + _rotate_half(x) * sin
