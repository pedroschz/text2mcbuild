"""Masked (absorbing-state) discrete diffusion over block tokens.

Why this objective
==================

Block states are categorical, so there is no reason to detour through a
continuous latent: no VQ reconstruction error, no codebook collapse, no
rounding. Masked discrete diffusion trains a bidirectional transformer to fill
in tokens that have been replaced by ``<mask>``, which gives us, for free:

* **Parallel decoding** -- a build is produced in 32-128 network evaluations
  rather than the 32,768 an autoregressive raster scan over a 32^3 grid needs.
* **Order-agnostic structure.**  A roof depends on the walls beneath it *and*
  on the footprint; a raster order forces the model to commit to the roof before
  it has seen the ground. Masked diffusion imposes no order.
* **Editing and extension for free.**  Inpainting is just "hold these tokens
  fixed and unmask the rest", so extending a build, filling a hole, or
  restyling a wing needs no extra training. See :func:`inpaint`.
* **Tolerance of small datasets.**  Diffusion objectives reuse data far longer
  than autoregressive ones before overfitting, which matters when the real
  Minecraft corpus is thousands, not millions, of builds.

The maths
=========

Forward process: each token is independently replaced by ``<mask>`` with
probability ``1 - alpha_t``.  With the log-linear schedule
``alpha_t = 1 - (1 - eps) * t`` the continuous-time NELBO collapses to a
weighted masked cross-entropy::

    L = E_{t ~ U(eps, 1)} [ (dsigma/expm1(sigma)) * sum_{i: z_t^i = MASK} -log p(x_0^i | z_t) ]

and for that schedule ``dsigma / expm1(sigma)`` simplifies exactly to ``1 / t``.

The **SUBS parameterisation** makes the bound tight and removes the
reconstruction term entirely: the ``<mask>`` logit is forced to ``-inf`` (the
model never predicts a mask), and already-revealed tokens are carried over with
probability one, so unmasked positions contribute exactly zero loss.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from ..blocks.vocab import AIR_ID, MASK_ID

__all__ = [
    "MaskedDiffusionConfig",
    "sample_time",
    "corrupt",
    "subs_logits",
    "zero_mask_logit",
    "carry_over",
    "diffusion_loss",
    "sample",
    "inpaint",
    "halton_order",
]

_EPS = 1e-3


@dataclass
class MaskedDiffusionConfig:
    """Training-side knobs for the diffusion objective."""

    eps: float = _EPS
    #: Probability of dropping the caption during training, which trains the
    #: unconditional branch that classifier-free guidance extrapolates from.
    cond_dropout: float = 0.1
    #: Down-weight the loss on air tokens.  A Minecraft canvas is 70-97% air, so
    #: an unweighted objective is dominated by predicting emptiness.
    #:
    #: 1.0 keeps the likelihood bound exact and measurably underperforms: in
    #: ``scripts/ablate_air_weight.py`` it generates volumes 7x sparser than the
    #: reference after 900 steps.  0.3 lands the sampled solid fraction on the
    #: reference and cuts floating blocks 3.3x, at the cost of the bound being
    #: exact.  ``nelbo`` is always reported unreweighted so runs stay comparable.
    air_loss_weight: float = 0.3
    #: Clamp on the ``1/t`` weight.  The estimator is unbiased but heavy-tailed;
    #: clamping trades a small bias for a large variance reduction early in
    #: training.  ``None`` disables.
    max_weight: float | None = 100.0


# --------------------------------------------------------------------------------------
# Forward (noising) process
# --------------------------------------------------------------------------------------


def sample_time(batch: int, device, eps: float = _EPS, *, antithetic: bool = True) -> Tensor:
    """Sample ``t ~ U(eps, 1)``.

    ``antithetic=True`` uses low-discrepancy stratified sampling (offset a
    single uniform draw by ``i/B``), which is what the MDLM reference
    implementation does and which measurably reduces gradient variance at small
    batch sizes.
    """
    if antithetic:
        u = torch.rand(1, device=device)
        t = (u + torch.arange(batch, device=device) / batch) % 1.0
    else:
        t = torch.rand(batch, device=device)
    return (1 - eps) * t + eps


def alpha_from_t(t: Tensor, eps: float = _EPS) -> Tensor:
    """Keep-probability of the log-linear schedule: ``alpha_t = 1 - (1 - eps) t``."""
    return 1.0 - (1.0 - eps) * t


def corrupt(
    x0: Tensor, t: Tensor, *, eps: float = _EPS, generator: torch.Generator | None = None
) -> tuple[Tensor, Tensor]:
    """Mask each token independently with probability ``1 - alpha_t``.

    Returns ``(z_t, masked)`` where ``masked`` is the boolean mask that was applied.
    """
    alpha = alpha_from_t(t, eps)
    shape = (x0.shape[0],) + (1,) * (x0.ndim - 1)
    p_mask = (1.0 - alpha).view(shape)
    u = torch.rand(x0.shape, device=x0.device, generator=generator)
    masked = u < p_mask
    return torch.where(masked, torch.full_like(x0, MASK_ID), x0), masked


# --------------------------------------------------------------------------------------
# SUBS parameterisation
# --------------------------------------------------------------------------------------


def zero_mask_logit(logits: Tensor) -> Tensor:
    """Step 1 of SUBS: the denoiser may never predict ``<mask>``.

    Returns normalised log-probabilities over the real block states.  ``-inf``
    appears at exactly one column, which matters because
    :func:`_guided_logp` has to do arithmetic on these.
    """
    logits = logits.float().clone()
    logits[..., MASK_ID] = float("-inf")
    return F.log_softmax(logits, dim=-1)


def carry_over(logp: Tensor, z_t: Tensor) -> Tensor:
    """Step 2 of SUBS: already-revealed tokens are copied with probability one.

    This is what drives the loss at unmasked positions to exactly zero and
    removes the reconstruction term from the bound entirely.
    """
    revealed = z_t != MASK_ID
    if not revealed.any():
        return logp
    onehot = torch.full_like(logp, float("-inf"))
    onehot.scatter_(-1, z_t.unsqueeze(-1), 0.0)
    return torch.where(revealed.unsqueeze(-1), onehot, logp)


def subs_logits(logits: Tensor, z_t: Tensor) -> Tensor:
    """The full SUBS parameterisation: mask the ``<mask>`` logit, then carry over."""
    return carry_over(zero_mask_logit(logits), z_t)


# --------------------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------------------


def diffusion_loss(
    model,
    x0: Tensor,
    *,
    ctx: Tensor | None = None,
    ctx_mask: Tensor | None = None,
    bbox: Tensor | None = None,
    solid_frac: Tensor | None = None,
    cfg: MaskedDiffusionConfig | None = None,
    t: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """One masked-diffusion training step.

    Returns a dict with ``loss`` (the scalar to back-propagate) plus detached
    diagnostics: ``nelbo`` (the unreweighted bound, comparable across runs),
    ``acc`` and ``solid_acc`` (token accuracy on masked positions, overall and
    restricted to non-air targets), and ``mask_rate``.
    """
    cfg = cfg or MaskedDiffusionConfig()
    b = x0.shape[0]
    device = x0.device
    if t is None:
        t = sample_time(b, device, cfg.eps)

    z_t, masked = corrupt(x0, t, eps=cfg.eps, generator=generator)

    # Classifier-free guidance needs an unconditional branch: drop the caption
    # on a random subset of the batch.
    if ctx is not None and cfg.cond_dropout > 0 and model.training:
        drop = torch.rand(b, device=device) < cfg.cond_dropout
        if drop.any():
            ctx = ctx.clone()
            ctx[drop] = model.null_ctx.to(ctx.dtype)
            if ctx_mask is not None:
                ctx_mask = ctx_mask.clone()
                ctx_mask[drop] = False
                ctx_mask[drop, 0] = True

    logits = model(
        z_t, ctx=ctx, ctx_mask=ctx_mask, t=t, bbox=bbox, solid_frac=solid_frac
    )
    # Only step 1 of SUBS is needed here.  Carry-over would force revealed
    # positions to a one-hot, but their loss is masked out two lines below
    # anyway -- so computing it would allocate two extra (B, H, L, W, V)
    # tensors per step to produce values that are then discarded.
    logp = zero_mask_logit(logits)
    ce = -logp.gather(-1, x0.unsqueeze(-1)).squeeze(-1)  # (B, H, L, W)
    # A ``<mask>`` in the *targets* means the data pipeline leaked a control
    # token into the ground truth.  Its log-probability is -inf by construction,
    # so a single one would turn the whole loss into inf and stall training with
    # no other symptom.  Drop those positions and surface the count instead.
    invalid = x0 == MASK_ID
    ce = torch.where(masked & ~invalid, ce, torch.zeros_like(ce))

    # dsigma / expm1(sigma) == 1 / t for the log-linear schedule.
    weight = 1.0 / t
    if cfg.max_weight is not None:
        weight = weight.clamp(max=cfg.max_weight)
    shape = (b,) + (1,) * (x0.ndim - 1)

    n_tokens = int(x0[0].numel())
    nelbo = (ce.flatten(1).sum(1) * (1.0 / t) / n_tokens).mean()

    if cfg.air_loss_weight != 1.0:
        w = torch.where(
            x0 == AIR_ID,
            torch.full_like(ce, cfg.air_loss_weight),
            torch.ones_like(ce),
        )
        ce = ce * w
    loss = (ce * weight.view(shape)).flatten(1).sum(1).mean() / n_tokens

    with torch.no_grad():
        pred = logp.argmax(-1)
        correct = (pred == x0) & masked
        n_masked = masked.sum().clamp(min=1)
        solid = masked & (x0 != AIR_ID)
        out = {
            "loss": loss,
            "nelbo": nelbo.detach(),
            "acc": correct.sum() / n_masked,
            "solid_acc": ((pred == x0) & solid).sum() / solid.sum().clamp(min=1),
            "mask_rate": masked.float().mean(),
            "invalid_targets": invalid.float().mean(),
        }
    return out


# --------------------------------------------------------------------------------------
# Guidance
# --------------------------------------------------------------------------------------


def _guided_logp(
    model, z_t, ctx, ctx_mask, t, bbox, solid_frac, gamma: float
) -> Tensor:
    """Denoiser log-probabilities with classifier-free guidance applied.

    Guidance is interpolated on the *x0 head* (the D-CFG form), which keeps the
    result a valid distribution over real block states.  ``gamma == 1`` is
    unguided.

    Order matters here.  The interpolation must happen *between* the two SUBS
    steps: after the ``<mask>`` column is zeroed but before revealed tokens are
    carried over.  Interpolating fully-SUBS log-probabilities would evaluate
    ``gamma * (-inf) + (1 - gamma) * (-inf)``, and since ``1 - gamma`` is
    negative for any real guidance that is ``-inf + inf = NaN`` -- which then
    propagates through the softmax and silently turns every sampled build into
    a single repeated token.
    """
    logp_c = zero_mask_logit(
        model(z_t, ctx=ctx, ctx_mask=ctx_mask, t=t, bbox=bbox, solid_frac=solid_frac)
    )
    if gamma == 1.0 or ctx is None:
        return carry_over(logp_c, z_t)
    logp_u = zero_mask_logit(
        model(z_t, ctx=None, ctx_mask=None, t=t, bbox=bbox, solid_frac=solid_frac)
    )
    mixed = gamma * logp_c + (1.0 - gamma) * logp_u
    # The one column that was -inf in both operands is now NaN; restore it.
    mixed[..., MASK_ID] = float("-inf")
    return carry_over(F.log_softmax(mixed, dim=-1), z_t)


def _gamma_at(step: int, n_steps: int, gamma_max: float, schedule: str) -> float:
    """Guidance strength at a sampling step.

    Guidance must *increase* over the trajectory: strong guidance while almost
    everything is still masked measurably hurts quality, while strong guidance
    near the end helps.  A linear ramp is the best-supported schedule; constant
    and front-loaded ones are worse.
    """
    if schedule == "constant":
        return gamma_max
    frac = (step + 1) / max(1, n_steps)
    if schedule == "cosine":
        frac = 0.5 * (1 - math.cos(math.pi * frac))
    return 1.0 + (gamma_max - 1.0) * frac


# --------------------------------------------------------------------------------------
# Unmasking orders
# --------------------------------------------------------------------------------------


def _van_der_corput(n: int, base: int) -> Tensor:
    """The first ``n`` terms of the van der Corput sequence in ``base``."""
    idx = torch.arange(1, n + 1, dtype=torch.float64)
    out = torch.zeros(n, dtype=torch.float64)
    denom = 1.0
    cur = idx.clone()
    while cur.max() > 0:
        denom *= base
        out += (cur % base) / denom
        cur = torch.div(cur, base, rounding_mode="floor")
    return out


@functools.lru_cache(maxsize=16)
def _halton_order_cpu(shape: tuple[int, int, int], oversample: int) -> Tensor:
    return _build_halton_order(shape, oversample)


def halton_order(shape: tuple[int, int, int], device=None, oversample: int = 12) -> Tensor:
    """Cached wrapper around :func:`_build_halton_order` (the order is deterministic)."""
    order = _halton_order_cpu(tuple(shape), oversample)
    return order.to(device) if device is not None else order


def _build_halton_order(shape: tuple[int, int, int], oversample: int = 12) -> Tensor:
    """A low-discrepancy visiting order over a 3D grid, as flat indices.

    Confidence-based unmasking has a specific failure mode on grids: the most
    confident tokens are almost always spatially adjacent, so a step commits a
    whole correlated neighbourhood at once and the model never gets to condition
    on a spread-out skeleton.  A Halton (quasi-random) order instead spreads
    each step's reveals across the whole volume, which is a better match for how
    3D structure propagates.
    """
    h, l, w = shape
    n = h * l * w
    m = n * oversample
    hy = (_van_der_corput(m, 2) * h).long().clamp(0, h - 1)
    hz = (_van_der_corput(m, 3) * l).long().clamp(0, l - 1)
    hx = (_van_der_corput(m, 5) * w).long().clamp(0, w - 1)
    flat = (hy * l + hz) * w + hx
    seen = torch.zeros(n, dtype=torch.bool)
    order = torch.empty(n, dtype=torch.long)
    k = 0
    for v in flat.tolist():
        if not seen[v]:
            seen[v] = True
            order[k] = v
            k += 1
            if k == n:
                break
    if k < n:  # fill any positions the sequence missed
        order[k:] = torch.nonzero(~seen, as_tuple=False).flatten()
    return order


def _cosine_keep(step: int, n_steps: int) -> float:
    """MaskGIT cosine schedule: fraction of tokens still masked after ``step``."""
    ratio = (step + 1) / n_steps
    return math.cos(ratio * math.pi / 2)


# --------------------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------------------


@torch.no_grad()
def sample(
    model,
    *,
    shape: tuple[int, int, int] | None = None,
    batch: int = 1,
    ctx: Tensor | None = None,
    ctx_mask: Tensor | None = None,
    bbox: Tensor | None = None,
    solid_frac: Tensor | None = None,
    n_steps: int = 64,
    guidance: float = 3.0,
    guidance_schedule: str = "linear",
    strategy: str = "halton",
    temperature: float = 1.0,
    temperature_end: float = 0.6,
    remask: float = 0.0,
    known: Tensor | None = None,
    known_mask: Tensor | None = None,
    device=None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Generate block tokens.

    Parameters
    ----------
    strategy:
        ``"halton"`` (low-discrepancy positions, the default and usually the
        best on grids), ``"confidence"`` (MaskGIT: unmask the most confident
        tokens), or ``"ancestral"`` (the MDLM reverse posterior, which is the
        principled sampler and the one whose likelihood the training objective
        bounds).
    remask:
        ReMDM remasking probability in ``[0, 1)``.  Non-zero lets the sampler
        revise tokens it has already committed to, fixing masked diffusion's
        "once written, frozen" failure mode.  Only used by ``ancestral``.
    known / known_mask:
        Optional conditioning volume for inpainting; ``known_mask`` marks cells
        held fixed throughout.
    """
    device = device or next(model.parameters()).device
    shape = shape or model.cfg.grid
    h, l, w = shape
    was_training = model.training
    model.eval()

    z = torch.full((batch, h, l, w), MASK_ID, dtype=torch.long, device=device)
    if known is not None and known_mask is not None:
        z = torch.where(known_mask, known, z)
    frozen = known_mask if known_mask is not None else torch.zeros_like(z, dtype=torch.bool)

    n_cells = h * l * w
    order = halton_order((h, l, w), device=device) if strategy == "halton" else None

    try:
        for step in range(n_steps):
            t_cur = 1.0 - step / n_steps
            t_next = 1.0 - (step + 1) / n_steps
            tt = torch.full((batch,), max(t_cur, _EPS), device=device)
            gamma = _gamma_at(step, n_steps, guidance, guidance_schedule)
            logp = _guided_logp(model, z, ctx, ctx_mask, tt, bbox, solid_frac, gamma)

            temp = temperature + (temperature_end - temperature) * (step / max(1, n_steps - 1))
            if strategy == "ancestral":
                z = _ancestral_step(z, logp, t_cur, t_next, temp, remask, generator)
            else:
                n_keep_masked = int(round(_cosine_keep(step, n_steps) * n_cells))
                z = _reveal_step(
                    z, logp, n_keep_masked, temp, strategy, order, step, n_steps, generator
                )
            if known is not None and known_mask is not None:
                z = torch.where(frozen, known, z)

        # Any cell still masked at the end resolves to its argmax.
        still = z == MASK_ID
        if still.any():
            tt = torch.full((batch,), _EPS, device=device)
            logp = _guided_logp(model, z, ctx, ctx_mask, tt, bbox, solid_frac,
                                _gamma_at(n_steps - 1, n_steps, guidance, guidance_schedule))
            z = torch.where(still, logp.argmax(-1), z)
            if known is not None and known_mask is not None:
                z = torch.where(frozen, known, z)
    finally:
        model.train(was_training)
    return z


def _sample_categorical(logp: Tensor, temperature: float, generator) -> Tensor:
    """Gumbel-max sampling from log-probabilities."""
    if temperature <= 0:
        return logp.argmax(-1)
    u = torch.rand(logp.shape, device=logp.device, generator=generator).clamp_(1e-9, 1 - 1e-9)
    gumbel = -torch.log(-torch.log(u))
    return (logp / temperature + gumbel).argmax(-1)


def _reveal_step(
    z: Tensor, logp: Tensor, n_keep_masked: int, temperature: float,
    strategy: str, order: Tensor | None, step: int, n_steps: int, generator,
) -> Tensor:
    """MaskGIT-style step: sample every masked cell, then keep the best subset."""
    b = z.shape[0]
    masked = z == MASK_ID
    if not masked.any():
        return z
    pred = _sample_categorical(logp, temperature, generator)
    conf = logp.gather(-1, pred.unsqueeze(-1)).squeeze(-1)

    flat_masked = masked.flatten(1)
    flat_pred = pred.flatten(1)
    flat_conf = conf.flatten(1).clone()
    n_cells = flat_masked.shape[1]

    if strategy == "halton" and order is not None:
        # Rank by position in the quasi-random order rather than by confidence.
        rank = torch.empty(n_cells, dtype=torch.float32, device=z.device)
        rank[order] = torch.arange(n_cells, dtype=torch.float32, device=z.device)
        score = -rank.unsqueeze(0).expand(b, -1).clone()
    else:
        score = flat_conf
    score = score.masked_fill(~flat_masked, float("-inf"))

    n_masked = flat_masked.sum(1)  # (B,)
    n_reveal = (n_masked - n_keep_masked).clamp(min=1)
    n_reveal = torch.minimum(n_reveal, n_masked)

    out = z.flatten(1).clone()
    max_reveal = int(n_reveal.max().item())
    if max_reveal > 0:
        idx = score.topk(max_reveal, dim=1).indices  # (B, max_reveal)
        keep = torch.arange(max_reveal, device=z.device)[None] < n_reveal[:, None]
        rows = torch.arange(b, device=z.device)[:, None].expand_as(idx)
        sel_r, sel_c = rows[keep], idx[keep]
        out[sel_r, sel_c] = flat_pred[sel_r, sel_c]
    return out.view_as(z)


def _ancestral_step(
    z: Tensor, logp: Tensor, t: float, s: float, temperature: float, remask: float, generator
) -> Tensor:
    """The MDLM reverse posterior, optionally with ReMDM remasking."""
    alpha_t = max(alpha_from_t(torch.tensor(t)).item(), 1e-6)
    alpha_s = alpha_from_t(torch.tensor(s)).item()
    move_t = 1.0 - alpha_t
    move_s = 1.0 - alpha_s

    p_x0 = (logp / max(temperature, 1e-6)).softmax(-1) if temperature != 1.0 else logp.exp()
    # q(z_s | z_t) for a masked position: stay masked, else emit x0.
    q = p_x0 * ((move_t - move_s) / max(move_t, 1e-9))
    q[..., MASK_ID] = move_s / max(move_t, 1e-9)

    if remask > 0.0:
        # ReMDM: allow already-revealed tokens to be sent back to <mask>.
        sigma = min(remask, (1.0 - alpha_s) / max(alpha_t, 1e-9))
        q_rev = p_x0 * (1.0 - sigma)
        q_rev[..., MASK_ID] = sigma
    else:
        q_rev = None

    z_s = torch.distributions.Categorical(probs=q.clamp_min(0) + 1e-12).sample()
    revealed = z != MASK_ID
    if q_rev is not None:
        z_rev = torch.distributions.Categorical(probs=q_rev.clamp_min(0) + 1e-12).sample()
        return torch.where(revealed, z_rev, z_s)
    return torch.where(revealed, z, z_s)


@torch.no_grad()
def inpaint(
    model, known: Tensor, known_mask: Tensor, **kwargs
) -> Tensor:
    """Fill the cells where ``known_mask`` is False, holding the rest fixed.

    This is what makes the model useful as a *tool* rather than a slot machine:
    extend a wing onto an existing build, replace a roof, complete a partially
    built structure, or outpaint a larger canvas around a finished build.  It
    needs no extra training -- the objective already teaches denoising from any
    partial observation.
    """
    shape = tuple(known.shape[-3:])
    return sample(
        model, shape=shape, batch=known.shape[0], known=known, known_mask=known_mask, **kwargs
    )
