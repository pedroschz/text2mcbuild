"""Backbone, diffusion objective, samplers and guidance."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from text2mc.blocks.vocab import AIR_ID, MASK_ID, N_SPECIAL, BlockVocab  # noqa: E402
from text2mc.models.diffusion import (  # noqa: E402
    MaskedDiffusionConfig,
    alpha_from_t,
    carry_over,
    corrupt,
    diffusion_loss,
    halton_order,
    inpaint,
    sample,
    sample_time,
    zero_mask_logit,
)
from text2mc.models.dit3d import VoxelDiT, VoxelDiTConfig, fourier_embed  # noqa: E402
from text2mc.models.rope import apply_rope, axial_channel_split, build_3d_rope_cache  # noqa: E402
from text2mc.models.text import TextEncoderConfig, build_text_encoder  # noqa: E402

pytestmark = pytest.mark.torch


@pytest.fixture(scope="module")
def vocab() -> BlockVocab:
    return BlockVocab.full()


@pytest.fixture(scope="module")
def model(vocab) -> VoxelDiT:
    torch.manual_seed(0)
    cfg = VoxelDiTConfig(
        vocab_size=vocab.size, n_types=vocab.n_types, n_orients=vocab.n_orients,
        grid=(8, 8, 8), patch=2, d_model=64, depth=2, n_heads=4,
        d_ctx=64, d_emb=16, d_out=16,
    )
    return VoxelDiT(
        cfg,
        type_of_token=torch.from_numpy(vocab.type_ids),
        orient_of_token=torch.from_numpy(vocab.orient_ids),
    )


@pytest.fixture(scope="module")
def encoder():
    torch.manual_seed(0)
    return build_text_encoder(TextEncoderConfig(d_ctx=64, depth=1, n_heads=4))


# -- rotary embeddings -----------------------------------------------------------------


def test_axial_split_is_even_and_exact():
    for d in (16, 32, 64, 96, 128):
        parts = axial_channel_split(d)
        assert sum(parts) == d
        assert all(p % 2 == 0 for p in parts)


def test_rope_cache_shape_and_finiteness():
    cos, sin = build_3d_rope_cache((4, 5, 6), 32)
    assert cos.shape == (4 * 5 * 6, 32) == sin.shape
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()


def test_rope_preserves_norm():
    """Rotary embeddings are rotations, so they must not change vector length."""
    cos, sin = build_3d_rope_cache((2, 2, 2), 16)
    x = torch.randn(1, 2, 8, 16)
    assert torch.allclose(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_fourier_embed_shape():
    assert fourier_embed(torch.rand(4), 32).shape == (4, 32)
    assert fourier_embed(torch.rand(4, 3), 16).shape == (4, 48)


# -- backbone --------------------------------------------------------------------------


def test_forward_shapes(model, vocab, encoder):
    x = torch.randint(N_SPECIAL - 1, vocab.size, (2, 8, 8, 8))
    ctx, mask = encoder(["a small oak house", "a tower"])
    out = model(x, ctx=ctx, ctx_mask=mask, t=torch.rand(2))
    assert out.shape == (2, 8, 8, 8, vocab.size)
    assert torch.isfinite(out).all()


def test_runs_unconditionally(model, vocab):
    x = torch.randint(N_SPECIAL - 1, vocab.size, (1, 8, 8, 8))
    assert torch.isfinite(model(x, t=torch.rand(1))).all()


@pytest.mark.parametrize("shape", [(8, 8, 8), (4, 8, 12), (16, 8, 8), (6, 10, 14)])
def test_model_is_resolution_agnostic(model, vocab, shape):
    """One set of weights must serve every canvas -- shape bucketing depends on it."""
    x = torch.randint(N_SPECIAL - 1, vocab.size, (1, *shape))
    out = model(x, t=torch.rand(1))
    assert out.shape == (1, *shape, vocab.size)


def test_non_divisible_grid_is_rejected(model, vocab):
    x = torch.randint(N_SPECIAL - 1, vocab.size, (1, 7, 8, 8))
    with pytest.raises(ValueError, match="divisible"):
        model(x, t=torch.rand(1))


def test_conditioning_is_inert_at_initialisation(model, vocab):
    """adaLN-Zero: every block starts as the identity, so conditioning does nothing.

    This is the property that makes deep diffusion transformers trainable from
    scratch, and it means a bbox-sensitivity check on a *fresh* model must fail.
    """
    x = torch.randint(N_SPECIAL - 1, vocab.size, (1, 8, 8, 8))
    with torch.no_grad():
        a = model(x, t=torch.zeros(1), bbox=torch.tensor([[4.0, 4.0, 4.0]]))
        b = model(x, t=torch.zeros(1), bbox=torch.tensor([[8.0, 8.0, 8.0]]))
    assert torch.allclose(a, b)


def test_micro_conditioning_reaches_the_output_once_trained(vocab):
    """With the modulation MLP off zero, the bounding box must change the logits.

    Uses its own model so it cannot perturb the module-scoped fixture.
    """
    torch.manual_seed(1)
    cfg = VoxelDiTConfig(
        vocab_size=vocab.size, n_types=vocab.n_types, n_orients=vocab.n_orients,
        grid=(8, 8, 8), patch=2, d_model=64, depth=2, n_heads=4,
        d_ctx=64, d_emb=16, d_out=16,
    )
    m = VoxelDiT(
        cfg,
        type_of_token=torch.from_numpy(vocab.type_ids),
        orient_of_token=torch.from_numpy(vocab.orient_ids),
    )
    with torch.no_grad():  # simulate a few steps of training
        m.cond_mlp[-1].weight.normal_(0, 0.05)
        m.unpatch.weight.normal_(0, 0.05)
    x = torch.randint(N_SPECIAL - 1, vocab.size, (1, 8, 8, 8))
    with torch.no_grad():
        a = m(x, t=torch.zeros(1), bbox=torch.tensor([[4.0, 4.0, 4.0]]))
        b = m(x, t=torch.zeros(1), bbox=torch.tensor([[8.0, 8.0, 8.0]]))
        c = m(x, t=torch.zeros(1), bbox=torch.tensor([[4.0, 4.0, 4.0]]),
              solid_frac=torch.tensor([0.9]))
    assert not torch.allclose(a, b), "bounding-box conditioning must reach the output"
    assert not torch.allclose(a, c), "solid-fraction conditioning must reach the output"


def test_save_and_load(tmp_path, model, vocab):
    model.save_pretrained(tmp_path / "m")
    back = VoxelDiT.from_pretrained(tmp_path / "m")
    x = torch.randint(N_SPECIAL - 1, vocab.size, (1, 8, 8, 8))
    with torch.no_grad():
        assert torch.allclose(model(x, t=torch.zeros(1)), back(x, t=torch.zeros(1)))


# -- forward process -------------------------------------------------------------------


def test_sample_time_is_in_range():
    t = sample_time(64, "cpu")
    assert (t > 0).all() and (t <= 1.0).all()


def test_alpha_endpoints():
    assert alpha_from_t(torch.tensor(0.0)).item() == pytest.approx(1.0)
    assert alpha_from_t(torch.tensor(1.0)).item() == pytest.approx(1e-3, abs=1e-6)


def test_corrupt_mask_rate_tracks_t():
    x = torch.full((4, 16, 16, 16), 7)
    z, m = corrupt(x, torch.tensor([0.05, 0.35, 0.65, 0.95]))
    rates = m.float().mean(dim=(1, 2, 3))
    assert rates[0] < rates[1] < rates[2] < rates[3]
    assert (z[m] == MASK_ID).all()
    assert (z[~m] == x[~m]).all()


# -- SUBS ------------------------------------------------------------------------------


def test_zero_mask_logit_excludes_the_mask_token():
    logits = torch.randn(2, 4, 4, 4, 12)
    logp = zero_mask_logit(logits)
    assert torch.isneginf(logp[..., MASK_ID]).all()
    assert torch.allclose(logp.exp().sum(-1), torch.ones(2, 4, 4, 4), atol=1e-5)


def test_carry_over_forces_revealed_tokens():
    logits = torch.randn(1, 2, 2, 2, 12)
    z = torch.full((1, 2, 2, 2), 5)
    z[0, 0, 0, 0] = MASK_ID
    logp = carry_over(zero_mask_logit(logits), z)
    assert logp[0, 1, 1, 1, 5].item() == pytest.approx(0.0)  # log 1
    assert logp[0, 0, 0, 0, 5].item() < 0.0  # still a distribution


# -- loss ------------------------------------------------------------------------------


def test_loss_is_finite_and_flows(model, vocab, encoder):
    x = torch.randint(N_SPECIAL - 1, vocab.size, (2, 8, 8, 8))
    ctx, mask = encoder(["a house", "a tower"])
    out = diffusion_loss(model, x, ctx=ctx, ctx_mask=mask)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    gn = sum(
        float((p.grad**2).sum()) for p in model.parameters() if p.grad is not None
    ) ** 0.5
    assert gn > 0
    model.zero_grad()


def test_mask_tokens_in_targets_do_not_poison_the_loss(model, vocab):
    """A single leaked control token would otherwise make the loss inf forever."""
    x = torch.randint(N_SPECIAL - 1, vocab.size, (1, 8, 8, 8))
    x[0, 0, 0, 0] = MASK_ID
    out = diffusion_loss(model, x, t=torch.tensor([0.9]))
    assert torch.isfinite(out["loss"])
    assert out["invalid_targets"] > 0


def test_air_weighting_reduces_the_loss_contribution_of_air(model, vocab):
    x = torch.full((2, 8, 8, 8), AIR_ID)
    x[:, :2] = 17
    t = torch.tensor([0.7, 0.7])
    torch.manual_seed(0)
    full = diffusion_loss(model, x, t=t, cfg=MaskedDiffusionConfig(air_loss_weight=1.0))
    torch.manual_seed(0)
    down = diffusion_loss(model, x, t=t, cfg=MaskedDiffusionConfig(air_loss_weight=0.1))
    assert float(down["loss"].detach()) < float(full["loss"].detach())
    assert float(down["nelbo"]) == pytest.approx(float(full["nelbo"]), rel=1e-4), (
        "nelbo must stay the unreweighted bound so runs remain comparable"
    )


# -- samplers --------------------------------------------------------------------------


def test_halton_order_is_a_permutation():
    order = halton_order((8, 8, 8))
    assert sorted(order.tolist()) == list(range(512))


@pytest.mark.parametrize("strategy", ["halton", "confidence", "ancestral"])
@pytest.mark.parametrize("guidance", [1.0, 3.0])
def test_samplers_produce_valid_tokens(model, vocab, encoder, strategy, guidance):
    ctx, mask = encoder(["a small stone tower"])
    z = sample(
        model, shape=(8, 8, 8), batch=1, ctx=ctx, ctx_mask=mask,
        n_steps=4, guidance=guidance, strategy=strategy,
    )
    assert z.shape == (1, 8, 8, 8)
    assert (z != MASK_ID).all(), "sampling must resolve every cell"
    assert (z >= 0).all() and (z < vocab.size).all()


def test_guidance_does_not_produce_nan(model, vocab, encoder):
    """Regression: mixing fully-SUBS log-probs gives -inf + inf = NaN.

    The symptom is silent -- every sampled build collapses to one repeated
    token instead of raising.
    """
    ctx, mask = encoder(["a house"])
    z = sample(
        model, shape=(8, 8, 8), batch=2, ctx=ctx.expand(2, -1, -1),
        ctx_mask=mask.expand(2, -1), n_steps=4, guidance=4.0, strategy="ancestral",
    )
    assert len(z.unique()) > 1, "guidance collapsed the sample to a single token"


def test_remasking_sampler_runs(model, vocab, encoder):
    ctx, mask = encoder(["a house"])
    z = sample(
        model, shape=(8, 8, 8), batch=1, ctx=ctx, ctx_mask=mask,
        n_steps=4, strategy="ancestral", remask=0.1,
    )
    assert (z != MASK_ID).all()


def test_inpainting_preserves_the_known_region(model, vocab, encoder):
    known = torch.full((1, 8, 8, 8), 20, dtype=torch.long)
    known_mask = torch.zeros_like(known, dtype=torch.bool)
    known_mask[:, :4] = True
    ctx, mask = encoder(["a house"])
    z = inpaint(model, known, known_mask, ctx=ctx, ctx_mask=mask, n_steps=4)
    assert (z[:, :4] == 20).all(), "frozen cells must survive sampling untouched"
    assert (z != MASK_ID).all()


def test_bbox_conditioning_is_accepted_by_the_sampler(model, vocab, encoder):
    ctx, mask = encoder(["a tall tower"])
    z = sample(
        model, shape=(8, 8, 8), batch=1, ctx=ctx, ctx_mask=mask, n_steps=3,
        bbox=torch.tensor([[8.0, 4.0, 4.0]]), solid_frac=torch.tensor([0.3]),
    )
    assert z.shape == (1, 8, 8, 8)


# -- text encoder ----------------------------------------------------------------------


def test_hashing_encoder_is_deterministic_across_calls(encoder):
    a, _ = encoder(["a spruce cabin"])
    b, _ = encoder(["a spruce cabin"])
    assert torch.allclose(a, b)


def test_hashing_encoder_distinguishes_prompts(encoder):
    a, _ = encoder(["a spruce cabin"])
    b, _ = encoder(["a stone tower"])
    assert not torch.allclose(a, b)


def test_empty_prompt_does_not_produce_nan(encoder):
    states, mask = encoder([""])
    assert torch.isfinite(states).all()
    assert mask.any(), "a fully masked row would make attention produce NaN"


def test_padding_mask_marks_only_real_tokens(encoder):
    _, mask = encoder(["one two three four", "one"])
    assert mask[0].sum() > mask[1].sum()


