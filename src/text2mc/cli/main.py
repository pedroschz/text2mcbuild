"""``text2mc`` command line.

    text2mc vocab   --out assets/vocab.json          # build the block vocabulary
    text2mc train   --config configs/train/tiny.yaml # train a model
    text2mc sample  --ckpt runs/x/ckpt_final.pt -p "a small oak cottage"
    text2mc eval    --ckpt runs/x/ckpt_final.pt      # full metric report
    text2mc inspect data/vanilla/structures/x.nbt    # summarise a schematic
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml


def _load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    base = cfg.pop("_base_", None)
    if base:
        parent = _load_config(Path(path).parent / base)
        cfg = _deep_merge(parent, cfg)
    return cfg


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


# --------------------------------------------------------------------------------------
# Model assembly (shared by train / sample / eval)
# --------------------------------------------------------------------------------------


def build_model(cfg: dict, vocab):
    import torch

    from ..models.dit3d import VoxelDiT, VoxelDiTConfig
    from ..models.text import TextEncoderConfig, build_text_encoder

    mcfg = dict(cfg.get("model", {}))
    tcfg = TextEncoderConfig(**cfg.get("text_encoder", {}))
    mcfg.update(
        vocab_size=vocab.size, n_types=vocab.n_types,
        n_orients=vocab.n_orients, d_ctx=tcfg.d_ctx,
    )
    if "grid" in mcfg:
        mcfg["grid"] = tuple(mcfg["grid"])
    model = VoxelDiT(
        VoxelDiTConfig(**mcfg),
        type_of_token=torch.from_numpy(vocab.type_ids),
        orient_of_token=torch.from_numpy(vocab.orient_ids),
    )
    return model, build_text_encoder(tcfg)


def load_checkpoint(path: str | Path, device="cpu"):
    """Rebuild model, text encoder and vocabulary from a training checkpoint."""
    import torch

    from ..blocks.vocab import BlockVocab
    from ..models.dit3d import VoxelDiT, VoxelDiTConfig
    from ..models.text import TextEncoderConfig, build_text_encoder

    state = torch.load(path, map_location=device, weights_only=False)
    vocab = BlockVocab(list(state["vocab"]))
    mcfg = VoxelDiTConfig.from_dict(state["model_config"])
    model = VoxelDiT(
        mcfg,
        type_of_token=torch.from_numpy(vocab.type_ids),
        orient_of_token=torch.from_numpy(vocab.orient_ids),
    )
    ema = state.get("ema", {}).get("shadow")
    model.load_state_dict(ema if ema else state["model"])
    model.to(device).eval()

    tcfg = TextEncoderConfig(**state.get("text_encoder_config", {"d_ctx": mcfg.d_ctx}))
    enc = build_text_encoder(tcfg)
    if "text_encoder" in state:
        enc.load_state_dict(state["text_encoder"])
    enc.to(device).eval()
    return model, enc, vocab, state


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------


def cmd_vocab(args) -> int:
    from collections import Counter

    from ..data.dataset import SchematicDataset, build_vocab_from_procedural

    extra: Counter = Counter()
    if args.corpus:
        from ..blocks.vocab import BlockVocab

        ds = SchematicDataset(args.corpus, BlockVocab.full(), require_caption=False)
        print(f"counting blocks over {len(ds)} real structures ...")
        extra = ds.block_counts()
    vocab = build_vocab_from_procedural(
        args.samples, max_size=args.max_size, min_count=args.min_count, extra_counts=extra
    )
    vocab.save(args.out)
    print(f"{vocab}\nwrote {args.out}")
    return 0


def cmd_train(args) -> int:
    import torch

    from ..blocks.vocab import BlockVocab
    from ..data.dataset import (
        CanvasSpec,
        MixtureDataset,
        ProceduralDataset,
        SchematicDataset,
    )
    from ..train.trainer import TrainConfig, Trainer

    cfg = _load_config(args.config)
    if args.out:
        cfg.setdefault("train", {})["out_dir"] = args.out
    if args.steps:
        cfg.setdefault("train", {})["steps"] = args.steps

    dcfg = cfg.get("data", {})
    canvas = CanvasSpec(
        shape=tuple(dcfg.get("canvas", [32, 32, 32])),
        granularity=dcfg.get("granularity", 2),
    )

    vocab_path = dcfg.get("vocab")
    if vocab_path and Path(vocab_path).exists():
        vocab = BlockVocab.load(vocab_path)
    else:
        from ..data.dataset import build_vocab_from_procedural

        print("building vocabulary from the procedural grammar ...")
        vocab = build_vocab_from_procedural(2000, max_size=dcfg.get("vocab_size", 2048))
        if vocab_path:
            vocab.save(vocab_path)
    print(f"vocabulary: {vocab}")

    train_sets, weights, final_weights = [], [], []
    proc = ProceduralDataset(
        vocab, canvas,
        length=dcfg.get("procedural_length", 100_000),
        seed=cfg.get("train", {}).get("seed", 0),
        augment=dcfg.get("augment", True),
        bbox_dropout=dcfg.get("bbox_dropout", 0.5),
        size_cache=dcfg.get("size_cache"),
    )
    train_sets.append(proc)
    weights.append(dcfg.get("procedural_weight", 1.0))
    final_weights.append(dcfg.get("procedural_weight_final", 1.0))

    real_root = dcfg.get("real_corpus")
    if real_root and Path(real_root).exists():
        real = SchematicDataset(
            real_root, vocab, canvas,
            augment=dcfg.get("augment", True),
            bbox_dropout=dcfg.get("bbox_dropout", 0.5),
        )
        print(f"real corpus: {len(real)} structures from {real_root}")
        train_sets.append(real)
        weights.append(dcfg.get("real_weight", 0.0))
        final_weights.append(dcfg.get("real_weight_final", 1.0))

    train_ds = (
        train_sets[0]
        if len(train_sets) == 1
        else MixtureDataset(
            train_sets, weights, final_weights=final_weights,
            length=dcfg.get("procedural_length", 100_000),
        )
    )
    val_ds = ProceduralDataset(
        vocab, canvas, length=dcfg.get("val_length", 512), seed=99_991,
        augment=False, bbox_dropout=0.0,
    )

    model, enc = build_model(cfg, vocab)
    n_params = sum(p.numel() for p in model.parameters())
    n_text = sum(p.numel() for p in enc.parameters())
    print(f"model: {n_params/1e6:.1f}M params | text encoder: {n_text/1e6:.1f}M")

    tc = TrainConfig(**cfg.get("train", {}))
    trainer = Trainer(
        model, enc, train_ds, vocab, tc, canvas=canvas, val_dataset=val_ds,
        eval_hook=_make_eval_hook(cfg),
    )
    # The sampler must be able to rebuild an identical text encoder, so the
    # encoder config travels inside the checkpoint alongside the weights.
    trainer.text_encoder_config = dict(cfg.get("text_encoder", {}))
    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"resumed from {args.resume} at step {trainer.step}")

    torch.set_float32_matmul_precision("high")
    result = trainer.fit()
    print(f"done: {result['steps']} steps -> {tc.out_dir}")
    return 0


def _make_eval_hook(cfg: dict):
    """Sample a few builds mid-training and score them structurally.

    Loss is a weak proxy on this task: a model that has learned "mostly air"
    has a fine NELBO.  Sampling a handful of builds every few thousand steps and
    checking that they are connected, enclosed and non-degenerate catches that
    within the first few thousand steps.
    """
    prompts = cfg.get("eval", {}).get(
        "prompts",
        ["a small oak house with a gable roof", "a tall stone tower",
         "a large sandstone pyramid", "a wooden bridge"],
    )
    steps = cfg.get("eval", {}).get("sample_steps", 32)
    guidance = cfg.get("eval", {}).get("guidance", 3.0)

    def hook(trainer, step: int) -> dict:
        from ..eval.metrics import aggregate
        from ..models.diffusion import sample as sample_fn
        from ..structure import Structure

        ctx, mask = trainer.encode_text(prompts)
        shape = trainer.canvas.round_up(16, 16, 16)
        tokens = sample_fn(
            trainer.ema.module, shape=shape, batch=len(prompts), ctx=ctx, ctx_mask=mask,
            n_steps=steps, guidance=guidance, device=trainer.device,
        )
        sts = [Structure.from_tokens(t.cpu().numpy(), trainer.vocab) for t in tokens]
        out = aggregate(sts)
        return {f"sample_{k}": v for k, v in out.items()}

    return hook


def cmd_sample(args) -> int:
    import torch

    from ..blocks.fixup import fix_derived_states, settle_gravity_blocks
    from ..eval.metrics import structural_metrics
    from ..models.diffusion import sample as sample_fn
    from ..structure import Structure

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, enc, vocab, state = load_checkpoint(args.ckpt, device)
    prompts = args.prompt * args.n if len(args.prompt) == 1 else args.prompt
    ctx, mask = enc(prompts)

    shape = tuple(args.size) if args.size else tuple(state.get("canvas", [32, 32, 32]))
    bbox = torch.tensor([shape] * len(prompts), dtype=torch.float32, device=device) \
        if args.size else None
    if args.seed is not None:
        torch.manual_seed(args.seed)

    tokens = sample_fn(
        model, shape=shape, batch=len(prompts), ctx=ctx.to(device), ctx_mask=mask.to(device),
        bbox=bbox, n_steps=args.steps, guidance=args.guidance, strategy=args.strategy,
        remask=args.remask, device=device,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    built = []
    for i, (tok, prompt) in enumerate(zip(tokens, prompts)):
        st = Structure.from_tokens(tok.cpu().numpy(), vocab).crop_to_content()
        if not args.raw:
            st = settle_gravity_blocks(fix_derived_states(st))
        st.metadata.update(name=f"sample_{i}", caption=prompt)
        stem = out_dir / f"sample_{i:03d}"
        _write_all_formats(st, stem, args.format)
        built.append(st)
        m = structural_metrics(st)
        print(
            f"[{i}] {prompt!r} -> {st.size} {st.n_solid} blocks  "
            f"floating={m['floating_fraction']:.2f} interior={m['interior_fraction']:.3f}"
        )
    if args.render:
        from ..eval.render import contact_sheet

        sheet = out_dir / "contact_sheet.png"
        contact_sheet(built, prompts, cols=min(4, len(built))).save(sheet)
        print(f"rendered {sheet}")
    print(f"wrote {len(prompts)} builds to {out_dir}")
    return 0


def _write_all_formats(st, stem: Path, fmt: str) -> None:
    from ..io.litematic import write_litematic
    from ..io.nbt_structure import write_nbt_structure
    from ..io.schem import write_schem

    formats = ["schem", "litematic", "nbt"] if fmt == "all" else [fmt]
    for f in formats:
        if f == "schem":
            write_schem(st, stem.with_suffix(".schem"))
        elif f == "litematic":
            write_litematic(st, stem.with_suffix(".litematic"))
        elif f == "nbt":
            write_nbt_structure(st, stem.with_suffix(".nbt"))


def cmd_eval(args) -> int:
    import torch

    from ..data.procedural import BuildGenerator
    from ..eval.attributes import score_many
    from ..eval.metrics import aggregate
    from ..models.diffusion import sample as sample_fn
    from ..structure import Structure

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, enc, vocab, state = load_checkpoint(args.ckpt, device)

    gen = BuildGenerator()
    refs = [gen.generate(900_000 + i) for i in range(args.n)]
    prompts = [r.caption for r in refs]
    attrs = [r.attributes for r in refs]

    gens: list[Structure] = []
    bs = args.batch
    for i in range(0, len(prompts), bs):
        chunk = prompts[i : i + bs]
        ctx, mask = enc(chunk)
        shape = tuple(args.size) if args.size else tuple(state.get("canvas", [32, 32, 32]))
        tokens = sample_fn(
            model, shape=shape, batch=len(chunk), ctx=ctx.to(device),
            ctx_mask=mask.to(device), n_steps=args.steps, guidance=args.guidance,
            strategy=args.strategy, device=device,
        )
        gens += [Structure.from_tokens(t.cpu().numpy(), vocab) for t in tokens]
        print(f"  sampled {len(gens)}/{len(prompts)}", flush=True)

    report = {
        "checkpoint": str(args.ckpt),
        "n_prompts": len(prompts),
        "guidance": args.guidance,
        "steps": args.steps,
        "strategy": args.strategy,
        **aggregate(gens, reference=[r.structure for r in refs]),
        **score_many(gens, attrs),
    }
    ref_report = {
        f"reference_{k}": v for k, v in aggregate([r.structure for r in refs]).items()
    }
    report.update(ref_report)
    print(json.dumps(report, indent=2, default=float))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, default=float))
    return 0


def cmd_inspect(args) -> int:
    from ..blocks.fixup import floating_fraction
    from ..data.dataset import load_structure
    from ..eval.metrics import structural_metrics

    for path in args.paths:
        st = load_structure(Path(path)).normalize_palette()
        print(f"\n{path}")
        print(f"  {st!r}")
        print(f"  floating={floating_fraction(st):.4f}")
        m = structural_metrics(st)
        for k in sorted(m):
            print(f"  {k:20s} {m[k]}")
        top = sorted(st.block_counts().items(), key=lambda kv: -kv[1])[:8]
        print("  top blocks: " + ", ".join(f"{k.split(':')[-1]}={v}" for k, v in top))
    return 0


def cmd_demo(args) -> int:
    """Generate procedural builds and export them -- no model required."""
    from ..blocks.fixup import fix_derived_states
    from ..data.procedural import BuildGenerator

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = BuildGenerator()
    built, captions = [], []
    for i in range(args.n):
        s = gen.generate(args.seed + i)
        st = fix_derived_states(s.structure)
        _write_all_formats(st, out / f"demo_{i:03d}", args.format)
        built.append(st)
        captions.append(s.caption)
        print(f"[{i}] {st.size} {st.n_solid:5d} blocks  {s.caption}")
    if args.render:
        from ..eval.render import contact_sheet

        sheet = out / "contact_sheet.png"
        contact_sheet(built, captions, cols=min(4, len(built))).save(sheet)
        print(f"rendered {sheet}")
    print(f"wrote {args.n} builds to {out}")
    return 0


# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="text2mc", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("vocab", help="build a block vocabulary")
    p.add_argument("--out", default="assets/vocab.json")
    p.add_argument("--samples", type=int, default=4000)
    p.add_argument("--max-size", type=int, default=2048)
    p.add_argument("--min-count", type=int, default=4)
    p.add_argument("--corpus", default=None, help="also count blocks in this schematic dir")
    p.set_defaults(fn=cmd_vocab)

    p = sub.add_parser("train", help="train a model")
    p.add_argument("--config", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--resume", default=None)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("sample", help="generate builds from prompts")
    p.add_argument("--ckpt", required=True)
    p.add_argument("-p", "--prompt", action="append", required=True)
    p.add_argument("-n", type=int, default=1, help="samples per prompt (single prompt only)")
    p.add_argument("--out", default="outputs")
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--guidance", type=float, default=3.0)
    p.add_argument("--strategy", default="halton", choices=["halton", "confidence", "ancestral"])
    p.add_argument("--remask", type=float, default=0.0)
    p.add_argument("--size", type=int, nargs=3, default=None, metavar=("H", "L", "W"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--format", default="schem", choices=["schem", "litematic", "nbt", "all"])
    p.add_argument("--raw", action="store_true", help="skip the block-state fixup pass")
    p.add_argument("--render", action="store_true", help="also write a PNG contact sheet")
    p.add_argument("--device", default=None)
    p.set_defaults(fn=cmd_sample)

    p = sub.add_parser("eval", help="score a checkpoint on the benchmark")
    p.add_argument("--ckpt", required=True)
    p.add_argument("-n", type=int, default=64)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--guidance", type=float, default=3.0)
    p.add_argument("--strategy", default="halton")
    p.add_argument("--size", type=int, nargs=3, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("inspect", help="summarise schematic files")
    p.add_argument("paths", nargs="+")
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("demo", help="export procedural builds (no model needed)")
    p.add_argument("-n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/demo")
    p.add_argument("--format", default="schem", choices=["schem", "litematic", "nbt", "all"])
    p.add_argument("--render", action="store_true", help="also write a PNG contact sheet")
    p.set_defaults(fn=cmd_demo)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except KeyboardInterrupt:  # pragma: no cover
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
