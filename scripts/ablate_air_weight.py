#!/usr/bin/env python3
"""Ablate ``air_loss_weight`` -- the biggest un-derisked knob in the recipe.

A Minecraft canvas is 75-97% air.  The masked-diffusion ELBO weights every
masked voxel equally, so a model can reach a good loss by predicting air
everywhere and the gradient reaching the blocks that actually carry the build is
tiny.  No published work addresses this for *generative* voxel masked diffusion
(the nearest literature is 3D semantic scene completion, which is discriminative
and solves it with class-guided sampling or an occupancy-then-semantics split).

So it has to be measured.  This script trains the same tiny model with several
values of ``air_loss_weight`` from identical seeds and reports:

``val_solid_acc``
    denoising accuracy restricted to non-air targets -- the number that stays
    pinned at zero while a model is learning only emptiness.
``sample_solid_fraction`` / ``floating_fraction`` / ``n_components``
    what the sampled builds actually look like.

Down-weighting air breaks the exact likelihood bound, so ``nelbo`` is reported
unreweighted and stays comparable across arms.

Usage::

    python scripts/ablate_air_weight.py --weights 1.0 0.3 0.1 --steps 900
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from text2mc.blocks.vocab import BlockVocab  # noqa: E402
from text2mc.cli.main import _load_config, _make_eval_hook, build_model  # noqa: E402
from text2mc.data.dataset import CanvasSpec, ProceduralDataset  # noqa: E402
from text2mc.train.trainer import TrainConfig, Trainer  # noqa: E402


def run_arm(cfg: dict, weight: float, steps: int, out_dir: Path) -> dict:
    canvas = CanvasSpec(
        shape=tuple(cfg["data"].get("canvas", [16, 16, 16])),
        granularity=cfg["data"].get("granularity", 2),
    )
    vocab = BlockVocab.load(cfg["data"]["vocab"])
    seed = cfg.get("train", {}).get("seed", 0)

    train_ds = ProceduralDataset(
        vocab, canvas, length=cfg["data"].get("procedural_length", 2048),
        seed=seed, augment=True, bbox_dropout=0.5,
        size_cache=cfg["data"].get("size_cache"),
    )
    val_ds = ProceduralDataset(
        vocab, canvas, length=cfg["data"].get("val_length", 128),
        seed=99_991, augment=False, bbox_dropout=0.0,
    )

    torch.manual_seed(seed)
    model, enc = build_model(cfg, vocab)

    tcfg = dict(cfg.get("train", {}))
    tcfg.update(
        steps=steps,
        out_dir=str(out_dir),
        diffusion={**tcfg.get("diffusion", {}), "air_loss_weight": weight},
        # Keep the arms cheap and comparable: checkpoint only at the end.
        ckpt_every=steps,
        eval_every=max(1, steps // 3),
        sample_every=max(1, steps // 3),
    )
    trainer = Trainer(
        model, enc, train_ds, vocab, TrainConfig(**tcfg),
        canvas=canvas, val_dataset=val_ds, eval_hook=_make_eval_hook(cfg),
    )
    trainer.text_encoder_config = dict(cfg.get("text_encoder", {}))

    t0 = time.time()
    trainer.fit()
    final = {"air_loss_weight": weight, "steps": steps, "wall_s": round(time.time() - t0, 1)}
    final.update(trainer.evaluate())
    final.update(_make_eval_hook(cfg)(trainer, steps))
    return final


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/train/tiny.yaml")
    ap.add_argument("--weights", type=float, nargs="+", default=[1.0, 0.3, 0.1])
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--out", type=Path, default=Path("runs/ablation_air"))
    args = ap.parse_args()

    cfg = _load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for w in args.weights:
        print(f"\n{'=' * 72}\n=== air_loss_weight = {w}\n{'=' * 72}", flush=True)
        row = run_arm(cfg, w, args.steps, args.out / f"w{w}")
        rows.append(row)
        (args.out / "results.json").write_text(json.dumps(rows, indent=2))

    keys = [
        "air_loss_weight", "val_nelbo", "val_acc", "val_solid_acc",
        "sample_solid_fraction", "sample_floating_fraction",
        "sample_n_components", "sample_mean_iou",
    ]
    width = max(len(k) for k in keys) + 2
    print("\n" + "=" * 72)
    print("ABLATION: air_loss_weight".center(72))
    print("=" * 72)
    print("metric".ljust(width) + "".join(f"{r['air_loss_weight']:>12}" for r in rows))
    for k in keys[1:]:
        print(k.ljust(width) + "".join(f"{r.get(k, float('nan')):>12.4f}" for r in rows))
    print(f"\nfull results -> {args.out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
