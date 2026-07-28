"""The training loop.

Deliberately a single readable file rather than a framework.  A masked-diffusion
run has exactly four moving parts -- sample a batch, encode the caption, compute
the weighted masked cross-entropy, step the optimiser -- and burying those in a
Trainer hierarchy makes the one thing you actually need to debug (why is the
loss not going down) harder to see.

What is here because it is load-bearing, not decorative:

* **EMA weights.**  Diffusion samples come from the EMA copy; the live weights
  produce visibly worse builds.
* **Periodic sampling during training.**  Loss curves are a poor proxy for
  sample quality on this task -- a model that has learned "mostly air" has a
  fine loss.  The eval hook generates real builds and scores their structural
  validity, which catches that failure in the first thousand steps.
* **Text embedding cache.**  A frozen encoder recomputes identical states every
  epoch; caching makes it a dict lookup.
* **Resumability.**  Checkpoints carry model, EMA, optimiser, scaler and step,
  so a preempted run continues exactly.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..blocks.vocab import BlockVocab
from ..data.dataset import CanvasSpec, ShapeBatchSampler, collate
from ..models.diffusion import MaskedDiffusionConfig, diffusion_loss
from ..models.text import TextEmbeddingCache
from .ema import ModelEMA
from .schedule import lr_at

__all__ = ["TrainConfig", "Trainer"]


@dataclass
class TrainConfig:
    steps: int = 100_000
    batch_size: int = 32
    grad_accum: int = 1
    lr: float = 3e-4
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    warmup_steps: int = 1000
    schedule: str = "wsd"
    decay_frac: float = 0.2
    grad_clip: float = 1.0
    ema_decay: float = 0.9999

    precision: str = "bf16"  # bf16 | fp16 | fp32
    compile: bool = False
    #: Canvas shapes vary batch to batch, so a compiled graph would recompile
    #: constantly.  ``dynamic=True`` is not optional here.
    compile_dynamic: bool = True

    num_workers: int = 2
    log_every: int = 50
    eval_every: int = 2000
    sample_every: int = 5000
    ckpt_every: int = 5000
    seed: int = 0
    out_dir: str = "runs/default"
    max_hours: float | None = None
    #: How many times to advance a MixtureDataset's curriculum weights over the
    #: run. Each update re-resolves the mixture and rebuilds the loader.
    curriculum_updates: int = 20

    diffusion: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d


class Trainer:
    """Trains a :class:`~text2mc.models.dit3d.VoxelDiT` with masked diffusion."""

    def __init__(
        self,
        model: nn.Module,
        text_encoder: nn.Module,
        train_dataset,
        vocab: BlockVocab,
        cfg: TrainConfig,
        *,
        canvas: CanvasSpec | None = None,
        val_dataset=None,
        device: str | torch.device | None = None,
        eval_hook: Callable[[Trainer, int], dict] | None = None,
    ) -> None:
        self.cfg = cfg
        self.vocab = vocab
        self.canvas = canvas or CanvasSpec()
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        torch.manual_seed(cfg.seed)

        self.model = model.to(self.device)
        self.text_encoder = text_encoder.to(self.device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.eval_hook = eval_hook
        self.diff_cfg = MaskedDiffusionConfig(**cfg.diffusion)

        # A frozen encoder gets its outputs cached; a trainable one must not be.
        self.text_trainable = any(p.requires_grad for p in text_encoder.parameters())
        self.text_cache = None if self.text_trainable else TextEmbeddingCache(self.text_encoder)

        params = list(self.model.parameters())
        if self.text_trainable:
            params += [p for p in self.text_encoder.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(
            params, lr=cfg.lr, betas=tuple(cfg.betas), weight_decay=cfg.weight_decay
        )
        self.ema = ModelEMA(self.model, cfg.ema_decay)

        self.amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.precision)
        self.use_amp = self.amp_dtype is not None and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.use_amp and cfg.precision == "fp16"
        )

        if cfg.compile and hasattr(torch, "compile"):
            self.model = torch.compile(self.model, dynamic=cfg.compile_dynamic)

        self.out_dir = Path(cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "train_config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        self.vocab.save(self.out_dir / "vocab.json")
        self.log_path = self.out_dir / "log.jsonl"
        self.step = 0
        self._t0 = time.time()

    # -- data --------------------------------------------------------------------------

    def make_loader(self, dataset, *, shuffle: bool = True, batch_size: int | None = None):
        bs = batch_size or self.cfg.batch_size
        extents = getattr(dataset, "extents", None)
        canvas = self.canvas
        if extents is not None and len(extents):
            sampler = ShapeBatchSampler(
                extents, bs, granularity=canvas.granularity,
                shuffle=shuffle, seed=self.cfg.seed, drop_last=True,
            )
            return DataLoader(
                dataset, batch_sampler=sampler, num_workers=self.cfg.num_workers,
                collate_fn=lambda b: collate(b, canvas),
                persistent_workers=self.cfg.num_workers > 0,
            )
        return DataLoader(
            dataset, batch_size=bs, shuffle=shuffle, drop_last=True,
            num_workers=self.cfg.num_workers,
            collate_fn=lambda b: collate(b, canvas),
            persistent_workers=self.cfg.num_workers > 0,
        )

    def encode_text(self, captions: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.text_cache is not None:
            ctx, mask = self.text_cache.encode(captions)
            return ctx.to(self.device), mask.to(self.device)
        return self.text_encoder(captions)

    # -- one step ----------------------------------------------------------------------

    def _forward_batch(self, batch: dict) -> dict[str, torch.Tensor]:
        tokens = batch["tokens"].to(self.device, non_blocking=True)
        bbox = batch["bbox"].to(self.device, non_blocking=True)
        solid = batch["solid_frac"].to(self.device, non_blocking=True)
        ctx, ctx_mask = self.encode_text(batch["caption"])
        return diffusion_loss(
            self.model, tokens, ctx=ctx, ctx_mask=ctx_mask,
            bbox=bbox, solid_frac=solid, cfg=self.diff_cfg,
        )

    def train_step(self, batches: list[dict]) -> dict[str, float]:
        self.model.train()
        cfg = self.cfg
        lr = cfg.lr * lr_at(
            self.step, total_steps=cfg.steps, warmup_steps=cfg.warmup_steps,
            schedule=cfg.schedule, decay_frac=cfg.decay_frac,
        )
        for g in self.opt.param_groups:
            g["lr"] = lr

        self.opt.zero_grad(set_to_none=True)
        agg: dict[str, float] = {}
        for batch in batches:
            ctx_mgr = (
                torch.autocast(self.device.type, dtype=self.amp_dtype)
                if self.use_amp
                else _nullcontext()
            )
            with ctx_mgr:
                out = self._forward_batch(batch)
                loss = out["loss"] / len(batches)
            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            for k, v in out.items():
                agg[k] = agg.get(k, 0.0) + float(v.detach()) / len(batches)

        if self.scaler.is_enabled():
            self.scaler.unscale_(self.opt)
        gnorm = torch.nn.utils.clip_grad_norm_(
            [p for group in self.opt.param_groups for p in group["params"]], cfg.grad_clip
        )
        if self.scaler.is_enabled():
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            self.opt.step()
        self.ema.update(self.model)

        agg["lr"] = lr
        agg["grad_norm"] = float(gnorm)
        return agg

    # -- loop --------------------------------------------------------------------------

    def fit(self) -> dict[str, Any]:
        cfg = self.cfg
        loader = self.make_loader(self.train_dataset)
        it = iter(loader)
        history: list[dict] = []
        running: dict[str, float] = {}
        n_running = 0

        # A MixtureDataset needs to be told how far through training it is, or
        # the curriculum never moves off its initial weights and stage-2
        # fine-tuning trains on the same mixture it started with. Re-resolving
        # the mixture changes which item each index maps to, so the loader (and
        # with it the shape sampler) has to be rebuilt.
        mixture = self.train_dataset if hasattr(self.train_dataset, "set_progress") else None
        next_curriculum = cfg.steps / max(1, cfg.curriculum_updates) if mixture else float("inf")

        while self.step < cfg.steps:
            if mixture is not None and self.step >= next_curriculum:
                mixture.set_progress(self.step / cfg.steps)
                loader = self.make_loader(self.train_dataset)
                it = iter(loader)
                next_curriculum += cfg.steps / max(1, cfg.curriculum_updates)
                self._log({
                    "step": self.step,
                    "event": "curriculum",
                    "weights": [round(float(w), 4) for w in mixture.weights],
                })

            batches = []
            for _ in range(cfg.grad_accum):
                try:
                    batches.append(next(it))
                except StopIteration:
                    it = iter(loader)
                    batches.append(next(it))

            stats = self.train_step(batches)
            self.step += 1
            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v
            n_running += 1

            if self.step % cfg.log_every == 0:
                row = {k: round(v / n_running, 5) for k, v in running.items()}
                row.update(
                    step=self.step,
                    elapsed=round(time.time() - self._t0, 1),
                    canvas=list(batches[-1]["canvas"]),
                )
                self._log(row)
                history.append(row)
                running, n_running = {}, 0

            if cfg.eval_every and self.step % cfg.eval_every == 0 and self.val_dataset is not None:
                self._log({"step": self.step, **self.evaluate()})

            if cfg.sample_every and self.step % cfg.sample_every == 0 and self.eval_hook:
                self._log({"step": self.step, **self.eval_hook(self, self.step)})

            if cfg.ckpt_every and self.step % cfg.ckpt_every == 0:
                self.save_checkpoint(self.out_dir / f"ckpt_{self.step:07d}.pt")

            if cfg.max_hours and (time.time() - self._t0) / 3600 > cfg.max_hours:
                self._log({"step": self.step, "event": "time_budget_reached"})
                break

        self.save_checkpoint(self.out_dir / "ckpt_final.pt")
        return {"steps": self.step, "history": history}

    # -- evaluation --------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self, max_batches: int = 20) -> dict[str, float]:
        """Held-out NELBO and accuracy, computed from the EMA weights."""
        if self.val_dataset is None:
            return {}
        model = self.ema.module
        was = model.training
        model.eval()
        loader = self.make_loader(self.val_dataset, shuffle=False)
        totals: dict[str, float] = {}
        n = 0
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            tokens = batch["tokens"].to(self.device)
            ctx, ctx_mask = self.encode_text(batch["caption"])
            out = diffusion_loss(
                model, tokens, ctx=ctx, ctx_mask=ctx_mask,
                bbox=batch["bbox"].to(self.device),
                solid_frac=batch["solid_frac"].to(self.device),
                cfg=self.diff_cfg,
            )
            for k, v in out.items():
                totals[k] = totals.get(k, 0.0) + float(v)
            n += 1
        model.train(was)
        if not n:
            return {}
        res = {f"val_{k}": round(v / n, 5) for k, v in totals.items()}
        res["val_ppl"] = round(math.exp(min(20.0, res.get("val_nelbo", 0.0))), 3)
        return res

    # -- persistence -------------------------------------------------------------------

    def save_checkpoint(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = getattr(self.model, "_orig_mod", self.model)
        payload = {
            "step": self.step,
            "model": raw.state_dict(),
            "ema": self.ema.state_dict(),
            "opt": self.opt.state_dict(),
            "scaler": self.scaler.state_dict(),
            "train_config": self.cfg.to_dict(),
            "model_config": getattr(raw, "cfg", None).to_dict()
            if hasattr(getattr(raw, "cfg", None), "to_dict")
            else None,
            "vocab": self.vocab.states,
            "canvas": list(self.canvas.shape),
        }
        # Always carry the text encoder: a checkpoint that cannot reproduce its
        # own conditioning is not a checkpoint.
        payload["text_encoder"] = self.text_encoder.state_dict()
        payload["text_encoder_config"] = getattr(self, "text_encoder_config", {})
        torch.save(payload, path)
        return path

    def load_checkpoint(self, path: str | Path, *, weights_only_model: bool = False) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        raw = getattr(self.model, "_orig_mod", self.model)
        raw.load_state_dict(state["model"])
        self.ema.load_state_dict(state["ema"])
        if not weights_only_model:
            self.opt.load_state_dict(state["opt"])
            self.scaler.load_state_dict(state.get("scaler", {}))
            self.step = int(state.get("step", 0))
        if "text_encoder" in state:
            self.text_encoder.load_state_dict(state["text_encoder"])

    def _log(self, row: dict) -> None:
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        parts = [
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in row.items()
            if k not in ("canvas",)
        ]
        print("  ".join(parts), flush=True)


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
