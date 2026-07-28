# text2mc

Text-conditioned generation of Minecraft structures in **native block space**.
A prompt goes in; a placeable `.schem` / `.litematic` / `.nbt` comes out.

```
"a small spruce cottage with a gable roof and a chimney"
                    ↓
        [ text encoder ] → [ 3D diffusion transformer ]
                    ↓
    32×32×32 grid of block-state tokens, denoised in 64 steps
                    ↓
   derived block states recomputed → cottage.schem → //paste
```

This is a **research scaffold, not a trained model**. Everything needed to train,
sample, export and evaluate is implemented and tested; the weights are yours to make.
[`ARCHITECTURE.md`](ARCHITECTURE.md) is the design record — what was chosen, what was
rejected, and the numbers behind each call.

---

## Why this exists

Two bodies of work exist and they do not overlap. One has **learned priors over block
space but no text** (Scaffold Diffusion, Dream-Cubed, World-GAN). The other has **text
control but no learned prior** — DreamCraft, T2BM, MC-Bench, and every commercial
"AI Minecraft builder", all of which have an LLM compose primitives.

The gap is the intersection: an amortised, text-conditioned generative model that has
actually learned what Minecraft builds look like.

It is open for a precise reason. A large paired corpus *does* exist — the PlanetMinecraft
index holds ~36.2k builds, ~33.9k with free-text descriptions averaging 74 words. It is
not missing; it is **unusable** — the terms prohibit scraping, the builds stay copyright
their authors, the index carries no licence, and not one record even links to a file
(they are all HTML landing pages). The blocker is not capability or compute but
**lawfully usable captions**, so the data plan here is as much of the design as the
model is.

---

## Quick start

```bash
pip install -e ".[torch,dev]"

# Export procedurally generated builds -- no model, no training, no downloads.
text2mc demo -n 8 --out outputs/demo --format all

# Train the tiny end-to-end config (CPU, a few minutes).
text2mc train --config configs/train/tiny.yaml

# Sample from a checkpoint.
text2mc sample --ckpt runs/tiny/ckpt_final.pt \
    -p "a small oak house with a gable roof" -p "a tall stone tower" \
    --steps 64 --guidance 3.0 --out outputs

# Score a checkpoint.
text2mc eval --ckpt runs/tiny/ckpt_final.pt -n 64

# Pull in Mojang's own 1,259 structures as a real fine-tuning corpus.
python scripts/fetch_vanilla_structures.py --out data/vanilla

# Bring your own archive (licensing is your responsibility).
python scripts/ingest_corpus.py --src ~/my_schematics --out data/mine --render

# Ablate the recipe's biggest open question -- how hard to down-weight air.
python scripts/ablate_air_weight.py --weights 1.0 0.3 0.1 --steps 900
```

The whole pipeline runs offline. The default text encoder hashes words into a small
trainable transformer, so nothing is downloaded; swap it for a frozen T5 by changing
`text_encoder.kind` to `hf`.

---

## What is in here

| | |
|---|---|
| `blocks/registry.py` | Collapses Minecraft's **34,347 block states → 5,317** learnable `(type, orientation)` pairs by dropping what the game recomputes |
| `blocks/vocab.py` | Token vocabulary, factorised embeddings, and rotation/mirror **permutation tables** |
| `blocks/fixup.py` | Regenerates the dropped states (fence joins, stair corners, `snowy`, gravity) |
| `io/` | `.schem` v2/v3, `.litematic`, vanilla `.nbt` — read *and* write, all round-trip tested |
| `data/procedural.py` | 17-family × 21-material build grammar: `(structure, caption, attributes)` at ~700/s |
| `data/dataset.py` | Shape-bucketed datasets, augmentation, curriculum mixtures |
| `models/dit3d.py` | 3D diffusion transformer: patchified, 3D RoPE, cross-attention + adaLN-single |
| `models/diffusion.py` | MDLM masked diffusion, three samplers, CFG, inpainting |
| `train/` | Trainer, EMA, WSD schedule |
| `eval/` | Structural, distributional and **programmatic prompt-following** metrics |
| `docs/RESEARCH_BRIEF.md` | The verified landscape survey behind every decision here |

---

## Three decisions worth knowing about

**1. Model the blocks a human chose; regenerate the rest.**
Minecraft recomputes fence connections, stair corners, `waterlogged` and `snowy` the
moment a block is placed. Asking a generative model to predict them wastes capacity on
noise. Dropping them takes 34,347 states to 5,317 `(type, orientation)` pairs;
`blocks/fixup.py` puts them back in ~0.1 s per 64³ volume. This is the difference
between a build that looks like Minecraft and one where every fence post is a lonely
stump.

**2. Size the canvas to the build, not to the largest build.**
Cropped builds are ~74% air inside their own bounding box, but padding everything to one
32³ canvas pushes that to **0.970** — and an objective that spends 97% of its gradient
predicting emptiness learns emptiness. Sorting batches by *shape* (not volume — a
40×4×8 bridge and a 12×12×12 cottage have similar volumes and pad terribly together)
brings it to **0.866** and cuts tokens per step by **4.6×**.

**3. Measure prompt-following programmatically.**
The procedural grammar knows the attributes that produced each build *and* which of them
the caption mentioned, so adherence is checked exactly — did asking for spruce produce
spruce; does the extent match the size word; are the named features present. Only
mentioned attributes are scored, so the model is never penalised for something the
prompt left free. Ground-truth ceiling: **0.981**. CLIP-score is the wrong instrument
here; its effective context is under 20 tokens and it is near-blind to exactly the
material and part-level distinctions build prompts are made of.

---

## Data

This repository **ships no scraped data and provides no scraper.** The only large corpus
with real captions is Planet Minecraft (36,290 builds, 34,018 descriptions), and its
terms of use prohibit scraping while the builds stay copyright of their creators.

What you can use today:

| Source | Size | Status |
|---|---|---|
| **Procedural grammar** | unlimited | implemented, ~700 samples/s |
| **Vanilla structures** | 1,259 builds | implemented — `scripts/fetch_vanilla_structures.py` |
| IGLU (MIT) | 8,136 pairs | plugs into `SchematicDataset` |
| CraftAssist / 3D-Craft (one artifact) | 1,432 after filtering | **CC-BY-NC 4.0** (declared on the code; inferred for the data) |
| Your own archive | — | point `SchematicDataset` at any directory + `captions.jsonl` |

The vanilla extractor handles a detail that matters: **1,273 of the 1,491 files contain
`minecraft:jigsaw`** worldgen scaffolding, which is invisible in-game and would teach the
model to emit worldgen markers.

---

## Status

**Implemented and tested**: block canonicalisation and vocabulary; all three schematic
formats; the fixup pass; procedural generation; shape-bucketed data pipeline;
`VoxelDiT`; MDLM loss with SUBS; Halton / confidence / ancestral samplers with CFG;
inpainting; EMA; trainer; metrics; CLI; the vanilla-corpus extractor.

**Designed, not implemented**: the coarse→fine cascade for 64³; Objaverse→voxel transfer
data; VLM captioning; human-eval harness; LLM→DSL baseline.

**Measured** (`ARCHITECTURE.md` §8): the tiny CPU config trains — `val_loss` 0.956 →
0.781 and `val_solid_acc` 0.000 → 0.050 over 900 steps, with sampled builds going from
64 disconnected components to 26. The same run reproduced the air-dominance failure
mode within 300 steps (`val_acc` pinned at the air fraction, `val_solid_acc` at exactly
zero), which is what the sampling eval hook exists to catch.

**Not claimed**: that a trained checkpoint produces good builds. That was a
0.4M-parameter smoke test, not evidence about the 187M reference config — which is
about 1.7 days on 8×H100. See §7 of `ARCHITECTURE.md` for the ten things most likely to
go wrong, each with the signal that will tell you first.

```bash
pytest -q                      # full suite
pytest -q -m "not slow"        # fast subset
```

---

## Licence

MIT. Minecraft is a trademark of Mojang Studios; this project is unaffiliated. Block
registry data is derived from the vanilla data pack via
[misode/mcmeta](https://github.com/misode/mcmeta).
