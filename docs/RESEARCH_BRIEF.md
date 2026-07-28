# text2mcbuild — Decision-Ready Landscape Brief

**Date:** 2026-07-28  ·  **Basis:** 8 verified research reports (40 verification passes: 24 CONFIRMED, 9 UNCERTAIN, 7 REFUTED)  ·  **Repo state:** `/home/user/text2mcbuild` @ ARCHITECTURE.md rev 485 lines

> **How to read this.** Every number is tagged by provenance. **[V]** = verified against primary source (code, data file, or a measurement re-run during verification). **[M]** = measured in this repository. **[E]** = estimate/derivation, arithmetic shown. **[U]** = unverified, do not put in a paper. Section 9 lists everything the verification pass **refuted** — several of those claims are currently load-bearing in `ARCHITECTURE.md` and must be corrected before they leak into code.

---

## 1. State of the art, and the precise open gap

### 1.1 Two clusters that do not overlap

**Cluster A — learned priors over block space, no text.**

| System | Setup | Conditioning | Status |
|---|---|---|---|
| Scaffold Diffusion (NeurIPS SPIGM 2025 **workshop**) | 32³, 1,024 sparse tokens, 12-block/12-head DiT (~85–100M), MDLM-derived, 1 RTX 5090 | **unconditional** | **[V]** Trained on **1,432** samples (not 2,500). **Occupancy is handed in, not generated**: `occupancy_map = (batch != 0).long()` at train, `RealOccupancyGenerator` loading `32_real_occupancy_maps.pth` at sample time. Source comments: `# TODO: generate binary occupancy map using continuous diffusion`. Repo has exactly one branch (`minimal`); it is **not** a GitHub fork of MDLM, it is code-derived. |
| Dream-Cubed (Sakana AI + NYU, arXiv 2604.22847) | 32³ chunks, 3D DiT, MD4 discrete + DDPM continuous | **biome label** | **[V]** `--num_classes 11`, `--cond_drop_prob 0.2`, `--default_cond_scale 4.0`; `biome_labels.npy`; code search for text/prompt/CLIP/caption returns **0 hits**. **[U]** "280M params", "2M chunks", "FID 59.26 vs 59.29" are all unverified and the FID pair is probably confabulated — in-code DiT defaults (hidden 768 / depth 6 / heads 8) are ≈40M, and the paper's metric is a **render-FID**, not standard FID. Do not cite those numbers. |
| World-GAN (CoG 2021) | 3D GAN from a single example, block2vec 32-d embeddings | none | **[V]** Established dense block embeddings as the answer to vocabulary blowup. |

**Cluster B — text controllability, no learned build prior.**

| System | Representation | Reality check |
|---|---|---|
| DreamCraft (FDG 2024) | quantised NeRF + score distillation | **hours per build.** No amortized model. 3D structure is hallucinated by a 2D image prior and then quantised. |
| T2BM (IEEE CoG 2024) | LLM → JSON "interlayer" → repair pass | The **repair module is the tell**: its own metrics are "completeness" (connected/stable) and "satisfaction" (named materials present), i.e. exactly where LLM-JSON breaks. |
| MC-Bench / MineBench | LLM writes **JavaScript** (**[V]** — not Python; MC-Bench parses ```` ```javascript ```` fences, MineBench runs `vm.Script`) | MineBench's `voxel.exec` exposes exactly three primitives: `block`, `box`, `line` — added explicitly because raw per-voxel JSON blows the context window. |
| 2.5-D decomposition (arXiv 2605.07066, **preprint, submitted to NAECON 2026**) | LLM plans the 2D footprint; a deterministic executor computes every y | **[V]** 94.6% (GPT-4o-mini + pipeline) vs 90.3% (GPT-4o) vs 76.3% (best competitor), 97.6% ceiling, 160 rounds × 12 runs. **[V] Version drift:** the ablation credit dropped from 50.7pp (v3) to **28.7pp** (v4). The 76.3% competitor number is self-reported on the authors' own benchmark. |
| BlockGPT / SchematicHelper etc. | undisclosed; 30–60 s latency + vanilla-only palette ⇒ LLM wrapper + schematic writer | Zero published architecture, dataset, or eval. No moat. Table stakes they reveal: `.schem`/`.litematic`/`.nbt` export, Java+Bedrock, vanilla palette, sub-60 s. |

### 1.2 The gap, stated precisely

**Not** "no paired data exists" — that was **refuted** (§9.1). The correct statement is four-part:

1. **No amortized, text-conditioned generative model over native Minecraft block space has ever been trained.** Cluster A has priors without text; Cluster B has text without priors. Nobody occupies the intersection.
2. **The blocker is licence + captioning, not structure count.** Planet Minecraft's index holds **36,160** records anchored on `/download/schematic/`, **33,889** with descriptions averaging **74.3 words** **[V]** — genuine caption↔structure pairs at 10⁴ scale. But **zero** of them are directly downloadable (every `downloadLink` is an HTML landing page on `www.planetminecraft.com`, **[V]** refuting the widely-repeated "static.planetminecraft.com direct file" claim), PMC creators retain copyright, and no site can grant redistribution rights it does not hold. Everything licence-clean is either tiny (**1,259** usable vanilla structures **[M]**; 1,432–2,586 3D-Craft houses, CC-BY-NC) or toy (IGLU: 8,136 MIT-licensed pairs on an **11×9×11 grid with 6 colours**).
3. **Occupancy generation is the unsolved half.** The closest prior art explicitly does not do it (Scaffold Diffusion's TODO). A model that generates the silhouette *and* the block identities jointly, conditioned on text, is the contribution.
4. **A second, cheaper, entirely unclaimed contribution:** *nobody has ever benchmarked a learned voxel model against an LLM-code baseline on the same prompts.* **[V]** MC-Bench and MineBench rank LLMs only against other LLMs; MineBench's own README says "No vision model or diffusion". Scaffold Diffusion's baselines are all learned. The claim "code beats learned voxel models on human preference" is **unmeasured**, not established. Running that head-to-head is a publishable result regardless of who wins.

**Strategic consequence:** ship the LLM→DSL path as a **product surface and a first-class eval baseline**, and build the learned block-space model as the differentiated asset. Do not frame the DSL path as a strawman — on a naive risk-adjusted score it is the strongest option available today (§2.3).

---

## 2. Representation decision matrix

**Scoring:** 1 (worst) – 5 (best) on every axis, including Risk (5 = safest). Weights reflect the stated objective — *a trainable model that is likely to work* — so ease-of-training and fidelity dominate.

**Weights:** data efficiency **0.20**, fidelity **0.25**, max buildable size **0.10**, inference speed **0.10**, ease of training **0.20**, risk **0.15**.

| Representation | Data eff | Fidelity | Max size | Infer speed | Ease | Risk | **Score** |
|---|---|---|---|---|---|---|---|
| **Dense grid of factorised block tokens** | 3 | **5** | 2 | 4 | **4** | 3 | **3.70** |
| Octree / hierarchical sequence | 4 | **5** | **5** | 3 | 1 | 2 | **3.35** |
| Sparse point-set (Scaffold-style) | 4 | 3 | 4 | 4 | 2 | 2 | **3.05** |
| 3D VQ latent | 4 | 2 | 4 | 4 | 2 | 2 | **2.80** |
| JSON/DSL emitted by a fine-tuned LM | **5** | 2 | **5** | 3 | **4** | 3 | **3.55** |
| LLM-prompted, zero training | **5** | 2 | **5** | 3 | **5** | 4 | **3.90** |

**Axis justifications (numbers, not opinions):**

- **Data efficiency.** Dense scores 3 because masked diffusion's data-reuse half-life is **R\*_D ≈ 493–513 epochs vs ≈32 for AR** **[V]** (arXiv 2507.15857; note the widely-quoted "15" is from a *different* paper, Muennighoff 2305.16264 — see §9.10). That converts a 10⁴-structure corpus into a usable one. LLM paths score 5 because they need zero paired data.
- **Fidelity.** Dense = 5: block states are natively discrete, so a joint head over legal `(type, orientation)` pairs makes *every logit a legal state* — reconstruction error is exactly zero and constrained decoding is free. VQ = 2: it injects error into a signal that has none, plus codebook-collapse risk. DSL/LLM = 2: they compose primitives and have no learned prior over what Minecraft builds look like; T2BM needed an explicit repair pass and MineAnyBuild's own conclusion on MLLM spatial planning is "severe limitations."
- **Max buildable size.** Dense = 2 is the honest score: **[V]** vanilla's `MAX_SIZE_PER_AXIS = 48` (Mojang `StructureBlockEntity.java`), and dense 64³ at patch 2 is 32,768 tokens ≈ **64,718 GMAC/sample** — 87× the 32³ cost **[E]**. Octree/DSL = 5 because their cost tracks content, not volume.
- **Ease of training.** Sparse = 2 because the one public implementation *does not implement the hard half*. Octree = 1 because no Minecraft octree tokenizer exists; you write it from scratch.

### 2.1 Recommendation

**Dense grid of factorised `(type, orientation)` block tokens on shape-bucketed variable canvases, patch 2×2×2, air modelled as a real token.**

Three decisions inside that, each with a measured justification:

1. **Shape-bucketed canvases, not one fixed canvas.** **[M]** Padding everything to 32³ pushes air to **0.970**; sorting batches by the *rounded (H, L, W) tuple* inside a shuffled window drops it to **0.866** at **7,127 cells/example vs 32,768** — 4.6× fewer tokens *and* far more gradient on blocks that matter. Volume-sorting alone only reaches 0.945 (a 40×4×8 bridge and a 12×12×12 cottage have similar volumes and pad into a mostly-empty 40×12×12). This is only possible because position comes from RoPE, not a learned table.
2. **No sparse-conv dependency.** At 32³ = 32,768 cells a dense bf16 tensor is trivial; every published sparse-conv benchmark (TorchSparse++, spconv, Minuet) is at 10⁵–10⁷ active voxels. **[U]** No direct measurement at 32³ exists — a 20-line microbenchmark settles it, but do not add the dependency on faith.
3. **No VQ stage.** MAGVIT-v2/LFQ exists to make *continuous* pixels discrete. Blocks already are.

### 2.2 Runner-up

**Octree / hierarchical coarse-to-fine token sequence.** This is the scale-up path, not the v1 path. It fixes air dominance and sequence length *simultaneously* (air regions collapse to single tokens), OctGPT reports ~50% token reduction at comparable quality, and XCube reached 1024³ on **4× A800-80GB**. Adopt it if (a) air dominance survives §6's ablation ladder, or (b) you need >48³. Budget 3–4 weeks of engineering.

### 2.3 The uncomfortable result

**Zero-training LLM prompting scores highest on this matrix (3.90).** That is the finding, not a bug in the scoring. It means:

- The LLM→DSL path is **mandatory as an eval baseline** and should ship as a product surface immediately (it is what commercial tools already do, at 30–60 s latency).
- The learned model must justify itself on capabilities the DSL path cannot deliver: **free inpainting/outpainting/editing from the plain training objective** ("condition on these voxels" = "don't mask them"), **sub-second amortized inference**, **no API dependency**, and **a learned prior over Minecraft aesthetics** rather than composed primitives.
- Write those three capabilities into the eval suite (§7) as first-class metrics, or the project has no defensible answer to "why not just prompt an LLM?"

---

## 3. Model architecture decision matrix

**Same axes and weights as §2.** Note that MaskGIT and MDLM are *not* independent training choices — MaskGIT-confidence is a **sampler** you get for free from an MDLM-trained model. They are scored separately only because the literature treats them as rivals.

| Architecture | Data eff | Fidelity | Max size | Infer speed | Ease | Risk | **Score** |
|---|---|---|---|---|---|---|---|
| **Discrete masked diffusion (MDLM/MD4 + SUBS)** | **5** | 4 | 3 | 4 | **4** | **4** | **4.10** |
| Masked generative transformer (MaskGIT-style) | 4 | 4 | 3 | **5** | **4** | 3 | **3.85** |
| LLM fine-tune emits DSL | **5** | 2 | **5** | 3 | **4** | 3 | **3.55** |
| Hybrid cascade (occupancy → block type; 16³→32³→64³) | 4 | 4 | **5** | 3 | 2 | 3 | **3.45** |
| SEDD (score entropy) | 4 | 4 | 3 | 4 | 2 | 2 | **3.20** |
| AR transformer (raster or octree order) | 2 | 4 | 3 | 1 | **4** | 3 | **3.05** |
| Continuous latent diffusion / flow matching | 3 | 2 | 4 | 3 | 2 | 2 | **2.50** |

**Why the scores land where they do:**

- **MDLM data-efficiency = 5.** The ~500-epoch reuse half-life **[V]** is the single most important property given a 10³–10⁴ real corpus.
- **MDLM risk = 4** because inpainting, outpainting and user-block-prompting all fall out of the plain objective with no extra machinery, and three samplers (ancestral, MaskGIT-confidence, Halton) plus ReMDM remasking are drop-in at inference with no retraining.
- **AR inference = 1.** A raster scan over 32³ is 32,768 sequential steps, and it forces the model to commit to a roof before it has seen the footprint. Scaffold Diffusion's AR baseline reportedly produced "structures dominated by a few block types or implausible block placements."
- **SEDD ease = 2.** **[V]** RADD (ICLR 2025) proved the absorbing-case concrete score factorises analytically, making SEDD's loss equivalent to masked cross-entropy — strictly more code, more numerically fragile over a 5k vocabulary, no upside.
- **Continuous fidelity = 2.** It reintroduces a discretisation step for a signal that is already discrete. **[U]** The often-cited "discrete and continuous tie at FID 59.26 vs 59.29" is unverified and should not be used to justify anything (§9.15).

### 3.1 Recommendation

**Absorbing-state masked discrete diffusion (MDLM/MD4 loss with SUBS parameterisation) on a 3D DiT.** Concretely:

```
t ~ U(1e-3, 1)   antithetic/stratified
α_t = 1 − (1−ε)·t                    # NOT 1 − t; ε = 1e-3  [V]
mask each token independently w.p. 1 − α_t
forward → SUBS: logits[:,:,MASK] = −inf; log_softmax; unmasked positions pinned
L = E_t [ (1/t) · Σ_{i: z_t^i = MASK} −log p_θ(x₀^i | z_t) ]
```

**[V] The `1/t` weight is exact, not approximate,** for the log-linear schedule at *any* ε: `dσ/expm1(σ) = [(1−ε)/(1−(1−ε)t)] / [((1−ε)t)/(1−(1−ε)t)] = 1/t`, verified numerically to 10 decimal places at ε ∈ {1e-3, 1e-5, 0}. **But it is schedule-specific** — a cosine schedule gives ~2.0× the log-linear weight at t=0.05 and ~1.66× at t=0.9. Compute `dσ/expm1(σ)` in code; do not hardcode `1/t` and then change the schedule.

Do **not** add a reconstruction term (it is exactly 0 under SUBS). Do **not** condition the network on t (MDLM ships `time_conditioning: False`; the mask pattern encodes t).

**Conditioning layout (corrected — see §9.2):** per-block **cross-attention** for the text token sequence, **adaLN-single** for scalars (diffusion time, bounding box, solid-block budget). The right framing is *sequence-valued conditions go through attention; scalar/pooled conditions go through adaLN* — DiT, PixArt-α, GenTron and SD3-MMDiT all retain adaLN for scalars. PixArt-α's 833M→611M reduction was a **parameter/memory** decision for the *time* pathway, and plain adaLN actually scored *better* FID than adaLN-single.

**Samplers:** implement all three, benchmark head-to-head. Default to **3D Halton** (bases 2, 3, 5) — confidence-based selection on a grid unmasks spatially adjacent, maximally-correlated voxels, which is exactly the conditional-independence violation the sampler is supposed to avoid. Add **ReMDM-loop** (σ ≤ (1−α_s)/α_t) so early mistakes are revisable; it is a drop-in sampler change with no retraining and directly addresses the "roof must match walls placed 20 steps ago" problem.

**CFG:** apply on the x₀ head **after** the MASK logit is zeroed but **before** carry-over. **The NaN trap is real and was hit in development:** mixing fully-SUBS log-probs computes `γ·(−inf) + (1−γ)·(−inf) = NaN`, which propagates through the softmax and silently collapses every sample to one repeated token. **[V] Mechanism correction:** the published CFG pathology in masked diffusion is **not** "guidance touches the MASK logit" — it is that guided logits get exponentiated into the rate matrix *without renormalisation*, so the partition function `Z_w` non-linearly accelerates unmasking ("rate explosion"). SUBS is safe because it applies `logsumexp` normalisation *after* pushing the MASK column to −inf, and because MDLM's sampler derives the unmask probability analytically from `move_chance = 1 − exp(−σ)` rather than from the network.

### 3.2 Fallback if it underperforms

**Hybrid cascade with an explicit occupancy stage.** Two variants, in order of cost:

1. **Semantic split (cheap, do this first if air dominance survives §6):** stage 1 predicts a *binary* occupancy field; stage 2 predicts block identity *only where occupied*. This is VoxFormer's documented fix for sparsity + class imbalance, it is exactly the half Scaffold Diffusion never built, and it decouples the imbalanced binary problem from the multi-class one.
2. **Spatial cascade (for >48³):** stage 1 = text → 16³ coarse occupancy + material class (d=512, L=12, ~94M, **407 GMAC** — under a day on 8×H100 **[E]**); stage 2 = (upsampled layout + text) → 32³/64³ full block field, trained on **cropped patches** so it never processes a full grid. Buys 64³ for a few percent of the 64,718 GMAC dense cost, and gives free layout-level editability (users perturb the 16³).

**Second fallback:** octree tokenisation (§2.2), which fixes imbalance and sequence length together.

**What is *not* a fallback:** switching to continuous latent diffusion. There is no verified evidence it helps, and it strictly costs fidelity.

---

## 4. Data plan — ranked and costed

Ranked by **usable paired samples per dollar per unit of legal risk**. All licence postures are stated as findings, not legal advice.

| # | Source | Raw | **Realistic yield after cleaning** | Captions | Licence posture | Compute cost | Wall-clock |
|---|---|---|---|---|---|---|---|
| **T0** | **Procedural grammar** (implemented) | ∞ | **10⁶+**, ~700/s | **Exact by construction** — generator params *are* the caption; **[M]** 96% unique over 4,000 samples, 9.9 words mean | Own work; ships freely | ~$0 | minutes |
| **T1** | **Vanilla structures** (implemented) | **1,491 .nbt [V]** | **1,259 [M]** | Path labels (462 unique **[M]**) | Mojang-owned. Generate locally from `misode/mcmeta`; **do not redistribute** | ~$0 | minutes |
| **T2** | **Cap3D coloured point clouds → voxelise** | 1,006,782 objects with the full bundle **[V]** | **300–400K** after TRELLIS-500K aesthetic ∩ commercial-safe licences | **Free, pre-computed** (1,816,350 caption pairs in `Cap3D_automated_Objaverse_full.csv`) | Captions ODC-By 1.0; **per-object mesh licences still apply** — filter the `license` column | ~80 GB download; **11 core-hours**, **<$5** | **~1 week** |
| **T3** | **IGLU** | 8,136 pairs | 8,136 | **Yes**, mean 18 words | **MIT** — the only fully redistributable paired corpus | ~$0 | hours |
| **T4** | **3D-Craft / CraftAssist** | **one 536.6 MiB tarball [V]** | 1,432–2,586 (filtering-dependent) | No; 1,038 component labels on 2,050 | **Assume CC-BY-NC 4.0.** **[V]** The two Meta repos genuinely contradict each other about the *same* S3 object (craftassist README: MIT; VoxelCNN README: CC-BY-NC 4.0). Non-commercial only. | ~$0 | hours |
| **T5** | **Licensed build packs** (schematicstore.com, itch.io) | ~10²–10³ | 10²–10³, high quality | Titles; VLM-caption them | **Unambiguously commercial** at $6–35/pack | ~$200–500 cash | days |
| **T6** | **Objaverse GLB → coloured 64³** | 500,777 (TRELLIS-500K) **[V]** | 350K | Free (Cap3D) | Same as T2 | **3.9 TB transfer**; 194 core-hours, **$10–40** | **2–3 days transfer** |
| **T7** | **VLM captioning of any archive you have rights to** | — | scales with T5/T8 | **Manufactured — yours to redistribute** | Captions you generate are yours; the builds are not | **40–60 H100-hr for 500K** at 4 full-res views; **15–25 H100-hr at 256px**; **$80–180** at $2–3/H100-hr | 1–3 days |
| **T8** | **Planet Minecraft** | 36,160 records **[V]** | **12,000–16,000 [V, corrected]** | **Yes** — 33,889 descriptions, mean 74.3 words, median 44 | **Do not scrape.** ToU reportedly prohibits it (unread — PMC is egress-blocked); creators retain copyright; **[V] no direct file links exist** — every one is an HTML landing page. Pursue licensing or creator opt-in (Dream-Cubed's precedent: explicit builder consent). | — | — |
| **T9** | Dream-Cubed 2M | 2M chunks | terrain, not builds | **No** (biome labels) | **[V] No LICENSE file in the repo**; "permissive" is a paper claim | — | — |
| **T10** | GrabCraft | ~6,000 | 0 | No | ToS forbids reproduction; proprietary format; contested provenance | — | **Avoid entirely** |

### 4.1 The Objaverse/Cap3D → voxelise → block-palette route, in detail

**Do it via the point clouds, not the meshes.** **[V]** Cap3D ships `PointCloud_zips` = "1,006,782 PointClouds (16,384 colorful points)"; the `.pt` form is `torch.Size([6, 16384])` = xyz + rgb. That is *already* the ideal input for coloured voxelisation. 200 KB/object × 400K = **~80 GB**, versus **3.9 TB** for the GLBs.

Pipeline:
```
Cap3D .ply/.pt  →  o3d.geometry.VoxelGrid.create_from_point_cloud_within_bounds(
                      pcd, voxel_size=1/32, min_bound=(-.5,)*3, max_bound=(.5,)*3,
                      pooling_mode=VoxelPoolingMode.AVG)          # ~71 ms at 32³ [V]
                →  per-voxel RGB → CIELAB → nearest full-opaque-cube block
                →  crop_to_content → shape bucket → uint16 + zstd L9
```

**Three traps:**
- **[V] The UID join is two-keyed.** 32-character identifiers are Objaverse 1.0 UIDs; **64-character ones are Objaverse-XL SHA256 hashes**. A naive `objaverse.load_uids()` join silently drops half the corpus.
- **[V] No mainstream voxeliser returns colour** — trimesh's subdivide/ray/binvox paths all return `SparseBinaryEncoding`; Open3D's `create_from_triangle_mesh_within_bounds` calls bare `AddVoxel(Voxel(grid_index))`; cuda_voxelizer lists colour under future work. But Open3D's **point-cloud** path *does* aggregate colour (`GetAverageColor`), so using Cap3D's coloured clouds skips the entire problem.
- **[V] Use the base-colour/albedo texture, never a render.** Baked lighting biases the palette toward greys.

**Honest domain-gap assessment (this is the part to not lie to yourself about):**

Voxelised Objaverse objects are **shapes with colour, not builds**. They have:
- no doors, no windows, no interiors — `enclosure` will be ~0 where real builds are 0.07–0.14 **[M]**;
- no structural logic — no walls carrying roofs, no support, no floor plan;
- **zero use of orientation-aware blocks** — stairs, slabs, logs, signs, beds, all the state that §5's orientation head exists to model;
- **wrong sparsity** — real cropped builds sit at solid fraction **0.257–0.29 [M]**; a voxelised chair is a shell.

**Expected effect:** helps *shape grounding* and *material/colour grounding* (which is genuinely where a small procedural corpus is weakest), and **actively hurts "Minecraft-ness."** Concrete policy: cap the Cap3D mixture weight at **≤25%**, anneal it to **0** before the stage-2 real-data decay, and **ablate it at {0, 10, 25, 50}%** — measuring `enclosure`, `floating_fraction` and `palette_entropy`, which are exactly the axes it will damage.

### 4.2 Procedural synthesis (T0) — why it ranks first

**[M]** 17 build families × 21 materials × 12 style tags, ~10⁷ attribute combinations before geometric jitter, emitted at ~700/s with caption and geometry aligned *by construction*. Three things it buys beyond volume:

1. **A curriculum floor.** Fine-tuning starts from a model that already knows enclosure, support, symmetry and material coherence — none of which a few-thousand-sample real corpus can teach from scratch.
2. **Free evaluation ground truth.** Because the generator records which attributes the caption *mentioned*, prompt adherence is scored exactly, with a measured ceiling of **0.981 [M]**.
3. **Day-one testability** with no downloads.

**Honest limitation:** procedural builds are cleaner and more repetitive than human ones. Also **[V, corrected]** the corpus is *more* diverse than previously believed — **278 unique palette entries corpus-wide**, ~6.7 per sample (the "13 unique block ids" figure was a near-maximum per-sample value, not a corpus statistic). That is good news for the transfer argument.

### 4.3 What to actually do, in order

| Week | Action | Deliverable |
|---|---|---|
| 1 | T0 + T1 already exist. Wire T3 (IGLU, MIT) as a licence-clean eval set. | Trainable pipeline, licence-clean |
| 1–2 | T2: Cap3D point clouds → 32³ coloured → block palette. 80 GB, <$5. | **+300–400K captioned samples** |
| 2–3 | T7: VLM caption the *voxelised* grids (not the source meshes) with structured JSON extraction. | Aligned captions, hallucination-filtered |
| 3–4 | T5: buy 3–5 build packs. T4: IGLU + CraftAssist under non-commercial flag. | Small high-quality real set |
| ongoing | T8: pursue PMC licensing / creator opt-in. **Ship no scraper.** | Optional 12–16K unlock |

**Caption the voxelised grid, not the source mesh.** A 32³ palette-quantised version of a mesh loses fine detail and shifts colours; Cap3D's mesh captions will over-describe what the model must actually produce. **[V]** Rendering costs nothing: a pure-NumPy orthographic isometric splat renderer measured **81 images/s/core**, so 4 views × 500K = 2M images in **~7 minutes on 64 vCPU**.

**Prefer structured attribute extraction over free-text captioning.** Constrain the VLM to a fixed JSON schema (`category, primary_material, secondary_material, dominant_colors[3], symmetry, parts, approx_dims`), then **verify `dominant_colors` against the grid's own palette histogram** — a free hallucination filter. 5–10× fewer output tokens, machine-checkable, and each record expands into many surface forms via templates.

### 4.4 Licence posture (non-negotiable)

Ship **`manifest.parquet`** — `(page_url, download_url, sha256, title, description, tags, category, source, license_if_known)` — plus a downloader. **Never ship structure bytes.** Carry `source` and `license` columns through to **every training example** so a commercial-clean subset can be reconstructed without re-scraping. This is the LAION-5B pattern and it is the only defensible posture given that no host can grant rights it does not hold.

---

## 5. Block vocabulary design

### 5.1 The recommendation

**Factorised two-table embedding, single joint head over legal `(type, orientation)` pairs, plus a 3-bit binary-flags head.**

```
input   :  h = type_emb[type_id] + orient_emb[orient_id]      # two tables
output  :  one linear → logits over LEGAL (type, orient) pairs  # joint head
         + one linear → 3 logits: {open, lit, waterlogged}     # binary flags
```

Why the joint head matters: **every logit is a legal block state**, so constrained decoding is free and the model can never emit `oak_stairs[axis=y]`. Why the factorised input matters: orientation is *shared across materials*, so "facing north" is learned once, not 1,254 times.

### 5.2 Property triage (this is the whole design)

| Bucket | Rule | Examples | Fate |
|---|---|---|---|
| **Derived** | Recomputed from neighbours on placement | fence/wall/pane `north/south/east/west/up`, stair corner `shape`, `waterlogged`, `snowy`, leaf `distance`, door `hinge` | **Drop**, regenerate in a rule pass |
| **Dynamic** | Transient game state | crop `age`, redstone `power`, cauldron `level` | **Canonicalise** to registry default |
| **Authored** | Genuine design decisions | `facing`, `axis`, `half`, slab `type`, sign `rotation`, door `open`, bed `part`, `face`, `orientation`, `attachment`, `vertical_direction` | **Keep** |

**Measured impact [V]:** dropping only the 6 connection props takes 1.21.8's 27,946 states → 15,927; dropping only `waterlogged` → 18,318; both → **11,139**. Those two property groups alone are **60% of the state space**. `redstone_wire` alone is 1,296 states, `note_block` 1,350, every `*_wall` 324.

### 5.3 Concrete numbers, and one discrepancy to resolve first

| Registry | Blocks | States | Factorised |
|---|---|---|---|
| 1.21.4 (dv 4189) | 1,095 | 27,866 **[V]** | — |
| **1.21.8 (dv 4440)** | **1,105** | **27,946 [V]** | **1,105 base + 187 shared orientation tuples = 1,292 embeddings**, or **5,719 flattened** **[V]** (with a specific 12-property ORIENT set) |
| 1.21.11 | 1,166 | 29,671 **[V]** (cross-validated: PrismarineJS max `maxStateId` = 29,670) | — |
| 26.3-snapshot-5 (dv 5004) — **what this repo ships** | 1,254 | **34,347 [M]** | **5,317 legal pairs over 549 orientation codes [M]** |

> **BLOCKING DISCREPANCY — resolve before writing the orientation head.** `ARCHITECTURE.md` and `blocks/vocab.py` state **549** orientation codes; an independent count of the *shipped* `assets/mc/blocks.json` found **269**; the 1.21.8 12-property analysis found **187**. These are not necessarily contradictory (different registry versions, different ORIENT sets) but **two of them describe the same shipped file**. Add one assert (`len(set(orient_codes)) == N_ORIENT`) and pin the answer. Sizing a head at 187 when the data needs 549 is a silent correctness bug.

**Also pin a release, not a snapshot.** Vendor `misode/mcmeta` at tag `<version>-summary`, file `blocks/data.json` (~300 KB, format `{name: [properties_dict, default_state_dict]}` — it carries **both** the property domains and the per-block defaults, which is exactly what the decoder needs to fill dropped properties back in). Recommend **1.21.8** (a release) over `26.3-snapshot-5` (a snapshot that will churn).

### 5.4 Reconstruction budget

**[V]** Measured on a real 48×37×80 WorldEdit build (142,080 cells, 238-entry palette): collapsing to base + orientation and restoring vanilla defaults reconstructs **93.96% of non-air blocks bit-exactly**. The 6.04% residual is concentrated in:
- **`open`** — 412 blocks (trapdoors/doors/gates used decoratively in the open position) → **semantic, model it**
- **`lit`** — 136 blocks (campfires/furnaces) → **semantic, model it**
- **connection props** — 174 blocks → **free to drop**, the game recomputes them **if you paste with block updates enabled**

Hence the 3-bit flags head `{open, lit, waterlogged}`. **[V] Warning:** FAWE and fast-paste configurations disable neighbour updates for speed, which leaves fences and walls visually disconnected. Test the paste path explicitly, or emit the connection properties.

### 5.5 Working vocabulary size

- **[M]** Pruning to what the data actually uses gives **~250–2,000 tokens at 98.9% exact coverage** on held-out procedural builds. `configs/train/base.yaml` pins `vocab_size: 2048` (11 bits/token) — correct.
- **[V, n=1 caveat]** Top-N coverage of non-air *states* on one real build: top-10 = 60.8%, top-20 = 72.9%, top-50 = 86.4%, top-100 = 95.0%, top-150 = 98.2%, top-200 = 99.6%. Only 75 distinct base types were used. **This is n=1.** Re-measure the curve over ≥1,000 real builds before freezing, and set N where marginal coverage drops below 0.1%.
- Special tokens: `PAD`, `MASK`, `UNK`, `AIR`. **AIR is a real modelled token**, not an absence — that is what lets the model *generate* occupancy rather than have it handed in.

### 5.6 Three concrete fixes required now

1. **[V] The falling-block predicate is wrong in two places.** `blocks/fixup.py:385` uses `(^|_)(sand|gravel|concrete_powder|anvil|dragon_egg)$` and `eval/metrics.py:110-113` uses `endswith(("sand","gravel","concrete_powder")) or n == "anvil"`. Both classify **`soul_sand`** as a falling block. It is not — Mojang's `SoulSandBlock extends Block`, while `SandBlock`/`GravelBlock`/`ConcretePowderBlock`/`ColoredFallingBlock`/`DragonEggBlock` all `extend FallingBlock` **[V, multiple decompiled mirrors]**. Consequences: false `gravity_violations` on nether builds, **and `settle_gravity_blocks` actively corrupts them** (soul_sand appears in 13/1,259 vanilla structures). Three further defects found in the same predicates: the two disagree on anvils (`metrics.py` misses `chipped_anvil`/`damaged_anvil`), `metrics.py` omits `dragon_egg` entirely, and both miss `pointed_dripstone` and `scaffolding`.
   **Fix:** one shared explicit allowlist constant:
   `{sand, red_sand, suspicious_sand, suspicious_gravel, gravel, *_concrete_powder, anvil, chipped_anvil, damaged_anvil, dragon_egg, pointed_dripstone, scaffolding}`. Never a suffix regex.
2. **Symmetry augmentation is a token permutation, not a transpose.** `rot_y_perm` / `mirror_x_perm` must remap `facing`, `axis`, `rotation` and rail `shape`. Assert `rot⁴ = I`, `mirror² = I`, and the stair corner case (north-edge stair facing north → east-edge stair facing east). Dihedral group of the square only — **no vertical flips** (gravity is not symmetric).
3. **Add palette permutation** within material equivalence classes (oak↔spruce↔birch↔dark_oak; cobblestone↔stone_bricks↔andesite), **gated on caption content** — an "oak cabin" must not silently become spruce. `data/materials.py` already carries the Material abstraction.

### 5.7 Colour palette (for the Cap3D route only)

- **Use average-texture colours, not map-art colours.** **[V]** The map-art palette is **62 base entries (61 non-transparent) → 245 distinct RGB values** for 1.21.8, and it is a *top-down rendering artefact* — many distinct blocks collapse to one map colour. The average-texture table (`RandomGamingDev/mc_block_color_mapper`, MIT, 1,060 rows) yields **337 full opaque cubes → 230 perceptually distinct at ΔE>3**.
- **[V, corrected] Global CIELAB nearest-neighbour is adequate.** The oft-quoted "mean ΔE 15.16" is **CIE76**; under **CIEDE2000** the same palette gives **mean 7.38 / p95 13.81**, and against a realistically desaturated colour distribution (real object albedo) **mean 5.52 / p95 9.92**. Minecraft's palette is dense exactly where real objects live. **Per-object k-means palette selection is over-engineering for the median asset** — keep it, if at all, only for the saturated minority.
- **Do not port Floyd–Steinberg.** It is a raster-scan 2D error-diffusion kernel with no sensible 3D surface scan order, and undithered flat colour regions are *more* authentic to how Minecraft builds look.
- **[V] Note:** `assets/mc/block_colors.json` in this repo is a **~1.21.5** table (contains `firefly_bush`, `leaf_litter`, `cactus_flower`; lacks `dried_ghast`, `copper_chest`), not 1.20.4. `io/schem.py:41` pins `_DEFAULT_DATA_VERSION = 4189` (1.21.4). Align these.

---

## 6. Training recipe

### 6.1 Optimizer

**Default: AdamW.** `lr 3e-4, betas (0.9, 0.999), weight_decay 0, grad_clip 1.0` — the MDLM reference configuration **[V]** (`configs/config.yaml`: lr 3e-4, global batch 512, EMA 0.9999, loglinear noise, T=0, `time_conditioning: False`).

**Run exactly one Muon A/B, at the 121M config, then decide.** `MuonWithAuxAdam`: Muon on all `ndim ≥ 2` non-embedding weights (`lr 0.025, wd 0.05, momentum 0.95, ns_steps 5, nesterov=True`), aux AdamW (`lr 3e-4, betas (0.9,0.95), eps 1e-10`) for embeddings and gains/biases. **Note: 99.8% of this model's parameters are Muon-eligible** (token embeddings are only ~0.41M), so the aux group barely matters — unlike an LLM.

**Expected upside, stated honestly:** the headline **1.56–1.61×** (and **2.09×** for the full SOAP-Muon stack) is **[V]** measured on a 124M *causal LM* against an Adam baseline the benchmark's own README annotates "most likely undertuned." Independent work reports **≤1.4× vs fully-tuned AdamW**, decaying to **~1.1× at 1.2B**. Transfer to a 3D bidirectional masked-diffusion DiT with cross-attention and a random per-sample mask ratio is **unverified anywhere public**. Budget a few GPU-hours; do not budget a 1.6× speedup.

**Do not use Lion.** Its diffusion result (lr 3e-5, λ 0.1, 2.3× compute saving) is real but its optimal batch size on ViT-B/16 is **4096 vs AdamW's 256**, and the big win only appears at 32K batch. It is also entirely absent from the 2026 controlled benchmark.

### 6.2 Schedule

**WSD (warmup–stable–decay), never cosine.** Cosine bakes the horizon in at step 0; WSD lets you train **one long stable-phase trunk and branch N decay runs off it** — one per data mixture, one per canvas size, three seeds for souping. That is the single highest-leverage schedule decision for a project with an uncertain step budget.

```
warmup_steps  = 1,000            (~0.3% of steps)
decay_ratio   = 0.20             (stage 1) / 0.40 (stage 2 fine-tune)
decay_type    = linear
min_lr_factor = 0.0
```

**OLMo-2 precedent [V]:** stage 2 resumes at **stage 1's exact terminal LR** (6.1499e-5) with `t_warmup: 0, alpha_f: 0`, linear to zero, over **1.3%** of the token budget. Use **5–15%** here, because the procedural→real domain gap is far larger than OLMo's web→high-quality-web gap. Then **soup 3 decay runs** with different seeds/data orders — it costs only the decay budget and OLMo shows it helps.

**Skip muP.** Muon carries built-in muP-style LR scaling; Dion auto-scales matrix LR by `sqrt(d_out/d_in)` explicitly for LR transfer. Add zero-init output projections and QK-norm instead. Validate by checking that optimal LR shifts **<2×** between the 121M and 503M configs; only adopt the `mup` package if it doesn't (it requires `MuReadout`, base/delta models, `1/d` attention scaling, `mup.init.*`, and re-calling `set_base_shapes` after **every** checkpoint load because `torch.save` does not preserve `infshape`).

### 6.3 Precision and parallelism

| Knob | Setting | Justification |
|---|---|---|
| Precision | **bf16** | — |
| fp8 | **NO** | **[V]** torchao's `_auto_filter_for_rowwise` skips when `N ≤ 2048` **or** `K ≤ 1024` **or** `(N ≤ 4096 and K ≤ 2048)`. Applied to DiT-shaped layers: **zero linears convert at d_model 768 or 1024**; only `mlp.fc1` at 1152/1280. Revisit past d_model 1536. Compounding: fp8 requires `torch.compile` fusion to be competitive, and `configs/train/base.yaml` sets `compile: false`. |
| torch.compile | **on, `dynamic=True`** | Canvas shapes vary per batch; static would recompile constantly. Worth ~+16% TPS **[V]** in torchtitan's H100 table. Raise `data.granularity` to 8 if you want static shapes. |
| Attention | `F.scaled_dot_product_attention` | At N=4096, head_dim 64, bidirectional, full FlashAttention is ~30% of FLOPs. **Do not** take a beta dependency on FlashAttention-3's `hopper/` build — its differentiated wins are long-context, causal masking and FP8-forward, none of which apply. |
| Parallelism | **DDP, not FSDP2** | 615M params + AdamW states ≈ **9.8 GB of 80 GB**; Muon (momentum-only) is less. Nothing to shard. Also **[V]** Muon supports single-device/DDP/FSDP2 but **not** FSDP2+TP. |
| Activation checkpointing | **off** | Activations at N=4096, d=1024, L=24, micro-batch 8 ≈ a few GB. If needed, per-op **SelectiveAC** (~+10–15% FLOPs, recompute every 2nd mm) not FullAC (+33%). |

### 6.4 Diffusion-specific knobs

| Knob | Value | Note |
|---|---|---|
| CFG condition dropout | **0.1** | **Do not tune.** DiT (`class_dropout_prob=0.1`), MAR (`--label_drop_prob 0.1`), MDLM and MUSE all converged here independently. |
| Guidance γ | **linear ramp 1 → 3–5** | Must *increase*: high guidance while almost everything is masked measurably hurts; very large γ makes reverse dynamics stiff (TV decay is **double-exponential in w**). Cap at 5. Publish your convention (γ where 1=off, vs w where 0=off) or you will misreport your own ablations. |
| Time sampling | antithetic/stratified `t ~ U(1e-3, 1)` | Reduces gradient variance at small batch. |
| `1/t` clamp | **100** | Estimator is unbiased but heavy-tailed. |
| `air_loss_weight` | **0.3** | **[M]** At 1.0 (exact ELBO) the model still emits volumes **7× too sparse** after 900 steps (solid_fraction 0.041 vs reference 0.29). At 0.3: solid_fraction **0.2965**, floating **0.644 → 0.197**. **Deliberately breaks the exact bound**; report `nelbo` unreweighted so runs stay comparable. **Re-ablate at ≥100M — the current result is one seed, 900 steps, 0.4M params.** |
| EMA | **`use_ema_warmup=True, power=3/4`** (or plain 0.999) for runs <100K steps; **0.9999** only for a long trunk | **[V]** 0.9999 has a **10,000-step time constant** — a 40K-step fine-tune spends its first quarter averaging in near-random weights. diffusers' `power=3/4` reaches 0.999 at 10K and 0.9999 at 215K. `stage2_finetune.yaml` already correctly uses 0.999. **Always evaluate from EMA.** |
| Dropout | **0.0** trunk, **0.1** decay phase | Data-unlimited in stage 1; MDLM's near-identically-sized `small` config uses 0.1. |
| Weight decay | `decay_embeddings: false` | OLMo-2 convention. |

### 6.5 Data loading

**[M]** Dense `uint16` + **zstd L9**, shards of ~1,024 samples, decompressed in DataLoader workers. Measured on procedural data (padded 32³ baseline, 65,536 B/sample): **209–277 B/sample**, **1,621 samples/s/core** decompression. **Sparse COO + zstd is 14× WORSE than dense + zstd** — do not build a sparse voxel format.

Skip webdataset and mosaic-streaming: 10M samples × 3 KB = **30 GB**, fits local NVMe. At 8 workers you get ~13K samples/s against the ~400–800 samples/s the GPUs consume — a 16–32× margin.

**Budget 1–3 KB/sample for real builds**, not 209 B. The procedural corpus spans 278 unique palette entries with ~6.7 per sample; real builds will compress less. The conclusion survives at 3 KB/sample.

### 6.6 Curriculum

```
Stage 1  (trunk, stable LR, indefinite)   procedural 100%
Stage 1.5 (optional)                      procedural 75% + Cap3D-voxel ≤25%, annealed to 0
Stage 2  (decay, 5-15% of total steps)    procedural 1.0→0.25, real 0.0→0.75, linear
         × 3 seeds → weight soup
```

Mixture weights interpolate **linearly** over the run. **[Repo doc, correct]** switching abruptly erases the structural priors that made stage 1 worth doing. Do **not** build DoReMi/Aioli machinery for 2–3 domains — Aioli's own README notes learned mixers sometimes *underperform* stratified sampling.

### 6.7 Compute budget and wall-clock at three tiers

**Cost model.** Forward MACs → `×2` = FLOPs; training = `3× forward`. Sustained throughput assumed at **30% MFU**: H100 = 300 TFLOP/s of 989 dense bf16; A100-80GB = 150 TFLOP/s; RTX 4090 = 100 TFLOP/s.

> **[V] Warning — do not measure FLOPs with `FlopCounterMode` on CPU.** `F.scaled_dot_product_attention` dispatches to `aten::_scaled_dot_product_flash_attention_for_cpu`, which is **not in `flop_registry`**, so attention contributes **exactly zero**. A CPU run on this repo's base config reported 873.70 GFLOP against a true ~1,502 GFLOP — a **40% undercount**, dropping precisely the N²-scaling term that dominates at larger N. The **746 GMAC** figure in `ARCHITECTURE.md` is analytic and correct (its accounting was validated by reproducing DiT-XL/2 at 118.4 GMAC vs the paper's 118.6). Trust the analytic table, not the counter.

**Reference configs (forward GMAC/sample at full 32³ canvas, `d_ctx=2048`, 128 text tokens):**

| Config | d | depth | tokens | params | GMAC fwd | TFLOP/sample (train) |
|---|---|---|---|---|---|---|
| Hobby S/2 @ 24³ | 512 | 12 | 1,728 | ~60M | ~140 | 0.84 |
| S/2 @ 16³ (cascade stage 1) | 512 | 12 | 512 | 94M | 407 | 2.44 |
| **B/2 @ 32³** | 768 | 12 | 4,096 | **187M** | **746** | **4.48** |
| **L/2 @ 32³** | 1024 | 24 | 4,096 | **615M** | **2,329** | **13.97** |
| XL/2 @ 32³ | 1152 | 28 | 4,096 | 888M | 3,289 | 19.73 |
| B/2 @ 48³ | 768 | 12 | 13,824 | 187M | 4,986 | 29.92 |
| L/2 @ 64³ **dense, patch 2** | 1024 | 24 | 32,768 | 615M | **64,718** | **388** — **do not attempt** |

**Shape bucketing multiplies all of this by ~1/4** in practice (7,127 vs 32,768 cells; MLP/projection FLOPs scale linearly, attention as N², so the true saving exceeds 4×). All wall-clocks below are quoted **without** bucketing, i.e. conservative.

#### Tier 1 — 1 GPU, hobby (1× RTX 4090, 24 GB)

| Config | Steps × global batch | FLOP | **Wall-clock** | With bucketing |
|---|---|---|---|---|
| **Hobby S/2 @ 24³ (recommended)** | 100K × 64 = 6.4M samples | 5.4e18 | **15 h** | **~5–6 h** |
| B/2 @ 32³ (final run only) | 300K × 256 = 76.8M | 1.72e20 | 20 days | ~5 days |

Memory: 187M with AdamW ≈ 3 GB states; activations at micro-batch 8, N=4096, d=768, L=12 ≈ 6–8 GB bf16 without checkpointing. Fits 24 GB comfortably. **Verdict: overnight iteration is achievable on one consumer GPU.** Use the 24³ config for all ablations; reserve B/2 for one final run.

#### Tier 2 — 8× H100 for one week (budget: 1.45e22 FLOP at 30% MFU)

| Config | Steps × global batch | FLOP | Wall-clock (no bucketing) | With bucketing |
|---|---|---|---|---|
| S/2 @ 16³ (cascade stage 1) | 300K × 256 | 1.87e20 | 0.9 d | 0.25 d |
| B/2 @ 32³ | 300K × 256 | 3.44e20 | **1.7 d** | 0.4 d |
| **L/2 @ 32³ (recommended)** | **600K × 512 = 307M samples** | **4.29e21** | **20.7 d** | **~5.2 d** |
| XL/2 @ 32³ | 300K × 512 | 3.03e21 | 14.6 d | 3.7 d |
| L/2 @ 64³ dense | — | — | **144 d** | — |

**Recommended tier-2 plan:** **L/2 (615M) at 32³, global batch 512, 600K steps with shape bucketing ≈ 5.2 days**, leaving ~2 days for three seed-souped stage-2 decay runs and the full eval sweep. That is **307M sample-presentations** against a corpus of ~400K Cap3D + ~1M procedural + ~10K real — roughly 200 epochs over the real slice, comfortably inside diffusion's ~500-epoch reuse half-life.

**Sizing note:** the 187M B/2 config is **under-ambitious** for an 8×H100-week. At these throughputs it finishes in under half a day with bucketing. Go to L/2.

#### Tier 3 — larger (32× H100 × 2 weeks = 1.16e22 FLOP)

Two things to buy, in order:

1. **The 48³/64³ cascade.** Stage 1 (16³ coarse occupancy + material, 94M) is <1 day on 8×H100. Stage 2 super-resolves on **cropped patches** so it never processes a full grid. This buys 64³ for a few percent of the 388 TFLOP/sample dense cost.
2. **A ~1B-class 32³ model** on the full Cap3D + procedural + licensed mixture: XL/2 at 1.15M steps × batch 512 fits the budget with room to spare.
3. Plus the human-eval tournament (§7.7), which is a cash cost, not a compute cost.

**Do not go dense at 64³ at any budget.** 388 TFLOP/sample is 87× the 32³ cost and 73% of it is quadratic self-attention.

---

## 7. Evaluation suite

Loss is a weak proxy: **[M]** a model that has learned "mostly air" posts `val_acc` 0.853 from the first evaluation while `val_solid_acc` sits at **0.000**. Five layers, in order of cost.

### 7.1 Layer 0 — Diagnostics that catch the failure mode (every eval step, free)

| Metric | Formula | Alarm |
|---|---|---|
| `val_solid_acc` | accuracy over masked positions whose target ≠ AIR | **≈0 while `val_acc` ≈ air fraction** ⇒ air dominance |
| `sampled solid_fraction` | \|S\| / \|bbox\| on generated samples | ≪ reference **0.257–0.29 [M]** |
| `mean pairwise IoU` | mean over ≤200 pairs of \|A∩B\|/\|A∪B\| after crop+align | **→1.0** ⇒ mode collapse (a solid blob scores exactly 1.000 **[M]**) |

### 7.2 Layer 1 — Structural validity (reference-free, <10 ms/sample)

Let `S` = solid cells, `A` = air cells inside the bounding box, `C` = the 6-connected component reachable from any solid cell at y=0.

| Metric | Formula | Reference | Target |
|---|---|---|---|
| `floating_fraction` | \|S \ C\| / \|S\| | vanilla median **0.0**, mean 0.0257, p95 0.12; 83.1% below 0.02 **[V]** | median 0, p90 < 0.05 |
| `n_components` | 6-connected components of S | real builds **6.6**; noise 64.0; blob 1.0 **[M]** | 1–3 |
| `enclosure` | \|air not 6-connected to bbox exterior\| / \|A\| | real **0.074 [M]** | > 0.03 |
| `symmetry_x`, `symmetry_z` | **\|S ∩ mirror(S)\| / \|S ∪ mirror(S)\|** | vanilla mean **0.782**, median 0.831, p5 0.367 **[V]** | — |
| `gravity_violations` | count of falling-block cells (explicit allowlist, §5.6) with air below | 0 | 0 |
| `palette_entropy` | −Σ_b p_b log₂ p_b over non-air names | vanilla median **2.03 bits**, p25 1.43, p75 2.45, p95 2.93 **[V]** | flag <1.0 (collapse) and >3.5 (noise) |
| `game_load_valid` | 3-tier gate | — | 100% |

> **[V] Fix `symmetry` first.** The current implementation uses `(solid == solid[:,:,::-1]).mean()` — accuracy over **all** cells, so air-matching-air counts as agreement. Measured inflation over 1,259 vanilla structures: **+0.109 mean** (0.891 vs 0.782), and the p5 moves **0.667 → 0.367**, i.e. accuracy compresses exactly the low-symmetry region you need discrimination in. Worse, a near-empty volume scores ~1.0, rewarding air collapse. **Use mirror-IoU. This objection applies to every voxel-vs-voxel agreement metric in the suite: always IoU over the occupied set, never accuracy over the grid.**

**`game_load_valid` — three tiers, all binary:**
1. The emitted `.schem`/`.litematic`/`.nbt` **re-parses**.
2. **Every palette string resolves** to a real block in the target version's registry. (This is the tier that catches a generative model inventing block states. Under a joint head it should be structurally impossible — which makes any failure a real bug.)
3. **Max axis ≤ 48** — **[V]** `MAX_SIZE_PER_AXIS = 48` in Mojang's `StructureBlockEntity.java`.

> **[V] Do NOT use `data/vanilla/structures` as the reference distribution for build quality.** Those 1,259 files are **template fragments** (bastion corners, tent pieces, village segments): median `enclosure` is **0.0** and **22%** have nonzero `floating_fraction`. Using them as reference teaches the metrics that floating, unenclosed geometry is normal. Use **held-out procedural output** as the quality reference; use vanilla only for **palette and material statistics**.

### 7.3 Layer 2 — Distributional: KID, not FID

Features: a small 3D CNN classifier trained on the 17 build families, **d = 128 or 256** (mirroring Point-E's 256-dim PointNet choice).

**Unbiased polynomial MMD², k(x,y) = (x·y/d + 1)³:**

```
MMD²_u = 1/(m(m−1)) Σ_{i≠j} k(xᵢ,xⱼ)
       + 1/(n(n−1)) Σ_{i≠j} k(yᵢ,yⱼ)
       − 2/(mn)     Σ_{i,j}  k(xᵢ,yⱼ)
```
Config: `subsets = 100`, `subset_size = min(1000, N/2)`, `degree = 3`, `coef = 1.0`, `gamma = 1/d`. **Report `kid_mean ± kid_std` — the std across subsets gives every checkpoint comparison an error bar for free.**

**Why not FID — the decisive number [V, corrected]:**

```
E[FID_null] ≈ d(d+5)/(2N)          # isotropic, unit-variance features
```
(The commonly cited `d(d+1)/(2N)` omits the mean term `2d/N`.) Verified within 1.1% for d ∈ {16, 64, 192, 768}.

| d | N | E[FID_null] |
|---|---|---|
| 256 | 500 | 66.8 |
| 256 | 2,000 | **16.7** |
| 2,048 | 5,000 | **420** |

At N in the low thousands — which is what a benchmark will realistically produce — a 2048-dim FID is **hundreds of times larger than any real quality difference between checkpoints**. FID would rank checkpoints by sample count. KID's measured null bias is **|·| < 0.002 at N=100** for both d=256 and d=2048, with no N-dependent trend.

Two corrections to carry: **anisotropy reduces the bias by 2–10×, not "somewhat"** (0.537× for a power-law spectrum a=1, 0.375× for exponential decay at effective rank 16, 0.093× for a=2), and **the bias is linear in the feature scale Σλᵢ**, so the formula presumes unit per-coordinate variance and can be wrong in *either* direction on real features. **Therefore: measure the null on your actual extractor. This is mandatory, not optional.**

**Permanent regression guard:** compute KID between two **disjoint halves of the reference set**. It must read ≈0. Any drift is a pipeline bug.

Also keep the existing **palette Jensen-Shannon divergence** (bounded [0, log 2], interpretable without a baseline; real 0.000, noise 0.693, blob 0.693 **[M]**).

### 7.4 Layer 3 — Shape distribution: COV / MMD / 1-NNA

Distance `d(A,B) = 1 − IoU(A,B)` on occupancy masks after `crop_to_content` and padding to a common canvas. Optionally add Chamfer over surface-voxel centroids as a second distance (catches shape errors IoU is blind to).

```
M_rs = pairwise(ref, sample)          # shape (N_ref, N_sample)
COV    = |unique argmin_j over M_rs| / N_ref                  # higher better, max 1.0
MMD    = (1/N_ref) Σ_i min_j M_rs[i,j]                        # lower better
1-NNA  = leave-one-out 1-NN accuracy on ref∪sample,
         diagonal set to +inf, refs labelled 1, samples 0      # OPTIMUM 0.5
score  = |1-NNA − 0.5|
```

**N_ref = N_sample ≥ 1,000.** **[V] Watch the transpose** — PointFlow's `lgan_mmd_cov` consumes `[N_sample, N_ref]`, and `compute_all_metrics` calls it on `M_rs.t()`. This is the single most common reimplementation bug. Also note `lgan_mmd_smp` (mean over *samples* of distance to nearest *reference*) is computed but is **not** the reported MMD.

1-NNA is the headline: it is the only one of the three that is simultaneously sensitive to fidelity *and* diversity and has a well-defined optimum. COV and MMD can each be gamed alone.

### 7.5 Layer 4 — Text alignment

**Primary: programmatic attribute score.** Because the procedural generator records both the attributes that produced each build *and* which of them the caption **mentioned**, adherence is checked exactly and only on mentioned attributes — the model is never penalised for a property the prompt left free.

```
AttrScore = macro-mean over {family, material, size_class, style, feature_presence}
            of  (1/|mentioned|) Σ_{a ∈ mentioned} 1[predicted(a) == requested(a)]
```
**[M] Ground-truth ceiling: 0.981.** Current 0.4M smoke-test checkpoint: **0.398** — live and unsaturated.

**Why not CLIP as primary [V]:** CLIP's positional embedding caps at 77 tokens and its *effective* length is under 20; text-to-3D work reports "chair with armrests" vs "chair with no armrests" at **0.983 cosine similarity**. It is structurally blind to exactly the part-level and material distinctions build prompts are made of.

**Secondary A — CLIP R-Precision, implemented correctly.** Render V=8 orbit views, mean-pool the CLIP image embedding, rank the true prompt against a **fixed distractor pool** drawn from the benchmark set. **Fix and report R = 99** (100-way retrieval); **always print the chance floor 1/(R+1) = 1%** next to the score so a broken pipeline is instantly visible.

> **[V] Never copy `evaluation/r_precision.py` from the stable-dreamfusion lineage.** It loads `SentenceTransformer('clip-ViT-B-32')`, encodes **one** render and **one** prompt, and prints a single `cos_sim` labelled "The final CLIP R-Precision is:". It has no notion of a retrieval set at all. GitHub code search found **22 near-identical copies** across stable-dreamfusion, IT3D, Magic3D reimplementations, Consistent123, IPDreamer, MTN and others.

**Secondary B — 3D-text encoder (Uni3D / OpenShape).** Two hard constraints:
- **[V, corrected] The gravity axis is per-checkpoint, not universally Z-up.** OpenShape's own table lists six z-axis checkpoints and **two y-axis** ones (`pointbert-vitl14-rgb`, `pointbert-vitb32-rgb`); the dataloader exposes `config.dataset.y_up`. Match the convention to the specific checkpoint. Minecraft is +Y-up and this repo's `Structure` is `[y,z,x]`.
- **[V] Absolute scale and yaw are unscoreable.** `normalize_pc` centres and divides by max radius (unit sphere), destroying absolute size; `random_rotate_z` trains yaw away. **Therefore size and orientation prompts must be scored programmatically, never by these encoders.**
- All checkpoints are HuggingFace-hosted — verify reachability in the target environment.

### 7.6 Layer 5 — VLM judge

Copy GPTEval3D's structure exactly, because absolute 1–5 VLM ratings are not stable across calls:

- **Pairwise forced choice with an explicit draw**: `{-1: A wins, 0: draw, +1: B wins}`. The draw option matters — without it judges are pushed into coin flips that inflate apparent discrimination.
- Randomise left/right per comparison.
- Render **8–12 orbit views at 512×512**, RGB **plus** a normal/depth pass (GPTEval3D uses 120 views; voxel builds need far fewer).
- Use **prompt-perturbation repeats** and report **judge self-consistency across repeats** as a reliability number.
- Aggregate to **Elo/Glicko**.
- **Gate acceptance on agreement with a human subsample** before trusting the judge at all.

### 7.7 Layer 6 — Human evaluation (mandatory before any quality claim)

Two instruments, both field-established:
1. **Blind pairwise voting with Glicko/Elo** — the MC-Bench / MineBench instrument. **Include the LLM→DSL baseline as a first-class arm.**
2. **GDMC four-axis rubric** — adaptability / functionality / evocative narrative / aesthetics, 10 points each. A decade-validated human instrument.

**Power (α = 0.05 two-sided, power = 0.80):**

| True win rate | Judgements needed |
|---|---|
| 55 / 45 | **783** |
| 60 / 40 | **194** |
| 65 / 35 | **85** |
| 70 / 30 | **47** |
| 75 / 25 | **29** |

**CI half-width on a win rate (worst case p=0.5):** ±9.8pp (n=100), ±6.9pp (200), ±5.7pp (300), ±4.4pp (500), ±3.1pp (1000), ±2.2pp (2000).

**Two independent proportions, per-arm n:** 388 for 0.50→0.60; **294 for 0.70→0.80**; 199 for 0.80→0.90; **435 for 0.90→0.95**. Note the ceiling effect — distinguishing 90% from 95% needs *more* samples than 70% from 80%, which matters because validity pass rates live near the ceiling.

**Practical read:** a 60/40 preference — a large, visible quality gap — still needs **~194 independent judgements**. Chasing a 55/45 edge costs 783 and is usually not worth it.

### 7.8 Benchmark prompt set and sample counts

**480 prompts × 4 seeds (fixed as 0–3) = 1,920 samples.** Five tiers, following T3Bench's verified 3×100 tiering **[V]** widened for Minecraft:

| Tier | Content | n | Why |
|---|---|---|---|
| A | Single build, one family + attributes | 200 | Weighted by `FAMILY_WEIGHTS` (house 4.0, tower 3.0, tree 2.0) |
| B | Attribute-compositional (material + size + feature) | 120 | "a large spruce barn with two windows" |
| C | **Counting** (explicit numerals) | 60 | The tier CLIP is known to fail |
| D | **Spatial relations** | 60 | "a well next to a stone wall" |
| E | OOD / unseen family-style pairs | 40 | Overfitting detector |

Freeze it, version it, hold out a private split. **Report every metric per-tier as well as pooled — pooled numbers hide that C and D are where models actually fail.**

> **[V, corrected — this is a real design error to avoid] 480×4 does NOT give 5pp resolution per tier.**
>
> Minimum detectable effect (two-proportion, α=0.05, power 0.80, p=0.5): **n=60 → 25.6pp**; **n=240 → 12.8pp**; n=480 → 9.0pp; **n=1,920 → 4.5pp**. So ~5pp is the **suite-wide** resolution, not the per-tier one. Worse, seeds on the same prompt are correlated: with `DEFF = 1 + (m−1)·ICC` at m=4, ICC 0.2 → 16.2pp, ICC 0.4 → 19.0pp, ICC 0.6 → 21.4pp. **Realistic per-tier resolution is 16–21pp.** A single tier's 95% CI at n=60 is ±12.7pp.
>
> **The lever is not more prompts — it is a paired design.** Run identical prompts *and* seeds across arms and test with **McNemar**. At discordance rate 0.1, detecting 3pp needs **~872 paired units vs 4,360 unpaired — a 5× saving.** Scaling prompts to reach 3pp unpaired would need ~1,090 prompts *per tier*. Do the paired design.

### 7.9 Significance and reporting

- **Never compare checkpoints on point estimates.**
- Scalar metrics: **paired bootstrap over prompts, 10,000 resamples** (both models see the identical prompt set; pairing removes prompt-difficulty variance).
- Win rates: **exact binomial** against 0.5, or **McNemar** for paired arms.
- Pass/fail rates: **Wilson score interval**, not the normal approximation — validity rates live near the ceiling where the normal approximation misbehaves.
- Emit one `results.json` per run keyed by `{commit_sha, seed, prompt_tier, metric}`, plus a markdown table with error bars on **every** number. Log sampler settings, step count, guidance schedule.

---

## 8. Top 10 risks

| # | Risk | Early warning signal | Mitigation |
|---|---|---|---|
| **1** | **Air dominance.** The model reaches a good NELBO by predicting emptiness. This is not hypothetical — **[M]** it appeared in the first 300 steps of the first real run. | `val_acc` pinned at the air fraction (0.853) while **`val_solid_acc` = 0.000**; sampled `solid_fraction` ≪ 0.29; samples 2.3% dense and 87% floating. | Shape bucketing, **done** (0.970 → 0.866 air, 4.6× fewer tokens). `air_loss_weight 0.3`, **measured** (solid_fraction 0.041 → 0.2965; floating 0.644 → 0.197). **Re-ablate at ≥100M.** Ladder if it fails: inverse-frequency reweighting → **explicit occupancy/block-type factorisation** → octree tokenisation. No published work addresses this for generative voxel masked diffusion — you are first. |
| **2** | **No licensed real paired corpus.** The one 10⁴-scale captioned source (PMC) is neither downloadable nor redistributable. | Procedural attribute score climbs while held-out **vanilla/real** attribute score stays flat; stage-2 anneal produces no gain over stage 1. | Tiered plan §4: Cap3D 300–400K (<$5) + IGLU (MIT) + purchased packs + VLM-manufactured captions. Pursue PMC licensing/creator opt-in in parallel. **Ship no scraper.** |
| **3** | **Cap3D/Objaverse transfer hurts "Minecraft-ness."** Voxelised objects are shapes with colour — no doors, no interiors, no orientation-aware blocks. | Raising the Cap3D mixture weight *increases* `palette_entropy` and `floating_fraction` while *decreasing* `enclosure`. | Cap at ≤25%, anneal to 0 before stage 2, **ablate at {0, 10, 25, 50}%** measuring exactly those three metrics. Treat it as shape/material grounding only. |
| **4** | **Evaluation self-deception.** Procedural metrics flatter a model trained on procedural data. | `AttrScore` > 0.85 while blind human A/B **vs the LLM→DSL baseline** sits below 50%. | LLM→DSL is a **first-class baseline arm**, not a strawman. KID null-guard on disjoint reference halves. Human eval (§7.7) is a gate, not a nice-to-have. Vanilla structures are **fragments** — never the quality reference. |
| **5** | **Mode collapse under guidance.** | `mean pairwise IoU` climbing toward 1.0 (a solid blob scores exactly 1.000 **[M]**); samples "snapping" to all-stone or all-air at high γ — that is the **double-exponential TV-decay stiffness**, not a bug. | Linear γ ramp 1 → 3–5, **done**; cap γ ≤ 5; monitor diversity at every eval. |
| **6** | **The 0.4M smoke test does not predict 615M.** Every measured number in the repo comes from a 0.4M model at 900 steps on CPU. | Optimal LR shifts >2× between 121M and 503M; the `air_loss_weight` optimum moves off 0.3; loss curves diverge from the small-scale shape. | Re-run the air-weight ablation at ≥100M **before** committing the long run. 3-point LR sweep at two scales. Muon's built-in muP-style scaling. **And never trust a CPU `FlopCounterMode` number** — it silently drops all attention FLOPs (40% undercount measured). |
| **7** | **Unmasking order is wrong for 3D.** Confidence-based selection commits spatially adjacent, maximally-correlated voxels — the exact conditional-independence violation the sampler should avoid. | Halton vs confidence vs ancestral diverge >10% on 1-NNA or `floating_fraction` at matched NFE. | All three implemented; benchmark at 32/64/128 steps. **[V] Caution:** a hierarchical/coarse-to-fine unmasking order at inference is **off-distribution** unless you also train for it — vanilla MDM with a univariate schedule corresponds to a *uniformly random* order, and learned/structured order requires **multivariate** noise schedules (an objective change, not a free corollary). |
| **8** | **Block-semantics bugs corrupt output.** | `soul_sand` appears in output and has been **settled to the floor**; fences/walls render as lonely stumps in a real client. | **[V] Fix now** (§5.6): one shared falling-block allowlist replacing two divergent suffix predicates; add `dragon_egg`, `chipped_anvil`, `damaged_anvil`, `pointed_dripstone`, `scaffolding`; remove `soul_sand`. Golden-file tests for the fixup pass against vanilla structures. Verify in a real client — FAWE/fast-paste skip neighbour updates. |
| **9** | **Licence contamination.** | Any file under `data/` without a `SOURCE.md`; any commit adding a scraper; any training example missing `source`/`license`. | Ship no scraped bytes; manifest-only loaders; per-example provenance columns so a commercial-clean subset is reconstructible. **[V]** Treat 3D-Craft as CC-BY-NC (the two Meta repos contradict each other about the same tarball). Keep `amulet-core` (numpy<2 pin, **[V]** observed downgrading numpy 2.4.6 → 1.26.4) **out of the training environment** in its own venv. |
| **10** | **Size ceiling and placeability.** **[M]** 21% of real builds exceed 32³; vanilla's structure-block cap is **48**; dense 64³ is 388 TFLOP/sample. | Any sample failing the 3-tier `game_load_valid` gate; any axis > 48; generator silently cropping castles. | Reject rather than crop at ingest. Enforce the 48-axis gate in the sampler. Round-trip test through WorldEdit `//schem load` + `//paste -a -o`. For >48³ use the **cascade**, never dense. Export must hit table stakes: `.schem` v3 / `.litematic` / `.nbt`, vanilla-only palette, sub-60 s. |

---

## 9. Corrections — what the verification pass REFUTED

**These must not leak into the design. Several are currently load-bearing in `ARCHITECTURE.md`.**

**9.1 — "No large paired (caption, structure) dataset exists publicly." → REFUTED.**
The `rom1504` index holds **36,160** Planet Minecraft records anchored on `/download/schematic/`, of which **33,889** carry free-text descriptions averaging **74.3 words** (median 44, p90 166). Additionally: **IGLU** (Microsoft, **MIT**) ships 8,136 instruction↔structure pairs, and the **Minecraft Dialogue Corpus** (509 dialogues, 150 target structures) exists. **And 3D-Craft and CraftAssist are the SAME artifact** — both READMEs point at the identical S3 object `house_data.tar.gz` (562,618,483 bytes) — so citing "2,500 + 2,586" double-counts.
**Corrected claim:** *no large, permissively-licensed, caption-style corpus with full block palettes exists.* The blocker is **licensing and captioning**, not existence. This changes the strategy from "build a bigger scraper" to "resolve licensing and manufacture captions."

**9.2 — "PixArt-α replaced adaLN with cross-attention because cross-attention beats adaLN for text." → REFUTED.**
The number is right (833M → 611M, 26–27%) but the inference inverts the result. **adaLN-single governs the TIME embedding, not text** — text always went through cross-attention in PixArt-α. The stated motivation was parameter/memory efficiency because there is no class condition (29 GB → 23 GB). And **plain adaLN scored *better* FID than adaLN-single**; adaLN-single was chosen *despite* being slightly worse.
**Corrected framing:** sequence-valued conditions (text tokens) go through attention; scalar/pooled conditions (timestep, pooled text, bbox) go through adaLN/adaLN-Zero/adaLN-single — which DiT, PixArt-α, GenTron **and** SD3-MMDiT all retain. The recommended block layout is unchanged; the rationale was wrong.

**9.3 — "Public Minecraft data is ~10³ structures, which caps useful model size at 100–200M params." → REFUTED.**
10⁴-scale corpora exist (§9.1). And the parameter ceiling has **no scaling-law citation, no compute-optimal token-budget calculation, and no measurement** behind it. It is a heuristic, not a result. With procedural augmentation the effective dataset is not the scraped-structure count anyway. **Size the model by compute budget and the diffusion data-reuse half-life (~500 epochs), not by a folk ceiling.**

**9.4 — "35,359 records point at directly-downloadable files on `static.planetminecraft.com`." → REFUTED.**
**Zero** do. All 69,341 `downloadLink` values are on `www.planetminecraft.com` in the form `.../project/<slug>/download/schematic/` — **HTML landing pages, not files**. `static.planetminecraft.com` appears only in image fields. The corpus is not directly downloadable; acquisition would require driving PMC's per-project download flow, which is materially harder and legally worse. The index file is also **118,822,410 bytes**, not 70 MB.

**9.5 — "Realistic PMC yield is 20,000–25,000 text-paired builds." → REFUTED.**
Following the stated method (≥10-word description **and** tags → 29,428; then architectural categories only → **17,472**; then title-dedup → **16,492**) — and that is *before* dead links and MCEdit parse failures. **Realistic central estimate: 12,000–16,000.** Reaching 20–25K requires retaining "3D Art Map" (6,697 records — pixel art, statues, portraits), which contradicts the stated exclusion and is poor material for a build model. Separately, "~1,000 usable vanilla structures" **understates**: the repo's own pipeline produces **1,259**.

**9.6 — FID null bias `d(d+1)/(2N)`. → REFUTED (incomplete).**
Correct leading order is **`d(d+5)/(2N)`** — the omitted `2d/N` is the mean-difference term. Verified within 1.1% for d ∈ {16, 64, 192, 768}; the old formula is ~24% low at d=16 and ~6% low at d=64. Two further corrections: **anisotropy reduces the bias by 2–10×, not "somewhat"** (0.537× / 0.375× / 0.093× for progressively steeper spectra), and **the bias is linear in Σλᵢ**, so the formula assumes unit per-coordinate variance and can err in either direction on real features. The operational conclusion (2048-dim FID is unusable at N in the low thousands; ~420 points of bias at N=5,000) **stands**.

**9.7 — "480 prompts × 4 seeds resolves ~5pp per tier; 2–3pp would need ~4× more." → REFUTED.**
~5pp is the **suite-wide** resolution (n=1,920 → 4.5pp). **Per tier the design resolves 12.8pp at best and 16–21pp** once seed clustering (ICC 0.2–0.6) is accounted for. Reaching 2–3pp from the true per-tier baseline needs **20–70×**, not 4× (n = 4,360 per arm for 3pp at p=0.5). **The correct prescription is a paired design + McNemar (5× cheaper), not more prompts.**

**9.8 — "Uni3D/OpenShape/ULIP all assume a Z-up gravity axis." → REFUTED.**
The convention is **per-checkpoint**. OpenShape's own table lists **two y-axis checkpoints** (`pointbert-vitl14-rgb`, `pointbert-vitb32-rgb`) among eight; the dataloader exposes `config.dataset.y_up`. Assuming Z-up universally silently lies on two of eight. Additionally, `random_rotate_z` during training makes **yaw/orientation unscoreable**, which the original claim did not mention. The unit-sphere/absolute-size conclusion **is** confirmed (`normalize_pc` verified in both OpenShape and ULIP source) — keep size scoring programmatic.

**9.9 — "MC-Bench and MineBench have LLMs emit Python." → REFUTED.**
Both use **JavaScript**. MC-Bench's seed prompt says "expert Minecraft builder, and JavaScript coder" and its parser searches for a ```` ```javascript ```` fence; MineBench's `voxel.exec` prompt says "You write JavaScript code that calls these runtime functions: `block(x,y,z,type)`, `box(...)`, `line(...)`", executed via node `vm.Script`.

**9.10 — "Diffusion's data-reuse half-life is ~500 epochs vs ~15 for AR." → REFUTED (the AR figure).**
AR's fitted half-life is **~31.9 epochs**, not 15. The ~15 figure is from a **different paper** (Muennighoff et al., arXiv 2305.16264, "Scaling Data-Constrained Language Models"). The correct contrast is **≈500 vs ≈32**, so diffusion's edge is overstated by roughly 2×. The sweep was also wider than stated: U ∈ {25M, 50M, 100M, **500M**} across 7M–2.5B params and up to 800 epochs. Also note the authors credit **random masking as implicit data augmentation** (AR with 16 random orderings approaches diffusion) — which suggests order-randomised AR as a cheaper alternative, and means the transfer to voxels is plausible but still unmeasured.

**9.11 — "Scaffold Diffusion validates MDLM on a dense categorical block field, and its repo is an MDLM fork." → REFUTED (both halves).**
It is **not a dense-field model**: it extracts occupied voxels into a length-1024 token sequence and **requires a pre-specified boolean occupancy map as a condition**, generating category labels only where already occupied. Its entire contribution is *avoiding* the dense grid. It is also **not text-conditioned**, trains on **1,432** samples (not 2,500), and the repo is **`fork=false`** — code-derived from MDLM, crediting it in the README. The headline metric recoverable (NLL 0.58 / perplexity 1.787 vs 3.369 / 29.05) is a **3D-sinusoidal-vs-learnable positional-encoding ablation**, not the AR comparison.
**Consequence: you have no published evidence that MDLM handles a dense ~5,000-way categorical field. Treat it as a design bet, not a validated one, and instrument accordingly.**

**9.12 — Dream-Cubed's "280M params / 2M chunks / FID 59.26 vs 59.29." → UNVERIFIED, do not cite.**
Confirmed: biome-conditional with CFG, no text pathway anywhere (`--num_classes 11`, `--cond_drop_prob 0.2`; code search for text/prompt/CLIP/caption = **0 hits**). Unverified: **280M appears nowhere** in the README or code, and in-code DiT defaults (hidden 768 / depth 6 / heads 8) compute to **~40M**. The metric is a **render-FID** ("we adapt the FID metric to assess semantic differences between real and generated world *renderings*"), not standard FID, so a bare "FID 59.26" is a category error and is not comparable to anything. The abstract says "tens of billions of tokens", not "2M chunks". **The repo has no LICENSE file.** The "discrete for controllability, not for quality" framing is independently defensible from the abstract *without* citing the FID pair — use that framing.

**9.13 — 2.5-D decomposition's "50.7 percentage points" ablation. → SUPERSEDED.**
v4 (current, announced 2026-07-14) says **28.7pp**; the edge-hardware result moved from 94.5% to **96.0%**. The authors' own repo README still quotes the stale 50.7. Also: the paper is a **preprint submitted to NAECON 2026**, not peer-reviewed, and the "76.3% best competing system" is a **self-reported comparison on the authors' own benchmark**, which their group leads. The headline six figures (94.6 / 90.3 / 76.3 / 97.6 / 160 rounds / 12 runs) are confirmed and stable.

**9.14 — CFG's failure mode in masked diffusion is "guidance touches the MASK logit." → MECHANISM REFUTED.**
The actual fault is that guided logits are **exponentiated into the rate matrix without renormalisation**, embedding the partition function `Z_w` in the rate entries and non-linearly accelerating unmasking as `w` grows ("rate explosion"). The paper's fix is a **per-column normalisation** — "achievable via a simple one-line code change." SUBS is protected because it applies `logsumexp` **after** pushing the MASK column to −inf (so `Z` is divided out), **and** because MDLM's sampler derives the unmask rate analytically from `move_chance = 1 − exp(−σ)`, so no model-side partition function can reach it. The `-inf` line alone is not what saves it. Note also the source paper (arXiv 2507.08965, ICLR 2026) tests ImageNet and QM9 only — it never evaluates MDLM or SUBS, so "SUBS structurally prevents it" remains a defensible inference, **labelled as such**.

**9.15 — "Masked diffusion = any-order AR, therefore learned/hierarchical orders apply directly." → HALF REFUTED.**
The equivalence is confirmed by three independent groups (RADD ICLR 2025; arXiv 2511.19152; Zheng et al. arXiv 2409.02908). But **learned order does not follow.** Vanilla MDM with a *univariate* schedule corresponds to a **uniformly random** order; identifying and optimising a decoding order requires **multivariate** noise schedules, which is an objective change that breaks the schedule-invariance of the MDM loss. Relatedly, a coarse-to-fine unmasking order at inference is **off-distribution** unless trained for. Also confirmed: **AR wins on held-out likelihood** — SMDM measures masked diffusion needing ~16× more compute to reach comparable validation loss, and MDLM's own OWT numbers show PPL ~23.0 vs AR ~20.9. Choose masked diffusion for **controllability, parallel decoding and repeated-data robustness**, not for likelihood.

**9.16 — "The procedural corpus has only 13 unique block ids." → REFUTED.**
It spans **278 unique palette entries corpus-wide** (`assets/vocab_procedural.json` declares size=272, n_types=191, n_orients=12); ~6.7 unique ids **per sample** (median 7, max 14). "13" is a near-maximum per-sample value. The compression ratios were also ~15–20% optimistic (263× / 250 B measured vs 313× / 209 B claimed) and are heavily inflated by air padding — against cropped structures the ratio is only ~67× for the same ~190–200 B/sample. **The "no webdataset needed" conclusion survives** (10M × 3 KB = 30 GB). Separately, framing the vocabulary as "1,300 × 300" overstates it: only **5,054 legal pairs** exist, not the 390,000 Cartesian product, and `vocab_size 2048` caps a token at 11 bits.

**9.17 — "187 shared orientation tuples" vs the repo's 549. → CONTRADICTED, unresolved.**
The 187 figure reproduces exactly for MC **1.21.8** under one specific 12-property ORIENT set — but other property sets give 137 or 103, and this repo ships a **different registry** (1,254 blocks / 34,347 states) for which `ARCHITECTURE.md` states **549** and an independent count found **269**. **Sizing an orientation head at 187 would be wrong for the registry actually shipped.** Resolve with an assert before writing the head (§5.3).

**9.18 — `FlopCounterMode` measurements of this model. → REFUTED as a method.**
On CPU, `F.scaled_dot_product_attention` dispatches to `aten::_scaled_dot_product_flash_attention_for_cpu`, which is **absent from `flop_registry`** — so attention contributes **exactly zero** and only `aten.addmm`/`aten.mm` are counted. The measured 873.70 GFLOP on the base config is ~40% below the true ~1,502 GFLOP, and it drops precisely the N²-scaling term. The **746 GMAC** analytic figure in `ARCHITECTURE.md` is correct (its accounting reproduces DiT-XL/2 at 118.4 GMAC vs the paper's 118.6). Related: the 64³-patch-2 figures circulating (88.1 TFLOP / 44× / ~70 TFLOP attention) are **mutually inconsistent** — they imply 82.4 TFLOP, or 38.7×, depending on which two you fix. The qualitative conclusion (dense 64³ is prohibitive) stands; the specific figures should not be quoted. Also note `ARCHITECTURE.md`'s wall-clock table is annotated "45–50% MFU" but the underlying arithmetic uses **300 TFLOP/s per H100 ≈ 30% MFU**. Fix the annotation.

**9.19 — "Planet Minecraft's ToU prohibits scraping, so no lawful bulk-acquisition path exists." → OVERSTATED, and the ToU is unread.**
`planetminecraft.com` and archive.org are both egress-blocked; the ToU text has not been read by any primary source. Two substantive cautions: (a) **"no lawful path exists" is false even if the ToU prohibits scraping** — seeking a licence from PMC, or from individual creators with permissive terms, is lawful, merely slow; (b) the claim conflates **contract** (ToU / scraping) with **copyright** (redistribution). The redistribution conclusion is well-founded on copyright grounds *alone* — PMC creators retain copyright — so that half is robust regardless.

**9.20 — Palette quantisation error "ΔE 15.16." → CORRECTED (metric).**
That is **CIE76**. Under **CIEDE2000** the same 337-block palette gives **mean 7.38 / p95 13.81** against uniform sRGB, and **mean 5.52 / p95 9.92** against a realistically desaturated (real-albedo) distribution — because Minecraft's palette is dense exactly where real objects live and sparse only in saturated corners. **Consequence: global nearest-neighbour is adequate and per-object k-means palette selection is over-engineering for the median asset.** Also, this repo's `block_colors.json` is a **~1.21.5** table, not 1.20.4.

---

### Immediate action list (in dependency order)

1. **Fix the falling-block allowlist** in `blocks/fixup.py` and `eval/metrics.py` (one shared constant). It currently corrupts nether builds.
2. **Switch `symmetry_x/z` to mirror-IoU.** It currently rewards air collapse.
3. **Assert the orientation-code count** and pin the registry to a *release* tag (1.21.8), not a snapshot.
4. **Correct the adaLN rationale** in `ARCHITECTURE.md` §3.2 and the MFU annotation in §3.4.
5. **Stop using vanilla structures as the quality reference distribution** — they are fragments.
6. **Add the 3-tier `game_load_valid` gate** and the 48-axis check to the sampler.
7. **Build the Cap3D point-cloud route** (80 GB, <$5, one week) — it is the only sub-$100 path to 10⁵ captioned samples.
8. **Re-ablate `air_loss_weight` at ≥100M** before committing the 8×H100 week.
9. **Stand up the LLM→DSL baseline arm.** Without it, no quality claim is meaningful, and the head-to-head is itself an unclaimed contribution.