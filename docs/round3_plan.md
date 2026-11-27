# Round 3 plan (2026-11-27, written before launching)

Branch `round3-20261127`, from `overnight-20261127`. Budget: 12 hours of wall time from 13:15 Eastern; no new
launches after 00:45; report by 01:15. GPUs: shared partitions (lab-free, preemptible) plus the lab
partitions and one local A100. Expect 15–25 GPUs at a time, so about 150–250 GPU-hours of capacity; the plan
below needs about 75, which leaves room for queueing, preemption and a second pass where something works.

Costs are estimated from overnight wall times (fine-tune on Similar-but-Different: ~2.5 min; frozen protocol:
~1 min; probe: ~0.4 min; one label-free step costs about one supervised step).

## Priority 1: label-free adaptation of the whole network (~25 GPU-hours)

A label-free phase updates every parameter (adapter and backbone) on the unlabeled training images, then the
model is evaluated exactly as before: linear probe, frozen + adapter, full fine-tune, at 100%, 10% and 1% labels.

Objectives
- `distill`: a frozen copy of the RGB model sees R, G, B; the student sees all bands; cosine loss on pooled
  features. `distill-patch`: the same on every spatial position / patch token.
- `bandpred`: a random half of the non-RGB bands is set to its mean; a linear decoder on the final feature map
  predicts all bands at native resolution; loss on the hidden bands. `maskpatch`: random input patches (all
  bands) are masked and predicted.
- `consist`: two views with different random band subsets (and augmentations); the student matches an EMA
  teacher (BYOL-style predictor). `consist-anchor`: plus the RGB distillation term to prevent collapse.
- `distill+bandpred`: the sum.

Stages
1. Screening (seed 0): 7 objectives x 3 learning rates x 2 models at 2,000 steps, input `spectral-whiten`;
   selection by linear-probe validation accuracy, then one 10%-label fine-tune per objective. ~4 GPU-h.
2. Main (seeds 0-2, paired with existing baselines): best objective at 500 / 2,000 / 10,000 steps; at 2,000
   steps also with `timm-repeat` and `split-stem` inputs, and the second-best objective. Each seed runs the
   label-free phase once and then all nine evaluations. ~15 GPU-h.
3. Controls: (i) compute-matched: no label-free phase, the same number of extra supervised fine-tune steps;
   (ii) label-free phase with the non-RGB bands hidden (adapting to the domain only); (iii) after every
   label-free phase, a probe through the original RGB first layer on RGB only (forgetting) and a probe with the
   extra bands mean-imputed (does the model ignore them?). ~4 GPU-h.
4. If time allows: more unlabeled data on So2Sat (its 352k-image training pool), see Priority 2.

## Priority 2: second and third datasets (~20 GPU-hours)

- So2Sat LCZ42 with its official splits (v4 on Hugging Face): 24,119 test images (cities held out from
  training), 17 classes, 10 Sentinel-2 bands. Training: a stratified 50k subset of the 352k training pool,
  validation: 5k from the official validation split (same 10 cities as test, western halves). Gate: all bands
  must beat RGB only clearly (as on SBD).
- BigEarthNet was considered: the full S2 archive is ~66 GB and multi-label; So2Sat already gives the 20k+ test
  set the brief asks for, so BigEarthNet is the next dataset if this round shows something worth confirming.
- Segmentation (stretch): only if Priorities 1-3 finish early; otherwise listed as not run with its cost.
- Methods: timm-repeat, split-stem, spectral-whiten, the 4-composite ensemble (probe), the best Priority 1
  method. Each trained method gets its own learning-rate sweep (4 rates, seed 0, validation). 5 seeds,
  100% and 10% labels, frozen + adapter and full fine-tune.
- Transfer of the whitening: the transform fitted on Similar-but-Different's training pixels, applied to
  So2Sat (its 10 bands are a subset), and fitted on EuroSAT, applied to Similar-but-Different.

## Priority 3: composites with training (~15 GPU-hours)

- K = 4 composites (natural, colour-infrared, SWIR, agriculture) through one shared backbone, embeddings
  concatenated; per-view trainable 1x1 projection (initialised at the composite) = the "adapter per view";
  frozen backbone + adapter, and full fine-tune; also mean-pooled embeddings.
- Learned composites = the same with the projections free to change; fixed composites = projections frozen.
- Matched compute: spectral-whiten fine-tuned for 4x the steps.

## Priority 4: why the decorrelation works (~5 GPU-hours)

Gram-Schmidt in reverse and in two random band orders, ZCA whitening of the RGB residuals of the extra bands,
residuals rescaled to unit variance; frozen and fine-tuned, 10% labels, 5 seeds, both models.

## Priority 5: Caleb's numbers (~3 GPU-hours)

- ViT-S/16 per-pixel MLP and 1x1 conv: extend the frozen learning-rate grid to 0.3 and 1.0; rerun 5 seeds if
  the selection moves.
- A probe head with 40 values of C (1e-6 to 1e4, as in his report), rerun RGB-only, PCA, RGB+NIR, timm.
- Alternating schedule: one continuous learning-rate schedule across rounds instead of a fresh warmup and
  cosine per round; more rounds.

## Outputs

`results/round3_report.md`, generated tables and figures, `results/round3_runs.csv`, and a zip with report,
tables, figures, code and CSV.
