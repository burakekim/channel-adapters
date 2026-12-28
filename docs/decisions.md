# Decisions

Dated design decisions that are not derivable from the code. Newest last.

## 2026-11-12: initial design

- **Datasets.** Primary: Similar-but-Different (HF `calebrob6/similar-but-different`, 12 Sentinel-2 L2A bands, 32x32, 10 classes, CC-BY-4.0), because it was built so that RGB alone is insufficient; the adapter therefore matters. Secondary: EuroSAT (torchgeo split, 13 bands, 64x64, 10 classes, MIT), because readers know it, with the caveat that RGB-only already reaches about 98.6%.
- **Models.** Conv: `resnet50.a1_in1k` (first_conv `conv1`). ViT: `vit_small_patch16_224.augreg_in21k` (first_conv `patch_embed.proj`). Both ImageNet checkpoints adapted by timm through `adapt_input_conv`.
- **Input resolution.** Bilinear upsample to 128 px for both datasets and both models. ViT is built with `img_size=128` (64 tokens, position embedding resampled by timm). Chosen to keep a full-budget run near two to three minutes on an L40S.
- **Normalization.** Per-band mean and standard deviation computed on the training split of each dataset, applied to all bands (including the RGB-only condition).
- **Augmentation.** Horizontal and vertical flips and 90-degree rotations only.
- **Adapter initializations.** `pseudo-rgb` starts as an exact RGB selector so that at initialization it equals `rgb-only`. `split-stem` initializes the extra-band conv to zero, so at initialization it also equals `rgb-only`. `mean-rgb-init` gives every band the mean of the R, G, B kernels, scaled by 3/N like timm. `random-init` uses the module's default initialization. `warmup` uses the timm-repeat initialization, trains only the first layer and the classifier head for 3 epochs with everything else frozen, then trains everything for the remaining epochs under the same total epoch budget.
- **Optimizer.** AdamW, weight decay 0.05, cosine schedule with one warmup epoch, mixed precision, batch size 256. 20 epochs at full budget; at 10% and 1% budgets the number of epochs is scaled so the number of optimizer steps is comparable (capped).
- **Learning-rate protocol.** Four learning rates {1e-4, 3e-4, 1e-3, 3e-3} swept on Similar-but-Different at full budget with seed 0 (E1). The best validation learning rate per model and adapter is used for every other full fine-tune run, including EuroSAT. Sensitivity is reported from the full sweep.
- **Linear probe.** Frozen backbone features (global pool for ResNet, CLS token for ViT), multinomial logistic regression, inverse-regularization strength swept on validation, refit on train+val, scored on test. Mirrors the Similar but Different post.
- **Budgets and seeds.** Budgets 100%, 10%, 1% of the training split, stratified by class; seeds 0, 1, 2. EuroSAT at full budget only.
- **Convergence speed.** Defined as the first epoch at which validation accuracy reaches 95% of its final value.
- **Compute.** Slurm array on `vision-beery-l40s`; the local L40S is for smoke tests and timing. Every script is single-GPU.
- **Preview.** Public GitHub repo with GitHub Pages. The post carries `draft: true`. Remote creation waits for explicit confirmation.

## 2026-11-12: after the first full pass

- **Learning-rate grid extended for the ResNet (E1b).** In E1 the best ResNet learning rate was the top of the grid (3e-3) for every adapter, so the grid did not bracket the optimum. Added 1e-2 and 3e-2 for the ResNet only. The picker reads E1 and E1b together; any adapter whose pick changes has its E0/E2/E4 ResNet rows rerun at the new rate (run ids include the rate, so old files stay and the figure script filters to the chosen rate).
- **Figure 8 (CKA versus fine-tuning gap) dropped from the post.** Linear CKA at initialisation between the adapted first layer and the RGB first layer is about 0.7 for timm-repeat, mean-RGB and random init alike, and exactly 1 for rgb-only, pseudo-rgb and split-stem, which end up 0 to 7.5 points apart after fine-tuning. The diagnostic does not track difficulty; the numbers stay in `results/E5/` and the post says so in one sentence.
- **Numbers quoted in prose.** `make_figures.py` also writes the derived gaps (adapter minus timm-repeat, adapter minus rgb-only, spread of the non-bottleneck adapters) into `numbers.json`, so `check_numbers.py` can verify them.
- **Headline, as the data supports it.** With full fine-tuning the five full-view adapters tie within 0.9 (ResNet-50) and 1.8 (ViT-S/16) points on Similar-but-Different; `split-stem` is +0.7 over the default on both and +3.4 on the ViT at 10% labels; `pseudo-rgb` loses 4.2 / 3.6; warmup loses 0.2 / 1.1; band order spread is 0.5 / 0.6. Frozen, the tiled stem beats RGB-only on Similar-but-Different and loses on EuroSAT. The post's takeaways are limited to these statements.

## 2026-11-14: second full pass (nine options, five seeds)

- **Two options added.** `wavelength-init` gives each band the R, G or B kernel whose Sentinel-2A centre wavelength (ESA SentiWiki, S2 mission, Table 3) is nearest its own, scaled by 3/N like timm; it isolates whether position-based assignment matters. `stem-lr10` keeps timm's initialisation and trains the first layer at 10x the base learning rate; it is the common alternative to a warmup stage.
- **Five seeds everywhere.** E0, E2 and E4 use seeds 0-4; probes use 5 labelled subsets. Comparisons with timm-repeat are paired by seed (shared labelled subset) and reported with 95% t-intervals.
- **Warmups as fractions of training.** The learning-rate ramp-up is 5% of steps and the `warmup` option's first-layer-only stage is 15% of steps. Previously both were fixed numbers of epochs (1 and 3), which at 1% labels meant 1 and 3 steps out of 200. At the full budget the two definitions give identical step counts (97 and 291 of 1940 on Similar-but-Different, 64 and 192 of 1280 on EuroSAT), so only runs at 10% and 1% labels were rerun. Results at those budgets without `lr_warmup_steps` in their JSON predate the change and are excluded by `make_results.py`.
- **Learning rates.** Selected per model and option on Similar-but-Different validation (seed 0, full labels) from E1 plus E1b. Every selected rate is interior to the swept range. The same rate is used at all budgets and on EuroSAT; whether low budgets prefer other rates is not tested.
- **Dropped.** The CKA diagnostic (E5) did not separate options and is not reported. The convergence-speed metric is still logged but not reported.

## 2026-11-21: second study, a testbed with headroom and options that try to beat timm

- **Why.** With full fine-tuning on Similar-but-Different every option except the bottlenecks ties within about one point, EuroSAT is saturated (98.8-99.1), and the frozen probe cannot rank `split-stem` or `pseudo-rgb` because frozen they equal `rgb-only`.
- **So2Sat LCZ42 added.** GEO-Bench `m-so2sat` (HF `recursix/geo-bench-1.0`), Sentinel-2 bands only (B02-B08, B8A, B11, B12), 32x32, 17 balanced classes, 19,992 / 986 / 986 images. Reflectance x 10000 is stored as uint16, like the other datasets. Go/no-go (E6, 3 seeds): timm's default reaches 55.6 (ResNet-50) and 58.8 (ViT-S/16), and is 2.4 and 2.3 points above `rgb-only`, so the gate (below 80%, at least 2 points above `rgb-only`) passes. The test set is small (seed-to-seed standard deviation up to 1.8 points), so So2Sat runs use 5 seeds.
- **New protocol `stemtune`.** Backbone frozen in eval mode; only the first layer (whatever the option puts there) and the head are trained, with the fine-tune schedule. Learning rate 1e-3 for both models, the best mean validation accuracy over {1e-3, 3e-3, 1e-2} in E6s.
- **Surface reflectance.** Similar-but-Different carries the L2A offset of 1000 (its lowest values sit just above 1000 in every band); EuroSAT (L1C) and m-so2sat do not. Options that compute ratios or logs subtract it (`DN_OFFSET` in `data.py`).
- **Unlabeled data.** Options in `NEEDS_CALIB` look at 2048 unlabeled training images before training (z-scored, native size, drawn from the whole training split whatever the label budget).
- **Learning rates of new options.** Inherited from the option each one modifies (`LR_PARENT` in `run.py`); a local sweep is run only for options that survive screening.
- **Screening outcome (E7-E9).** The split-stem ablation (E7) shows that what costs timm's default is shrinking the R, G, B kernels by 3/N: `rgb-exact-tiled` (unscaled R, G, B, timm's tiling elsewhere) matches `split-stem`, while `rgb-scaled-zero` does not. Physical priors added without changing the start function (`index-stem`, `composite-stem*`, `log-*`, `act-matched-*`, `wavelength-eps*`) do not beat `split-stem`. Decorrelating the extra bands does: `spectral-residual` (residuals on R, G, B) and, more so, `spectral-whiten` (Gram-Schmidt in wavelength order, so each band keeps only what R, G, B and the shorter extra bands do not explain). The decorrelation, not the epsilon start, is what helps (`spectral-residual-eps0` performs the same as `spectral-residual`).
- **Confirmed (E10, E11; 5 seeds, paired 95% intervals).** On Similar-but-Different, `spectral-whiten` beats timm's default in all eight settings (fine-tune at 100/10/1% labels and stemtune, both models): +1.4 and +2.7 points with all labels, +3.8 and +7.5 at 10%, +2.8 and +4.2 at 1%, +4.3 and +3.1 frozen (ResNet-50, ViT-S/16). It also beats `split-stem` in seven of eight. On So2Sat no option separates from timm's default (intervals of 2-5 points); `spectral-whiten`'s point estimates are positive in all four settings.
- **Not tuned.** New options use the parent's learning rate. For `spectral-residual` on the ResNet, E10lr gives a higher validation accuracy at 0.3x the rate, so the gains above may be conservative.

## 2026-11-27: round 3 (plan in docs/round3_plan.md)

- **So2Sat with official splits.** `so2sat-lcz`: Hugging Face `zhu-xlab/So2Sat-LCZ42` v4. Test = `testing.h5`
  (24,188 images, eastern halves of 10 held-out cities); validation = a stratified 5k of `validation.h5`
  (western halves of the same cities); training = a stratified 50k of `training.h5` (352k, 42 other cities), plus a
  disjoint random 150k of `training.h5` as an unlabeled pool (`pool_x.npy`) for the label-free phase. 10 Sentinel-2
  bands, reflectance x 10000 as uint16. BigEarthNet was not added: ~66 GB and multi-label, and So2Sat already gives a
  test set above 20k.
- **Segmentation stretch: DL4GAM Alps.** Chosen among torchgeo's Sentinel-2 segmentation datasets because (i) it has
  all 13 bands at a common 10 m grid, (ii) the small version is 5.8 GB with fixed geographic splits (by glacier),
  (iii) the physics favours multispectral input: shortwave infrared separates ice and snow from cloud and bright
  rock, so all-band input should beat RGB (checked: the gate). Alternatives: Cloud Cover Detection has only 4 bands;
  SeasoNet (1.7M patches) and SEN12MS (500 m MODIS labels) are too big or too coarse for one round. Patches are
  averaged 2 x 2 to 128 px (20 m) to keep the cost of a run near 1-2 minutes; split 1 of the five provided.
- **Label-free phase.** Learning rates per objective were selected on SBD probe validation; on So2Sat the same rate
  was used (not re-tuned). Downstream evaluations of a label-free checkpoint use the learning rate selected for the
  same input option without the phase, so the comparison isolates the phase.

## 2026-11-27: consolidating with Caleb's frozen-encoder report

- **Why.** Caleb's report (frozen adapters, label fractions 2-100%, his probe head) and our overnight study measure the same options with different heads, fractions and names. Four cells did not reproduce (RGB-only probe on ResNet-50, PCA to 3, timm on RGB+NIR untrained, the alternating schedule), and the most likely cause is the head. His code is not available to us (no fork, nothing on disk); only his report is.
- **His head, exactly.** `probe_l2: harness` reproduces `geo_eval_harness.linear.LogisticRegression` (torchgeo/geo-eval-harness, commit 55ef3c3) in `harness_head.py`: raw features, no standardisation, objective mean CE + 0.5/(C n) ||W||², bias unpenalised, L-BFGS with 1000 iterations, history 10, tolerance 1e-5, 40 values of C from 1e-6 to 1e4, C chosen on validation, refit on the training subset only. It applies to probes and to the frozen protocol's head refit; the run id carries `l2harness`. `probe_l2: caleb` (round 3, P5) keeps our standardised head and only borrows his grid, so the two together separate the grid from the head. Experiments C1-hprobe (both datasets, both inputs) and C1-hfr.
- **His label fractions.** `EPOCHS_FOR_BUDGET` now includes 50 / 20 / 5 / 2% with his epoch counts (32 / 62 / 123 / 162), between our 100 / 10 / 1%. The frozen protocol keeps 485 steps at every fraction, as in his report. Experiments C2-ft, C2-ft-nir, C2-fr fill his fractions for the options both studies share plus spectral-whiten. Learning rates are the ones selected at 100% (our protocol); his re-selection from {0.1x, 1x, 10x} per fraction is not reproduced.
- **One CSV.** `export_runs.py` also exports R1/R3/R4/R5/C1/C2 and adds `source`, `caleb_name`, `caleb_input`, `probe_head`, `C`, with his option names mapped from ours (`CALEB_NAMES`), so one pivot holds both studies once his rows arrive with `source = caleb`.
- **RGB+NIR band order.** With his head, RGB only, timm on all bands and PCA reproduce within 0.2-1.1 points, but timm on RGB+NIR stays 2.2-2.5 points above his (65.4 / 63.1 vs 62.9 / 60.9). Our `rgbnir` keeps the native order B02, B03, B04, B08, so timm's tiling puts the R kernel on blue and the B kernel on red; his input is B04, B03, B02, B08. Added `rgbnir-c` (his order); C1-nirc and C2-ft-nirc rerun the RGB+NIR probes and fine-tunes under it. Earlier RGB+NIR rows keep `rgbnir`.
- **Not changed.** The round-3 report stays with the round-3 session; the recommendation is to add it as a section of `overnight_report.md` and to append to `overnight_runs.csv` rather than write a third report and CSV.
