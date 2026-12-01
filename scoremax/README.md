# Scoremax: the best-scoring solution

This folder holds the solution that finished **1st on the private leaderboard** of Kaggle [cats-and-dogs](https://www.kaggle.com/competitions/cats-and-dogs) with macro F1 **0.99836**. It lives only in the `scoremax` branch. The course solution (custom CNN, single ConvNeXt-B, report) is described in the top-level [README](../README.md) and lives in `master`.

The code here was written in five days under a deadline. It is a working record of a competition run, not a polished library. The day-by-day journal, with every submission and finding, is [LOG.md](LOG.md) (in Ukrainian).

## Result

| | Public LB | Private LB |
|---|---|---|
| Starting point: one ConvNeXt-B in22k fold with allowed label combinations (`master`) | 0.98060 | 0.97031 |
| **Final submission `d5_Q_D_in21k_all_t50_cd50.csv`** | **0.99767** | **0.99836** |
| Second selected submission `d5_Q_D_in21k_all_t40_cd50.csv` | 0.99767 | 0.99750 |
| 2nd place team | – | 0.99627 |
| 3rd place team | – | 0.99335 |

The two selected submissions are the same ensemble with a different threshold for the named animals. They differ in one label on one test photo.

## The solution in short

- **48 fine-tuned models in 9 families**: 18 EVA02-B/14 (a ViT) and 30 ConvNeXt (B, L and V2-B), all pretrained on ImageNet-22k.
- Each family is one training recipe run on the same 5 folds. Families differ in backbone, seed, mosaic mode and pseudo-labels.
- **Pseudo-labels**: confident ensemble predictions on test photos are added to the training set. They roughly quadruple the number of photos with a named animal (125 in train, about 390 more from test).
- **Masking**: a model trained with a pseudo-label set never votes on the test photos of that set, because there it only repeats the label it was given.
- **Ensembling**: mean of probabilities, equal weight per family.
- **Decoding**: thresholds 0.5 for all five labels, then the best-scoring label combination out of 11 allowed ones.

## Training recipe (`finetune.py`)

- All photos are cached once as uint8 at native resolution 375×450 (`common.py`). Resizing and augmentation run on the GPU.
- Augmentations: random crop of 0.6–1.0 of the area with aspect ratio ±25%, rotation ±15° with probability 0.5, horizontal flip, brightness and contrast ±0.2. Colours are left alone, because the named animals are told apart by coat colour.
- AdamW with layer-wise learning-rate decay, 1 epoch of warm-up, then cosine decay. BCE loss. 6 epochs.
- Photos with a named animal are repeated 3 times per epoch.
- EMA of the weights (decay 0.998). Predictions come from the EMA weights of the last epoch with horizontal-flip TTA; no checkpoint is picked by validation score.
- **Mosaic** (`--mosaic 0.5`): two photos are shrunk and tiled into a 2×2 grid, and their labels are joined with OR. This teaches "a small named animal next to another animal", which train shows in only 14 photos. By default only label combinations seen in train are produced; `--mosaic-any 1` lifts that limit.
- Steps with a non-finite loss or gradient are skipped (fp16 overflow on T4).
- Validation uses the 5 folds from `data/folds.csv`, the same split as in `master`.

## Models in the final ensemble

| Family | Runs in `results/scoremax/` | timm model | Input | Pseudo-labels | Mosaic | Models |
|---|---|---|---|---|---|---|
| EVA02-B base | `eva02b448`, `eva02b448_m`, `eva02b448_ma` | `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | 448 | – | none / train combinations / any | 1 + 2 + 5 |
| EVA02-B + r3 | `eva02b448_p3m` | same | 448 | r3 | train combinations | 5 |
| EVA02-B + r5 | `eva02b448_p5ma` | same | 448 | r5 | any | 5 |
| ConvNeXt-B base | `cnxb384` | `convnext_base.fb_in22k_ft_in1k_384` | 384 | – | none | 5 |
| ConvNeXt-B + r5 | `cnxb384_p5m` | same | 384 | r5 | train combinations | 5 |
| ConvNeXt-B + r5, seed 7 | `cnxb384_p5m_s7` | same | 384 | r5 | train combinations | 5 |
| ConvNeXt-L + r5 | `cnxl384_in22k_p5m` | `convnext_large.fb_in22k_ft_in1k_384` | 384 | r5 | train combinations | 5 |
| ConvNeXt-L + r5, seed 7 | `cnxl384_in22k_p5m_s7` | same | 384 | r5 | train combinations | 5 |
| ConvNeXtV2-B + r5 | `cnxv2b384_p5m` | `convnextv2_base.fcmae_ft_in22k_in1k_384` | 384 | r5 | train combinations | 5 |

- Learning rates: 5e-5 for EVA02-B (layer decay 0.75), 1e-4 for ConvNeXt-B, 6e-5 for ConvNeXt-L and ConvNeXtV2-B (layer decay 0.8).
- Inside the EVA02-B base family the three runs are weighted by their number of folds.
- 5-fold out-of-fold macro F1 of this ensemble recipe on train: 0.9951. The errors are 16 Cat, 19 Dog, 1 Moris and 1 Biatrix labels out of 12,260 photos.

## Pseudo-labels (`make_sub.py`, `pseudo/`)

`pseudo()` builds a set from ensemble predictions on test:

1. A photo is confident if every one of its five probabilities is below 0.1 or above 0.9.
2. For each named animal the photos are ranked by probability. The top 80% of the expected count (the sum of probabilities) are kept if they are confident and predicted positive.
3. A random sample of confident photos with no named animal (every named probability below 0.01) is added as negatives.

| Set | Photos | Moris / Motya / Biatrix labels | Built from |
|---|---|---|---|
| `r3.csv` | 2,381 | 138 / 110 / 148 | ensemble of the ConvNeXt families; labels restricted to the 8 combinations seen in train |
| `r5.csv` | 2,390 | 143 / 115 / 148 | ensemble of EVA02-B and EVA02-L; labels by threshold with the hierarchy "named animal implies its species", so new combinations are allowed |

`r1`, `r2` and `r4` are earlier rounds; `r5a` and `r5b` are two halves of `r5` used for a cross-fitting experiment. None of them is used by the final ensemble.

Restricting pseudo-labels and mosaic to the combinations seen in train turned out to be harmful: models learned that no cat except Moris can stand next to Biatrix. The later rounds and runs drop this restriction.

## Ensembling and decoding (`make_sub.py`, `blend.py`, `build_d4.py`, `build_d5.py`)

- Each run's test prediction is the mean over its folds.
- Families are averaged in probability space with equal weight. Averaging logits lets pseudo-label models dominate, because they output ±10.
- On a test photo that belongs to a family's pseudo-label set, that family gets weight 0.
- Decoding scores every allowed label combination by the sum of `logit(p) − logit(threshold)` over its positive labels and takes the best one. Allowed are the 8 combinations seen in train plus Cat+Dog+Biatrix, Cat+Dog+Motya+Biatrix and all five labels together.
- Thresholds: 0.5 for all five labels. For Cat and Dog, 0.5 gives fewer out-of-fold errors than the earlier 0.2/0.3 (30 against 38 for the 5-family ensemble).

## How the score grew

| Step | File | Public | Private |
|---|---|---|---|
| ConvNeXt-B in22k, 5 folds, EMA, named threshold 0.3 | `s2_cnxb384_5f_t30.csv` | 0.98566 | 0.98565 |
| + ConvNeXt-B with CLIP and DINOv3 pretraining | `s5_cnxb5_clip3_dinov3_t30.csv` | 0.98993 | 0.99305 |
| + masked pseudo-label models | `n2_M1_clip5_in22k5_cdv3_pseudo_masked.csv` | 0.99160 | 0.99468 |
| EVA02-B only, 4 models | `cand_E1.csv` | 0.99397 | 0.99926 |
| EVA02-B only, 9 models, probability mean, open decoding | `cand_E9.csv` | 0.99413 | 0.99832 |
| EVA02-B + ConvNeXt-B in22k, 5 families | `d4_D_evab_in22k_t40.csv` | 0.99740 | 0.99840 |
| + ConvNeXt-L (2 seeds), ConvNeXt-B seed 7, ConvNeXtV2-B: 9 families | `d5_Q_D_in21k_all_t50.csv` | 0.99759 | 0.99838 |
| Cat/Dog thresholds 0.5 (final) | `d5_Q_D_in21k_all_t50_cd50.csv` | 0.99767 | 0.99836 |

What the two leaderboards say together:

- The public part is about a third of the test set. One wrong named label costs about 0.0017 there and about 0.0009 on private; one wrong Cat/Dog photo costs about 0.00004.
- Above 0.994 the public score moves by one or two named photos, so it is a weak guide. Four earlier ensembles scored higher on private than the final one (up to 0.99951 for `d4_B_all10_t40.csv`, public 0.99596). The gap to the final file is about one named label.
- The realistic ceiling is about 0.999: 19 train photos have a Cat/Dog label that at least 80% of the models reject, and the test set has the same label noise.

## What did not help

- Lower thresholds for the named animals (0.96944 with thresholds 0.02–0.05).
- Linear heads on frozen DINOv2 embeddings (`embed.py`, `probe.py`).
- DINOv2 ViT-B fine-tuning: weaker than every ConvNeXt.
- TTA with five crops: worse out-of-fold log loss.
- EVA02-L: best on Cat/Dog, but it invents a second cat on contested photos.
- CLIP-pretrained ConvNeXt on contested photos: it loses Motya, with or without pseudo-labels.
- ViT-B AugReg in21k with pseudo-labels: the weakest of the late runs.
- Cross-fitted pseudo-label halves (`r5a`, `r5b`): same named labels as the final ensemble plus one that turned out wrong.

## Reproduce

Setup and data are the same as in the top-level README (`uv sync`, Kaggle data in `data/`). Paths can be moved with `DATA_DIR`, `OUT_DIR` and `CACHE_DIR`.

Train one family, for example ConvNeXt-B with pseudo-labels r5:

```bash
python -m scoremax.finetune --name cnxb384_p5m \
  --model convnext_base.fb_in22k_ft_in1k_384 --size 384 \
  --epochs 6 --bs 24 --lr 1e-4 --layer-decay 0.8 \
  --mosaic 0.5 --pseudo scoremax/pseudo/r5.csv \
  --val-every 0 --crops 0 --save-emb 0 --folds 0,1,2,3,4
```

- Each fold writes `fold<k>_val_ema.npy`, `fold<k>_test_ema.npy` and a log to `results/scoremax/<name>/`. Finished folds are skipped on restart.
- The exact arguments of every run are in its `args.json`; the launch commands used on Kaggle are in `launch_28*.sh` and in `LOG.md`.
- One fold takes 40–60 minutes for ConvNeXt-B and about 110 minutes for EVA02-B, ConvNeXt-L and ConvNeXtV2-B on a T4.

Build the submissions once all runs of the table above are in `results/scoremax/`:

```bash
python -m scoremax.build_d4
python -m scoremax.build_d5
```

- `build_d5` writes `results/scoremax/subs/d5_<candidate>_t<threshold>[_cd50].csv`. The final file is `d5_Q_D_in21k_all_t50_cd50.csv`; rebuilding it gives a byte-identical file.
- Both scripts also print how each candidate differs from an earlier submission (`cand_E9.csv` for `build_d4`, `d4_D_evab_in22k_t40.csv` for `build_d5`), so those files must exist in `results/scoremax/subs/`.
- Predictions and submission files are not in git.

## Files

| File | Purpose |
|---|---|
| `common.py` | paths, image cache, GPU augmentations, model creation |
| `finetune.py` | 5-fold fine-tuning: optimizer, EMA, mosaic, pseudo-labels, TTA |
| `blend.py` | collecting fold predictions, metrics, thresholds, decoding, submission files |
| `make_sub.py` | ensembling with masking, pseudo-label export, submission from a list of runs |
| `build_d4.py`, `build_d5.py` | family definitions and the candidate ensembles of 28–30.11 |
| `build_clean.py` | candidates without any pseudo-label models (not submitted) |
| `pseudo/` | pseudo-label sets r1–r5, r5a, r5b |
| `embed.py`, `probe.py` | frozen embeddings and linear heads on them |
| `post.py` | crop-TTA and fold-level analysis |
| `kaggle_job.py`, `kg.sh`, `status.py`, `watch.py` | Kaggle script kernels with the code embedded, CLI wrapper, monitoring |
| `colabx.sh`, `colab_run.py`, `colab_fg.py`, `vm.py`, `vm_setup.sh`, `pull.py` | Colab sessions: setup, foreground runs, pulling results |
| `launch_28*.sh`, `submit_d4.sh` | one-off launch and submit scripts |
| `LOG.md` | journal of the whole run |

`kg.sh` reads Kaggle credentials from `.env` in the repo root, which is not in git.
