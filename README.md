# HemaZoom

**Same Size, Different Fate: Non-Contrast CT Deep Learning for Hematoma Expansion at Similar Baseline Volumes**

HemaZoom predicts hematoma expansion from the baseline non-contrast head CT of patients
with spontaneous intracerebral hemorrhage. On the native scan grid, it locates the largest
3D baseline hematoma connected component, identifies the axial slice with the largest
component area, and samples three 96 mm planes along the scan axis (that slice and ±5 mm)
at 0.5 mm in-plane spacing, each displayed in three HU windows and resized to 224 × 224.
One ImageNet-initialised DenseNet161 scores the three planes, and the patient probability
is the mean of the three plane probabilities.

This repository contains preprocessing (including the `--mask-outside-hematoma` switch for
the hematoma-only comparator), five-fold cross-validation (with an inner validation split),
five-fold ensemble inference, main discrimination/calibration/DCA metrics, volume-conditional
analyses (equal-volume concordance, within-stratum tertile trends, optional spline OR), and
class activation maps (CAM). It does not include patient data or trained model weights.

## Scope

Included in this repository:
- HemaZoom preprocessing, five-fold training (`seed=42`, repeatable with `--set train.seed=142`
  or `242`), and hematoma-only masking (`--mask-outside-hematoma`);
- Pooled out-of-fold evaluation, frozen external evaluation (with blind prediction and
  post-freeze `--labels` merge), and fixed-slope calibration-in-the-large;
- Volume-conditional evaluation (`evaluation.volume_conditional`: equal-volume concordance,
  within-stratum tertile expansion rates / Cochran–Armitage trend tests, and optional
  natural cubic spline logistic regression);
- 7 × 7 CAM spatial enrichment and mismatch-mask control (`evaluation.cam`), plus nnU-Net v2
  automatic-localisation configuration (`docs/segmentation.md`) and a synthetic smoke test.

Excluded from this repository (available from the corresponding authors upon reasonable request):
- Alternative input comparators (whole-slice, resampled-grid, and background-softened models)
  and Supplementary Fig. S1 exploratory architectures/radiomics fusion;
- nnU-Net segmentation weights and training code, the 40-case reader-study interface, and
  publication-figure layout scripts.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Optional, only needed for `evaluation.volume_conditional --spline`:
pip install -r requirements-analysis.txt
```

Tested with Python 3.13.9, PyTorch 2.7.1 and CUDA 12.6. ImageNet DenseNet161 weights are
downloaded by torchvision on first use; to use a local copy, set `model.pretrained` in
`configs/hemazoom.json` to the `.pth` file.

## Input data

* Baseline CT as NIfTI in Hounsfield units and a binary hematoma mask with the same
  geometry, named `<case_id>.nii.gz` in an image folder and a mask folder. The study used
  manually delineated masks; see `docs/segmentation.md` for the nnU-Net settings used for
  automatic localisation.
* A CSV with `case_id` and `label` (1 = expansion, 0 = no expansion; optional for blind
  external inference). An optional `stratum` column can be used to stratify the folds.
* `preprocess.row_flip_case_ids` in `configs/hemazoom.json` optionally lists case IDs whose
  pixel-array row orientation disagrees with the header geometry and needs paired CT/mask
  row flipping.

The exact fold assignment used in the paper is not included; `hemazoom.folds` generates a
stratified five-fold split with an inner validation split.

## Workflow

```bash
CFG=configs/hemazoom.json

# 1. preprocessing (add --mask-outside-hematoma for the hematoma-only comparator)
python -m preprocess.run --config $CFG --cases dev_cases.csv --images dev/images --masks dev/masks --out work/dev

# 2. five-fold split (with inner validation split)
python -m hemazoom.folds --config $CFG --cases dev_cases.csv --out work/folds.csv

# 3. training (repeat with --set train.seed=142 or 242 for additional seeds)
python -m hemazoom.train --config $CFG --index work/dev/index.csv --folds work/folds.csv --out runs/hemazoom

# 4. out-of-fold evaluation; also fits the thresholds and calibration used for external data
python -m evaluation.cross_validation --config $CFG --runs runs/hemazoom --index work/dev/index.csv \
    --folds work/folds.csv --out results/cv

# 5. volume-conditional analyses (equal-volume concordance, tertile trends, optional --spline)
python -m evaluation.volume_conditional --config $CFG --predictions results/cv/oof_predictions.csv \
    --out results/cv_volume --mode development --tertiles

# 6. external cohort (blind prediction before merging outcome labels)
python -m preprocess.run --config $CFG --cases ext_unlabelled.csv --images ext/images --masks ext/masks --out work/ext
python -m hemazoom.predict --config $CFG --index work/ext/index.csv --runs runs/hemazoom \
    --deployment results/cv/deployment.json --out results/external_predictions.csv
python -m evaluation.external --config $CFG --predictions results/external_predictions.csv \
    --deployment results/cv/deployment.json --labels ext_labels.csv --out results/external
python -m evaluation.volume_conditional --config $CFG --predictions results/external_predictions.csv \
    --out results/external_volume --mode external --label-column label

# 7. class activation maps
python -m evaluation.cam --config $CFG --index work/dev/index.csv --folds work/folds.csv --runs runs/hemazoom \
    --deployment results/cv/deployment.json --out results/cam
```

## Model and training settings

| Setting | Value |
| --- | --- |
| Input | 3 planes (largest-component peak-area slice and ±5 mm) × 3 windows (0–80, −20–180, −150–230 HU), 96 × 96 mm at 0.5 mm in-plane spacing, resized to 224 × 224 |
| Network | DenseNet161 shared by the three planes, global average pooling, one linear output |
| Loss | Binary cross-entropy, label smoothing 0.05 |
| Optimiser | AdamW, learning rate 1e-4, weight decay 0.03 |
| Schedule | 20 epochs, warm-up in the first epoch, then cosine decay |
| Batch | 4 patients, gradients accumulated to 16 patients per update |
| Augmentation | Horizontal flip, rotation ±10°, translation ±5% |
| Checkpoint | Exponential moving average weights; epoch with the lowest unsmoothed inner-validation BCE |
| Seed | 42 (main model; 142 and 242 for seed stability) |
| External use | Mean of the five fold models; thresholds and calibration taken from the development cohort |

## Model weights and data availability

The trained model weights and de-identified clinical and imaging data are not publicly
available because of patient privacy and ethical restrictions, but are available from the
corresponding authors upon reasonable request. Place the five fold checkpoints as `runs/hemazoom/fold1/model.pt`
… `fold5/model.pt` and run step 6.

## Smoke test

```bash
python -m tests.smoke_test --work work/smoke --epochs 1
```

Runs the whole workflow (including hematoma-only masking, blind external label merge,
volume-conditional concordance/tertiles, and CAM) on 12 synthetic cases on CPU in a few
minutes. Add `--workers 0` if multiprocessing is not available.

## License

MIT, see `LICENSE`.
