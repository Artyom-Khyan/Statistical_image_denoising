# Statistical Methods of Image Denoising

Three team members compare statistical image-denoising methods using the same paired dataset, split, preprocessing, and evaluation metrics.

## Project structure

```text
src/
  dataset.py       Dataset pairing, image loading, and fixed 270/30 split
  evaluation.py    Shared MSE, PSNR, and SSIM
MarkovRandomFields/ MRF/MAP implementation and its results/
method2/           Reserved for the second method
method3/           Haar + BayesShrink implementation and its results
statistical_methods_image_denoising.tex
```

## Shared data and metrics

The Kaggle dataset contains 300 clean images and matching noisy versions for seven noise types. `src/dataset.py` matches files by name, loads grayscale center crops normalized to `[0,1]`, and returns a reproducible 270-pair calibration split and 30-pair held-out test split using seed 42. All three methods must use this same split.

```python
from src.dataset import discover_pairs, load_image, split_pairs
from src.evaluation import evaluate

pairs = discover_pairs(dataset_root)
calibration_pairs, test_pairs = split_pairs(pairs, seed=42)
scores = evaluate(clean_image, reconstructed_image)
```

`evaluate` returns `MSE`, `PSNR` in dB, and `SSIM`. Inputs must be aligned, same-shaped grayscale arrays normalized to `[0,1]`. Use only the 270-pair calibration set for estimating parameters and choosing method settings. Reserve all 30 test pairs for final evaluation.

## Method 1: MRF/MAP

The MRF implementation uses noise-specific likelihoods, compares quadratic and smoothed absolute-value priors, and minimizes the explicit MAP energy with L-BFGS-B.

From the project root:

```bash
python -m pip install numpy pillow scipy scikit-image matplotlib kagglehub
python -c 'import kagglehub; print(kagglehub.dataset_download("goutham1208/multi-noises-for-image-denoising"))'
python -m MarkovRandomFields.denoising
```

The results are saved in `MarkovRandomFields/results/`.

## Method 2: Maximum Likelihood Estimation (MLE)

Method 2 treats image denoising as a statistical estimation problem. It uses noise-specific likelihood models to estimate clean pixel intensities from local neighborhoods. Noise parameters are estimated using calibration image pairs, and the resulting estimators are applied to the test images.

From the project root:
```bash
python -m pip install numpy pandas opencv-python scipy scikit-image kagglehub
python -c 'import kagglehub; print(kagglehub.dataset_download("goutham1208/multi-noises-for-image-denoising"))'
python mle_implementation.py
```

The results are saved in dataset/mle_results_280_20_seed42/: estimated_parameters.csv contains estimated noise parameters, per_image_metrics.csv contains test metrics, summary_metrics.csv contains aggregate results, split_manifest.csv records the calibration/test split, and reconstructions/ contains the denoised test images.

## Method 3: Haar + BayesShrink

Method 3 uses Haar wavelets with BayesShrink soft thresholding. It selects a decomposition level separately for each noise type using the 270 calibration pairs, then reports results on the 30 held-out test pairs.

From the project root:

```bash
python -m pip install numpy pillow scikit-image matplotlib kagglehub
python -c 'import kagglehub; print(kagglehub.dataset_download("goutham1208/multi-noises-for-image-denoising"))'
python -m method3.run_dataset
```

The results are saved in `method3/results/`: `calibration.csv` records the level selection, `metrics.csv` contains per-image test metrics, `summary.csv` contains aggregate metrics, and `table.tex` is the LaTeX summary table. `denoised.png` shows an example Gaussian-noise test image before and after denoising. To use a dataset stored elsewhere, pass its root with `--data DATASET_ROOT`.
