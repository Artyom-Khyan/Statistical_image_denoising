"""Method 3: Haar wavelet + BayesShrink on the shared team split.

Run from the project root:

    python -m method3.run_dataset [--data DATASET_ROOT] [--out method3/results]

Protocol (identical to the other methods):
  * pairs come from src.dataset.discover_pairs (grayscale, 96x96 centre crop, [0,1]);
  * the decomposition depth J is chosen per noise type on the 270 calibration
    pairs only (highest mean PSNR);
  * the final scores are computed on the 30 held-out test pairs (seed 42),
    i.e. the same images every other method is scored on;
  * metrics come from src.evaluation.evaluate.
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:               # lets `python method3/run_dataset.py` work too
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.dataset import (CALIBRATION_COUNT, IMAGE_SIZE, NOISE_TYPES, SPLIT_SEED,
                         TEST_COUNT, discover_pairs, load_image, split_pairs)
from src.evaluation import evaluate
from method3.bayesshrink_haar import denoise

DEFAULT_DATA = (Path.home() / ".cache/kagglehub/datasets/goutham1208/"
                "multi-noises-for-image-denoising/versions/1")
LEVEL_GRID = (1, 2, 3, 4)
METRICS = ("MSE", "PSNR", "SSIM")


def mean_psnr(pairs, levels, size):
    """Mean PSNR of the denoised calibration images for one depth."""
    scores = []
    for clean_path, noisy_path in pairs:
        clean, noisy = load_image(clean_path, size), load_image(noisy_path, size)
        scores.append(evaluate(clean, denoise(noisy, levels)[0])["PSNR"])
    return float(np.mean(scores))


def save_example(clean, noisy, denoised, noisy_scores, denoised_scores, levels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = ["Original",
              f"Noisy\n{noisy_scores['PSNR']:.2f} dB / {noisy_scores['SSIM']:.3f}",
              f"BayesShrink (Haar, J={levels})\n"
              f"{denoised_scores['PSNR']:.2f} dB / {denoised_scores['SSIM']:.3f}"]
    for ax, img, title in zip(axes, (clean, noisy, denoised), titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA,
                    help="dataset root (the folder that contains 'dataset/')")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    ap.add_argument("--size", type=int, default=IMAGE_SIZE)
    args = ap.parse_args()

    pairs = discover_pairs(args.data)
    calibration, test = split_pairs(pairs, CALIBRATION_COUNT, TEST_COUNT, SPLIT_SEED)
    args.out.mkdir(parents=True, exist_ok=True)

    calib_rows, image_rows, summary_rows = [], [], []
    for noise in NOISE_TYPES:
        # 1) choose J on the calibration split only
        scores = {J: mean_psnr(calibration[noise], J, args.size) for J in LEVEL_GRID}
        best = max(scores, key=scores.get)
        calib_rows += [[noise, J, len(calibration[noise]), scores[J], J == best]
                       for J in LEVEL_GRID]

        # 2) evaluate once on the held-out test split
        base, den_scores, sigmas = [], [], []
        for image_index, (clean_path, noisy_path) in enumerate(test[noise]):
            clean, noisy = load_image(clean_path, args.size), load_image(noisy_path, args.size)
            den, sigma_hat, _ = denoise(noisy, best)
            sn, sd = evaluate(clean, noisy), evaluate(clean, den)
            base.append(sn); den_scores.append(sd); sigmas.append(sigma_hat)
            image_rows.append([noise, clean_path.name, best, sigma_hat,
                               *[sn[m] for m in METRICS], *[sd[m] for m in METRICS]])
            if noise == NOISE_TYPES[0] and image_index == 0:
                save_example(clean, noisy, den, sn, sd, best, args.out / "denoised.png")

        def stat(rows, m, f):
            return f([r[m] for r in rows])
        summary_rows.append([noise, best, len(test[noise]), np.mean(sigmas),
                             *[stat(base, m, np.mean) for m in METRICS],
                             *[stat(den_scores, m, np.mean) for m in METRICS],
                             *[stat(den_scores, m, statistics.stdev) for m in METRICS]])
        r = summary_rows[-1]
        print(f"{noise:16s} J={best}  PSNR {r[5]:.2f} -> {r[8]:.2f} dB   "
              f"SSIM {r[6]:.3f} -> {r[9]:.3f}")

    def write(name, header, rows):
        with (args.out / name).open("w", newline="") as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)

    write("calibration.csv", ["noise", "levels", "n_calibration", "PSNR_mean", "selected"],
          calib_rows)
    write("metrics.csv",
          ["noise", "image", "levels", "sigma_hat",
           "MSE_noisy", "PSNR_noisy", "SSIM_noisy",
           "MSE_denoised", "PSNR_denoised", "SSIM_denoised"], image_rows)
    write("summary.csv",
          ["noise", "levels", "n", "sigma_hat",
           "MSE_noisy", "PSNR_noisy", "SSIM_noisy",
           "MSE_denoised", "PSNR_denoised", "SSIM_denoised",
           "MSE_sd", "PSNR_sd", "SSIM_sd"], summary_rows)

    lines = [r"\begin{table}[H]", r"\centering",
             rf"\caption{{Haar + BayesShrink (soft thresholding): mean MSE, PSNR (dB), and SSIM on "
             rf"the {TEST_COUNT} held-out test images; $J$ chosen per noise type on the "
             rf"{CALIBRATION_COUNT} calibration images.}}",
             r"\label{tab:method3}", r"\begin{tabular}{lcccccccc}", r"\hline",
             r" & & & \multicolumn{3}{c}{Noisy} & \multicolumn{3}{c}{Denoised} \\",
             r"Noise & $J$ & $\hat{\sigma}$ & MSE & PSNR & SSIM & MSE & PSNR & SSIM \\",
             r"\hline"]
    for r in summary_rows:
        name = "JPEG" if r[0] == "jpeg" else r[0].replace("_", " ").capitalize()
        lines.append(f"{name} & {r[1]} & {r[3]:.3f} & {r[4]:.6f} & {r[5]:.2f} & "
                     f"{r[6]:.3f} & {r[7]:.6f} & {r[8]:.2f} & {r[9]:.3f} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (args.out / "table.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
