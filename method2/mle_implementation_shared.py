#!/usr/bin/env python3
"""
MLE-based image denoising experiment using the shared project pipeline.

Expected project layout:
    project_root/
        mle_implementation.py
        src/
            dataset.py
            evaluation.py
        dataset/
            original/
            noises/
                gaussian/
                salt_and_pepper/
                speckle/
                quantization/
                multiplicative/
                poisson/
                jpeg/

The script uses the shared grayscale [0,1] loader, filename pairing,
270/30 split (seed 42), and evaluation function.
"""

from pathlib import Path
import math

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import digamma

from src.dataset import (
    NOISE_TYPES,
    discover_pairs,
    split_pairs,
    load_image,
)
from src.evaluation import evaluate


# ---------------------------- USER SETTINGS ----------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "mle_results"

WINDOW_SIZE = 3
INTENSITY_THRESHOLD = 20.0 / 255.0

# Keep the shared project's category order.
NOISE_CATEGORIES = list(NOISE_TYPES)


# ---------------------------- IMAGE HELPERS ----------------------------

def load_pair(clean_path, noisy_path):
    """Load an aligned clean/noisy pair using the shared preprocessing."""
    clean = load_image(clean_path)
    noisy = load_image(noisy_path)

    if clean.shape != noisy.shape:
        raise ValueError(
            f"Shape mismatch for {clean_path.name}: "
            f"clean={clean.shape}, noisy={noisy.shape}"
        )

    return clean, noisy


def save_image(path, image):
    """Save a normalized grayscale image as an 8-bit PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image_u8 = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(path), image_u8):
        raise IOError(f"Could not save image: {path}")


def local_mean(image, window_size=WINDOW_SIZE):
    """Local arithmetic mean, using the original MLE implementation's blur."""
    return cv2.blur(
        image.astype(np.float32),
        (window_size, window_size)
    ).astype(np.float64)


def iter_pair_arrays(pairs):
    """Yield filename, clean image, noisy image for a list of path pairs."""
    for clean_path, noisy_path in pairs:
        clean, noisy = load_pair(clean_path, noisy_path)
        yield clean_path.name, clean, noisy


def concatenate_valid(values):
    if values.size == 0:
        raise RuntimeError(
            "No valid calibration observations for parameter fitting."
        )
    return values


# ---------------------------- CALIBRATION ----------------------------

def estimate_gaussian(calibration):
    """Estimate additive residual mean and standard deviation."""
    residual_sum = 0.0
    residual_sq_sum = 0.0
    count = 0

    for _, x, y in iter_pair_arrays(calibration):
        residual = (y - x).ravel()
        residual_sum += float(np.sum(residual))
        residual_sq_sum += float(np.dot(residual, residual))
        count += residual.size

    bias = residual_sum / count
    variance = max(residual_sq_sum / count - bias * bias, 0.0)
    sigma = math.sqrt(variance)

    return {
        "sigma": sigma,
        "residual_mean": bias,
        "n_observations": count,
    }


def estimate_multiplicative(calibration):
    """Estimate mean and standard deviation of Y/X ratios."""
    ratios = []

    for _, x, y in iter_pair_arrays(calibration):
        mask = (
            (x > INTENSITY_THRESHOLD)
            & (y > 0.0)
            & (y < 1.0)
        )
        ratios.append(concatenate_valid((y[mask] / x[mask]).ravel()))

    r = np.concatenate(ratios)

    return {
        "mu": float(np.mean(r)),
        "sigma": float(np.std(r, ddof=0)),
        "n_valid_ratios": int(r.size),
    }


def estimate_quantization(calibration):
    """Fit Y = slope*X + intercept + residual on calibration pairs."""
    sx = sy = sxx = sxy = 0.0
    n = 0

    for _, x, y in iter_pair_arrays(calibration):
        xf = x.ravel()
        yf = y.ravel()

        sx += float(np.sum(xf))
        sy += float(np.sum(yf))
        sxx += float(np.dot(xf, xf))
        sxy += float(np.dot(xf, yf))
        n += xf.size

    denom = n * sxx - sx * sx
    if abs(denom) < 1e-12:
        raise RuntimeError(
            "Cannot fit quantization affine model: singular design."
        )

    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n

    rss = 0.0
    for _, x, y in iter_pair_arrays(calibration):
        residual = y - (slope * x + intercept)
        rss += float(np.sum(residual ** 2))

    sigma = math.sqrt(rss / n)

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "sigma": sigma,
        "n_observations": n,
    }


def estimate_salt_pepper(calibration):
    """
    Estimate impulse probabilities among clean pixels strictly inside (0,1).
    Noisy endpoint values 0 and 1 are treated as impulse observations.
    """
    n_eligible = 0
    n_zero = 0
    n_one = 0

    for _, x, y in iter_pair_arrays(calibration):
        eligible = (x > 0.0) & (x < 1.0)

        n_eligible += int(np.count_nonzero(eligible))
        n_zero += int(np.count_nonzero(eligible & (y == 0.0)))
        n_one += int(np.count_nonzero(eligible & (y == 1.0)))

    if n_eligible == 0:
        raise RuntimeError(
            "No eligible pixels for salt-and-pepper estimation."
        )

    return {
        "p0": n_zero / n_eligible,
        "p1": n_one / n_eligible,
        "n_eligible": n_eligible,
    }


def estimate_speckle(calibration):
    """Estimate Gamma multiplicative-noise shape from Y/X ratios."""
    ratios = []

    for _, x, y in iter_pair_arrays(calibration):
        mask = (
            (x > INTENSITY_THRESHOLD)
            & (y > 0.0)
            & (y < 1.0)
        )
        ratios.append(concatenate_valid((y[mask] / x[mask]).ravel()))

    r = np.concatenate(ratios)
    mean_r = float(np.mean(r))
    mean_log_r = float(np.mean(np.log(r)))

    # Gamma(shape=L, scale=1/L) MLE equation:
    # log(L) - digamma(L) = log(mean(r)) - mean(log(r)).
    rhs = math.log(mean_r) - mean_log_r

    if rhs <= 0:
        shape = 1e8
    else:
        def equation(L):
            return math.log(L) - float(digamma(L)) - rhs

        shape = float(brentq(equation, 1e-3, 1e8))

    return {
        "L": shape,
        "ratio_mean": mean_r,
        "n_valid_ratios": int(r.size),
    }


def estimate_all_parameters(category, calibration):
    if category in ("gaussian", "jpeg"):
        return estimate_gaussian(calibration)

    if category == "multiplicative":
        return estimate_multiplicative(calibration)

    if category == "poisson":
        # No global parameter is fitted for this local-constant Poisson MLE.
        return {
            "model": "ordinary_poisson_local_constant",
            "assumption": "E[Y|X=x]=Var(Y|X=x)=x",
        }

    if category == "quantization":
        return estimate_quantization(calibration)

    if category == "salt_and_pepper":
        return estimate_salt_pepper(calibration)

    if category == "speckle":
        return estimate_speckle(calibration)

    raise ValueError(f"Unknown noise category: {category}")


# ---------------------------- RECONSTRUCTION ----------------------------

def denoise_gaussian_or_jpeg(noisy, params):
    # Local-constant Gaussian MLE.
    # JPEG is treated as an additive-Gaussian approximation.
    return local_mean(noisy)


def denoise_multiplicative(noisy, params):
    """
    Model:
        Y_j | x ~ Normal(mu*x, sigma^2*x^2)

    The positive MLE solves:
        m*sigma^2*x^2 + mu*S*x - S2 = 0,
    where S=sum(y_j), S2=sum(y_j^2), and m is the window size.
    """
    y = noisy.astype(np.float64)

    k = WINDOW_SIZE
    m = float(k * k)

    S = cv2.boxFilter(
        y, -1, (k, k), normalize=False,
        borderType=cv2.BORDER_REFLECT
    )
    S2 = cv2.boxFilter(
        y * y, -1, (k, k), normalize=False,
        borderType=cv2.BORDER_REFLECT
    )

    mu = max(float(params["mu"]), 1e-8)
    sigma = max(float(params["sigma"]), 1e-8)

    A = m * sigma * sigma
    B = mu * S
    discriminant = np.maximum(B * B + 4.0 * A * S2, 0.0)
    denominator = B + np.sqrt(discriminant)

    estimate = np.divide(
        2.0 * S2,
        denominator,
        out=np.zeros_like(S2, dtype=np.float64),
        where=denominator > 1e-12,
    )

    return np.clip(estimate, 0.0, 1.0)


def denoise_poisson(noisy):
    # For a common local Poisson intensity theta, the MLE is mean(y_j).
    return local_mean(noisy)


def denoise_quantization(noisy, params):
    slope = float(params["slope"])
    intercept = float(params["intercept"])

    if abs(slope) < 1e-8:
        raise RuntimeError(
            "Estimated quantization slope is too close to zero."
        )

    return np.clip(
        (local_mean(noisy) - intercept) / slope,
        0.0,
        1.0,
    )


def denoise_salt_pepper(noisy):
    y = noisy.astype(np.float32)

    valid = ((y > 0.0) & (y < 1.0)).astype(np.float32)
    k = WINDOW_SIZE

    numerator = cv2.boxFilter(
        y * valid,
        -1,
        (k, k),
        normalize=False,
        borderType=cv2.BORDER_REFLECT,
    )
    denominator = cv2.boxFilter(
        valid,
        -1,
        (k, k),
        normalize=False,
        borderType=cv2.BORDER_REFLECT,
    )

    mean_valid = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 0,
    )

    # Median fallback for windows containing only endpoint values.
    median = cv2.medianBlur(y, k)

    result = np.where(np.isfinite(mean_valid), mean_valid, median)
    return np.clip(result.astype(np.float64), 0.0, 1.0)


def denoise_speckle(noisy, params):
    # For a unit-mean Gamma multiplicative factor, the local likelihood
    # is maximized at the arithmetic mean of the observations.
    return local_mean(noisy)


def reconstruct(category, noisy, params):
    if category in ("gaussian", "jpeg"):
        result = denoise_gaussian_or_jpeg(noisy, params)
    elif category == "multiplicative":
        result = denoise_multiplicative(noisy, params)
    elif category == "poisson":
        result = denoise_poisson(noisy)
    elif category == "quantization":
        result = denoise_quantization(noisy, params)
    elif category == "salt_and_pepper":
        result = denoise_salt_pepper(noisy)
    elif category == "speckle":
        result = denoise_speckle(noisy, params)
    else:
        raise ValueError(f"Unknown noise category: {category}")

    return np.clip(np.asarray(result, dtype=np.float64), 0.0, 1.0)


# ---------------------------- MAIN EXPERIMENT ----------------------------

def main():
    if WINDOW_SIZE <= 0 or WINDOW_SIZE % 2 == 0:
        raise ValueError("WINDOW_SIZE must be a positive odd integer.")

    # The shared function checks that all filenames match across categories
    # and returns the same seeded filename split for every noise type.
    pairs = discover_pairs(PROJECT_ROOT)
    calibration, test = split_pairs(pairs)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reconstruction_root = OUTPUT_DIR / "reconstructions"
    reconstruction_root.mkdir(parents=True, exist_ok=True)

    parameter_rows = []
    metric_rows = []
    manifest_rows = []

    for category in NOISE_CATEGORIES:
        print(f"\n{'=' * 70}\nProcessing: {category}\n{'=' * 70}")

        calibration_pairs = calibration[category]
        test_pairs = test[category]

        print(
            f"Calibration: {len(calibration_pairs)} | "
            f"Test: {len(test_pairs)}"
        )

        for clean_path, _ in calibration_pairs:
            manifest_rows.append({
                "category": category,
                "image_key": clean_path.name,
                "split": "calibration",
            })

        for clean_path, _ in test_pairs:
            manifest_rows.append({
                "category": category,
                "image_key": clean_path.name,
                "split": "test",
            })

        params = estimate_all_parameters(category, calibration_pairs)
        print("Estimated parameters:", params)

        parameter_rows.append({"category": category, **params})

        category_output = reconstruction_root / category
        category_output.mkdir(parents=True, exist_ok=True)

        for index, (clean_path, noisy_path) in enumerate(test_pairs, start=1):
            clean, noisy = load_pair(clean_path, noisy_path)

            denoised = reconstruct(category, noisy, params)

            # Use the shared evaluation implementation on floating-point
            # grayscale arrays in [0,1]. Do not round before evaluation.
            noisy_metrics = evaluate(clean, noisy)
            denoised_metrics = evaluate(clean, denoised)

            metric_rows.append({
                "category": category,
                "image_key": clean_path.name,
                "noisy_mse": noisy_metrics["MSE"],
                "denoised_mse": denoised_metrics["MSE"],
                "mse_gain": noisy_metrics["MSE"] - denoised_metrics["MSE"],
                "noisy_psnr": noisy_metrics["PSNR"],
                "denoised_psnr": denoised_metrics["PSNR"],
                "psnr_gain": denoised_metrics["PSNR"] - noisy_metrics["PSNR"],
                "noisy_ssim": noisy_metrics["SSIM"],
                "denoised_ssim": denoised_metrics["SSIM"],
                "ssim_gain": denoised_metrics["SSIM"] - noisy_metrics["SSIM"],
            })

            # Shared dataset uses flat .jpg filenames, so filename is unique.
            output_path = category_output / f"{clean_path.stem}.png"
            save_image(output_path, denoised)

            if index % 5 == 0 or index == len(test_pairs):
                print(f"  Reconstructed {index}/{len(test_pairs)} test images")

    # ---------------------------- SAVE RESULTS ----------------------------

    params_df = pd.DataFrame(parameter_rows)
    metrics_df = pd.DataFrame(metric_rows)
    manifest_df = pd.DataFrame(manifest_rows)

    summary_df = (
        metrics_df
        .groupby("category", as_index=False)
        .agg(
            n_test=("image_key", "count"),
            mean_noisy_mse=("noisy_mse", "mean"),
            mean_denoised_mse=("denoised_mse", "mean"),
            mean_mse_gain=("mse_gain", "mean"),
            mean_noisy_psnr=("noisy_psnr", "mean"),
            mean_denoised_psnr=("denoised_psnr", "mean"),
            mean_psnr_gain=("psnr_gain", "mean"),
            mean_noisy_ssim=("noisy_ssim", "mean"),
            mean_denoised_ssim=("denoised_ssim", "mean"),
            mean_ssim_gain=("ssim_gain", "mean"),
        )
    )

    params_df.to_csv(OUTPUT_DIR / "estimated_parameters.csv", index=False)
    metrics_df.to_csv(OUTPUT_DIR / "per_image_metrics.csv", index=False)
    summary_df.to_csv(OUTPUT_DIR / "summary_metrics.csv", index=False)
    manifest_df.to_csv(OUTPUT_DIR / "split_manifest.csv", index=False)

    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)
    print(summary_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
    ))
    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
