"""Paired-image MRF MAP experiments for the Kaggle multi-noise dataset."""

import argparse
import csv
import statistics
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize
from src.dataset import (CALIBRATION_COUNT, IMAGE_SIZE, NOISE_TYPES, SPLIT_SEED,
                         TEST_COUNT, discover_pairs, load_image, split_pairs)
from src.evaluation import evaluate


NOISES = NOISE_TYPES
PRIORS = ("quadratic", "absolute")
LAMBDAS = (0.1, 1.0, 10.0, 100.0)
EDGE_SCALE = 0.1


image = load_image
discover = discover_pairs


def fit_models(pairs, calibration, size):
    estimates = {}
    for noise, samples in pairs.items():
        residuals, originals, observations = [], [], []
        for clean_path, noisy_path in samples[:calibration]:
            x, y = image(clean_path, size), image(noisy_path, size)
            originals.append(x.ravel())
            observations.append(y.ravel())
            residuals.append((y - x).ravel())
        x, y, r = map(np.concatenate, (originals, observations, residuals))
        if noise in ("gaussian", "jpeg"):
            estimates[noise] = {"sigma": max(float(np.std(r)), 1e-3),
                                "gaussian_sigma": max(float(np.std(r)), 1e-3)}
        elif noise == "salt_and_pepper":
            outlier = np.abs(r) > 0.25
            inlier = r[~outlier]
            estimates[noise] = {"p": float(np.clip(outlier.mean(), .005, .45)),
                                "sigma": max(float(1.4826 * np.median(np.abs(inlier - np.median(inlier)))), .003),
                                "gaussian_sigma": max(float(np.std(r)), .003)}
        elif noise == "speckle":
            ratio = r / np.maximum(x, 0.04)
            estimates[noise] = {"gain": 1.0, "sigma": max(float(np.std(ratio)), .01),
                                "gaussian_sigma": max(float(np.std(r)), .003)}
        elif noise == "multiplicative":
            gain = float(np.sum(x * y) / np.sum(x * x))
            ratio = (y - gain * x) / np.maximum(x, 0.04)
            estimates[noise] = {"gain": gain, "sigma": max(float(np.std(ratio)), .01),
                                "gaussian_sigma": max(float(np.std(r)), .003)}
        elif noise == "poisson":
            estimates[noise] = {"exposure": float(np.clip(np.sum(x) / np.sum(r * r), 10, 1e6)),
                                "gaussian_sigma": max(float(np.std(r)), .003)}
        else:
            estimates[noise] = {"step": float(np.clip(-2 * np.mean(r), 1 / 255, .25)),
                                "tolerance": .01,
                                "gaussian_sigma": max(float(np.std(r)), .003)}
    return estimates


def likelihood(z, y, noise, params, likelihood_type):
    z = z.reshape(y.shape)
    eps = 1e-8
    if likelihood_type == "gaussian" or noise in ("gaussian", "jpeg"):
        sigma = params["gaussian_sigma"] if likelihood_type == "gaussian" else params["sigma"]
        var = sigma ** 2
        r = z - y
        return 0.5 * np.sum(r * r / var), r / var
    if noise == "salt_and_pepper":
        r, sigma, p = z - y, params["sigma"], params["p"]
        density = (1 - p) * np.exp(-0.5 * (r / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
        mix = density + p
        grad = (density / mix) * r / (sigma * sigma)
        return -np.sum(np.log(mix + eps)), grad
    if noise in ("speckle", "multiplicative"):
        gain = params["gain"]
        sigma = params["sigma"]
        denom = z * z + 0.02 ** 2
        var = sigma * sigma * denom
        r = y - gain * z
        loss = 0.5 * np.sum(r * r / var + np.log(var))
        grad = -gain * r / var + z / denom - r * r * z / (sigma * sigma * denom * denom)
        return loss, grad
    if noise == "poisson":
        scale = params["exposure"]
        x = np.maximum(z, eps)
        return np.sum(scale * x - scale * y * np.log(x)), scale * (1 - y / x)
    # Interval-censored floor quantization: y <= clean < y + step.
    lo, hi = y, np.minimum(y + params["step"], 1)
    below, above = np.minimum(z - lo, 0), np.maximum(z - hi, 0)
    d = below + above
    tau = params["tolerance"]
    return 0.5 * np.sum((d / tau) ** 2), d / (tau * tau)


def energy(z, y, noise, params, likelihood_type, prior, strength):
    data_loss, grad = likelihood(z, y, noise, params, likelihood_type)
    x = z.reshape(y.shape)
    gx = grad.reshape(y.shape).copy()
    dx, dy = x[:, 1:] - x[:, :-1], x[1:, :] - x[:-1, :]
    if prior == "quadratic":
        px, py = dx / EDGE_SCALE, dy / EDGE_SCALE
        data_loss += 0.5 * strength * (np.sum(px * px) + np.sum(py * py))
        px *= strength / EDGE_SCALE
        py *= strength / EDGE_SCALE
    else:
        smooth = 1e-3
        px = dx / np.sqrt(dx * dx + smooth * smooth) / EDGE_SCALE
        py = dy / np.sqrt(dy * dy + smooth * smooth) / EDGE_SCALE
        data_loss += strength * (np.sum(np.sqrt(dx * dx + smooth * smooth)) / EDGE_SCALE
                                 + np.sum(np.sqrt(dy * dy + smooth * smooth)) / EDGE_SCALE)
        px *= strength
        py *= strength
    gx[:, :-1] -= px
    gx[:, 1:] += px
    gx[:-1, :] -= py
    gx[1:, :] += py
    return data_loss, gx.ravel()


def denoise(y, noise, params, likelihood_type, prior, strength, maxiter):
    result = minimize(energy, y.ravel().copy(), args=(y, noise, params, likelihood_type, prior, strength),
                      method="L-BFGS-B", jac=True, bounds=[(0, 1)] * y.size,
                      options={"maxiter": maxiter, "ftol": 1e-7})
    return result.x.reshape(y.shape), result.success, result.nit, result.message


def metrics(reference, estimate):
    mse = float(np.mean((reference - estimate) ** 2))
    psnr = float(10 * np.log10(1 / max(mse, 1e-15)))
    ssim = float(structural_similarity(reference, estimate, data_range=1.0))
    return mse, psnr, ssim


def save_preview(rows, path):
    cell, label_h = 160, 22
    sheet = Image.new("L", (cell * (len(rows[0]) + 1), (cell + label_h) * len(rows)), 255)
    draw = ImageDraw.Draw(sheet)
    for ri, row in enumerate(rows):
        for ci, (name, arr) in enumerate(row):
            x, y = ci * cell, ri * (cell + label_h)
            draw.text((x + 2, y + 4), name, fill=0)
            im = Image.fromarray(np.uint8(np.clip(arr, 0, 1) * 255)).resize((cell, cell))
            sheet.paste(im, (x, y + label_h))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None, help="kagglehub dataset root")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--count", type=int, default=TEST_COUNT, help="held-out evaluation images")
    parser.add_argument("--calibration", type=int, default=CALIBRATION_COUNT,
                        help="image pairs used to estimate noise parameters")
    parser.add_argument("--size", type=int, default=IMAGE_SIZE, help="square center crop for the experiment")
    parser.add_argument("--maxiter", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()
    data = args.data or Path.home() / ".cache/kagglehub/datasets/goutham1208/multi-noises-for-image-denoising/versions/1"
    pairs = discover(data)
    calibration_pairs, test_pairs = split_pairs(pairs, args.calibration, args.count, args.seed)
    params = fit_models(calibration_pairs, args.calibration, args.size)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "noise_model_estimates.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["noise", "estimated_parameters"])
        writer.writerows((k, repr(v)) for k, v in params.items())

    calibration_names = [clean.name for clean, _ in calibration_pairs[NOISES[0]]]
    eval_names = [clean.name for clean, _ in test_pairs[NOISES[0]]]
    images = {
        noise: {
            name: (image(clean_path, args.size), image(noisy_path, args.size))
            for clean_path, noisy_path in calibration_pairs[noise] + test_pairs[noise]
            for name in [clean_path.name]
        }
        for noise in NOISES
    }

    tuning = []
    selected = {}
    for noise in NOISES:
        print(f"Selecting prior and lambda on {args.calibration} calibration images: {noise}", flush=True)
        candidates = []
        for prior in PRIORS:
            for strength in LAMBDAS:
                scores = []
                for name in calibration_names:
                    clean, noisy = images[noise][name]
                    estimate, _, _, _ = denoise(
                        noisy, noise, params[noise], "matched", prior, strength, args.maxiter)
                    scores.append(evaluate(clean, estimate))
                candidates.append((prior, strength, scores))
                tuning.append([noise, "matched", prior, strength, len(scores)] +
                              [statistics.mean(s[key] for s in scores) for key in ("MSE", "PSNR", "SSIM")])
        selected[noise] = max(candidates, key=lambda c: statistics.mean(s["PSNR"] for s in c[2]))[:2]

    with (args.out / "tuning_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["noise", "likelihood", "prior", "lambda", "n", "MSE_mean", "PSNR_mean", "SSIM_mean"])
        writer.writerows(tuning)
    with (args.out / "selected_settings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["noise", "likelihood", "prior", "lambda", "calibration_PSNR_mean"])
        for noise, (prior, strength) in selected.items():
            row = next(r for r in tuning if r[0] == noise and r[2] == prior and r[3] == strength)
            writer.writerow([noise, "matched", prior, strength, row[6]])

    rows, results = [], []
    for noise in NOISES:
        prior, strength = selected[noise]
        print(f"Evaluating selected {prior}, lambda={strength} on {len(eval_names)} test images: {noise}", flush=True)
        for index, name in enumerate(eval_names):
            clean, noisy = images[noise][name]
            base = evaluate(clean, noisy)
            results.append([noise, name, "observed", "noisy", "", base["MSE"], base["PSNR"], base["SSIM"], "", "", ""])
            estimate, converged, iterations, message = denoise(
                noisy, noise, params[noise], "matched", prior, strength, args.maxiter)
            score = evaluate(clean, estimate)
            results.append([noise, name, "matched", prior, strength,
                            score["MSE"], score["PSNR"], score["SSIM"],
                            converged, iterations, message])
            if index == 0:
                rows.append([(noise + " noisy", noisy), (f"{prior} MAP", estimate)])
    with (args.out / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["noise", "image", "likelihood", "prior", "lambda", "MSE", "PSNR", "SSIM",
                         "converged", "iterations", "optimizer_message"])
        writer.writerows(results)
    summary = []
    groups = [(n, "observed", "noisy", "") for n in NOISES]
    groups += [(n, "matched", selected[n][0], str(selected[n][1])) for n in NOISES]
    for noise, likelihood_type, prior, strength in groups:
        group = [r for r in results if r[0] == noise and r[2] == likelihood_type
                 and r[3] == prior and str(r[4]) == strength]
        if group:
            summary.append([noise, likelihood_type, prior, strength, len(group)] +
                           [statistics.mean(float(r[i]) for r in group) for i in (5, 6, 7)] +
                           [statistics.stdev(float(r[i]) for r in group) if len(group) > 1 else 0
                            for i in (5, 6, 7)])
    with (args.out / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["noise", "likelihood", "prior", "lambda", "n", "MSE_mean", "PSNR_mean",
                         "SSIM_mean", "MSE_sd", "PSNR_sd", "SSIM_sd"])
        writer.writerows(summary)
    save_preview(rows, args.out / "reconstructions.png")
    print(f"Processed {len(eval_names)} held-out images after tuning on {len(calibration_names)} calibration images; size={args.size}")
    print(f"Results: {args.out.resolve()}")


if __name__ == "__main__":
    main()
