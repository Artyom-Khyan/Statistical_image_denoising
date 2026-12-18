"""Haar wavelet denoising with BayesShrink soft thresholding (Method 3).

Core algorithm only. Images are 2-D grayscale float arrays in [0, 1], exactly as
returned by ``src.dataset.load_image``. Dataset pairing, the 270/30 split and
the metrics come from ``src/`` (see ``run_dataset.py``).
"""
import numpy as np

S2 = np.sqrt(2.0)


# ---------- orthonormal Haar transform ----------
def haar_step(x):
    """One level. First letter = operation along a row, second = down a column."""
    lo = (x[:, 0::2] + x[:, 1::2]) / S2
    hi = (x[:, 0::2] - x[:, 1::2]) / S2
    LL = (lo[0::2] + lo[1::2]) / S2
    LH = (lo[0::2] - lo[1::2]) / S2
    HL = (hi[0::2] + hi[1::2]) / S2
    HH = (hi[0::2] - hi[1::2]) / S2
    return LL, {"HL": HL, "LH": LH, "HH": HH}


def inverse_haar_step(LL, d):
    h, w = LL.shape
    lo, hi = np.empty((2 * h, w)), np.empty((2 * h, w))
    lo[0::2], lo[1::2] = (LL + d["LH"]) / S2, (LL - d["LH"]) / S2
    hi[0::2], hi[1::2] = (d["HL"] + d["HH"]) / S2, (d["HL"] - d["HH"]) / S2
    x = np.empty((2 * h, 2 * w))
    x[:, 0::2], x[:, 1::2] = (lo + hi) / S2, (lo - hi) / S2
    return x


# ---------- BayesShrink ----------
def soft(y, T):
    return np.sign(y) * np.maximum(np.abs(y) - T, 0.0)


def bayes_threshold(band, sigma):
    """T = sigma^2 / sigma_x, with sigma_x^2 = max(mean(band^2) - sigma^2, 0)."""
    if sigma == 0:
        return 0.0
    signal_var = np.mean(band ** 2) - sigma ** 2
    if signal_var <= 0:
        return np.inf                      # whole band is set to zero
    return sigma ** 2 / np.sqrt(signal_var)


def denoise(y, levels=3):
    """Denoise one grayscale image in [0, 1].

    Returns (denoised image clipped to [0, 1], estimated noise sigma, thresholds).
    sigma is estimated from the level-1 HH band with the median rule
    (MAD / 0.6745), so it is on the same [0, 1] scale as the image.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError("denoise expects a 2-D grayscale image")
    h, w = y.shape
    m = 2 ** levels
    a = np.pad(y, ((0, -h % m), (0, -w % m)), mode="symmetric")
    pyramid = []
    for _ in range(levels):
        a, details = haar_step(a)
        pyramid.append(details)
    sigma = float(np.median(np.abs(pyramid[0]["HH"])) / 0.6745)
    thresholds = []
    for j, details in enumerate(pyramid, start=1):
        for name, band in details.items():
            T = bayes_threshold(band, sigma)
            details[name] = soft(band, T)
            thresholds.append({"level": j, "band": name, "T": float(T)})
    for details in reversed(pyramid):
        a = inverse_haar_step(a, details)
    return np.clip(a[:h, :w], 0.0, 1.0), sigma, thresholds
