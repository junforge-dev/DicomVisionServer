"""Directional Gaussian LSF fits backed by radforge_core.bead_mtf."""
from dataclasses import dataclass
import math

import numpy as np
from radforge_core.bead_mtf import _fit_gaussian_lsf, has_negative_sidelobes


def has_negative_lobe(profile, width, noise):
    return has_negative_sidelobes(profile, noise, width=width)


@dataclass(frozen=True)
class GaussianAxis:
    frequency: np.ndarray
    response: np.ndarray
    fwhm_pixels: float
    f50: float | None
    f10: float | None
    quality: float


def fit_axis(profile, spacing):
    values = np.asarray(profile, dtype=float)
    total = float(np.sum((values - values.mean()) ** 2))
    if total <= np.finfo(float).tiny:
        raise ValueError("No detectable point-source variation in Gaussian LSF.")
    _, sigma, quality = _fit_gaussian_lsf(values, float(spacing))
    nfft = 1 << (max(1024, 16 * len(values)) - 1).bit_length()
    freq = np.fft.rfftfreq(nfft, d=float(spacing))
    decay = 2.0 * (math.pi * sigma) ** 2
    response = np.exp(-decay * freq ** 2)

    def crossing(level):
        f = math.sqrt(-math.log(level) / decay)
        return f if f <= freq[-1] else None

    return GaussianAxis(
        freq,
        response,
        float(sigma / float(spacing) * math.sqrt(8.0 * math.log(2.0))),
        crossing(0.5),
        crossing(0.1),
        quality,
    )
