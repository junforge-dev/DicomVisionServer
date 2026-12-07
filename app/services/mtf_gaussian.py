"""Directional Gaussian LSF fits in source-pixel coordinates."""
import math
from dataclasses import dataclass

import numpy as np


def has_negative_lobe(profile, width, noise):
    if width is None:
        return False
    center = int(profile.argmax())
    radius = max(3, math.ceil(2*width))
    limit = max(.05*profile[center], 3*noise)
    for side in (profile[max(0,center-radius):center], profile[center+1:center+1+radius]):
        below = side < -limit
        if np.any(below[1:] & below[:-1]):
            return True
    return False


@dataclass(frozen=True)
class GaussianAxis:
    frequency: np.ndarray
    response: np.ndarray
    fwhm_pixels: float
    f50: float | None
    f10: float | None
    quality: float


def fit_axis(profile, spacing):
    # For each center and sigma, solve amplitude and constant baseline analytically.
    # Batch by sigma rather than allocating a center x sigma x profile tensor.
    x = np.arange(profile.size, dtype=float)
    centered = profile-profile.mean()
    total = centered@centered
    if total <= np.finfo(float).tiny:
        raise ValueError("No detectable point-source variation in Gaussian LSF.")
    span, peak = x[-1], float(profile.argmax())
    left, right = max(0.,peak-span/4), min(span,peak+span/4)
    narrow, wide = .2, span
    best, mu, sigma = math.inf, peak, 1.
    for _ in range(4):
        sigmas = np.geomspace(max(.05,narrow),wide,45)
        for center in np.linspace(left,right,35):
            shapes = np.exp(-.5*((x-center)/sigmas[:,None])**2)
            shapes -= shapes.mean(axis=1,keepdims=True)
            var = np.einsum('ij,ij->i',shapes,shapes)
            cov = np.einsum('ij,j->i',shapes,centered)
            valid = (var>np.finfo(float).tiny) & (cov>0)
            errors = np.full(sigmas.size,np.inf)
            errors[valid] = np.maximum(0.,total-cov[valid]**2/var[valid])
            i = int(errors.argmin())
            if errors[i]<best:
                best,mu,sigma = errors[i],center,sigmas[i]
        if not math.isfinite(best):
            raise ValueError("Gaussian LSF fit did not converge.")
        dm,ds = max((right-left)/8,.01),max((wide-narrow)/8,.01)
        left,right = max(0.,mu-dm),min(span,mu+dm)
        narrow,wide = max(.05,sigma-ds),sigma+ds

    freq = np.fft.rfftfreq(1 << (max(1024,16*len(x))-1).bit_length(),d=spacing)
    decay = 2*(math.pi*sigma*spacing)**2
    def crossing(level):
        f = math.sqrt(-math.log(level)/decay)
        return f if f<=freq[-1] else None
    return GaussianAxis(freq,np.exp(-decay*freq**2),sigma*math.sqrt(8*math.log(2)),
                        crossing(.5),crossing(.1),max(0.,1-best/total))
