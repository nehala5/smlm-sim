"""Candidate emitter spot detection in noisy SMLM camera frames."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


def detect_spots(
    frame: np.ndarray,
    psf_sigma_px: float = 0.87,
    threshold_std: float = 4.0,
    min_separation_px: int = 3,
    roi_radius_px: int = 3,
) -> np.ndarray:
    """Detect candidate single-molecule spots in a 2D camera frame.

    Physics & Algorithm:
        1. Background estimation: Subtract a robust global background estimate
           using the frame median (insensitive to sparse bright emitters).
        2. Difference-of-Gaussians (DoG) matched filtering:
           Convolve the background-subtracted frame with a narrow Gaussian
           (sigma_1 = psf_sigma_px) to suppress pixel-level shot/read noise,
           and subtract a broader Gaussian (sigma_2 = 2.5 * psf_sigma_px) to
           remove slowly varying background structure.
        3. Noise-adaptive thresholding:
           Estimate the DoG noise floor sigma_noise via the Median Absolute
           Deviation (MAD): sigma_noise = 1.4826 * median(|dog - median(dog)|).
           Accept pixels exceeding `threshold_std * sigma_noise`.
        4. Non-maximum suppression:
           Keep only local maxima within a `(2*r + 1) x (2*r + 1)` neighborhood
           (radius = `max(1, min_separation_px // 2)`), excluding candidates
           whose `roi_radius_px` border would fall outside the frame.

    Args:
        frame: 2D camera frame (ny, nx) in photon-equivalent counts.
        psf_sigma_px: Expected PSF standard deviation in pixels (default 0.87 px
            for 87 nm PSF at 100 nm/px).
        threshold_std: Detection threshold in units of MAD-estimated DoG noise std.
        min_separation_px: Minimum neighborhood size (in pixels) for local maxima.
        roi_radius_px: Half-width of the fitting ROI in pixels (3 -> 7x7 ROI),
            used to exclude border pixels that cannot host a full ROI.

    Returns:
        (M, 2) integer array of `(row, col)` candidate pixel coordinates.
    """
    img = np.asarray(frame, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("frame must be a 2D array.")
    ny, nx = img.shape
    if ny < 2 * roi_radius_px + 1 or nx < 2 * roi_radius_px + 1:
        return np.empty((0, 2), dtype=np.int64)

    bg_median = float(np.median(img))
    sub = img - bg_median

    sigma_low = max(0.5, float(psf_sigma_px))
    sigma_high = 2.5 * sigma_low
    dog = gaussian_filter(sub, sigma=sigma_low) - gaussian_filter(sub, sigma=sigma_high)

    dog_med = float(np.median(dog))
    mad = float(np.median(np.abs(dog - dog_med)))
    noise_std = 1.4826 * mad
    if noise_std <= 1e-12:
        noise_std = float(np.std(dog))
    if noise_std <= 1e-12:
        return np.empty((0, 2), dtype=np.int64)

    thresh = dog_med + threshold_std * noise_std
    footprint_size = max(3, int(min_separation_px))
    local_max = maximum_filter(dog, size=footprint_size, mode="constant", cval=-np.inf)

    mask = (dog == local_max) & (dog > thresh)
    if roi_radius_px > 0:
        mask[:roi_radius_px, :] = False
        mask[-roi_radius_px:, :] = False
        mask[:, :roi_radius_px] = False
        mask[:, -roi_radius_px:] = False

    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    return np.column_stack([rows, cols]).astype(np.int64)
