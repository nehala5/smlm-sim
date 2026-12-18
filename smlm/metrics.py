"""Quantitative evaluation metrics for SMLM: RMSE, Thompson, FRC, resolvability."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .fit import thompson_precision_nm
from .reconstruct import render_histogram


def match_localizations_to_truth(
    loc_xy_nm: np.ndarray,
    true_xy_nm: np.ndarray,
    max_dist_nm: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match 2D localizations to ground-truth emitter coordinates in a frame.

    Uses greedy/nearest-neighbor 1-to-1 matching via a KD-tree: each true
    emitter can be claimed by at most one localization (the closest within
    `max_dist_nm`).

    Args:
        loc_xy_nm: (K, 2) localized (x, y) coordinates in nm.
        true_xy_nm: (M, 2) ground-truth active emitter (x, y) coordinates in nm.
        max_dist_nm: Maximum Euclidean distance (nm) for a valid match.

    Returns:
        Tuple `(matched_errors_nm, n_matched, n_false)` where:
        - `matched_errors_nm`: 1D array of Euclidean errors for matched pairs.
        - `n_matched`: Number of true-positive 1-to-1 matches.
        - `n_false`: Number of unmatched (false or merged) localizations.
    """
    locs = np.asarray(loc_xy_nm, dtype=np.float64)
    truth = np.asarray(true_xy_nm, dtype=np.float64)
    if len(locs) == 0 or len(truth) == 0:
        return np.empty((0,), dtype=np.float64), 0, len(locs)

    tree = cKDTree(truth)
    dists, indices = tree.query(locs, k=1)

    # Sort candidate matches by distance so closest localization claims each emitter.
    order = np.argsort(dists)
    claimed = set()
    matched_errs: list[float] = []

    for idx in order:
        d = float(dists[idx])
        t_idx = int(indices[idx])
        if d <= max_dist_nm and t_idx not in claimed:
            claimed.add(t_idx)
            matched_errs.append(d)

    n_matched = len(matched_errs)
    n_false = len(locs) - n_matched
    return np.asarray(matched_errs, dtype=np.float64), n_matched, n_false


def compute_frc(
    x_nm: np.ndarray,
    y_nm: np.ndarray,
    fov_nm: tuple[float, float] = (2000.0, 2000.0),
    bin_size_nm: float = 5.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Fourier Ring Correlation (FRC) and 1/7-threshold resolution.

    Physics & Algorithm (Nieuwenhuizen et al., Nature Methods 2013):
        1. Randomly split the localization list into two statistically
           independent halves of equal size.
        2. Render each half as a 2D super-resolution histogram with pixel size
           `bin_size_nm` (default 5 nm, Nyquist frequency = 1 / (2 * 5 nm) = 0.1 nm^-1).
        3. Compute 2D FFTs F1(q), F2(q) (after subtracting mean intensity).
        4. Average the normalized cross-correlation over concentric rings of
           spatial frequency magnitude q = sqrt(qx^2 + qy^2):
               FRC(q) = Re(sum F1 * conj(F2)) / sqrt(sum |F1|^2 * sum |F2|^2)
        5. Smooth FRC(q) slightly (3-bin moving average) to suppress ring-bin
           discretization noise, and find the first frequency q* where
           FRC(q) drops below the 1/7 (~0.1429) threshold.
           Resolution is R = 1 / q* in nm (or np.nan if it never drops below 1/7).

    Args:
        x_nm: 1D array of localized x-coordinates in nm.
        y_nm: 1D array of localized y-coordinates in nm.
        fov_nm: `(width_nm, height_nm)` field of view.
        bin_size_nm: Super-resolution pixel size in nm.
        seed: Random seed for the 50/50 split.

    Returns:
        Tuple `(freqs_inv_nm, frc_values, resolution_nm)`.
    """
    x_arr = np.asarray(x_nm, dtype=np.float64)
    y_arr = np.asarray(y_nm, dtype=np.float64)
    n = len(x_arr)
    if n < 10:
        raise ValueError("Need at least 10 localizations to compute FRC.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    half = n // 2
    idx1, idx2 = perm[:half], perm[half : 2 * half]

    img1 = render_histogram(x_arr[idx1], y_arr[idx1], fov_nm=fov_nm, bin_size_nm=bin_size_nm)
    img2 = render_histogram(x_arr[idx2], y_arr[idx2], fov_nm=fov_nm, bin_size_nm=bin_size_nm)

    img1 = img1 - np.mean(img1)
    img2 = img2 - np.mean(img2)

    f1 = np.fft.fftshift(np.fft.fft2(img1))
    f2 = np.fft.fftshift(np.fft.fft2(img2))

    ny, nx = img1.shape
    qx = np.fft.fftshift(np.fft.fftfreq(nx, d=bin_size_nm))
    qy = np.fft.fftshift(np.fft.fftfreq(ny, d=bin_size_nm))
    qxx, qyy = np.meshgrid(qx, qy)
    q_mag = np.hypot(qxx, qyy)

    # Ring spacing = fundamental frequency step
    dq = 1.0 / max(fov_nm[0], fov_nm[1])
    q_nyquist = 0.5 / bin_size_nm
    n_rings = int(np.floor(q_nyquist / dq))
    ring_idx = np.floor(q_mag / dq).astype(np.int64)

    num = np.zeros(n_rings, dtype=np.float64)
    den1 = np.zeros(n_rings, dtype=np.float64)
    den2 = np.zeros(n_rings, dtype=np.float64)

    cross = np.real(f1 * np.conj(f2))
    p1 = np.abs(f1) ** 2
    p2 = np.abs(f2) ** 2

    valid = ring_idx < n_rings
    np.add.at(num, ring_idx[valid], cross[valid])
    np.add.at(den1, ring_idx[valid], p1[valid])
    np.add.at(den2, ring_idx[valid], p2[valid])

    denom = np.sqrt(den1 * den2)
    frc = np.where(denom > 1e-15, num / denom, 0.0)
    freqs = (np.arange(n_rings, dtype=np.float64) + 0.5) * dq

    # Light 3-bin smoothing for stable 1/7 crossing (skipping DC bin 0).
    frc_smooth = frc.copy()
    if n_rings >= 5:
        kernel = np.ones(3, dtype=np.float64) / 3.0
        frc_smooth[1:-1] = np.convolve(frc, kernel, mode="valid")

    threshold = 1.0 / 7.0
    resolution_nm = float("nan")
    for k in range(1, n_rings):
        if frc_smooth[k] < threshold:
            # Linear interpolation between k-1 and k
            y0, y1 = frc_smooth[k - 1], frc_smooth[k]
            if y0 != y1:
                frac = (y0 - threshold) / (y0 - y1)
                q_star = freqs[k - 1] + frac * (freqs[k] - freqs[k - 1])
            else:
                q_star = freqs[k]
            if q_star > 0:
                resolution_nm = float(1.0 / q_star)
            break

    return freqs, frc_smooth, resolution_nm


def line_profile_valley_ratio(
    profile: np.ndarray,
) -> tuple[float, bool]:
    """Evaluate two-peak resolvability from a 1D transverse intensity profile.

    Physics:
        Under the Rayleigh-like two-point criterion for equal Gaussians, two
        peaks are considered resolved when there is a distinct central minimum
        (valley) between two maxima and the valley-to-mean-peak ratio is
        <= 0.735 (approx. 26.5% dip).

    Args:
        profile: 1D intensity profile across the two parallel lines.

    Returns:
        Tuple `(valley_to_peak_ratio, is_resolved)`.
    """
    prof = np.asarray(profile, dtype=np.float64)
    mid = len(prof) // 2
    if mid < 2:
        return 1.0, False

    left_peak_idx = int(np.argmax(prof[:mid]))
    right_peak_idx = mid + int(np.argmax(prof[mid:]))
    if right_peak_idx - left_peak_idx < 2:
        return 1.0, False

    peak_mean = 0.5 * (float(prof[left_peak_idx]) + float(prof[right_peak_idx]))
    if peak_mean <= 0.0:
        return 1.0, False

    valley = float(np.min(prof[left_peak_idx : right_peak_idx + 1]))
    ratio = valley / peak_mean
    return ratio, bool(ratio <= 0.735)


__all__ = [
    "thompson_precision_nm",
    "match_localizations_to_truth",
    "compute_frc",
    "line_profile_valley_ratio",
]
