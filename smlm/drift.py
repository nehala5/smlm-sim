"""Stage drift simulation, Redundant Cross-Correlation (RCC) estimation, and correction."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from .reconstruct import render_histogram


def apply_linear_drift(
    emitter_frames: list[np.ndarray],
    drift_rate_nm_per_frame: tuple[float, float],
) -> list[np.ndarray]:
    """Add linear lateral stage drift to simulated per-frame emitter positions.

    Physics:
        Models uniform thermal/mechanical sample-stage drift at constant
        velocity `(vx, vy)` in nm/frame:
            x_obs(t) = x_true + vx * t
            y_obs(t) = y_true + vy * t
        Over an acquisition of T frames, total drift is `(vx * T, vy * T)`.

    Args:
        emitter_frames: List of `(K_t, 3)` arrays `[x_nm, y_nm, photons]`.
        drift_rate_nm_per_frame: `(vx, vy)` drift velocity in nm/frame.

    Returns:
        New list of `(K_t, 3)` arrays with drifted `(x_nm, y_nm)` coordinates.
    """
    vx, vy = float(drift_rate_nm_per_frame[0]), float(drift_rate_nm_per_frame[1])
    drifted: list[np.ndarray] = []
    for t, frame_arr in enumerate(emitter_frames):
        arr = np.asarray(frame_arr, dtype=np.float64).copy()
        if len(arr) > 0:
            arr[:, 0] += vx * t
            arr[:, 1] += vy * t
        drifted.append(arr)
    return drifted


def apply_nonlinear_drift(
    emitter_frames: list[np.ndarray],
    drift_fn,
) -> list[np.ndarray]:
    """Add arbitrary time-dependent lateral stage drift `(dx(t), dy(t))` in nm.

    Args:
        emitter_frames: List of `(K_t, 3)` arrays `[x_nm, y_nm, photons]`.
        drift_fn: Callable `drift_fn(t) -> (dx_nm, dy_nm)` for frame index `t`.

    Returns:
        New list of `(K_t, 3)` arrays with drifted `(x_nm, y_nm)` coordinates.
    """
    drifted: list[np.ndarray] = []
    for t, frame_arr in enumerate(emitter_frames):
        arr = np.asarray(frame_arr, dtype=np.float64).copy()
        if len(arr) > 0:
            dx, dy = drift_fn(t)
            arr[:, 0] += float(dx)
            arr[:, 1] += float(dy)
        drifted.append(arr)
    return drifted


def _fft_shift_2d(
    ref_img: np.ndarray,
    mov_img: np.ndarray,
    bin_size_nm: float,
) -> tuple[float, float]:
    """Estimate (dx, dy) shift of `mov_img` relative to `ref_img` in nm via FFT."""
    r0 = ref_img - np.mean(ref_img)
    m0 = mov_img - np.mean(mov_img)

    cc = np.real(np.fft.ifft2(np.fft.fft2(m0) * np.conj(np.fft.fft2(r0))))
    cc = np.fft.fftshift(cc)
    ny, nx = cc.shape
    iy, ix = np.unravel_index(np.argmax(cc), cc.shape)

    # Sub-pixel quadratic interpolation around peak
    dx_sub = 0.0
    if 0 < ix < nx - 1:
        denom_x = cc[iy, ix - 1] - 2.0 * cc[iy, ix] + cc[iy, ix + 1]
        if denom_x < -1e-12:
            dx_sub = 0.5 * (cc[iy, ix - 1] - cc[iy, ix + 1]) / denom_x

    dy_sub = 0.0
    if 0 < iy < ny - 1:
        denom_y = cc[iy - 1, ix] - 2.0 * cc[iy, ix] + cc[iy + 1, ix]
        if denom_y < -1e-12:
            dy_sub = 0.5 * (cc[iy - 1, ix] - cc[iy + 1, ix]) / denom_y

    shift_x_px = (ix + dx_sub) - (nx // 2)
    shift_y_px = (iy + dy_sub) - (ny // 2)
    return float(shift_x_px * bin_size_nm), float(shift_y_px * bin_size_nm)


def estimate_drift_rcc(
    x_nm: np.ndarray,
    y_nm: np.ndarray,
    frame_indices: np.ndarray,
    n_frames: int,
    n_bins: int = 6,
    fov_nm: tuple[float, float] = (2000.0, 2000.0),
    bin_size_nm: float = 10.0,
    smooth_sigma_nm: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate arbitrary 2D drift via Redundant Cross-Correlation (RCC).

    Physics & Algorithm (Wang et al., Optics Express 2014):
        1. Partition localizations into `n_bins` contiguous time windows and
           render each into a Gaussian-smoothed 2D super-resolution histogram.
        2. Instead of correlating only against bin 0 (which is sensitive to
           noise in a single bin), compute all pairwise FFT cross-correlations
           (i < j) to measure relative shifts delta_{ij} = r_j - r_i.
        3. Solve the overdetermined linear system A * r = delta (with r_0 = 0)
           via ordinary least squares (`np.linalg.lstsq`) to obtain a
           noise-averaged drift trajectory `(shifts_x, shifts_y)` at `bin_times`.

    Args:
        x_nm: 1D array of localized x-coordinates in nm.
        y_nm: 1D array of localized y-coordinates in nm.
        frame_indices: 1D integer array of frame indices.
        n_frames: Total number of frames in the stack.
        n_bins: Number of contiguous time bins (default 6).
        fov_nm: `(width_nm, height_nm)` field of view.
        bin_size_nm: Super-resolution histogram pixel size in nm.
        smooth_sigma_nm: Gaussian smoothing std in nm.

    Returns:
        Tuple `(bin_times, shifts_x_nm, shifts_y_nm)` relative to bin 0.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2.")

    x_arr = np.asarray(x_nm, dtype=np.float64)
    y_arr = np.asarray(y_nm, dtype=np.float64)
    t_arr = np.asarray(frame_indices, dtype=np.float64)

    edges = np.linspace(0, n_frames, n_bins + 1)
    bin_imgs: list[np.ndarray] = []
    bin_times: list[float] = []
    smooth_px = max(0.5, smooth_sigma_nm / bin_size_nm)

    for b in range(n_bins):
        if b < n_bins - 1:
            mask = (t_arr >= edges[b]) & (t_arr < edges[b + 1])
        else:
            mask = (t_arr >= edges[b]) & (t_arr <= edges[b + 1])
        hist = render_histogram(x_arr[mask], y_arr[mask], fov_nm=fov_nm, bin_size_nm=bin_size_nm)
        bin_imgs.append(gaussian_filter(hist, sigma=smooth_px))
        bin_times.append(float(np.mean(t_arr[mask])) if np.any(mask) else float(0.5 * (edges[b] + edges[b + 1])))

    # Build overdetermined pairwise system A * r = delta with r[0] = 0 (n_bins - 1 unknowns).
    pairs = [(i, j) for i in range(n_bins) for j in range(i + 1, n_bins)]
    a_mat = np.zeros((len(pairs), n_bins - 1), dtype=np.float64)
    dx_obs = np.zeros(len(pairs), dtype=np.float64)
    dy_obs = np.zeros(len(pairs), dtype=np.float64)

    for row_idx, (i, j) in enumerate(pairs):
        if i > 0:
            a_mat[row_idx, i - 1] = -1.0
        a_mat[row_idx, j - 1] = 1.0
        dx, dy = _fft_shift_2d(bin_imgs[i], bin_imgs[j], bin_size_nm=bin_size_nm)
        dx_obs[row_idx] = dx
        dy_obs[row_idx] = dy

    rx_unk, _, _, _ = np.linalg.lstsq(a_mat, dx_obs, rcond=None)
    ry_unk, _, _, _ = np.linalg.lstsq(a_mat, dy_obs, rcond=None)

    shifts_x = np.concatenate([[0.0], rx_unk])
    shifts_y = np.concatenate([[0.0], ry_unk])
    return np.asarray(bin_times, dtype=np.float64), shifts_x, shifts_y


def estimate_linear_drift(
    x_nm: np.ndarray,
    y_nm: np.ndarray,
    frame_indices: np.ndarray,
    n_frames: int,
    n_bins: int = 5,
    fov_nm: tuple[float, float] = (2000.0, 2000.0),
    bin_size_nm: float = 10.0,
    smooth_sigma_nm: float = 15.0,
) -> tuple[tuple[float, float], np.ndarray, np.ndarray, np.ndarray]:
    """Estimate linear stage drift `(vx, vy)` via RCC + linear regression."""
    t_vec, shifts_x, shifts_y = estimate_drift_rcc(
        x_nm,
        y_nm,
        frame_indices,
        n_frames=n_frames,
        n_bins=n_bins,
        fov_nm=fov_nm,
        bin_size_nm=bin_size_nm,
        smooth_sigma_nm=smooth_sigma_nm,
    )
    dt = t_vec - t_vec[0]
    denom = float(np.dot(dt, dt))
    if denom <= 1e-12:
        return (0.0, 0.0), t_vec, shifts_x, shifts_y

    vx_est = float(np.dot(dt, shifts_x) / denom)
    vy_est = float(np.dot(dt, shifts_y) / denom)
    return (vx_est, vy_est), t_vec, shifts_x, shifts_y


def correct_linear_drift(
    x_nm: np.ndarray,
    y_nm: np.ndarray,
    frame_indices: np.ndarray,
    drift_rate_nm_per_frame: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract estimated linear stage drift `(vx, vy) * t` from localizations."""
    vx, vy = float(drift_rate_nm_per_frame[0]), float(drift_rate_nm_per_frame[1])
    t_arr = np.asarray(frame_indices, dtype=np.float64)
    return np.asarray(x_nm, dtype=np.float64) - vx * t_arr, np.asarray(y_nm, dtype=np.float64) - vy * t_arr


def correct_piecewise_drift(
    x_nm: np.ndarray,
    y_nm: np.ndarray,
    frame_indices: np.ndarray,
    bin_times: np.ndarray,
    shifts_x_nm: np.ndarray,
    shifts_y_nm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract piecewise-linear interpolated RCC drift trajectory from localizations."""
    t_arr = np.asarray(frame_indices, dtype=np.float64)
    dx_interp = np.interp(t_arr, bin_times, shifts_x_nm)
    dy_interp = np.interp(t_arr, bin_times, shifts_y_nm)
    return np.asarray(x_nm, dtype=np.float64) - dx_interp, np.asarray(y_nm, dtype=np.float64) - dy_interp
