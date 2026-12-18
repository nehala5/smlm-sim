"""Super-resolution image reconstruction from nm-scale localizations."""

from __future__ import annotations

import numpy as np


def render_histogram(
    x_nm: np.ndarray,
    y_nm: np.ndarray,
    fov_nm: tuple[float, float] = (2000.0, 2000.0),
    bin_size_nm: float = 10.0,
) -> np.ndarray:
    """Render localizations as a 2D super-resolution histogram.

    Physics:
        Bins sub-diffraction localization coordinates `(x_nm, y_nm)` onto a
        fine grid of pixel size `bin_size_nm` (default 10 nm, 10x finer than
        the 100 nm camera pixels).

    Args:
        x_nm: 1D array of localized x-coordinates in nm.
        y_nm: 1D array of localized y-coordinates in nm.
        fov_nm: `(width_nm, height_nm)` of the reconstruction field of view.
        bin_size_nm: Super-resolution pixel size in nm (default 10.0 nm).

    Returns:
        2D float64 array of shape `(ny, nx)` containing localization counts.
    """
    if bin_size_nm <= 0:
        raise ValueError("bin_size_nm must be positive.")
    wx, hy = fov_nm
    nx = int(np.ceil(wx / bin_size_nm))
    ny = int(np.ceil(hy / bin_size_nm))

    x_edges = np.arange(nx + 1, dtype=np.float64) * bin_size_nm
    y_edges = np.arange(ny + 1, dtype=np.float64) * bin_size_nm

    hist, _, _ = np.histogram2d(
        np.asarray(y_nm, dtype=np.float64),
        np.asarray(x_nm, dtype=np.float64),
        bins=[y_edges, x_edges],
    )
    return hist.astype(np.float64)


def render_gaussian_map(
    x_nm: np.ndarray,
    y_nm: np.ndarray,
    precision_nm: np.ndarray | float = 15.0,
    fov_nm: tuple[float, float] = (2000.0, 2000.0),
    bin_size_nm: float = 10.0,
    min_sigma_nm: float = 5.0,
) -> np.ndarray:
    """Render each localization as a 2D Gaussian of width = estimated precision.

    Physics:
        Each localization `(x_k, y_k)` represents a probability density over the
        emitter's true position, modeled as a normalized 2D Gaussian with
        standard deviation `sigma_k = max(precision_nm[k], min_sigma_nm)`.
        Summing these Gaussians over all K localizations produces a smooth
        super-resolution probability-density map where brighter/more precise
        localizations appear sharper.

    Args:
        x_nm: 1D array of localized x-coordinates in nm.
        y_nm: 1D array of localized y-coordinates in nm.
        precision_nm: Scalar or 1D array of estimated 1D precisions in nm.
        fov_nm: `(width_nm, height_nm)` of the reconstruction field of view.
        bin_size_nm: Super-resolution pixel size in nm (default 10.0 nm).
        min_sigma_nm: Floor on Gaussian width in nm to avoid sub-pixel aliasing.

    Returns:
        2D float64 super-resolution image of shape `(ny, nx)`.
    """
    if bin_size_nm <= 0:
        raise ValueError("bin_size_nm must be positive.")
    wx, hy = fov_nm
    nx = int(np.ceil(wx / bin_size_nm))
    ny = int(np.ceil(hy / bin_size_nm))
    canvas = np.zeros((ny, nx), dtype=np.float64)

    x_arr = np.asarray(x_nm, dtype=np.float64)
    y_arr = np.asarray(y_nm, dtype=np.float64)
    if x_arr.size == 0:
        return canvas

    if np.ndim(precision_nm) == 0:
        sig_arr = np.full(x_arr.shape, float(precision_nm), dtype=np.float64)
    else:
        sig_arr = np.asarray(precision_nm, dtype=np.float64)
    sig_arr = np.maximum(sig_arr, min_sigma_nm)

    for x0, y0, sig in zip(x_arr, y_arr, sig_arr):
        cx = x0 / bin_size_nm
        cy = y0 / bin_size_nm
        sig_px = sig / bin_size_nm
        rad = int(np.ceil(4.0 * sig_px))

        j0 = max(0, int(np.floor(cx)) - rad)
        j1 = min(nx, int(np.floor(cx)) + rad + 1)
        i0 = max(0, int(np.floor(cy)) - rad)
        i1 = min(ny, int(np.floor(cy)) + rad + 1)
        if j0 >= j1 or i0 >= i1:
            continue

        xs = (np.arange(j0, j1, dtype=np.float64) + 0.5) * bin_size_nm
        ys = (np.arange(i0, i1, dtype=np.float64) + 0.5) * bin_size_nm
        xx, yy = np.meshgrid(xs, ys)
        r2 = (xx - x0) ** 2 + (yy - y0) ** 2
        g = np.exp(-r2 / (2.0 * sig ** 2)) / (2.0 * np.pi * sig ** 2)
        canvas[i0:i1, j0:j1] += g * (bin_size_nm ** 2)

    return canvas
