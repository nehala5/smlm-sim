"""2D Gaussian sub-pixel localization: Least-Squares (LSQ) and Poisson MLE."""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit, minimize
from scipy.special import erf

from .imaging import DEFAULT_PIXEL_SIZE_NM, DEFAULT_PSF_SIGMA_NM


def thompson_precision_nm(
    photons: float,
    psf_sigma_nm: float,
    pixel_size_nm: float,
    background_std_photons: float,
) -> float:
    """Compute theoretical 1D localization precision (Thompson et al., 2002).

    Physics:
        In photon-limited and background-limited 2D Gaussian localization:
            sigma_loc^2 = (s^2 + a^2 / 12) / N + (8 * pi * s^4 * b^2) / (a^2 * N^2)
        where:
            s = PSF standard deviation (nm)
            a = camera pixel size (nm)
            N = detected signal photons
            b = background noise standard deviation per pixel (photons/px),
                including Poisson background shot noise and read noise:
                b = sqrt(b_mean + sigma_read^2).

    Args:
        photons: Estimated signal photon count N (> 0).
        psf_sigma_nm: PSF standard deviation s in nm.
        pixel_size_nm: Pixel size a in nm.
        background_std_photons: Background noise std b in photons/pixel.

    Returns:
        Estimated 1D localization precision sigma_loc in nm.
    """
    n_phot = max(float(photons), 1.0)
    s2 = psf_sigma_nm ** 2
    a2 = pixel_size_nm ** 2
    term_photon = (s2 + a2 / 12.0) / n_phot
    term_bg = (8.0 * np.pi * (s2 ** 2) * (background_std_photons ** 2)) / (a2 * (n_phot ** 2))
    return float(np.sqrt(term_photon + term_bg))


def _gaussian_2d_flat(
    coords: tuple[np.ndarray, np.ndarray],
    x0_px: float,
    y0_px: float,
    sigma_px: float,
    amplitude: float,
    offset: float,
) -> np.ndarray:
    """Isotropic 2D Gaussian model evaluated at pixel centers (in pixels)."""
    xx, yy = coords
    r2 = (xx - x0_px) ** 2 + (yy - y0_px) ** 2
    return (amplitude * np.exp(-r2 / (2.0 * sigma_px ** 2)) + offset).ravel()


def _fit_roi_lsq(
    roi: np.ndarray,
    true_sigma_px: float,
) -> tuple[float, float, float, float, float] | None:
    """Fit a 2D Gaussian (x0, y0, sigma, amplitude, offset) in ROI pixel units.

    Returns (x0_px, y0_px, sigma_px, photons, offset) relative to the ROI
    origin (0..W), or None if the fit fails or violates physical bounds.
    """
    h, w = roi.shape
    x_c = np.arange(w, dtype=np.float64) + 0.5
    y_c = np.arange(h, dtype=np.float64) + 0.5
    xx, yy = np.meshgrid(x_c, y_c)

    offset_init = float(np.percentile(roi, 15))
    amp_init = max(float(np.max(roi) - offset_init), 1.0)
    p0 = [0.5 * w, 0.5 * h, true_sigma_px, amp_init, offset_init]

    try:
        popt, _ = curve_fit(
            _gaussian_2d_flat,
            (xx, yy),
            roi.ravel(),
            p0=p0,
            maxfev=2000,
        )
    except (RuntimeError, ValueError):
        return None

    x0_px, y0_px, sigma_px, amp, offset = [float(v) for v in popt]
    sigma_px = abs(sigma_px)

    # Physical rejection criteria
    if amp <= 0.0:
        return None
    if not (0.5 * true_sigma_px <= sigma_px <= 2.0 * true_sigma_px):
        return None
    if not (0.0 <= x0_px <= w and 0.0 <= y0_px <= h):
        return None

    # Total integrated photons under 2D Gaussian: 2 * pi * sigma_px^2 * amplitude
    photons = 2.0 * np.pi * (sigma_px ** 2) * amp
    return x0_px, y0_px, sigma_px, photons, offset


def _fit_roi_mle(
    roi: np.ndarray,
    true_sigma_px: float,
) -> tuple[float, float, float, float, float] | None:
    """Fit an erf-integrated 2D Gaussian with fixed sigma via Poisson MLE.

    Physics:
        Minimizes the negative Poisson log-likelihood over pixel counts Y_{ij}:
            NLL(x0, y0, N, b) = sum_{i,j} [ mu_{ij} - Y_{ij} * log(mu_{ij}) ]
        where mu_{ij} = N * P_x(j; x0, sigma) * P_y(i; y0, sigma) + b.
        Counts Y_{ij} are clipped at >= 0 to ensure valid Poisson likelihood
        even when Gaussian read noise produces slightly negative pixel values.
    """
    h, w = roi.shape
    y_obs = np.maximum(roi, 0.0)
    x_edges = np.arange(w + 1, dtype=np.float64)
    y_edges = np.arange(h + 1, dtype=np.float64)
    inv_sqrt2_s = 1.0 / (np.sqrt(2.0) * true_sigma_px)

    b_init = max(float(np.percentile(y_obs, 15)), 0.5)
    n_init = max(float(np.sum(y_obs - b_init)), 10.0)
    x0_init = 0.5 * w
    y0_init = 0.5 * h

    def nll(params: np.ndarray) -> float:
        x0, y0, n_phot, bg = params
        ex = erf((x_edges - x0) * inv_sqrt2_s)
        ey = erf((y_edges - y0) * inv_sqrt2_s)
        px = 0.5 * (ex[1:] - ex[:-1])
        py = 0.5 * (ey[1:] - ey[:-1])
        mu = np.maximum(n_phot * np.outer(py, px) + bg, 1e-9)
        return float(np.sum(mu - y_obs * np.log(mu)))

    bounds = [
        (0.0, float(w)),
        (0.0, float(h)),
        (1.0, 1e7),
        (1e-4, 1e5),
    ]
    res = minimize(
        nll,
        x0=np.array([x0_init, y0_init, n_init, b_init], dtype=np.float64),
        method="L-BFGS-B",
        bounds=bounds,
    )
    if not res.success:
        return None

    x0_px, y0_px, n_phot, bg = [float(v) for v in res.x]
    if n_phot <= 0.0 or not (0.0 < x0_px < w and 0.0 < y0_px < h):
        return None

    return x0_px, y0_px, true_sigma_px, n_phot, bg


def localize_frame(
    frame: np.ndarray,
    candidates: np.ndarray,
    pixel_size_nm: float = DEFAULT_PIXEL_SIZE_NM,
    psf_sigma_nm: float = DEFAULT_PSF_SIGMA_NM,
    roi_size_px: int = 7,
    method: str = "lsq",
    read_noise_std: float = 2.0,
) -> np.ndarray:
    """Localize candidate emitters in a single frame and return positions in nm.

    Physics & Output:
        Extracts a `roi_size_px x roi_size_px` (default 7x7) ROI around each
        candidate `(row, col)` and fits a 2D Gaussian using either:
        - `method="lsq"`: Nonlinear least-squares (`scipy.optimize.curve_fit`)
          fitting `(x0, y0, sigma, amplitude, offset)` with rejection of fits
          having `sigma` outside `[0.5, 2.0] * true_sigma`, center outside the
          ROI, or non-positive amplitude.
        - `method="mle"`: Poisson maximum-likelihood fit with fixed
          `sigma = psf_sigma_nm / pixel_size_nm` and erf-integrated PSF.

        Estimated 1D precision `precision_nm` is computed for each localization
        using the Thompson et al. (2002) formula with the fitted photon count N
        and local background noise std `sqrt(max(offset, 0) + read_noise_std^2)`.

    Args:
        frame: 2D camera frame (ny, nx) in photon-equivalent counts.
        candidates: (M, 2) array of `(row, col)` candidate centers.
        pixel_size_nm: Camera pixel size in nm.
        psf_sigma_nm: Expected PSF std in nm.
        roi_size_px: Odd integer ROI side length (default 7).
        method: `"lsq"` or `"mle"`.
        read_noise_std: Camera read noise std in photons/pixel for precision est.

    Returns:
        (K, 5) float64 array of accepted localizations with columns:
        `[x_nm, y_nm, photons, sigma_nm, precision_nm]`.
    """
    if roi_size_px % 2 != 1 or roi_size_px < 3:
        raise ValueError("roi_size_px must be an odd integer >= 3.")
    if method not in ("lsq", "mle"):
        raise ValueError("method must be 'lsq' or 'mle'.")

    img = np.asarray(frame, dtype=np.float64)
    ny, nx = img.shape
    r = roi_size_px // 2
    true_sigma_px = psf_sigma_nm / pixel_size_nm

    results: list[list[float]] = []
    for row, col in np.asarray(candidates, dtype=np.int64):
        if row - r < 0 or row + r + 1 > ny or col - r < 0 or col + r + 1 > nx:
            continue
        roi = img[row - r : row + r + 1, col - r : col + r + 1]

        fit = _fit_roi_lsq(roi, true_sigma_px) if method == "lsq" else _fit_roi_mle(roi, true_sigma_px)
        if fit is None:
            continue

        x0_roi, y0_roi, sigma_px, photons, offset = fit
        x_nm = ((col - r) + x0_roi) * pixel_size_nm
        y_nm = ((row - r) + y0_roi) * pixel_size_nm
        sigma_nm = sigma_px * pixel_size_nm

        bg_std = np.sqrt(max(offset, 0.0) + read_noise_std ** 2)
        prec_nm = thompson_precision_nm(
            photons=photons,
            psf_sigma_nm=psf_sigma_nm,
            pixel_size_nm=pixel_size_nm,
            background_std_photons=bg_std,
        )
        results.append([x_nm, y_nm, photons, sigma_nm, prec_nm])

    if not results:
        return np.empty((0, 5), dtype=np.float64)
    return np.asarray(results, dtype=np.float64)


def localize_stack(
    frames: list[np.ndarray],
    detect_fn,
    pixel_size_nm: float = DEFAULT_PIXEL_SIZE_NM,
    psf_sigma_nm: float = DEFAULT_PSF_SIGMA_NM,
    roi_size_px: int = 7,
    method: str = "lsq",
    read_noise_std: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run detection and localization across a sequence of camera frames.

    Args:
        frames: List of 2D camera frames.
        detect_fn: Callable `detect_fn(frame) -> (M, 2)` candidate `(row, col)`.
        pixel_size_nm: Camera pixel size in nm.
        psf_sigma_nm: Expected PSF std in nm.
        roi_size_px: ROI side length in pixels.
        method: `"lsq"` or `"mle"`.
        read_noise_std: Camera read noise std in photons/pixel.

    Returns:
        Tuple `(localizations, frame_indices)` where `localizations` is `(K, 5)`
        `[x_nm, y_nm, photons, sigma_nm, precision_nm]` and `frame_indices` is
        a `(K,)` int64 array of frame numbers.
    """
    all_locs: list[np.ndarray] = []
    all_frames: list[np.ndarray] = []
    for t, frame in enumerate(frames):
        cands = detect_fn(frame)
        if len(cands) == 0:
            continue
        locs = localize_frame(
            frame,
            cands,
            pixel_size_nm=pixel_size_nm,
            psf_sigma_nm=psf_sigma_nm,
            roi_size_px=roi_size_px,
            method=method,
            read_noise_std=read_noise_std,
        )
        if len(locs) > 0:
            all_locs.append(locs)
            all_frames.append(np.full(len(locs), t, dtype=np.int64))

    if not all_locs:
        return np.empty((0, 5), dtype=np.float64), np.empty((0,), dtype=np.int64)
    return np.vstack(all_locs), np.concatenate(all_frames)
