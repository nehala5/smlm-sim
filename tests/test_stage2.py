"""Stage 2 unit tests: detection, LSQ vs Poisson MLE localization, reconstruction."""

from __future__ import annotations

import numpy as np
import pytest

from smlm import (
    DEFAULT_PIXEL_SIZE_NM,
    DEFAULT_PSF_SIGMA_NM,
    detect_spots,
    localize_frame,
    render_frame,
    render_gaussian_map,
    render_histogram,
    thompson_precision_nm,
)


def test_detect_spots_finds_emitter_and_skips_blank() -> None:
    """DoG detector finds an isolated emitter and returns empty on blank frames."""
    rng = np.random.default_rng(10)
    blank = render_frame(np.empty((0, 3)), image_shape=(20, 20), background_photons=10.0, read_noise_std=2.0, rng=rng)
    cands_blank = detect_spots(blank, psf_sigma_px=0.87, threshold_std=5.0)
    assert len(cands_blank) == 0

    emitter = np.array([[1035.0, 965.0, 1500.0]])
    frame = render_frame(emitter, image_shape=(20, 20), background_photons=10.0, read_noise_std=2.0, rng=rng)
    cands = detect_spots(frame, psf_sigma_px=0.87, threshold_std=4.0)
    assert len(cands) == 1
    row, col = cands[0]
    assert abs(row - 9) <= 1 and abs(col - 10) <= 1


def test_lsq_rejects_bad_sigma_and_negative_amplitude() -> None:
    """LSQ fit rejects hot pixels (sigma too small) and negative troughs."""
    # Single hot pixel (sigma -> 0, well below 0.5 * 0.87 px)
    hot_frame = np.full((20, 20), 10.0, dtype=np.float64)
    hot_frame[10, 10] = 2000.0
    locs_hot = localize_frame(hot_frame, np.array([[10, 10]]), method="lsq")
    assert len(locs_hot) == 0

    # Negative dip (amplitude < 0)
    neg_frame = np.full((20, 20), 100.0, dtype=np.float64)
    neg_frame[10, 10] = 10.0
    locs_neg = localize_frame(neg_frame, np.array([[10, 10]]), method="lsq")
    assert len(locs_neg) == 0


def test_lsq_vs_poisson_mle_comparison() -> None:
    """Compare LSQ and fixed-sigma Poisson MLE on 40 noisy single-emitter frames."""
    rng = np.random.default_rng(2025)
    n_trials = 40
    n_photons = 500.0
    bg = 10.0
    read_std = 2.0

    err_lsq: list[float] = []
    err_mle: list[float] = []

    for _ in range(n_trials):
        x_true = rng.uniform(950.0, 1050.0)
        y_true = rng.uniform(950.0, 1050.0)
        frame = render_frame(
            np.array([[x_true, y_true, n_photons]]),
            image_shape=(20, 20),
            pixel_size_nm=DEFAULT_PIXEL_SIZE_NM,
            psf_sigma_nm=DEFAULT_PSF_SIGMA_NM,
            background_photons=bg,
            read_noise_std=read_std,
            add_noise=True,
            rng=rng,
        )
        cands = detect_spots(frame, psf_sigma_px=DEFAULT_PSF_SIGMA_NM / DEFAULT_PIXEL_SIZE_NM, threshold_std=3.5)
        assert len(cands) >= 1
        # Use brightest/first candidate
        loc_lsq = localize_frame(frame, cands[:1], method="lsq", read_noise_std=read_std)
        loc_mle = localize_frame(frame, cands[:1], method="mle", read_noise_std=read_std)
        if len(loc_lsq) == 1:
            err_lsq.append(float(np.hypot(loc_lsq[0, 0] - x_true, loc_lsq[0, 1] - y_true)))
        if len(loc_mle) == 1:
            err_mle.append(float(np.hypot(loc_mle[0, 0] - x_true, loc_mle[0, 1] - y_true)))

    assert len(err_lsq) >= 35
    assert len(err_mle) >= 35

    rmse_lsq = float(np.sqrt(np.mean(np.square(err_lsq))))
    rmse_mle = float(np.sqrt(np.mean(np.square(err_mle))))
    theo_1d = thompson_precision_nm(n_photons, DEFAULT_PSF_SIGMA_NM, DEFAULT_PIXEL_SIZE_NM, np.sqrt(bg + read_std ** 2))
    theo_2d = np.sqrt(2.0) * theo_1d

    print(f"\n[LSQ vs MLE @ N={n_photons:.0f}] RMSE_LSQ={rmse_lsq:.2f} nm, RMSE_MLE={rmse_mle:.2f} nm, Thompson_2D={theo_2d:.2f} nm")
    # Both should achieve sub-diffraction precision (< 30 nm) and MLE <= LSQ * 1.1
    assert rmse_lsq < 30.0
    assert rmse_mle < 30.0
    assert rmse_mle <= rmse_lsq * 1.1


def test_reconstruct_histogram_and_gaussian_conservation() -> None:
    """2D histogram and Gaussian precision map preserve localization counts."""
    x = np.array([1005.0, 1005.0, 1055.0])
    y = np.array([1005.0, 1005.0, 955.0])
    prec = np.array([12.0, 12.0, 15.0])

    hist = render_histogram(x, y, fov_nm=(2000.0, 2000.0), bin_size_nm=10.0)
    assert hist.shape == (200, 200)
    assert hist.sum() == pytest.approx(3.0)
    assert hist[100, 100] == 2.0

    gmap = render_gaussian_map(x, y, precision_nm=prec, fov_nm=(2000.0, 2000.0), bin_size_nm=10.0)
    assert gmap.shape == (200, 200)
    assert gmap.sum() == pytest.approx(3.0, rel=1e-2)
