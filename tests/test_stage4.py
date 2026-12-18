"""Stage 4 unit tests: linear stage drift simulation, RCC estimation, correction."""

from __future__ import annotations

import numpy as np

from smlm import (
    apply_linear_drift,
    correct_linear_drift,
    correct_piecewise_drift,
    estimate_drift_rcc,
    estimate_linear_drift,
    make_ring,
)


def test_linear_drift_estimation_and_correction() -> None:
    """Cross-correlation of time-binned subsets recovers linear drift."""
    rng = np.random.default_rng(42)
    n_frames = 1500
    n_locs = 2000
    cx, cy = 1000.0, 1000.0

    # Sample localizations along a 100 nm ring with realistic 5 nm jitter
    x_true, y_true = make_ring(n_fluorophores=n_locs, diameter_nm=100.0, center_nm=(cx, cy), jitter_nm=5.0, rng=rng)
    frame_idx = np.sort(rng.integers(0, n_frames, size=n_locs))

    vx_true, vy_true = 0.04, -0.03  # 60 nm in x, -45 nm in y over 1500 frames
    x_drift = x_true + vx_true * frame_idx
    y_drift = y_true + vy_true * frame_idx

    (vx_est, vy_est), _, _, _ = estimate_linear_drift(
        x_drift,
        y_drift,
        frame_idx,
        n_frames=n_frames,
        n_bins=5,
        fov_nm=(2000.0, 2000.0),
        bin_size_nm=10.0,
        smooth_sigma_nm=15.0,
    )

    assert abs(vx_est - vx_true) < 0.008
    assert abs(vy_est - vy_true) < 0.008

    x_corr, y_corr = correct_linear_drift(x_drift, y_drift, frame_idx, (vx_est, vy_est))
    err_before = float(np.sqrt(np.mean((x_drift - x_true) ** 2 + (y_drift - y_true) ** 2)))
    err_after = float(np.sqrt(np.mean((x_corr - x_true) ** 2 + (y_corr - y_true) ** 2)))
    assert err_after < err_before * 0.2


def test_apply_linear_drift_frames() -> None:
    """apply_linear_drift shifts emitter coordinates linearly with frame index."""
    frames = [
        np.array([[100.0, 200.0, 1000.0]]),
        np.empty((0, 3)),
        np.array([[100.0, 200.0, 1000.0]]),
    ]
    drifted = apply_linear_drift(frames, (0.5, -0.25))
    np.testing.assert_allclose(drifted[0][0, :2], [100.0, 200.0])
    assert len(drifted[1]) == 0
    np.testing.assert_allclose(drifted[2][0, :2], [101.0, 199.5])


def test_nonlinear_sinusoidal_drift_rcc_piecewise() -> None:
    """RCC + piecewise-linear correction handles non-linear thermal drift."""
    rng = np.random.default_rng(99)
    n_frames = 1800
    n_locs = 2400
    x_true, y_true = make_ring(n_fluorophores=n_locs, diameter_nm=100.0, center_nm=(1000.0, 1000.0), jitter_nm=4.0, rng=rng)
    frame_idx = np.sort(rng.integers(0, n_frames, size=n_locs))

    # Non-linear sinusoidal + linear drift (~50 nm excursion)
    dx_true = 35.0 * np.sin(np.pi * frame_idx / n_frames) + 0.015 * frame_idx
    dy_true = -25.0 * (1.0 - np.cos(np.pi * frame_idx / n_frames))
    x_drift = x_true + dx_true
    y_drift = y_true + dy_true

    bin_times, sx, sy = estimate_drift_rcc(
        x_drift, y_drift, frame_idx, n_frames=n_frames, n_bins=8, fov_nm=(2000.0, 2000.0)
    )
    x_corr, y_corr = correct_piecewise_drift(x_drift, y_drift, frame_idx, bin_times, sx, sy)
    # Remove global mean offset relative to t=0 bin
    x_corr -= float(np.mean(x_corr - x_true))
    y_corr -= float(np.mean(y_corr - y_true))

    err_before = float(np.sqrt(np.mean((x_drift - x_true) ** 2 + (y_drift - y_true) ** 2)))
    err_after = float(np.sqrt(np.mean((x_corr - x_true) ** 2 + (y_corr - y_true) ** 2)))
    assert err_after < err_before * 0.25
