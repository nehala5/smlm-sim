"""Stage 3 unit tests: matching, FRC, and resolvability metrics."""

from __future__ import annotations

import numpy as np

from smlm import (
    compute_frc,
    line_profile_valley_ratio,
    make_ring,
    match_localizations_to_truth,
)


def test_match_localizations_one_to_one() -> None:
    """KD-tree 1-to-1 matching counts true matches and false/merged points."""
    truth = np.array([[1000.0, 1000.0], [1200.0, 1000.0]])
    locs = np.array([[1005.0, 1002.0], [1010.0, 1005.0], [1500.0, 1500.0]])
    errs, n_matched, n_false = match_localizations_to_truth(locs, truth, max_dist_nm=50.0)
    assert n_matched == 1
    assert n_false == 2
    assert len(errs) == 1
    assert errs[0] < 10.0


def test_compute_frc_returns_finite_resolution() -> None:
    """FRC on a densely sampled noisy ring yields a sub-diffraction resolution."""
    rng = np.random.default_rng(77)
    x_base, y_base = make_ring(n_fluorophores=1000, diameter_nm=150.0, center_nm=(1000.0, 1000.0), jitter_nm=6.0, rng=rng)
    freqs, frc_vals, res_nm = compute_frc(x_base, y_base, fov_nm=(2000.0, 2000.0), bin_size_nm=5.0, seed=77)
    assert len(freqs) == len(frc_vals)
    assert np.isfinite(res_nm)
    assert 5.0 < res_nm < 100.0


def test_line_profile_valley_ratio() -> None:
    """Valley-to-peak criterion distinguishes resolved vs merged profiles."""
    y = np.linspace(-100.0, 100.0, 201)
    # Two well-separated Gaussians (sigma=10, sep=80)
    prof_resolved = np.exp(-0.5 * ((y + 40.0) / 10.0) ** 2) + np.exp(-0.5 * ((y - 40.0) / 10.0) ** 2)
    ratio_r, is_res_r = line_profile_valley_ratio(prof_resolved)
    assert is_res_r and ratio_r < 0.1

    # Merged single Gaussian (sep=10, sigma=20)
    prof_merged = np.exp(-0.5 * ((y + 5.0) / 20.0) ** 2) + np.exp(-0.5 * ((y - 5.0) / 20.0) ** 2)
    ratio_m, is_res_m = line_profile_valley_ratio(prof_merged)
    assert not is_res_m and ratio_m > 0.735
