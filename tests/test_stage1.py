"""Stage 1 unit tests: structures, blinking, and erf-integrated PSF imaging."""

from __future__ import annotations

import numpy as np
import pytest

from smlm import (
    DEFAULT_PIXEL_SIZE_NM,
    DEFAULT_PSF_SIGMA_NM,
    make_curved_filament,
    make_parallel_lines,
    make_ring,
    render_frame,
    render_psf_erf,
    render_widefield,
    simulate_blinking,
)


def test_structures_geometry_and_reproducibility() -> None:
    """Structures match target geometry (0 jitter) and are reproducible."""
    cx, cy = 1000.0, 1000.0
    xr1, yr1 = make_ring(n_fluorophores=100, diameter_nm=100.0, center_nm=(cx, cy), jitter_nm=0.0, rng=42)
    xr2, yr2 = make_ring(n_fluorophores=100, diameter_nm=100.0, center_nm=(cx, cy), jitter_nm=0.0, rng=42)
    np.testing.assert_allclose(xr1, xr2)
    np.testing.assert_allclose(yr1, yr2)
    radii = np.hypot(xr1 - cx, yr1 - cy)
    np.testing.assert_allclose(radii, 50.0, atol=1e-12)

    xl, yl = make_parallel_lines(
        n_fluorophores=120,
        separation_nm=80.0,
        length_nm=600.0,
        center_nm=(cx, cy),
        angle_deg=0.0,
        jitter_nm=0.0,
        rng=7,
    )
    assert len(xl) == 120
    # Half at cy - 40 nm, half at cy + 40 nm.
    np.testing.assert_allclose(np.sort(np.unique(np.round(yl, 6))), [cy - 40.0, cy + 40.0])

    xf, yf = make_curved_filament(n_fluorophores=150, rng=11)
    assert len(xf) == 150 and len(yf) == 150


def test_blinking_statistics_and_reproducibility() -> None:
    """Blinking reproduces marginal ON probability and fixed-seed determinism."""
    x = np.full(200, 1000.0)
    y = np.full(200, 1000.0)
    frames_a = simulate_blinking(x, y, n_frames=500, p_on=0.03, mean_on_frames=2.0, mean_photons=1200.0, rng=123)
    frames_b = simulate_blinking(x, y, n_frames=500, p_on=0.03, mean_on_frames=2.0, mean_photons=1200.0, rng=123)
    for fa, fb in zip(frames_a, frames_b):
        np.testing.assert_allclose(fa, fb)

    total_active = sum(len(f) for f in frames_a)
    observed_p_on = total_active / (200 * 500)
    assert abs(observed_p_on - 0.03) < 0.005


def test_photon_conservation_interior_and_edge() -> None:
    """Noiseless erf PSF conserves N photons in the interior and clips at edges."""
    n_photons = 2500.0
    img = render_psf_erf(
        x_nm=1030.0,
        y_nm=970.0,
        photons=n_photons,
        image_shape=(20, 20),
        pixel_size_nm=DEFAULT_PIXEL_SIZE_NM,
        psf_sigma_nm=DEFAULT_PSF_SIGMA_NM,
    )
    # 1000 nm from every boundary (> 11 sigma), so photon loss is negligible.
    assert img.sum() == pytest.approx(n_photons, rel=1e-6)

    # Emitter centered on the left sensor edge (x = 0 nm) should lose ~50% of photons.
    edge_img = render_psf_erf(
        x_nm=0.0,
        y_nm=1000.0,
        photons=n_photons,
        image_shape=(20, 20),
        pixel_size_nm=DEFAULT_PIXEL_SIZE_NM,
        psf_sigma_nm=DEFAULT_PSF_SIGMA_NM,
    )
    assert edge_img.sum() == pytest.approx(0.5 * n_photons, rel=1e-4)


def test_psf_subpixel_center_location() -> None:
    """Rendered PSF centroid matches the true subpixel (x0, y0) in nm."""
    x0, y0 = 1037.5, 962.5  # non-integer pixel coordinates (10.375 px, 9.625 px)
    img = render_psf_erf(
        x_nm=x0,
        y_nm=y0,
        photons=5000.0,
        image_shape=(20, 20),
        pixel_size_nm=DEFAULT_PIXEL_SIZE_NM,
        psf_sigma_nm=DEFAULT_PSF_SIGMA_NM,
    )
    ny, nx = img.shape
    x_centers = (np.arange(nx) + 0.5) * DEFAULT_PIXEL_SIZE_NM
    y_centers = (np.arange(ny) + 0.5) * DEFAULT_PIXEL_SIZE_NM
    xx, yy = np.meshgrid(x_centers, y_centers)

    cx_est = float(np.sum(xx * img) / np.sum(img))
    cy_est = float(np.sum(yy * img) / np.sum(img))
    # Discrete pixel-center centroid is within a couple nm of true subpixel center.
    assert abs(cx_est - x0) < 2.0
    assert abs(cy_est - y0) < 2.0


def test_render_frame_and_widefield_shapes_and_noise() -> None:
    """Noisy frame and widefield images have expected shapes and photon levels."""
    x, y = make_ring(n_fluorophores=100, rng=99)
    wf_clean = render_widefield(x, y, mean_photons=1000.0, background_photons=10.0, add_noise=False, rng=99)
    wf_noisy = render_widefield(x, y, mean_photons=1000.0, background_photons=10.0, add_noise=True, rng=99)
    assert wf_clean.shape == (20, 20)
    assert wf_noisy.shape == (20, 20)
    # Total expected photons: 100 * 1000 + 400 * 10 = 104,000.
    assert wf_clean.sum() == pytest.approx(104000.0, rel=1e-4)

    empty_frame = render_frame(np.empty((0, 3)), image_shape=(20, 20), background_photons=10.0, read_noise_std=2.0, rng=1)
    assert empty_frame.shape == (20, 20)
    assert abs(empty_frame.mean() - 10.0) < 1.0
