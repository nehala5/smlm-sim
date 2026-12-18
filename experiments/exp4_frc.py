"""Experiment 4: Fourier Ring Correlation (FRC) resolution estimation."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from smlm import (
    DEFAULT_PIXEL_SIZE_NM,
    DEFAULT_PSF_SIGMA_NM,
    compute_frc,
    detect_spots,
    localize_stack,
    make_curved_filament,
    render_frame,
    render_gaussian_map,
    simulate_blinking,
)


def run_experiment(
    n_fluorophores: int = 500,
    n_frames: int = 1500,
    seed: int = 404,
) -> tuple[Path, Path]:
    """Simulate a curved filament, compute FRC, and report 1/7-threshold resolution."""
    rng = np.random.default_rng(seed)
    image_shape = (20, 20)
    fov_nm = (image_shape[1] * DEFAULT_PIXEL_SIZE_NM, image_shape[0] * DEFAULT_PIXEL_SIZE_NM)
    psf_sigma_px = DEFAULT_PSF_SIGMA_NM / DEFAULT_PIXEL_SIZE_NM

    xf, yf = make_curved_filament(
        n_fluorophores=n_fluorophores,
        span_nm=1400.0,
        amplitude_nm=250.0,
        center_nm=(1000.0, 1000.0),
        jitter_nm=0.0,
        rng=rng,
    )
    emitter_frames = simulate_blinking(
        xf, yf, n_frames=n_frames, p_on=0.004, mean_on_frames=1.5, mean_photons=1500.0, rng=rng
    )
    cam_frames = [
        render_frame(
            ef,
            image_shape=image_shape,
            background_photons=10.0,
            read_noise_std=2.0,
            add_noise=True,
            rng=rng,
        )
        for ef in emitter_frames
    ]

    locs, _ = localize_stack(
        cam_frames,
        detect_fn=lambda fr: detect_spots(fr, psf_sigma_px=psf_sigma_px, threshold_std=4.0),
        method="mle",
        read_noise_std=2.0,
    )

    freqs, frc_vals, res_nm = compute_frc(
        locs[:, 0], locs[:, 1], fov_nm=fov_nm, bin_size_nm=5.0, seed=seed
    )
    print(
        f"[FRC] localizations={len(locs)} | median_precision={np.median(locs[:, 4]):.2f} nm | "
        f"FRC_resolution(1/7)={res_nm:.2f} nm"
    )

    gmap = render_gaussian_map(
        locs[:, 0], locs[:, 1], precision_nm=locs[:, 4], fov_nm=fov_nm, bin_size_nm=5.0, min_sigma_nm=5.0
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=150, constrained_layout=True)

    ax1.imshow(gmap, origin="lower", extent=[0.0, fov_nm[0], 0.0, fov_nm[1]], cmap="hot")
    ax1.set_xlim(200, 1800)
    ax1.set_ylim(500, 1500)
    ax1.set_title(f"Curved Filament Reconstruction ({len(locs)} locs)")
    ax1.set_xlabel("x (nm)")
    ax1.set_ylabel("y (nm)")

    ax2.plot(freqs[1:], frc_vals[1:], color="#1f77b4", lw=1.8, label="FRC curve")
    ax2.axhline(1.0 / 7.0, color="#d62728", linestyle="--", lw=1.2, label="1/7 threshold (0.143)")
    if np.isfinite(res_nm):
        q_star = 1.0 / res_nm
        ax2.axvline(q_star, color="#2ca02c", linestyle=":", lw=1.4, label=f"Resolution = {res_nm:.1f} nm")
        ax2.plot([q_star], [1.0 / 7.0], "o", color="#2ca02c", markersize=6)
    ax2.set_xlabel("Spatial Frequency q (nm^-1)")
    ax2.set_ylabel("Fourier Ring Correlation")
    ax2.set_ylim(-0.1, 1.05)
    ax2.set_title("Exp 4: Fourier Ring Correlation (FRC)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend()

    out_dir = REPO_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "exp4_frc.png"
    csv_path = out_dir / "exp4_frc.csv"

    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["freq_inv_nm", "frc", "frc_resolution_nm"])
        writer.writeheader()
        for q, val in zip(freqs, frc_vals):
            writer.writerow({"freq_inv_nm": float(q), "frc": float(val), "frc_resolution_nm": res_nm})

    print(f"Saved {png_path} and {csv_path}")
    return png_path, csv_path


if __name__ == "__main__":
    run_experiment()
