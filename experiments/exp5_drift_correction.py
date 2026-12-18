"""Stage 4 Experiment: Linear stage drift simulation, RCC estimation, and correction."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from smlm import (
    DEFAULT_PIXEL_SIZE_NM,
    DEFAULT_PSF_SIGMA_NM,
    apply_linear_drift,
    correct_linear_drift,
    detect_spots,
    estimate_linear_drift,
    localize_stack,
    make_ring,
    render_frame,
    render_gaussian_map,
    simulate_blinking,
)


def run_experiment(
    n_frames: int = 1500,
    drift_rate: tuple[float, float] = (0.04, -0.025),
    seed: int = 505,
) -> tuple[Path, Path]:
    """Simulate a drifted 100 nm ring, estimate/correct drift, and compare errors."""
    rng = np.random.default_rng(seed)
    image_shape = (20, 20)
    fov_nm = (image_shape[1] * DEFAULT_PIXEL_SIZE_NM, image_shape[0] * DEFAULT_PIXEL_SIZE_NM)
    psf_sigma_px = DEFAULT_PSF_SIGMA_NM / DEFAULT_PIXEL_SIZE_NM
    cx, cy = 1000.0, 1000.0

    xr, yr = make_ring(n_fluorophores=250, diameter_nm=100.0, center_nm=(cx, cy), jitter_nm=0.0, rng=rng)
    emitter_frames = simulate_blinking(
        xr, yr, n_frames=n_frames, p_on=0.004, mean_on_frames=1.5, mean_photons=1500.0, rng=rng
    )
    drifted_frames = apply_linear_drift(emitter_frames, drift_rate_nm_per_frame=drift_rate)

    cam_frames = [
        render_frame(
            ef,
            image_shape=image_shape,
            background_photons=10.0,
            read_noise_std=2.0,
            add_noise=True,
            rng=rng,
        )
        for ef in drifted_frames
    ]

    locs, frame_idx = localize_stack(
        cam_frames,
        detect_fn=lambda fr: detect_spots(fr, psf_sigma_px=psf_sigma_px, threshold_std=4.8),
        method="mle",
        read_noise_std=2.0,
    )

    x_before, y_before = locs[:, 0], locs[:, 1]
    (vx_est, vy_est), bin_times, shifts_x, shifts_y = estimate_linear_drift(
        x_before,
        y_before,
        frame_idx,
        n_frames=n_frames,
        n_bins=5,
        fov_nm=fov_nm,
        bin_size_nm=10.0,
        smooth_sigma_nm=15.0,
    )
    x_after, y_after = correct_linear_drift(x_before, y_before, frame_idx, (vx_est, vy_est))

    # Ground-truth error against the static 100 nm ring
    truth_tree = cKDTree(np.column_stack([xr, yr]))
    dists_before, _ = truth_tree.query(np.column_stack([x_before, y_before]))
    dists_after, _ = truth_tree.query(np.column_stack([x_after, y_after]))

    rmse_before = float(np.sqrt(np.mean(dists_before ** 2)))
    rmse_after = float(np.sqrt(np.mean(dists_after ** 2)))
    mean_before = float(np.mean(dists_before))
    mean_after = float(np.mean(dists_after))
    med_before = float(np.median(dists_before))
    med_after = float(np.median(dists_after))

    print(
        f"[Drift] True rate=({drift_rate[0]:.4f}, {drift_rate[1]:.4f}) nm/frame | "
        f"Est=({vx_est:.4f}, {vy_est:.4f}) nm/frame"
    )
    print(
        f"[Error] Before: median={med_before:.2f} nm, mean={mean_before:.2f} nm, RMSE={rmse_before:.2f} nm | "
        f"After: median={med_after:.2f} nm, mean={mean_after:.2f} nm, RMSE={rmse_after:.2f} nm"
    )

    gmap_before = render_gaussian_map(
        x_before, y_before, precision_nm=locs[:, 4], fov_nm=fov_nm, bin_size_nm=5.0, min_sigma_nm=5.0
    )
    gmap_after = render_gaussian_map(
        x_after, y_after, precision_nm=locs[:, 4], fov_nm=fov_nm, bin_size_nm=5.0, min_sigma_nm=5.0
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=150, constrained_layout=True)

    axes[0].imshow(gmap_before, origin="lower", extent=[0.0, fov_nm[0], 0.0, fov_nm[1]], cmap="hot")
    axes[0].set_xlim(750, 1250)
    axes[0].set_ylim(750, 1250)
    axes[0].set_title(f"Before Drift Correction\nMedian err = {med_before:.1f} nm")
    axes[0].set_xlabel("x (nm)")
    axes[0].set_ylabel("y (nm)")

    axes[1].imshow(gmap_after, origin="lower", extent=[0.0, fov_nm[0], 0.0, fov_nm[1]], cmap="hot")
    axes[1].set_xlim(750, 1250)
    axes[1].set_ylim(750, 1250)
    axes[1].set_title(f"After Drift Correction\nMedian err = {med_after:.1f} nm")
    axes[1].set_xlabel("x (nm)")
    axes[1].set_ylabel("y (nm)")

    t_line = np.linspace(0, n_frames, 50)
    t0 = bin_times[0]
    axes[2].plot(t_line, drift_rate[0] * (t_line - t0), "--", color="#1f77b4", label="True dx")
    axes[2].plot(bin_times, shifts_x, "o", color="#1f77b4", label="RCC bin dx")
    axes[2].plot(t_line, vx_est * (t_line - t0), "-", color="#1f77b4", alpha=0.6, label="Fit dx")
    axes[2].plot(t_line, drift_rate[1] * (t_line - t0), "--", color="#d62728", label="True dy")
    axes[2].plot(bin_times, shifts_y, "s", color="#d62728", label="RCC bin dy")
    axes[2].plot(t_line, vy_est * (t_line - t0), "-", color="#d62728", alpha=0.6, label="Fit dy")
    axes[2].set_title("Estimated vs True Stage Drift")
    axes[2].set_xlabel("Frame")
    axes[2].set_ylabel("Relative Drift (nm)")
    axes[2].grid(True, linestyle=":", alpha=0.5)
    axes[2].legend(fontsize=8, ncol=2)

    out_dir = REPO_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "stage4_drift_correction.png"
    csv_path = out_dir / "stage4_drift_correction.csv"

    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "true_vx_nm_per_frame",
                "true_vy_nm_per_frame",
                "est_vx_nm_per_frame",
                "est_vy_nm_per_frame",
                "median_error_before_nm",
                "mean_error_before_nm",
                "rmse_before_nm",
                "median_error_after_nm",
                "mean_error_after_nm",
                "rmse_after_nm",
                "n_localizations",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "true_vx_nm_per_frame": drift_rate[0],
                "true_vy_nm_per_frame": drift_rate[1],
                "est_vx_nm_per_frame": vx_est,
                "est_vy_nm_per_frame": vy_est,
                "median_error_before_nm": med_before,
                "mean_error_before_nm": mean_before,
                "rmse_before_nm": rmse_before,
                "median_error_after_nm": med_after,
                "mean_error_after_nm": mean_after,
                "rmse_after_nm": rmse_after,
                "n_localizations": len(locs),
            }
        )

    print(f"Saved {png_path} and {csv_path}")
    return png_path, csv_path


if __name__ == "__main__":
    run_experiment()
