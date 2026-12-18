"""Experiment 2: Parallel-line resolvability at 200, 100, 60, and 40 nm."""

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
    detect_spots,
    line_profile_valley_ratio,
    localize_stack,
    make_parallel_lines,
    render_frame,
    render_gaussian_map,
    simulate_blinking,
)


def run_experiment(
    separations_nm: list[float] | None = None,
    n_frames: int = 1200,
    seed: int = 202,
) -> tuple[Path, Path]:
    """Simulate and reconstruct parallel lines across separations."""
    if separations_nm is None:
        separations_nm = [200.0, 100.0, 60.0, 40.0]

    image_shape = (20, 20)
    fov_nm = (image_shape[1] * DEFAULT_PIXEL_SIZE_NM, image_shape[0] * DEFAULT_PIXEL_SIZE_NM)
    psf_sigma_px = DEFAULT_PSF_SIGMA_NM / DEFAULT_PIXEL_SIZE_NM
    bin_size_nm = 5.0

    fig, axes = plt.subplots(2, len(separations_nm), figsize=(14.5, 6.8), dpi=150, constrained_layout=True)
    rows: list[dict[str, float | bool]] = []

    for col_idx, sep in enumerate(separations_nm):
        rng = np.random.default_rng(seed + col_idx)
        xl, yl = make_parallel_lines(
            n_fluorophores=400,
            separation_nm=sep,
            length_nm=800.0,
            center_nm=(1000.0, 1000.0),
            angle_deg=0.0,
            jitter_nm=0.0,
            rng=rng,
        )
        emitter_frames = simulate_blinking(
            xl, yl, n_frames=n_frames, p_on=0.003, mean_on_frames=1.5, mean_photons=1500.0, rng=rng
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

        gmap = render_gaussian_map(
            locs[:, 0], locs[:, 1], precision_nm=locs[:, 4], fov_nm=fov_nm, bin_size_nm=bin_size_nm, min_sigma_nm=5.0
        )

        # Transverse profile: average over central x in [700, 1300] nm, y in [800, 1200] nm
        x_lo, x_hi = int(700 / bin_size_nm), int(1300 / bin_size_nm)
        y_lo, y_hi = int(800 / bin_size_nm), int(1200 / bin_size_nm)
        y_axis = (np.arange(y_lo, y_hi) + 0.5) * bin_size_nm
        profile = np.mean(gmap[y_lo:y_hi, x_lo:x_hi], axis=1)
        ratio, resolved = line_profile_valley_ratio(profile)

        rows.append(
            {
                "separation_nm": sep,
                "n_localizations": float(len(locs)),
                "median_precision_nm": float(np.median(locs[:, 4])),
                "valley_to_peak_ratio": ratio,
                "resolved_rayleigh": resolved,
            }
        )
        print(
            f"[sep={sep:5.1f} nm] locs={len(locs):4d} | med_prec={np.median(locs[:, 4]):4.2f} nm | "
            f"valley/peak={ratio:.3f} | resolved={resolved}"
        )

        ax_top = axes[0, col_idx]
        ax_top.imshow(gmap, origin="lower", extent=[0.0, fov_nm[0], 0.0, fov_nm[1]], cmap="hot")
        ax_top.set_xlim(600, 1400)
        ax_top.set_ylim(750, 1250)
        ax_top.set_title(f"{sep:.0f} nm ({'Resolved' if resolved else 'Unresolved'})")
        ax_top.set_xlabel("x (nm)")
        if col_idx == 0:
            ax_top.set_ylabel("y (nm)")

        ax_bot = axes[1, col_idx]
        ax_bot.plot(y_axis, profile, color="#1f77b4", lw=1.8)
        ax_bot.axvline(1000.0 - 0.5 * sep, color="gray", linestyle="--", lw=0.9, alpha=0.7)
        ax_bot.axvline(1000.0 + 0.5 * sep, color="gray", linestyle="--", lw=0.9, alpha=0.7)
        ax_bot.set_title(f"Valley/Peak = {ratio:.2f}")
        ax_bot.set_xlabel("y (nm)")
        if col_idx == 0:
            ax_bot.set_ylabel("Mean Intensity (a.u.)")
        ax_bot.grid(True, linestyle=":", alpha=0.4)

    out_dir = REPO_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "exp2_resolvability.png"
    csv_path = out_dir / "exp2_resolvability.csv"

    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {png_path} and {csv_path}")
    return png_path, csv_path


if __name__ == "__main__":
    run_experiment()
