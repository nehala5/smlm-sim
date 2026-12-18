"""Experiment 3: Emitter density per frame sweep (recall, false/merged, error)."""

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
    localize_frame,
    match_localizations_to_truth,
    render_frame,
    simulate_blinking,
)


def run_experiment(
    p_on_values: list[float] | None = None,
    n_fluorophores: int = 400,
    n_frames: int = 150,
    seed: int = 303,
) -> tuple[Path, Path]:
    """Sweep per-frame emitter density in a 1x1 um^2 region and measure quality."""
    if p_on_values is None:
        p_on_values = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.035, 0.05, 0.08]

    rng = np.random.default_rng(seed)
    image_shape = (20, 20)
    psf_sigma_px = DEFAULT_PSF_SIGMA_NM / DEFAULT_PIXEL_SIZE_NM

    # Uniform fluorophores in central 1000 x 1000 nm (1.0 um^2) region
    x_nm = rng.uniform(500.0, 1500.0, size=n_fluorophores)
    y_nm = rng.uniform(500.0, 1500.0, size=n_fluorophores)
    area_um2 = 1.0

    rows: list[dict[str, float]] = []

    for p_on in p_on_values:
        emitter_frames = simulate_blinking(
            x_nm,
            y_nm,
            n_frames=n_frames,
            p_on=p_on,
            mean_on_frames=1.0,
            mean_photons=1500.0,
            rng=rng,
        )

        total_true = 0
        total_locs = 0
        total_matched = 0
        total_false = 0
        matched_errs: list[np.ndarray] = []

        for ef in emitter_frames:
            total_true += len(ef)
            cam = render_frame(
                ef,
                image_shape=image_shape,
                background_photons=10.0,
                read_noise_std=2.0,
                add_noise=True,
                rng=rng,
            )
            cands = detect_spots(cam, psf_sigma_px=psf_sigma_px, threshold_std=4.0)
            locs = localize_frame(cam, cands, method="mle", read_noise_std=2.0)
            total_locs += len(locs)

            errs, n_m, n_f = match_localizations_to_truth(
                locs[:, :2] if len(locs) > 0 else np.empty((0, 2)),
                ef[:, :2] if len(ef) > 0 else np.empty((0, 2)),
                max_dist_nm=50.0,
            )
            total_matched += n_m
            total_false += n_f
            if len(errs) > 0:
                matched_errs.append(errs)

        density = (total_true / n_frames) / area_um2
        correct_frac = total_matched / max(total_true, 1)
        false_frac = total_false / max(total_locs, 1)
        mean_err = float(np.mean(np.concatenate(matched_errs))) if matched_errs else float("nan")

        rows.append(
            {
                "p_on": p_on,
                "density_emitters_per_um2_per_frame": density,
                "total_true_active": float(total_true),
                "total_localizations": float(total_locs),
                "correct_recall_fraction": correct_frac,
                "false_merged_fraction": false_frac,
                "mean_matched_error_nm": mean_err,
            }
        )
        print(
            f"[density={density:5.2f} /um^2/frame] recall={correct_frac:.3f} | "
            f"false/merged={false_frac:.3f} | mean_err={mean_err:.2f} nm"
        )

    densities = [r["density_emitters_per_um2_per_frame"] for r in rows]
    recalls = [r["correct_recall_fraction"] for r in rows]
    falses = [r["false_merged_fraction"] for r in rows]
    errors = [r["mean_matched_error_nm"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150, constrained_layout=True)

    ax1.semilogx(densities, recalls, "o-", color="#2ca02c", label="Correct Recall (<=50 nm)")
    ax1.semilogx(densities, falses, "s--", color="#d62728", label="False / Merged Locs")
    ax1.set_xlabel("Active Emitter Density (emitters / um^2 / frame)")
    ax1.set_ylabel("Fraction")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_title("Exp 3a: Detection Recall & False/Merged Fraction")
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)
    ax1.legend()

    ax2.semilogx(densities, errors, "o-", color="#1f77b4")
    ax2.set_xlabel("Active Emitter Density (emitters / um^2 / frame)")
    ax2.set_ylabel("Mean Matched Error (nm)")
    ax2.set_title("Exp 3b: Localization Error vs Emitter Density")
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)

    out_dir = REPO_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "exp3_density_study.png"
    csv_path = out_dir / "exp3_density_study.csv"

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
