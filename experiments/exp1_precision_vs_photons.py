"""Experiment 1: Localization RMSE vs photon count N compared to Thompson (2002)."""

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
    render_frame,
    thompson_precision_nm,
)


def run_experiment(
    photon_counts: list[int] | None = None,
    n_trials: int = 120,
    seed: int = 101,
) -> tuple[Path, Path]:
    """Measure 1D localization RMSE vs photon count at two background levels."""
    if photon_counts is None:
        photon_counts = [100, 200, 400, 700, 1000, 1500, 2500, 5000]

    rng = np.random.default_rng(seed)
    image_shape = (20, 20)
    psf_sigma_px = DEFAULT_PSF_SIGMA_NM / DEFAULT_PIXEL_SIZE_NM

    bg_configs = [
        {"label": "Low bg (b=2, read=1)", "b": 2.0, "read": 1.0, "color": "#1f77b4"},
        {"label": "High bg (b=25, read=3)", "b": 25.0, "read": 3.0, "color": "#d62728"},
    ]

    rows: list[dict[str, float | str]] = []
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150, constrained_layout=True)

    n_dense = np.logspace(np.log10(80), np.log10(6000), 200)

    for cfg in bg_configs:
        b_mean = float(cfg["b"])
        r_std = float(cfg["read"])
        b_std = float(np.sqrt(b_mean + r_std ** 2))

        theo_dense = [
            thompson_precision_nm(n, DEFAULT_PSF_SIGMA_NM, DEFAULT_PIXEL_SIZE_NM, b_std)
            for n in n_dense
        ]
        ax.loglog(n_dense, theo_dense, "--", color=cfg["color"], alpha=0.85, label=f"Thompson theory: {cfg['label']}")

        meas_rmse: list[float] = []
        for n_phot in photon_counts:
            sq_errs_1d: list[float] = []
            for _ in range(n_trials):
                x_true = rng.uniform(900.0, 1100.0)
                y_true = rng.uniform(900.0, 1100.0)
                frame = render_frame(
                    np.array([[x_true, y_true, float(n_phot)]]),
                    image_shape=image_shape,
                    pixel_size_nm=DEFAULT_PIXEL_SIZE_NM,
                    psf_sigma_nm=DEFAULT_PSF_SIGMA_NM,
                    background_photons=b_mean,
                    read_noise_std=r_std,
                    add_noise=True,
                    rng=rng,
                )
                cands = detect_spots(frame, psf_sigma_px=psf_sigma_px, threshold_std=3.0)
                if len(cands) == 0:
                    continue
                # Pick candidate closest to true position
                cand_xy = (cands[:, ::-1] + 0.5) * DEFAULT_PIXEL_SIZE_NM
                dists = np.hypot(cand_xy[:, 0] - x_true, cand_xy[:, 1] - y_true)
                best_idx = int(np.argmin(dists))
                if dists[best_idx] > 200.0:
                    continue

                locs = localize_frame(
                    frame,
                    cands[best_idx : best_idx + 1],
                    pixel_size_nm=DEFAULT_PIXEL_SIZE_NM,
                    psf_sigma_nm=DEFAULT_PSF_SIGMA_NM,
                    method="mle",
                    read_noise_std=r_std,
                )
                if len(locs) == 1:
                    dx = locs[0, 0] - x_true
                    dy = locs[0, 1] - y_true
                    sq_errs_1d.append(0.5 * (dx ** 2 + dy ** 2))

            rmse_1d = float(np.sqrt(np.mean(sq_errs_1d))) if sq_errs_1d else float("nan")
            theo_1d = thompson_precision_nm(float(n_phot), DEFAULT_PSF_SIGMA_NM, DEFAULT_PIXEL_SIZE_NM, b_std)
            yield_pct = 100.0 * len(sq_errs_1d) / n_trials
            meas_rmse.append(rmse_1d)
            rows.append(
                {
                    "background_label": cfg["label"],
                    "b_photons": b_mean,
                    "read_noise_std": r_std,
                    "b_std_total": b_std,
                    "photons_N": float(n_phot),
                    "measured_1d_rmse_nm": rmse_1d,
                    "thompson_1d_nm": theo_1d,
                    "detection_yield_pct": yield_pct,
                }
            )
            print(
                f"[{cfg['label']}] N={n_phot:4d} | RMSE_1D={rmse_1d:5.2f} nm | "
                f"Thompson={theo_1d:5.2f} nm | yield={yield_pct:5.1f}%"
            )

        ax.loglog(
            photon_counts,
            meas_rmse,
            "o",
            color=cfg["color"],
            markersize=6,
            label=f"Measured MLE: {cfg['label']}",
        )

    ax.set_xlabel("Signal Photons per Localization (N)")
    ax.set_ylabel("1D Localization Precision / RMSE (nm)")
    ax.set_title("Exp 1: Localization Precision vs Photon Count (Thompson et al., 2002)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)

    out_dir = REPO_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "exp1_precision_vs_photons.png"
    csv_path = out_dir / "exp1_precision_vs_photons.csv"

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
