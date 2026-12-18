"""Stage 5 Experiment: PyTorch SubpixelCNN vs Poisson MLE & LSQ at low photons."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from smlm import (
    DEFAULT_PIXEL_SIZE_NM,
    DEFAULT_PSF_SIGMA_NM,
    localize_frame,
    render_frame,
    thompson_precision_nm,
)
from smlm.cnn_loc import normalize_roi, train_subpixel_cnn


def run_experiment(
    photon_counts: list[int] | None = None,
    n_test_per_level: int = 150,
    seed: int = 606,
) -> tuple[Path, Path]:
    """Train SubpixelCNN on simulated ROIs and benchmark against MLE & LSQ."""
    if photon_counts is None:
        photon_counts = [100, 150, 250, 400, 700, 1000]

    print("Training SubpixelCNN (4000 ROIs, 35 epochs)...")
    model, loss_history = train_subpixel_cnn(
        n_train=4000, epochs=35, batch_size=128, lr=2e-3, seed=seed
    )
    print(f"Training MSE (px^2): epoch 1 = {loss_history[0]:.4f} -> epoch 35 = {loss_history[-1]:.4f}")

    rng = np.random.default_rng(seed + 1)
    bg = 10.0
    read_std = 2.0
    b_std = float(np.sqrt(bg + read_std ** 2))
    center_cand = np.array([[3, 3]], dtype=np.int64)

    rows: list[dict[str, float]] = []
    cnn_rmses: list[float] = []
    mle_rmses: list[float] = []
    lsq_rmses: list[float] = []
    theo_rmses: list[float] = []

    for n_phot in photon_counts:
        err_cnn: list[float] = []
        err_mle: list[float] = []
        err_lsq: list[float] = []

        for _ in range(n_test_per_level):
            dx_px = float(rng.uniform(-0.5, 0.5))
            dy_px = float(rng.uniform(-0.5, 0.5))
            x_true_nm = (3.5 + dx_px) * DEFAULT_PIXEL_SIZE_NM
            y_true_nm = (3.5 + dy_px) * DEFAULT_PIXEL_SIZE_NM

            roi = render_frame(
                np.array([[x_true_nm, y_true_nm, float(n_phot)]]),
                image_shape=(7, 7),
                pixel_size_nm=DEFAULT_PIXEL_SIZE_NM,
                psf_sigma_nm=DEFAULT_PSF_SIGMA_NM,
                background_photons=bg,
                read_noise_std=read_std,
                add_noise=True,
                rng=rng,
            )

            # CNN prediction
            x_in = torch.from_numpy(normalize_roi(roi)[None, None, :, :])
            with torch.no_grad():
                pred = model(x_in).numpy()[0]
            x_cnn = (3.5 + float(pred[0])) * DEFAULT_PIXEL_SIZE_NM
            y_cnn = (3.5 + float(pred[1])) * DEFAULT_PIXEL_SIZE_NM
            err_cnn.append(0.5 * ((x_cnn - x_true_nm) ** 2 + (y_cnn - y_true_nm) ** 2))

            # Poisson MLE
            loc_mle = localize_frame(roi, center_cand, method="mle", read_noise_std=read_std)
            if len(loc_mle) == 1:
                err_mle.append(0.5 * ((loc_mle[0, 0] - x_true_nm) ** 2 + (loc_mle[0, 1] - y_true_nm) ** 2))

            # 2D Gaussian LSQ
            loc_lsq = localize_frame(roi, center_cand, method="lsq", read_noise_std=read_std)
            if len(loc_lsq) == 1:
                err_lsq.append(0.5 * ((loc_lsq[0, 0] - x_true_nm) ** 2 + (loc_lsq[0, 1] - y_true_nm) ** 2))

        r_cnn = float(np.sqrt(np.mean(err_cnn)))
        r_mle = float(np.sqrt(np.mean(err_mle))) if err_mle else float("nan")
        r_lsq = float(np.sqrt(np.mean(err_lsq))) if err_lsq else float("nan")
        r_theo = thompson_precision_nm(float(n_phot), DEFAULT_PSF_SIGMA_NM, DEFAULT_PIXEL_SIZE_NM, b_std)

        cnn_rmses.append(r_cnn)
        mle_rmses.append(r_mle)
        lsq_rmses.append(r_lsq)
        theo_rmses.append(r_theo)

        rows.append(
            {
                "photons_N": float(n_phot),
                "cnn_1d_rmse_nm": r_cnn,
                "mle_1d_rmse_nm": r_mle,
                "lsq_1d_rmse_nm": r_lsq,
                "thompson_1d_nm": r_theo,
            }
        )
        print(
            f"[N={n_phot:4d}] CNN={r_cnn:5.2f} nm | MLE={r_mle:5.2f} nm | "
            f"LSQ={r_lsq:5.2f} nm | Thompson={r_theo:5.2f} nm"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150, constrained_layout=True)

    ax1.loglog(photon_counts, theo_rmses, "k--", lw=1.4, label="Thompson (2002) theory")
    ax1.loglog(photon_counts, mle_rmses, "o-", color="#1f77b4", label="Poisson MLE (fixed sigma)")
    ax1.loglog(photon_counts, lsq_rmses, "s-", color="#ff7f0e", label="2D Gaussian LSQ")
    ax1.loglog(photon_counts, cnn_rmses, "^-", color="#9467bd", label="PyTorch SubpixelCNN")
    ax1.set_xlabel("Signal Photons per ROI (N)")
    ax1.set_ylabel("1D Localization RMSE (nm)")
    ax1.set_title("Stage 5: CNN vs Physics-Based Fitters (Low Photons)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5)

    ax2.plot(range(1, len(loss_history) + 1), loss_history, color="#9467bd", lw=1.8)
    ax2.set_xlabel("Training Epoch")
    ax2.set_ylabel("MSE Loss (px^2)")
    ax2.set_title("SubpixelCNN Training Curve")
    ax2.grid(True, linestyle=":", alpha=0.5)

    out_dir = REPO_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "stage5_cnn_vs_mle.png"
    csv_path = out_dir / "stage5_cnn_vs_mle.csv"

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
