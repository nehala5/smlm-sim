"""Generate Stage 1 verification figure: ground truth, one noisy frame, widefield."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Allow running directly as `python scripts/stage1_figure.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from smlm import (
    DEFAULT_PIXEL_SIZE_NM,
    DEFAULT_PSF_SIGMA_NM,
    make_ring,
    render_frame,
    render_widefield,
    simulate_blinking,
)


def main() -> Path:
    """Run deterministic Stage 1 simulation and save the 3-panel figure."""
    rng = np.random.default_rng(42)
    image_shape = (20, 20)
    fov_nm = image_shape[0] * DEFAULT_PIXEL_SIZE_NM
    center_nm = (0.5 * fov_nm, 0.5 * fov_nm)

    x_nm, y_nm = make_ring(
        n_fluorophores=200,
        diameter_nm=100.0,
        center_nm=center_nm,
        jitter_nm=0.0,
        rng=rng,
    )

    frames = simulate_blinking(
        x_nm,
        y_nm,
        n_frames=50,
        p_on=0.015,
        mean_on_frames=2.0,
        mean_photons=1500.0,
        rng=rng,
    )

    # Pick the first frame that has at least 2 active emitters for visualization.
    chosen_idx = next((i for i, f in enumerate(frames) if len(f) >= 2), 0)
    noisy_frame = render_frame(
        frames[chosen_idx],
        image_shape=image_shape,
        pixel_size_nm=DEFAULT_PIXEL_SIZE_NM,
        psf_sigma_nm=DEFAULT_PSF_SIGMA_NM,
        background_photons=10.0,
        read_noise_std=2.0,
        add_noise=True,
        rng=rng,
    )

    widefield = render_widefield(
        x_nm,
        y_nm,
        mean_photons=1500.0,
        image_shape=image_shape,
        pixel_size_nm=DEFAULT_PIXEL_SIZE_NM,
        psf_sigma_nm=DEFAULT_PSF_SIGMA_NM,
        background_photons=10.0,
        read_noise_std=2.0,
        add_noise=True,
        rng=rng,
    )

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150, constrained_layout=True)
    extent = [0.0, fov_nm, 0.0, fov_nm]

    # Panel 1: Ground truth
    ax = axes[0]
    ax.scatter(x_nm, y_nm, s=14, color="#1f77b4", alpha=0.85, edgecolors="none")
    ax.set_xlim(700, 1300)
    ax.set_ylim(700, 1300)
    ax.set_aspect("equal")
    ax.set_title("Ground Truth (100 nm Ring, N=200)")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    ax.grid(True, linestyle=":", alpha=0.4)

    # Panel 2: Single noisy blinking frame
    ax = axes[1]
    im1 = ax.imshow(noisy_frame, origin="lower", extent=extent, cmap="inferno")
    ax.set_xlim(500, 1500)
    ax.set_ylim(500, 1500)
    ax.set_title(f"Single Noisy Frame (#{chosen_idx}, {len(frames[chosen_idx])} ON)")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04, label="Photons")

    # Panel 3: Widefield (all emitters ON)
    ax = axes[2]
    im2 = ax.imshow(widefield, origin="lower", extent=extent, cmap="inferno")
    ax.set_xlim(500, 1500)
    ax.set_ylim(500, 1500)
    ax.set_title("Widefield Image (All Emitters ON)")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label="Photons")

    out_path = REPO_ROOT / "figures" / "stage1_simulator.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


if __name__ == "__main__":
    main()
