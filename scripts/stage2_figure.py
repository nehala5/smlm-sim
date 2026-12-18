"""Generate Stage 2 figure: Widefield vs SMLM reconstruction for ring and two lines."""

from __future__ import annotations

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
    localize_stack,
    make_parallel_lines,
    make_ring,
    render_frame,
    render_gaussian_map,
    render_histogram,
    render_widefield,
    simulate_blinking,
)


def _run_pipeline(
    x_nm: np.ndarray,
    y_nm: np.ndarray,
    n_frames: int = 1000,
    p_on: float = 0.004,
    mean_on_frames: float = 1.5,
    mean_photons: float = 1500.0,
    image_shape: tuple[int, int] = (20, 20),
    background_photons: float = 10.0,
    read_noise_std: float = 2.0,
    method: str = "mle",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate blinking stack, localize, and render widefield + super-res maps."""
    rng = np.random.default_rng(seed)
    fov_nm = (image_shape[1] * DEFAULT_PIXEL_SIZE_NM, image_shape[0] * DEFAULT_PIXEL_SIZE_NM)

    widefield = render_widefield(
        x_nm,
        y_nm,
        mean_photons=mean_photons,
        image_shape=image_shape,
        background_photons=background_photons,
        read_noise_std=read_noise_std,
        add_noise=True,
        rng=rng,
    )

    emitter_frames = simulate_blinking(
        x_nm,
        y_nm,
        n_frames=n_frames,
        p_on=p_on,
        mean_on_frames=mean_on_frames,
        mean_photons=mean_photons,
        rng=rng,
    )
    camera_frames = [
        render_frame(
            ef,
            image_shape=image_shape,
            background_photons=background_photons,
            read_noise_std=read_noise_std,
            add_noise=True,
            rng=rng,
        )
        for ef in emitter_frames
    ]

    psf_sigma_px = DEFAULT_PSF_SIGMA_NM / DEFAULT_PIXEL_SIZE_NM
    locs, _ = localize_stack(
        camera_frames,
        detect_fn=lambda fr: detect_spots(fr, psf_sigma_px=psf_sigma_px, threshold_std=4.0),
        method=method,
        read_noise_std=read_noise_std,
    )

    hist = render_histogram(locs[:, 0], locs[:, 1], fov_nm=fov_nm, bin_size_nm=10.0)
    gmap = render_gaussian_map(locs[:, 0], locs[:, 1], precision_nm=locs[:, 4], fov_nm=fov_nm, bin_size_nm=10.0)
    return widefield, hist, gmap, locs


def main() -> Path:
    """Generate and save Stage 2 widefield vs reconstruction comparison."""
    fov = 2000.0
    extent = [0.0, fov, 0.0, fov]

    # 1. 100 nm Ring
    xr, yr = make_ring(n_fluorophores=200, diameter_nm=100.0, center_nm=(1000.0, 1000.0), rng=42)
    wf_ring, hist_ring, gmap_ring, locs_ring = _run_pipeline(xr, yr, seed=42)

    # 2. Two Parallel Lines (80 nm separation)
    xl, yl = make_parallel_lines(
        n_fluorophores=300,
        separation_nm=80.0,
        length_nm=800.0,
        center_nm=(1000.0, 1000.0),
        angle_deg=0.0,
        rng=43,
    )
    wf_lines, hist_lines, gmap_lines, locs_lines = _run_pipeline(xl, yl, seed=43)

    print(f"Ring localizations: {len(locs_ring)}, median precision: {np.median(locs_ring[:, 4]):.2f} nm")
    print(f"Lines localizations: {len(locs_lines)}, median precision: {np.median(locs_lines[:, 4]):.2f} nm")

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=150, constrained_layout=True)

    # Row 0: Ring
    axes[0, 0].imshow(wf_ring, origin="lower", extent=extent, cmap="inferno")
    axes[0, 0].set_xlim(700, 1300)
    axes[0, 0].set_ylim(700, 1300)
    axes[0, 0].set_title("100 nm Ring: Widefield")

    axes[0, 1].imshow(hist_ring, origin="lower", extent=extent, cmap="hot")
    axes[0, 1].set_xlim(700, 1300)
    axes[0, 1].set_ylim(700, 1300)
    axes[0, 1].set_title(f"10 nm Histogram ({len(locs_ring)} locs)")

    axes[0, 2].imshow(gmap_ring, origin="lower", extent=extent, cmap="hot")
    axes[0, 2].set_xlim(700, 1300)
    axes[0, 2].set_ylim(700, 1300)
    axes[0, 2].set_title("Gaussian Precision Map (MLE)")

    # Row 1: Two Parallel Lines (80 nm)
    axes[1, 0].imshow(wf_lines, origin="lower", extent=extent, cmap="inferno")
    axes[1, 0].set_xlim(500, 1500)
    axes[1, 0].set_ylim(500, 1500)
    axes[1, 0].set_title("80 nm Parallel Lines: Widefield")

    axes[1, 1].imshow(hist_lines, origin="lower", extent=extent, cmap="hot")
    axes[1, 1].set_xlim(500, 1500)
    axes[1, 1].set_ylim(500, 1500)
    axes[1, 1].set_title(f"10 nm Histogram ({len(locs_lines)} locs)")

    axes[1, 2].imshow(gmap_lines, origin="lower", extent=extent, cmap="hot")
    axes[1, 2].set_xlim(500, 1500)
    axes[1, 2].set_ylim(500, 1500)
    axes[1, 2].set_title("Gaussian Precision Map (MLE)")

    for ax in axes.ravel():
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("y (nm)")

    out_path = REPO_ROOT / "figures" / "stage2_reconstruction.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


if __name__ == "__main__":
    main()
