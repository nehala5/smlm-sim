"""FastAPI backend serving the SMLM simulator API and built React frontend."""

from __future__ import annotations

import base64
import csv
import io
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent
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
    make_curved_filament,
    make_parallel_lines,
    make_ring,
    render_frame,
    render_gaussian_map,
    render_histogram,
    render_psf_erf,
    render_widefield,
    simulate_blinking,
)

app = FastAPI(title="SMLM Simulator API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FIGURES_DIR = REPO_ROOT / "figures"
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


class SimParams(BaseModel):
    structure: str = "ring"  # "ring" | "lines" | "filament"
    n_fluor: int = 200
    jitter_nm: float = 0.0
    ring_diam_nm: float = 100.0
    line_sep_nm: float = 80.0
    line_angle_deg: float = 0.0
    fil_amp_nm: float = 250.0
    n_frames: int = 300
    p_on: float = 0.006
    mean_on_frames: float = 1.5
    mean_photons: float = 1500.0
    pixel_size_nm: float = DEFAULT_PIXEL_SIZE_NM
    psf_sigma_nm: float = DEFAULT_PSF_SIGMA_NM
    bg_photons: float = 10.0
    read_noise_std: float = 2.0
    seed: int = 42
    frame_idx: int = 0
    fit_method: str = "mle"
    thresh_std: float = 4.0
    bin_size_nm: float = 10.0
    enable_drift: bool = False
    drift_vx: float = 0.05
    drift_vy: float = -0.03


def _fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_structure(p: SimParams, rng: np.random.Generator, fov_nm: float) -> tuple[np.ndarray, np.ndarray]:
    center = (0.5 * fov_nm, 0.5 * fov_nm)
    if p.structure == "ring":
        return make_ring(p.n_fluor, diameter_nm=p.ring_diam_nm, center_nm=center, jitter_nm=p.jitter_nm, rng=rng)
    if p.structure == "lines":
        return make_parallel_lines(
            p.n_fluor,
            separation_nm=p.line_sep_nm,
            length_nm=0.5 * fov_nm,
            center_nm=center,
            angle_deg=p.line_angle_deg,
            jitter_nm=p.jitter_nm,
            rng=rng,
        )
    return make_curved_filament(
        p.n_fluor,
        span_nm=0.7 * fov_nm,
        amplitude_nm=p.fil_amp_nm,
        center_nm=center,
        jitter_nm=p.jitter_nm,
        rng=rng,
    )


@app.post("/api/simulate")
def api_simulate(p: SimParams) -> dict:
    """Run Stage 1 simulation and return 3-panel plot + physics metrics."""
    image_shape = (20, 20)
    fov_nm = image_shape[0] * p.pixel_size_nm
    rng = np.random.default_rng(p.seed)
    x_nm, y_nm = _build_structure(p, rng, fov_nm)
    frames_emitters = simulate_blinking(
        x_nm, y_nm, n_frames=p.n_frames, p_on=p.p_on, mean_on_frames=p.mean_on_frames, mean_photons=p.mean_photons, rng=rng
    )
    idx = max(0, min(p.frame_idx, p.n_frames - 1))
    noisy_frame = render_frame(
        frames_emitters[idx],
        image_shape=image_shape,
        pixel_size_nm=p.pixel_size_nm,
        psf_sigma_nm=p.psf_sigma_nm,
        background_photons=p.bg_photons,
        read_noise_std=p.read_noise_std,
        add_noise=True,
        rng=np.random.default_rng(p.seed + 1000 + idx),
    )
    widefield = render_widefield(
        x_nm,
        y_nm,
        mean_photons=p.mean_photons,
        image_shape=image_shape,
        pixel_size_nm=p.pixel_size_nm,
        psf_sigma_nm=p.psf_sigma_nm,
        background_photons=p.bg_photons,
        read_noise_std=p.read_noise_std,
        add_noise=True,
        rng=np.random.default_rng(p.seed + 2000),
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1), constrained_layout=True)
    extent = [0.0, fov_nm, 0.0, fov_nm]
    axes[0].scatter(x_nm, y_nm, s=12, color="#38bdf8", alpha=0.9, edgecolors="none")
    axes[0].set_xlim(0.0, fov_nm)
    axes[0].set_ylim(0.0, fov_nm)
    axes[0].set_aspect("equal")
    axes[0].set_title("Ground Truth (nm)")
    axes[0].grid(True, linestyle=":", alpha=0.35)

    im1 = axes[1].imshow(noisy_frame, origin="lower", extent=extent, cmap="inferno")
    axes[1].set_title(f"Frame #{idx} ({len(frames_emitters[idx])} ON)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Photons")

    im2 = axes[2].imshow(widefield, origin="lower", extent=extent, cmap="inferno")
    axes[2].set_title("Widefield (All ON)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="Photons")

    for ax in axes:
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("y (nm)")

    total_active = sum(len(f) for f in frames_emitters)
    noiseless_sum = (
        float(
            render_psf_erf(
                frames_emitters[idx][:, 0],
                frames_emitters[idx][:, 1],
                frames_emitters[idx][:, 2],
                image_shape=image_shape,
                pixel_size_nm=p.pixel_size_nm,
                psf_sigma_nm=p.psf_sigma_nm,
            ).sum()
        )
        if len(frames_emitters[idx]) > 0
        else 0.0
    )
    expected_sum = float(frames_emitters[idx][:, 2].sum()) if len(frames_emitters[idx]) > 0 else 0.0

    return {
        "image_b64": _fig_to_b64(fig),
        "metrics": {
            "fwhm_nm": round(2.35482 * p.psf_sigma_nm, 1),
            "mean_on_per_frame": round(total_active / p.n_frames, 2),
            "noiseless_sum": round(noiseless_sum, 1),
            "expected_sum": round(expected_sum, 1),
            "total_events": int(total_active),
        },
    }


@app.post("/api/reconstruct")
def api_reconstruct(p: SimParams) -> dict:
    """Run Stage 2 & 4 detection, localization, optional drift RCC, and reconstruction."""
    image_shape = (20, 20)
    fov_nm = image_shape[0] * p.pixel_size_nm
    rng = np.random.default_rng(p.seed)
    x_nm, y_nm = _build_structure(p, rng, fov_nm)
    frames_emitters = simulate_blinking(
        x_nm, y_nm, n_frames=p.n_frames, p_on=p.p_on, mean_on_frames=p.mean_on_frames, mean_photons=p.mean_photons, rng=rng
    )
    widefield = render_widefield(
        x_nm,
        y_nm,
        mean_photons=p.mean_photons,
        image_shape=image_shape,
        pixel_size_nm=p.pixel_size_nm,
        psf_sigma_nm=p.psf_sigma_nm,
        background_photons=p.bg_photons,
        read_noise_std=p.read_noise_std,
        add_noise=True,
        rng=np.random.default_rng(p.seed + 2000),
    )

    ef_stack = apply_linear_drift(frames_emitters, (p.drift_vx, p.drift_vy)) if p.enable_drift else frames_emitters
    cam_rng = np.random.default_rng(p.seed + 5000)
    cam_frames = [
        render_frame(
            ef,
            image_shape=image_shape,
            pixel_size_nm=p.pixel_size_nm,
            psf_sigma_nm=p.psf_sigma_nm,
            background_photons=p.bg_photons,
            read_noise_std=p.read_noise_std,
            add_noise=True,
            rng=cam_rng,
        )
        for ef in ef_stack
    ]
    psf_sigma_px = p.psf_sigma_nm / p.pixel_size_nm
    locs, frame_idx = localize_stack(
        cam_frames,
        detect_fn=lambda fr: detect_spots(fr, psf_sigma_px=psf_sigma_px, threshold_std=p.thresh_std),
        pixel_size_nm=p.pixel_size_nm,
        psf_sigma_nm=p.psf_sigma_nm,
        method=p.fit_method,
        read_noise_std=p.read_noise_std,
    )

    if len(locs) == 0:
        return {"error": "No valid localizations accepted. Lower threshold or increase N0."}

    x_plot, y_plot = locs[:, 0], locs[:, 1]
    est_drift = None
    if p.enable_drift and len(locs) >= 20:
        (vx_est, vy_est), _, _, _ = estimate_linear_drift(
            x_plot, y_plot, frame_idx, n_frames=p.n_frames, fov_nm=(fov_nm, fov_nm), bin_size_nm=p.bin_size_nm
        )
        x_plot, y_plot = correct_linear_drift(x_plot, y_plot, frame_idx, (vx_est, vy_est))
        est_drift = [round(vx_est, 4), round(vy_est, 4)]

    hist = render_histogram(x_plot, y_plot, fov_nm=(fov_nm, fov_nm), bin_size_nm=p.bin_size_nm)
    gmap = render_gaussian_map(
        x_plot, y_plot, precision_nm=locs[:, 4], fov_nm=(fov_nm, fov_nm), bin_size_nm=p.bin_size_nm
    )

    zoom = 0.25 * fov_nm
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1), constrained_layout=True)
    extent = [0.0, fov_nm, 0.0, fov_nm]
    axes[0].imshow(widefield, origin="lower", extent=extent, cmap="inferno")
    axes[0].set_title("Widefield")
    axes[1].imshow(hist, origin="lower", extent=extent, cmap="hot")
    axes[1].set_title(f"{p.bin_size_nm:.0f} nm Histogram ({len(locs)} locs)")
    axes[2].imshow(gmap, origin="lower", extent=extent, cmap="hot")
    axes[2].set_title(f"Gaussian Precision Map ({p.fit_method.upper()})")
    for ax in axes:
        ax.set_xlim(zoom, fov_nm - zoom)
        ax.set_ylim(zoom, fov_nm - zoom)
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("y (nm)")

    return {
        "image_b64": _fig_to_b64(fig),
        "metrics": {
            "n_localizations": int(len(locs)),
            "median_precision_nm": round(float(np.median(locs[:, 4])), 2),
            "median_photons": round(float(np.median(locs[:, 2])), 0),
            "est_drift": est_drift,
        },
    }


@app.get("/api/experiments")
def api_experiments() -> dict:
    """Return pre-computed Stage 3-5 experiment figures and CSV rows."""
    items = [
        ("Exp 1: Precision vs Photon Count (Thompson 2002)", "exp1_precision_vs_photons"),
        ("Exp 2: Parallel-Line Resolvability (200 to 40 nm)", "exp2_resolvability"),
        ("Exp 3: Emitter Density Sweep", "exp3_density_study"),
        ("Exp 4: Fourier Ring Correlation (1/7 Threshold)", "exp4_frc"),
        ("Stage 4: Linear Stage Drift Correction (RCC)", "stage4_drift_correction"),
        ("Stage 5: PyTorch SubpixelCNN vs Poisson MLE", "stage5_cnn_vs_mle"),
    ]
    out = []
    for title, stem in items:
        png_path = FIGURES_DIR / f"{stem}.png"
        csv_path = FIGURES_DIR / f"{stem}.csv"
        rows = []
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))[:25]
        out.append(
            {
                "title": title,
                "stem": stem,
                "image_url": f"/figures/{stem}.png" if png_path.exists() else None,
                "rows": rows,
            }
        )
    return {"experiments": out}


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
