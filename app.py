"""Streamlit web UI for the SMLM Simulator & Reconstruction Pipeline."""

from __future__ import annotations

from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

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


st.set_page_config(
    page_title="SMLM Simulator & Reconstruction",
    layout="wide",
)

st.title("Single-Molecule Localization Microscopy (SMLM) Simulator")
st.caption(
    "Physically accurate forward simulator (nm ground truth -> stochastic blinking -> "
    "erf-integrated 2D Gaussian PSF + shot/read noise) and super-resolution reconstruction."
)

with st.sidebar:
    st.header("1. Structure")
    structure_name = st.selectbox(
        "Target geometry",
        ["Ring (Nuclear Pore)", "Parallel Lines", "Curved Filament"],
    )
    n_fluor = st.slider("Fluorophores (N)", 50, 600, 200, step=25)
    jitter_nm = st.slider("Labeling jitter (nm)", 0.0, 20.0, 0.0, step=1.0)

    if structure_name == "Ring (Nuclear Pore)":
        ring_diam = st.slider("Ring diameter (nm)", 40.0, 300.0, 100.0, step=10.0)
    elif structure_name == "Parallel Lines":
        line_sep = st.slider("Line separation (nm)", 20.0, 300.0, 80.0, step=10.0)
        line_angle = st.slider("Line angle (deg)", 0.0, 90.0, 0.0, step=5.0)
    else:
        fil_amp = st.slider("Filament amplitude (nm)", 50.0, 400.0, 250.0, step=25.0)

    st.header("2. Blinking")
    n_frames = st.slider("Frames", 50, 1000, 300, step=50)
    p_on = st.slider("p_on (per-frame ON prob)", 0.002, 0.10, 0.006, step=0.002, format="%.3f")
    mean_on = st.slider("Mean ON duration (frames)", 1.0, 5.0, 1.5, step=0.5)
    mean_photons = st.slider("Mean photons / ON event (N0)", 100, 5000, 1500, step=100)

    st.header("3. Camera & Optics")
    pixel_size_nm = st.number_input(
        "Pixel size (nm)", min_value=20.0, max_value=200.0, value=DEFAULT_PIXEL_SIZE_NM, step=10.0
    )
    psf_sigma_nm = st.number_input(
        "PSF sigma (nm)",
        min_value=30.0,
        max_value=200.0,
        value=round(DEFAULT_PSF_SIGMA_NM, 2),
        step=5.0,
    )
    bg_photons = st.slider("Background b (photons/px)", 0.0, 50.0, 10.0, step=1.0)
    read_noise = st.slider("Read noise std (photons/px)", 0.0, 10.0, 2.0, step=0.5)
    seed = int(st.number_input("Random seed", min_value=0, max_value=99999, value=42, step=1))

    st.header("4. Localization & Drift")
    fit_method = st.radio(
        "Estimator",
        ["mle", "lsq"],
        format_func=lambda m: "Poisson MLE (fixed sigma)" if m == "mle" else "2D Gaussian LSQ",
    )
    thresh_std = st.slider("Detection threshold (MAD std)", 2.5, 7.0, 4.0, step=0.5)
    bin_size_nm = st.slider("Super-res pixel size (nm)", 5.0, 25.0, 10.0, step=5.0)
    enable_drift = st.checkbox("Simulate linear stage drift & RCC correction", value=False)
    if enable_drift:
        drift_vx = st.slider("Drift vx (nm/frame)", -0.15, 0.15, 0.05, step=0.01, format="%.2f")
        drift_vy = st.slider("Drift vy (nm/frame)", -0.15, 0.15, -0.03, step=0.01, format="%.2f")

image_shape = (20, 20)
fov_nm = image_shape[0] * pixel_size_nm
center_nm = (0.5 * fov_nm, 0.5 * fov_nm)
rng = np.random.default_rng(seed)

if structure_name == "Ring (Nuclear Pore)":
    x_nm, y_nm = make_ring(n_fluor, diameter_nm=ring_diam, center_nm=center_nm, jitter_nm=jitter_nm, rng=rng)
elif structure_name == "Parallel Lines":
    x_nm, y_nm = make_parallel_lines(
        n_fluor,
        separation_nm=line_sep,
        length_nm=0.5 * fov_nm,
        center_nm=center_nm,
        angle_deg=line_angle,
        jitter_nm=jitter_nm,
        rng=rng,
    )
else:
    x_nm, y_nm = make_curved_filament(
        n_fluor,
        span_nm=0.7 * fov_nm,
        amplitude_nm=fil_amp,
        center_nm=center_nm,
        jitter_nm=jitter_nm,
        rng=rng,
    )

frames_emitters = simulate_blinking(
    x_nm,
    y_nm,
    n_frames=n_frames,
    p_on=p_on,
    mean_on_frames=mean_on,
    mean_photons=float(mean_photons),
    rng=rng,
)

widefield = render_widefield(
    x_nm,
    y_nm,
    mean_photons=float(mean_photons),
    image_shape=image_shape,
    pixel_size_nm=pixel_size_nm,
    psf_sigma_nm=psf_sigma_nm,
    background_photons=bg_photons,
    read_noise_std=read_noise,
    add_noise=True,
    rng=np.random.default_rng(seed + 2000),
)

tab1, tab2, tab3 = st.tabs([
    "Stage 1: Forward Simulator",
    "Stage 2: Localization & Reconstruction",
    "Stage 3: Quantitative Experiments",
])

with tab1:
    frame_idx = st.slider("Inspect Frame #", 0, n_frames - 1, 0)
    noisy_frame = render_frame(
        frames_emitters[frame_idx],
        image_shape=image_shape,
        pixel_size_nm=pixel_size_nm,
        psf_sigma_nm=psf_sigma_nm,
        background_photons=bg_photons,
        read_noise_std=read_noise,
        add_noise=True,
        rng=np.random.default_rng(seed + 1000 + frame_idx),
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=130, constrained_layout=True)
    extent = [0.0, fov_nm, 0.0, fov_nm]

    axes[0].scatter(x_nm, y_nm, s=12, color="#1f77b4", alpha=0.85, edgecolors="none")
    axes[0].set_xlim(0.0, fov_nm)
    axes[0].set_ylim(0.0, fov_nm)
    axes[0].set_aspect("equal")
    axes[0].set_title(f"Ground Truth ({structure_name})")
    axes[0].set_xlabel("x (nm)")
    axes[0].set_ylabel("y (nm)")
    axes[0].grid(True, linestyle=":", alpha=0.4)

    im1 = axes[1].imshow(noisy_frame, origin="lower", extent=extent, cmap="inferno")
    axes[1].set_title(f"Frame #{frame_idx} ({len(frames_emitters[frame_idx])} emitters ON)")
    axes[1].set_xlabel("x (nm)")
    axes[1].set_ylabel("y (nm)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Photons")

    im2 = axes[2].imshow(widefield, origin="lower", extent=extent, cmap="inferno")
    axes[2].set_title("Widefield (All Emitters ON)")
    axes[2].set_xlabel("x (nm)")
    axes[2].set_ylabel("y (nm)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="Photons")

    st.pyplot(fig)
    plt.close(fig)

    total_active = sum(len(f) for f in frames_emitters)
    mean_active = total_active / n_frames
    noiseless_sum = (
        render_psf_erf(
            frames_emitters[frame_idx][:, 0],
            frames_emitters[frame_idx][:, 1],
            frames_emitters[frame_idx][:, 2],
            image_shape=image_shape,
            pixel_size_nm=pixel_size_nm,
            psf_sigma_nm=psf_sigma_nm,
        ).sum()
        if len(frames_emitters[frame_idx]) > 0
        else 0.0
    )
    expected_sum = float(frames_emitters[frame_idx][:, 2].sum()) if len(frames_emitters[frame_idx]) > 0 else 0.0
    fwhm_nm = 2.35482 * psf_sigma_nm

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PSF FWHM (diffraction limit)", f"{fwhm_nm:.1f} nm")
    c2.metric("Mean ON / frame", f"{mean_active:.2f}")
    c3.metric("Frame signal (noiseless / true)", f"{noiseless_sum:.0f} / {expected_sum:.0f}")
    c4.metric("Total blinking events", f"{total_active}")

with tab2:
    if st.button("Run Detection & Reconstruction", type="primary"):
        with st.spinner(f"Rendering {n_frames} frames and fitting ({fit_method.upper()})..."):
            ef_stack = (
                apply_linear_drift(frames_emitters, (drift_vx, drift_vy))
                if enable_drift
                else frames_emitters
            )
            cam_rng = np.random.default_rng(seed + 5000)
            camera_frames = [
                render_frame(
                    ef,
                    image_shape=image_shape,
                    pixel_size_nm=pixel_size_nm,
                    psf_sigma_nm=psf_sigma_nm,
                    background_photons=bg_photons,
                    read_noise_std=read_noise,
                    add_noise=True,
                    rng=cam_rng,
                )
                for ef in ef_stack
            ]
            psf_sigma_px = psf_sigma_nm / pixel_size_nm
            locs, frame_idx = localize_stack(
                camera_frames,
                detect_fn=lambda fr: detect_spots(fr, psf_sigma_px=psf_sigma_px, threshold_std=thresh_std),
                pixel_size_nm=pixel_size_nm,
                psf_sigma_nm=psf_sigma_nm,
                method=fit_method,
                read_noise_std=read_noise,
            )

        if len(locs) == 0:
            st.warning("No valid localizations accepted. Try lowering the detection threshold or increasing N0.")
        else:
            x_plot, y_plot = locs[:, 0], locs[:, 1]
            drift_msg = ""
            if enable_drift and len(locs) >= 20:
                (vx_est, vy_est), _, _, _ = estimate_linear_drift(
                    x_plot, y_plot, frame_idx, n_frames=n_frames, fov_nm=(fov_nm, fov_nm), bin_size_nm=bin_size_nm
                )
                x_plot, y_plot = correct_linear_drift(x_plot, y_plot, frame_idx, (vx_est, vy_est))
                drift_msg = f" | RCC drift est: ({vx_est:.3f}, {vy_est:.3f}) nm/frame"

            hist = render_histogram(x_plot, y_plot, fov_nm=(fov_nm, fov_nm), bin_size_nm=bin_size_nm)
            gmap = render_gaussian_map(
                x_plot, y_plot, precision_nm=locs[:, 4], fov_nm=(fov_nm, fov_nm), bin_size_nm=bin_size_nm
            )

            zoom_margin = 0.25 * fov_nm
            fig2, axes2 = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=130, constrained_layout=True)
            extent = [0.0, fov_nm, 0.0, fov_nm]

            axes2[0].imshow(widefield, origin="lower", extent=extent, cmap="inferno")
            axes2[0].set_title("Widefield (Diffraction-Limited)")
            axes2[1].imshow(hist, origin="lower", extent=extent, cmap="hot")
            axes2[1].set_title(f"{bin_size_nm:.0f} nm Histogram ({len(locs)} locs)")
            axes2[2].imshow(gmap, origin="lower", extent=extent, cmap="hot")
            axes2[2].set_title(f"Gaussian Precision Map ({fit_method.upper()})")

            for ax in axes2:
                ax.set_xlim(zoom_margin, fov_nm - zoom_margin)
                ax.set_ylim(zoom_margin, fov_nm - zoom_margin)
                ax.set_xlabel("x (nm)")
                ax.set_ylabel("y (nm)")

            st.pyplot(fig2)
            plt.close(fig2)

            m1, m2, m3 = st.columns(3)
            m1.metric("Accepted localizations", f"{len(locs)}")
            m2.metric("Median Thompson precision", f"{np.median(locs[:, 4]):.2f} nm")
            m3.metric("Median fitted photons", f"{np.median(locs[:, 2]):.0f}{drift_msg}")
    else:
        st.info("Click **Run Detection & Reconstruction** to localize all frames and render the super-resolution image.")

with tab3:
    st.subheader("Pre-computed Quantitative Experiments (Stage 3)")
    fig_dir = Path(__file__).resolve().parent / "figures"
    exp_items = [
        ("Exp 1: Precision vs Photon Count (Thompson 2002)", "exp1_precision_vs_photons"),
        ("Exp 2: Parallel-Line Resolvability (200 to 40 nm)", "exp2_resolvability"),
        ("Exp 3: Emitter Density Sweep", "exp3_density_study"),
        ("Exp 4: Fourier Ring Correlation (1/7 Threshold)", "exp4_frc"),
        ("Stage 4: Linear Stage Drift Correction (RCC)", "stage4_drift_correction"),
        ("Stage 5: PyTorch SubpixelCNN vs Poisson MLE", "stage5_cnn_vs_mle"),
    ]
    for title, stem in exp_items:
        png_file = fig_dir / f"{stem}.png"
        csv_file = fig_dir / f"{stem}.csv"
        with st.expander(title, expanded=(stem == "exp1_precision_vs_photons")):
            if png_file.exists():
                st.image(str(png_file), width="stretch")
            else:
                st.warning(f"Missing {png_file.name}. Run `python experiments/{stem}.py`.")
            if csv_file.exists():
                with csv_file.open("r", encoding="utf-8") as f:
                    data = list(csv.DictReader(f))
                st.dataframe(data[:20], width="stretch")
