# SMLM Simulator & Reconstruction Pipeline (`smlm-sim`)

A self-contained, physically grounded Python simulator and super-resolution reconstruction pipeline for Single-Molecule Localization Microscopy (PALM/STORM). Starting from nanometer-scale ground-truth structures, it models stochastic fluorophore photoswitching, exact `erf`-integrated 2D Gaussian PSFs with shot and read noise, sub-pixel localization via least squares and Poisson maximum-likelihood estimation (MLE), redundant cross-correlation (RCC) drift correction, Fourier Ring Correlation (FRC), and an optional PyTorch CNN comparison—plus an interactive Streamlit web UI.

---

## Physics Background

1. **The Diffraction Limit:** In conventional widefield fluorescence microscopy, all fluorophores emit simultaneously. Each point emitter is blurred by the microscope's Point Spread Function (PSF), approximated here by an isotropic 2D Gaussian with standard deviation
   $$\sigma \approx \frac{0.21\,\lambda}{\text{NA}} \approx \frac{0.21 \times 580\text{ nm}}{1.4} \approx 87.0\text{ nm}$$
   corresponding to a Full Width at Half Maximum (FWHM) of $2.355\,\sigma \approx 205\text{ nm}$. Features closer than this limit (such as a `100 nm` nuclear-pore-like ring or `40–80 nm` parallel filaments) overlap into a single blurred spot.
2. **Breaking the Limit via Sparse Activation:** PALM/STORM separates overlapping emitters in **time** rather than space. Only a sparse random subset of fluorophores is active (ON) in each camera frame, so individual PSFs remain isolated and their centers $(x_0, y_0)$ can be localized with nanometer precision.
3. **Thompson Localization Precision (2002):** For an isolated emitter with $N$ detected photons, PSF std $s$, camera pixel size $a$, and background noise std $b$ (in photons/pixel), the 1D localization variance is approximately:
   $$\sigma_{\text{loc}}^2 = \frac{s^2 + a^2/12}{N} + \frac{8\pi s^4 b^2}{a^2 N^2}$$

---

## Pipeline Architecture

```text
Ground-Truth Structure (nm)          [structures.py: ring, parallel lines, curved filament]
          |
          v
Stochastic ON/OFF Blinking           [blinking.py: Markov p_on, geometric duration, Poisson(N0)]
          |
          v
Optional Stage Drift (nm)            [drift.py: linear or time-varying lateral drift]
          |
          v
Camera Frame Formation (px)          [imaging.py: erf-integrated 2D Gaussian + bg + shot + read noise]
          |
          v
Spot Detection & 7x7 ROI Fitting     [detect.py + fit.py: DoG + MAD threshold -> LSQ or Poisson MLE]
          |
          v
RCC Drift Correction (optional)      [drift.py: pairwise FFT cross-correlation across time bins]
          |
          v
Super-Res Reconstruction & Metrics   [reconstruct.py + metrics.py: 10 nm hist, Gaussian map, FRC, RMSE]
```

---

## Key Quantitative Figures

### 1. Localization Precision vs Photon Count (`exp1_precision_vs_photons.py`)
![Exp 1 Precision vs Photons](figures/exp1_precision_vs_photons.png)
*1D localization RMSE of Poisson MLE vs photon count $N \in [100, 5000]$ at low (`b=2, read=1`) and high (`b=25, read=3`) background, overlaid on the Thompson et al. (2002) theoretical curve.*

### 2. Parallel-Line Resolvability (`exp2_resolvability.py`)
![Exp 2 Parallel-Line Resolvability](figures/exp2_resolvability.png)
*Gaussian precision reconstructions (top) and transverse intensity profiles (bottom) for parallel lines separated by `200`, `100`, `60`, and `40 nm` (`N0=1500` photons, `0 nm` labeling jitter).*

### 3. Emitter Density Sweep (`exp3_density_study.py`)
![Exp 3 Emitter Density Sweep](figures/exp3_density_study.png)
*Detection recall (`<=50 nm` match), false/merged localization fraction, and mean localization error as active emitter density increases from `0.42` to `32.27 emitters/µm²/frame`.*

### 4. Fourier Ring Correlation (`exp4_frc.py`)
![Exp 4 Fourier Ring Correlation](figures/exp4_frc.png)
*Super-resolution reconstruction of a curved microtubule-like filament (`2162` localizations) and its 50/50 split FRC curve crossing the `1/7` (`0.143`) threshold at `15.44 nm`.*

---

## What I Found (Measured Results)

All numbers below come directly from the deterministic scripts and CSV outputs in `figures/`:

- **MLE vs LSQ (`N=500`, `b=10`, `read=2`, 40 frames):** Fixed-$\sigma$ Poisson MLE achieved `7.61 nm` 2D RMSE vs `8.26 nm` for `curve_fit` 2D Gaussian LSQ (Thompson 2D bound: `7.05 nm`).
- **Precision vs Photons (Exp 1):**
  - At low background (`b=2, read=1`), 1D RMSE fell from `13.31 nm` (Thompson `11.28 nm`, `100%` yield) at `N=100` to `1.34 nm` (Thompson `1.30 nm`, `100%` yield) at `N=5000`.
  - At high background (`b=25, read=3`), detection yield collapsed to `59.2%` at `N=100` with `64.95 nm` RMSE (vs `23.95 nm` Thompson), because background fluctuations triggered false/shifted DoG peaks. For `N >= 400` (`100%` yield), RMSE tracked Thompson (`8.83` vs `7.18 nm` at `N=400`, down to `1.65` vs `1.37 nm` at `N=5000`).
- **Resolvability (Exp 2):** With `N0=1500` photons and `0 nm` labeling jitter (median precision `2.61–2.85 nm`), all four separations remained resolved under the `<=0.735` valley-to-peak criterion: `0.013` (`200 nm`), `0.078` (`100 nm`), `0.176` (`60 nm`), and `0.331` (`40 nm`).
- **Density Collapse (Exp 3):** Single-emitter recall dropped from `90.5%` (`4.98 nm` mean error, `5.0%` false/merged) at `0.42 emitters/µm²/frame` to `64.0%` at `2.00 emitters/µm²/frame`, and collapsed to `36.6%` (`37.5%` false/merged, `13.15 nm` error) at `4.31 emitters/µm²/frame`.
- **FRC Resolution (Exp 4):** On the curved filament (`2162` localizations, median precision `2.83 nm`), FRC at the `1/7` threshold measured **`15.44 nm`** resolution (~13× below the `~205 nm` diffraction limit).
- **Drift Correction (Stage 4):** With `(0.0400, -0.0250) nm/frame` drift over `1500` frames, Redundant Cross-Correlation (RCC) estimated `(0.0385, -0.0223) nm/frame` and reduced localization error from `17.70 nm` median / `25.98 nm` RMSE before correction to `5.10 nm` median / `15.26 nm` RMSE after correction.
- **PyTorch CNN vs MLE (Stage 5):** At very low photon counts (`N=100–150`), a 3-layer CNN (`17.96 nm` at `N=100`, `13.68 nm` at `N=150`) slightly outperformed Poisson MLE (`21.69 nm`, `14.10 nm`), likely due to implicitly learning the bounded ROI offset prior; for `N >= 250`, Poisson MLE won (`8.72` vs `9.16 nm` at `N=250`; `3.67` vs `4.46 nm` at `N=1000`).

---

## Limitations

1. **2D Only:** No axial ($z$) coordinate or 3D PSF engineering (astigmatism, biplane, double-helix).
2. **Gaussian PSF Approximation:** Models the PSF as an ideal, spatially invariant isotropic 2D Gaussian ($\sigma = 87\text{ nm}$), neglecting Airy rings, optical aberrations, and dipole-orientation effects.
3. **Idealized Camera Model:** Assumes unity gain, spatially uniform background, Poisson shot noise, and zero-mean Gaussian read noise—no EMCCD excess noise, sCMOS pixel-response non-uniformity, or pixel saturation.
4. **Simulated Data Only:** All benchmarks use synthetic data generated by the same forward model; real microscopy datasets introduce structured autofluorescence and sample heterogeneity.
5. **No Labeling-Linker Effects:** Fluorophores are placed directly on the target geometry (plus optional isotropic Gaussian jitter) without modeling finite antibody/nanobody linker lengths (`~2–15 nm`).

---

## Reproducibility & Usage

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run all unit tests (17 tests across Stages 1-5)
python -m pytest -v tests/

# 3. Regenerate every figure and CSV from scratch
python run_all.py

# 4. Launch the interactive React + FastAPI web UI (http://localhost:8000)
python server.py

# (Alternative) Launch the Streamlit UI
streamlit run app.py
```
