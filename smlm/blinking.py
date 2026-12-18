"""Stochastic fluorophore blinking (ON/OFF photoswitching) model."""

from __future__ import annotations

import numpy as np


def simulate_blinking(
    x_nm: np.ndarray,
    y_nm: np.ndarray,
    n_frames: int,
    p_on: float = 0.02,
    mean_on_frames: float = 2.0,
    mean_photons: float = 1000.0,
    rng: np.random.Generator | int | None = None,
) -> list[np.ndarray]:
    """Simulate stochastic ON/OFF fluorophore blinking across camera frames.

    Physics & Stochastic Model:
        In PALM/STORM, only a sparse random subset of fluorophores is active
        (ON) in any single camera exposure so that diffraction-limited PSFs
        rarely overlap.

        Each fluorophore is modeled as an independent 2-state Markov chain:
        - An ON event has a geometric duration D ~ Geometric(p_off) >= 1 frame,
          with mean duration `mean_on_frames = 1 / p_off`.
        - An OFF fluorophore transitions to ON with per-frame probability
          p_act = p_on * p_off / (1 - p_on), chosen so the stationary
          marginal probability of being ON in any given frame equals `p_on`
          (clamped to <= 1.0 if p_on is large). Frame 0 is initialized from the
          stationary Bernoulli(p_on) distribution.
        - Each ON event emits a total photon budget N_event ~ Poisson(N0),
          where N0 = `mean_photons`. Those photons are distributed uniformly
          across the D frames of the event via Multinomial(N_event, [1/D]*D).
          (When `mean_on_frames == 1.0`, every ON event lasts 1 frame and emits
          Poisson(N0) photons in that frame.)

        Assumptions:
        - No permanent photobleaching (stationary blinking over `n_frames`).
        - Fluorophores blink independently (no triplet-state coupling or
          photophysics saturation).
        - Frame-integrated photons are assigned to the emitter's fixed (x, y)
          coordinate in nm.

    Args:
        x_nm: 1D array of fluorophore x-coordinates in nm.
        y_nm: 1D array of fluorophore y-coordinates in nm.
        n_frames: Number of camera frames to simulate.
        p_on: Marginal probability that a fluorophore is ON in a frame (0 <= p_on <= 1).
        mean_on_frames: Mean duration of an ON event in frames (>= 1.0).
        mean_photons: Mean total photons emitted per ON event (N0 >= 0).
        rng: Seed or numpy Generator for reproducibility.

    Returns:
        List of length `n_frames`. Element `t` is an (K_t, 3) float64 array
        with columns `[x_nm, y_nm, photons]` for all emitters active in frame `t`.
    """
    x_arr = np.asarray(x_nm, dtype=np.float64)
    y_arr = np.asarray(y_nm, dtype=np.float64)
    if x_arr.shape != y_arr.shape or x_arr.ndim != 1:
        raise ValueError("x_nm and y_nm must be 1D arrays of equal length.")
    if n_frames <= 0:
        raise ValueError("n_frames must be positive.")
    if not (0.0 <= p_on <= 1.0):
        raise ValueError("p_on must be in [0, 1].")
    if mean_on_frames < 1.0:
        raise ValueError("mean_on_frames must be >= 1.0.")
    if mean_photons < 0.0:
        raise ValueError("mean_photons must be non-negative.")

    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    n_emitters = len(x_arr)
    p_off = 1.0 / mean_on_frames
    if p_on >= 1.0:
        p_act = 1.0
    else:
        p_act = min(1.0, (p_on * p_off) / (1.0 - p_on))

    # Build (n_emitters, n_frames) boolean ON-state matrix and per-frame photons.
    photons_matrix = np.zeros((n_emitters, n_frames), dtype=np.float64)

    for i in range(n_emitters):
        t = 0
        # Initial state from stationary distribution.
        is_on = gen.random() < p_on
        while t < n_frames:
            if not is_on:
                t += 1
                if t < n_frames:
                    is_on = gen.random() < p_act
                continue

            # Draw geometric ON duration (>= 1) and event photon budget.
            dur = int(gen.geometric(p_off))
            end = min(t + dur, n_frames)
            actual_dur = end - t
            n_event = int(gen.poisson(mean_photons))
            if n_event > 0:
                if actual_dur == 1 and dur == 1:
                    photons_matrix[i, t] = float(n_event)
                else:
                    # Allocate event photons across the full ON event duration `dur`,
                    # keeping only the portion inside [t, end).
                    probs = np.full(dur, 1.0 / dur, dtype=np.float64)
                    counts = gen.multinomial(n_event, probs)
                    photons_matrix[i, t:end] = counts[:actual_dur]

            t = end
            is_on = False

    frames: list[np.ndarray] = []
    for t in range(n_frames):
        active = photons_matrix[:, t] > 0
        if np.any(active):
            frame_arr = np.column_stack(
                [x_arr[active], y_arr[active], photons_matrix[active, t]]
            )
        else:
            frame_arr = np.empty((0, 3), dtype=np.float64)
        frames.append(frame_arr)

    return frames
