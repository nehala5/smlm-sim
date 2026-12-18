"""Ground-truth fluorophore spatial distributions in nanometers.

All coordinates are returned in nanometers (nm) in a 2D Cartesian frame
where (0, 0) corresponds to the bottom-left corner of the field of view.
"""

from __future__ import annotations

import numpy as np


def _get_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    """Return a NumPy Generator from an int seed, Generator, or None."""
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _apply_jitter(
    x_nm: np.ndarray,
    y_nm: np.ndarray,
    jitter_nm: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Add isotropic 2D Gaussian labeling jitter with std `jitter_nm`."""
    if jitter_nm < 0:
        raise ValueError("jitter_nm must be non-negative.")
    if jitter_nm == 0.0:
        return x_nm, y_nm
    dx = rng.normal(0.0, jitter_nm, size=x_nm.shape)
    dy = rng.normal(0.0, jitter_nm, size=y_nm.shape)
    return x_nm + dx, y_nm + dy


def make_ring(
    n_fluorophores: int = 200,
    diameter_nm: float = 100.0,
    center_nm: tuple[float, float] = (1000.0, 1000.0),
    jitter_nm: float = 0.0,
    rng: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate fluorophore positions along a 2D ring (nuclear-pore-like).

    Physics & Geometry:
        Models a circular protein complex (e.g., nuclear pore complex) of
        diameter `diameter_nm` (radius R = diameter_nm / 2) in the focal plane.
        Fluorophores are sampled uniformly in angle theta ~ U(0, 2*pi), with
        optional isotropic Gaussian labeling uncertainty N(0, jitter_nm^2) nm.

    Args:
        n_fluorophores: Number of fluorophores to place on the ring.
        diameter_nm: Ring diameter in nm (default 100.0 nm).
        center_nm: (cx, cy) ring center in nm.
        jitter_nm: Standard deviation of isotropic Gaussian labeling jitter in nm.
        rng: Seed or numpy Generator for reproducibility.

    Returns:
        Tuple (x_nm, y_nm) of 1D float64 arrays in nm.
    """
    if n_fluorophores <= 0:
        raise ValueError("n_fluorophores must be positive.")
    if diameter_nm <= 0:
        raise ValueError("diameter_nm must be positive.")

    gen = _get_rng(rng)
    radius_nm = 0.5 * diameter_nm
    theta = gen.uniform(0.0, 2.0 * np.pi, size=n_fluorophores)
    x_nm = center_nm[0] + radius_nm * np.cos(theta)
    y_nm = center_nm[1] + radius_nm * np.sin(theta)
    return _apply_jitter(x_nm, y_nm, jitter_nm, gen)


def make_parallel_lines(
    n_fluorophores: int = 200,
    separation_nm: float = 100.0,
    length_nm: float = 1000.0,
    center_nm: tuple[float, float] = (1000.0, 1000.0),
    angle_deg: float = 0.0,
    jitter_nm: float = 0.0,
    rng: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate fluorophore positions along two parallel lines.

    Physics & Geometry:
        Standard resolution-benchmark target consisting of two parallel linear
        filaments separated center-to-center by `separation_nm` and extending
        `length_nm` along an axis tilted by `angle_deg` from the x-axis.
        Fluorophores are split evenly between the two lines, sampled uniformly
        along their length, with optional Gaussian jitter N(0, jitter_nm^2) nm.

    Args:
        n_fluorophores: Total number of fluorophores across both lines.
        separation_nm: Perpendicular center-to-center distance in nm.
        length_nm: Length of each line segment in nm.
        center_nm: (cx, cy) midpoint between the two lines in nm.
        angle_deg: Orientation angle of the lines in degrees.
        jitter_nm: Standard deviation of isotropic Gaussian labeling jitter in nm.
        rng: Seed or numpy Generator for reproducibility.

    Returns:
        Tuple (x_nm, y_nm) of 1D float64 arrays in nm.
    """
    if n_fluorophores <= 0:
        raise ValueError("n_fluorophores must be positive.")
    if separation_nm < 0 or length_nm <= 0:
        raise ValueError("separation_nm must be >= 0 and length_nm > 0.")

    gen = _get_rng(rng)
    n_first = n_fluorophores // 2
    n_second = n_fluorophores - n_first

    along_1 = gen.uniform(-0.5 * length_nm, 0.5 * length_nm, size=n_first)
    along_2 = gen.uniform(-0.5 * length_nm, 0.5 * length_nm, size=n_second)
    perp_1 = np.full(n_first, -0.5 * separation_nm, dtype=np.float64)
    perp_2 = np.full(n_second, 0.5 * separation_nm, dtype=np.float64)

    u = np.concatenate([along_1, along_2])
    v = np.concatenate([perp_1, perp_2])

    rad = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    x_nm = center_nm[0] + u * cos_a - v * sin_a
    y_nm = center_nm[1] + u * sin_a + v * cos_a
    return _apply_jitter(x_nm, y_nm, jitter_nm, gen)


def make_curved_filament(
    n_fluorophores: int = 300,
    span_nm: float = 1400.0,
    amplitude_nm: float = 250.0,
    center_nm: tuple[float, float] = (1000.0, 1000.0),
    jitter_nm: float = 0.0,
    rng: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate fluorophore positions along a curved microtubule-like filament.

    Physics & Geometry:
        Models a smooth 2D cytoskeletal filament following
            x(t) = cx + t * span_nm
            y(t) = cy + amplitude_nm * sin(2 * pi * t)
        for t in [-0.5, 0.5]. To ensure physically uniform linear labeling
        density (fluorophores per nm) along the curved backbone rather than
        uniform in x, samples are drawn uniformly with respect to arc length s
        via inverse-CDF interpolation on a dense grid.

    Args:
        n_fluorophores: Number of fluorophores along the filament.
        span_nm: Horizontal span of the filament in nm.
        amplitude_nm: Peak transverse deflection in nm.
        center_nm: (cx, cy) center of the filament in nm.
        jitter_nm: Standard deviation of isotropic Gaussian labeling jitter in nm.
        rng: Seed or numpy Generator for reproducibility.

    Returns:
        Tuple (x_nm, y_nm) of 1D float64 arrays in nm.
    """
    if n_fluorophores <= 0:
        raise ValueError("n_fluorophores must be positive.")
    if span_nm <= 0:
        raise ValueError("span_nm must be positive.")

    gen = _get_rng(rng)

    # Parameterize uniformly by arc length on a dense grid.
    t_grid = np.linspace(-0.5, 0.5, 2000)
    x_grid = t_grid * span_nm
    y_grid = amplitude_nm * np.sin(2.0 * np.pi * t_grid)
    ds = np.hypot(np.diff(x_grid), np.diff(y_grid))
    s_grid = np.concatenate([[0.0], np.cumsum(ds)])
    s_samples = gen.uniform(0.0, s_grid[-1], size=n_fluorophores)
    t_samples = np.interp(s_samples, s_grid, t_grid)

    x_nm = center_nm[0] + t_samples * span_nm
    y_nm = center_nm[1] + amplitude_nm * np.sin(2.0 * np.pi * t_samples)
    return _apply_jitter(x_nm, y_nm, jitter_nm, gen)
