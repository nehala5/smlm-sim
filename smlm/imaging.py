"""2D PSF rendering and camera noise formation.

Converts nanometer emitter coordinates into pixelated camera frames using
exact pixel integration of an isotropic 2D Gaussian PSF via `scipy.special.erf`.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf

DEFAULT_PIXEL_SIZE_NM: float = 100.0
DEFAULT_WAVELENGTH_NM: float = 580.0
DEFAULT_NA: float = 1.4
# Standard Gaussian approximation to the Airy PSF: sigma ~ 0.21 * lambda / NA.
DEFAULT_PSF_SIGMA_NM: float = 0.21 * DEFAULT_WAVELENGTH_NM / DEFAULT_NA


def render_psf_erf(
    x_nm: np.ndarray | float,
    y_nm: np.ndarray | float,
    photons: np.ndarray | float,
    image_shape: tuple[int, int],
    pixel_size_nm: float = DEFAULT_PIXEL_SIZE_NM,
    psf_sigma_nm: float = DEFAULT_PSF_SIGMA_NM,
) -> np.ndarray:
    """Render emitters by exact pixel-integrated 2D Gaussian PSF using `erf`.

    Physics & Mathematics:
        An isotropic 2D Gaussian PSF centered at (x0, y0) with standard
        deviation sigma is:
            PSF(x, y) = (1 / (2*pi*sigma^2)) * exp(-((x-x0)^2 + (y-y0)^2) / (2*sigma^2))

        Pixel (i, j) (row i along y, column j along x) spans the physical
        region x in [j*a, (j+1)*a] and y in [i*a, (i+1)*a], where `a` is
        `pixel_size_nm`. Because the 2D Gaussian is separable, the expected
        photon count in pixel (i, j) from an emitter with N photons is:
            I_{i,j} = N * P_x(j) * P_y(i)
        where
            P_x(j) = 0.5 * [erf(((j+1)*a - x0)/(sqrt(2)*sigma)) - erf((j*a - x0)/(sqrt(2)*sigma))]
        and analogously for P_y(i).

        Frame-edge bounds are handled naturally: only pixels within
        [0, ny) x [0, nx) are evaluated, so photons falling outside the FOV
        exit the sensor without wrap-around.

    Args:
        x_nm: Emitter x-coordinate(s) in nm.
        y_nm: Emitter y-coordinate(s) in nm.
        photons: Photon count(s) for each emitter.
        image_shape: (ny, nx) sensor dimensions in pixels.
        pixel_size_nm: Camera pixel pitch `a` in nm (default 100.0 nm).
        psf_sigma_nm: Gaussian PSF standard deviation `sigma` in nm (~87.0 nm).

    Returns:
        2D float64 array of shape `image_shape` containing expected signal
        photons per pixel (noiseless).
    """
    ny, nx = image_shape
    if ny <= 0 or nx <= 0:
        raise ValueError("image_shape dimensions must be positive.")
    if pixel_size_nm <= 0 or psf_sigma_nm <= 0:
        raise ValueError("pixel_size_nm and psf_sigma_nm must be positive.")

    x_arr = np.atleast_1d(np.asarray(x_nm, dtype=np.float64))
    y_arr = np.atleast_1d(np.asarray(y_nm, dtype=np.float64))
    n_arr = np.atleast_1d(np.asarray(photons, dtype=np.float64))
    if not (x_arr.shape == y_arr.shape == n_arr.shape) or x_arr.ndim != 1:
        raise ValueError("x_nm, y_nm, and photons must have matching 1D shapes.")

    image = np.zeros((ny, nx), dtype=np.float64)
    if x_arr.size == 0:
        return image

    inv_sqrt2_sigma = 1.0 / (np.sqrt(2.0) * psf_sigma_nm)
    x_edges = np.arange(nx + 1, dtype=np.float64) * pixel_size_nm
    y_edges = np.arange(ny + 1, dtype=np.float64) * pixel_size_nm

    for x0, y0, n_phot in zip(x_arr, y_arr, n_arr):
        if n_phot <= 0.0:
            continue
        erf_x = erf((x_edges - x0) * inv_sqrt2_sigma)
        erf_y = erf((y_edges - y0) * inv_sqrt2_sigma)
        px = 0.5 * (erf_x[1:] - erf_x[:-1])
        py = 0.5 * (erf_y[1:] - erf_y[:-1])
        image += n_phot * np.outer(py, px)

    return image


def render_frame(
    emitters: np.ndarray,
    image_shape: tuple[int, int] = (20, 20),
    pixel_size_nm: float = DEFAULT_PIXEL_SIZE_NM,
    psf_sigma_nm: float = DEFAULT_PSF_SIGMA_NM,
    background_photons: float = 10.0,
    read_noise_std: float = 2.0,
    add_noise: bool = True,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Render a single camera frame from active emitters with background and noise.

    Physics & Noise Model:
        1. Expected photon image: E[I_{i,j}] = sum_k PSF_k(i, j) + b, where `b`
           is uniform `background_photons` per pixel.
        2. Photon shot noise: drawn from Poisson(E[I_{i,j}]).
        3. Camera read noise: additive zero-mean Gaussian N(0, sigma_read^2)
           in photon-equivalent units (assuming unity gain, no EMCCD excess
           noise, and no saturation). Note: read noise can produce small
           negative pixel values at low background; values are not clipped to
           preserve an unbiased noise floor.

    Args:
        emitters: (K, 3) array with columns [x_nm, y_nm, photons].
        image_shape: (ny, nx) sensor dimensions in pixels.
        pixel_size_nm: Camera pixel pitch in nm.
        psf_sigma_nm: Gaussian PSF standard deviation in nm.
        background_photons: Uniform background `b` in photons/pixel.
        read_noise_std: Gaussian read noise standard deviation in photons/pixel.
        add_noise: If False, return the noiseless expected image.
        rng: Seed or numpy Generator for reproducibility.

    Returns:
        2D float64 array of shape `image_shape` in photon-equivalent counts.
    """
    if background_photons < 0.0:
        raise ValueError("background_photons must be non-negative.")
    if read_noise_std < 0.0:
        raise ValueError("read_noise_std must be non-negative.")

    emitters_arr = np.asarray(emitters, dtype=np.float64)
    if emitters_arr.size == 0:
        expected = np.full(image_shape, background_photons, dtype=np.float64)
    else:
        if emitters_arr.ndim != 2 or emitters_arr.shape[1] != 3:
            raise ValueError("emitters must have shape (K, 3).")
        expected = render_psf_erf(
            emitters_arr[:, 0],
            emitters_arr[:, 1],
            emitters_arr[:, 2],
            image_shape=image_shape,
            pixel_size_nm=pixel_size_nm,
            psf_sigma_nm=psf_sigma_nm,
        )
        expected += background_photons

    if not add_noise:
        return expected

    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    frame = gen.poisson(np.maximum(expected, 0.0)).astype(np.float64)
    if read_noise_std > 0.0:
        frame += gen.normal(0.0, read_noise_std, size=image_shape)
    return frame


def render_widefield(
    x_nm: np.ndarray,
    y_nm: np.ndarray,
    mean_photons: float = 1000.0,
    image_shape: tuple[int, int] = (20, 20),
    pixel_size_nm: float = DEFAULT_PIXEL_SIZE_NM,
    psf_sigma_nm: float = DEFAULT_PSF_SIGMA_NM,
    background_photons: float = 10.0,
    read_noise_std: float = 2.0,
    add_noise: bool = True,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Render a diffraction-limited widefield image with all emitters ON at once.

    Physics:
        In conventional widefield fluorescence microscopy, all fluorophores
        emit simultaneously during a single exposure, overlapping their PSFs
        and preventing sub-diffraction separation below ~lambda/(2*NA).

    Args:
        x_nm: 1D array of all fluorophore x-coordinates in nm.
        y_nm: 1D array of all fluorophore y-coordinates in nm.
        mean_photons: Mean photons per fluorophore (Poisson(N0) if `add_noise`).
        image_shape: (ny, nx) sensor dimensions in pixels.
        pixel_size_nm: Camera pixel pitch in nm.
        psf_sigma_nm: Gaussian PSF standard deviation in nm.
        background_photons: Uniform background in photons/pixel.
        read_noise_std: Gaussian read noise std in photons/pixel.
        add_noise: Whether to apply Poisson photon, shot, and read noise.
        rng: Seed or numpy Generator for reproducibility.

    Returns:
        2D float64 widefield image of shape `image_shape`.
    """
    x_arr = np.asarray(x_nm, dtype=np.float64)
    y_arr = np.asarray(y_nm, dtype=np.float64)
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

    if add_noise:
        photons = gen.poisson(mean_photons, size=x_arr.shape).astype(np.float64)
    else:
        photons = np.full(x_arr.shape, mean_photons, dtype=np.float64)

    emitters = np.column_stack([x_arr, y_arr, photons])
    return render_frame(
        emitters=emitters,
        image_shape=image_shape,
        pixel_size_nm=pixel_size_nm,
        psf_sigma_nm=psf_sigma_nm,
        background_photons=background_photons,
        read_noise_std=read_noise_std,
        add_noise=add_noise,
        rng=gen,
    )
