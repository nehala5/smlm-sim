"""Small PyTorch CNN for sub-pixel 2D emitter localization from 7x7 ROIs."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .imaging import DEFAULT_PIXEL_SIZE_NM, DEFAULT_PSF_SIGMA_NM, render_frame


def normalize_roi(roi: np.ndarray) -> np.ndarray:
    """Normalize a 7x7 ROI for scale-invariant CNN input.

    Subtracts the 15th-percentile background estimate and divides by the
    total positive signal so the input sums to ~1 regardless of photon count N.
    """
    arr = np.asarray(roi, dtype=np.float32)
    bg = float(np.percentile(arr, 15))
    sub = arr - bg
    denom = float(np.sum(np.maximum(sub, 0.0)))
    if denom > 1e-6:
        sub = sub / denom
    return sub


class SubpixelCNN(nn.Module):
    """Lightweight 2D CNN regressing sub-pixel (dx, dy) from a 7x7 ROI.

    Architecture:
        3x Conv2d(padding=1) + ReLU preserving the 7x7 spatial grid, followed
        by a 2-layer MLP predicting `(dx_px, dy_px)` relative to the ROI center.
    """

    def __init__(self, roi_size: int = 7) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * roi_size * roi_size, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict `(dx_px, dy_px)` offset in pixels for batch `(B, 1, H, W)`."""
        return self.regressor(self.features(x))


def generate_roi_dataset(
    n_samples: int,
    photon_range: tuple[float, float] = (100.0, 2000.0),
    bg_range: tuple[float, float] = (5.0, 25.0),
    read_noise_std: float = 2.0,
    pixel_size_nm: float = DEFAULT_PIXEL_SIZE_NM,
    psf_sigma_nm: float = DEFAULT_PSF_SIGMA_NM,
    roi_size_px: int = 7,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate simulated noisy 7x7 ROIs and ground-truth sub-pixel offsets.

    Returns:
        Tuple `(X, y)` where `X` has shape `(n_samples, 1, 7, 7)` float32 and
        `y` has shape `(n_samples, 2)` float32 containing `(dx_px, dy_px)` in
        `[-0.75, 0.75]` pixels relative to ROI center `(3.5, 3.5)`.
    """
    rng = np.random.default_rng(seed)
    x_data = np.zeros((n_samples, 1, roi_size_px, roi_size_px), dtype=np.float32)
    y_data = np.zeros((n_samples, 2), dtype=np.float32)
    center_px = 0.5 * roi_size_px

    for i in range(n_samples):
        dx_px = float(rng.uniform(-0.75, 0.75))
        dy_px = float(rng.uniform(-0.75, 0.75))
        n_phot = float(rng.uniform(photon_range[0], photon_range[1]))
        bg = float(rng.uniform(bg_range[0], bg_range[1]))

        x_nm = (center_px + dx_px) * pixel_size_nm
        y_nm = (center_px + dy_px) * pixel_size_nm
        roi = render_frame(
            np.array([[x_nm, y_nm, n_phot]]),
            image_shape=(roi_size_px, roi_size_px),
            pixel_size_nm=pixel_size_nm,
            psf_sigma_nm=psf_sigma_nm,
            background_photons=bg,
            read_noise_std=read_noise_std,
            add_noise=True,
            rng=rng,
        )
        x_data[i, 0] = normalize_roi(roi)
        y_data[i, 0] = dx_px
        y_data[i, 1] = dy_px

    return x_data, y_data


def train_subpixel_cnn(
    n_train: int = 6000,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[SubpixelCNN, list[float]]:
    """Train `SubpixelCNN` on simulated 7x7 ROIs and return model + loss history."""
    torch.manual_seed(seed)
    x_train, y_train = generate_roi_dataset(n_samples=n_train, seed=seed)
    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = SubpixelCNN(roi_size=7)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    history: list[float] = []
    model.train()
    for _ in range(epochs):
        total_loss = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(xb)
        history.append(total_loss / n_train)

    model.eval()
    return model, history
