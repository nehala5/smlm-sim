"""Stage 5 unit tests: PyTorch SubpixelCNN dataset, forward pass, and training."""

from __future__ import annotations

import torch

from smlm.cnn_loc import SubpixelCNN, generate_roi_dataset, train_subpixel_cnn


def test_subpixel_cnn_forward_and_dataset() -> None:
    """Dataset shapes and CNN forward pass match (B, 2)."""
    x_np, y_np = generate_roi_dataset(n_samples=16, seed=12)
    assert x_np.shape == (16, 1, 7, 7)
    assert y_np.shape == (16, 2)

    model = SubpixelCNN(roi_size=7)
    out = model(torch.from_numpy(x_np))
    assert out.shape == (16, 2)


def test_subpixel_cnn_training_reduces_loss() -> None:
    """Short training run lowers MSE loss."""
    _, history = train_subpixel_cnn(n_train=400, epochs=10, batch_size=64, lr=2e-3, seed=7)
    assert len(history) == 10
    assert history[-1] < history[0] * 0.6
