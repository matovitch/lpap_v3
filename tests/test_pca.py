"""Stage A tests for Phase 1 exact PCA teacher."""

from __future__ import annotations

import torch

from lpap.pca import PCATeacher


def test_pca_teacher_orthonormality_rms_and_targets() -> None:
    torch.manual_seed(0)
    # Correlated synthetic dataset with decaying spectrum.
    raw = torch.randn(512, 32)
    scale = torch.linspace(3.0, 0.2, 32)
    basis, _ = torch.linalg.qr(torch.randn(32, 32))
    data = raw * scale @ basis.T + torch.linspace(-1.0, 1.0, 32)

    rungs = (8, 16, 24, 32)
    teacher = PCATeacher.fit([data[:200], data[200:]], rungs)

    # Orthonormality U^T U == I and descending eigenvalues.
    eye = torch.eye(32)
    assert torch.allclose(teacher.components.T @ teacher.components, eye, atol=1e-5)
    assert (teacher.eigenvalues[:-1] >= teacher.eigenvalues[1:] - 1e-6).all()

    # Base residual equals t_0 unscaled; delta residuals have unit scalar RMS on training data and telescope to x.
    residuals, targets = teacher.residuals_and_targets(data)
    assert tuple(r.shape for r in residuals) == ((512, 32), (512, 32), (512, 32), (512, 32))
    assert torch.equal(residuals[0], targets[0])
    rebuilt = residuals[0].clone()
    for idx, r in enumerate(residuals[1:]):
        rms = r.square().mean().sqrt()
        assert torch.isclose(rms, torch.tensor(1.0), atol=1e-4), f"expected unit RMS, got {rms.item()}"
        rebuilt = rebuilt + r * teacher.delta_rms[idx]
    assert torch.allclose(rebuilt, data, atol=1e-5)

    # Targets strictly decrease in reconstruction MSE and final target is exact input x.
    mses = [(t - data).square().mean().item() for t in targets]
    assert mses[0] > mses[1] > mses[2] > mses[3]
    assert torch.equal(targets[-1], data)

    # Round-trip payload serialization.
    restored = PCATeacher.from_payload(teacher.to_payload())
    residuals2, targets2 = restored.residuals_and_targets(data[:16])
    for a, b in zip(residuals, residuals2, strict=True):
        assert torch.allclose(a[:16], b, atol=1e-6)
    for a, b in zip(targets, targets2, strict=True):
        assert torch.allclose(a[:16], b, atol=1e-6)
