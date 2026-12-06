"""LPAP v3 training stages: Phase 1 (PCA) → Phase 2 (Lifters) → Phase 3a (Distill) → Phase 3b (E2E) → Phase 4 (Polish)."""

from lpap.stages import phase1, phase2, phase3a, phase3b, phase4

__all__ = ["phase1", "phase2", "phase3a", "phase3b", "phase4"]
