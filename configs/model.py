"""Learned Lorenzo ablation configuration."""

from __future__ import annotations

from dataclasses import dataclass

from models.model import LearnedLorenzoPredictor


@dataclass(frozen=True)
class ECHOModelConfig:
    """Configuration for a time-shared learned Lorenzo stencil field."""

    dimensions: int
    field_shape: tuple[int, int, int]
    ablation: str
    Hb: int = 16
    Wb: int = 32
    ph: int = 2
    pw: int = 4

    def build(self) -> LearnedLorenzoPredictor:
        return LearnedLorenzoPredictor(
            dimensions=self.dimensions,
            field_shape=self.field_shape,
            ablation=self.ablation,
            Hb=self.Hb,
            Wb=self.Wb,
            ph=self.ph,
            pw=self.pw,
        )
