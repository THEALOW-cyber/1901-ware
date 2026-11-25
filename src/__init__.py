"""B part: label-only boundary attack package."""

from .boundary_attack import BoundaryAttack, AttackResult
from .interface import PredictFn, load_predict_fn

__all__ = ["BoundaryAttack", "AttackResult", "PredictFn", "load_predict_fn"]
