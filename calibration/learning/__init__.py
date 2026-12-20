"""Evaluate a PyTorch learner and optional operand reconstruction programs."""

from .learning import evaluate
from .learning.witness import Witness

__all__ = ["Witness", "evaluate"]
