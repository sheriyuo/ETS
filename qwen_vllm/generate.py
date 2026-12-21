"""Use the same block budgets, stopping rules and weights as Transformers."""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen.generate import generate

__all__ = ["generate"]
