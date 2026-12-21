"""Compatibility exports for standalone evaluation scripts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen.utils.reward import (
    compute_entropy, compute_entropy_reward, compute_self_certainty_reward,
    compute_sequence_log_probability, compute_srt_reward, is_valid,
)
