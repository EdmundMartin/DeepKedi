"""Multi-benchmark evaluation suite and scaling-law analytics for DeepKedi."""

from deepkedi.eval.benchmarks import (
    eval_multihop_accuracy,
    eval_recall_accuracy,
    eval_test_time_loop_scaling,
    eval_tool_protocol,
    train_and_eval_probe_task,
)
from deepkedi.eval.scaling_laws import PowerLawFit, fit_power_law, format_scaling_report

__all__ = [
    "PowerLawFit",
    "eval_multihop_accuracy",
    "eval_recall_accuracy",
    "eval_test_time_loop_scaling",
    "eval_tool_protocol",
    "fit_power_law",
    "format_scaling_report",
    "train_and_eval_probe_task",
]
