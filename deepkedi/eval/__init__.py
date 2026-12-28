"""Multi-benchmark evaluation suite and scaling-law analytics for DeepKedi."""

from deepkedi.eval.benchmarks import (
    eval_multihop_accuracy,
    eval_recall_accuracy,
    eval_test_time_loop_scaling,
    eval_tool_protocol,
    train_and_eval_probe_task,
)
from deepkedi.eval.retrieval import (
    DEFAULT_ZERO_SHOT_TEMPLATES,
    DeepKediEmbedder,
    compute_retrieval_metrics,
    evaluate_dual_encoder_retrieval,
    evaluate_knn_probe,
    evaluate_zero_shot_classification,
)
from deepkedi.eval.scaling_laws import PowerLawFit, fit_power_law, format_scaling_report

__all__ = [
    "DEFAULT_ZERO_SHOT_TEMPLATES",
    "DeepKediEmbedder",
    "PowerLawFit",
    "compute_retrieval_metrics",
    "eval_multihop_accuracy",
    "eval_recall_accuracy",
    "eval_test_time_loop_scaling",
    "eval_tool_protocol",
    "evaluate_dual_encoder_retrieval",
    "evaluate_knn_probe",
    "evaluate_zero_shot_classification",
    "fit_power_law",
    "format_scaling_report",
    "train_and_eval_probe_task",
]
