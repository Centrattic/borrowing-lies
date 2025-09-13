"""
Visualization package for probe evaluation results.

This package provides tools to:
1. Build metrics index from results JSON files
2. Generate visualizations with cross-validation
3. Create plots showing performance across experiments
"""

from .build_metrics_index import main as build_metrics_index
from .data_loader import (
    load_metrics_data,
    get_data_for_visualization,
    get_probe_types,
    get_experiments,
    get_run_names,
    get_seeds,
    get_layers,
    get_components,
    get_best_c_value_by_cross_validation,
    get_test_performance_with_best_c,
    get_performance_with_confidence_intervals
)
from .plot_generator import (
    plot_probe_performance_across_experiments,
    plot_all_probes_comparison,
    plot_roc_curves_across_experiments,
)

__version__ = "1.0.0"
__author__ = "Probe Evaluation Team"

__all__ = [
    "build_metrics_index",
    "load_metrics_data",
    "get_data_for_visualization", 
    "get_probe_types",
    "get_experiments",
    "get_run_names",
    "get_seeds",
    "get_layers",
    "get_components",
    "get_best_c_value_by_cross_validation",
    "get_test_performance_with_best_c",
    "get_performance_with_confidence_intervals",
    "plot_probe_performance_across_experiments",
    "plot_all_probes_comparison",
    "plot_roc_curves_across_experiments",

]
