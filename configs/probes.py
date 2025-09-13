# configs/probes.py
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Set sklearn to use only 1 thread for CPU-based training
# os.environ["OMP_NUM_THREADS"] = "1"

@dataclass
class ProbeJob:
    """Represents a single probe training/evaluation job."""
    # Basic identifiers
    experiment_name: str
    train_dataset: str
    eval_datasets: List[str]
    layer: int
    component: str
    seed: int

    # Probe configuration
    architecture_name: str  # sklearn_linear, linear, sae, attention, act_sim, mass_mean
    probe_config: Any  # Union[SklearnLinearProbeConfig, PytorchAttentionProbeConfig, SAEProbeConfig, MassMeanProbeConfig, ActivationSimilarityProbeConfig]

    # Data configuration
    on_policy: bool  # Whether this is an on-policy probe - must be specified
    rebuild_config: Optional[Dict] = None

    # Training configuration
    train_size: float = 0.75
    val_size: float = 0.10
    test_size: float = 0.15

@dataclass
class ProbeConfig:
    """Base class for probe configurations."""
    pass


@dataclass
class SklearnLinearProbeConfig(ProbeConfig):
    """Hyperparameters for the sklearn LinearProbe."""
    aggregation: str = None  # mean, max, last, softmax
    solver: str = "liblinear"  # liblinear, lbfgs, newton-cg, sag, saga
    C: float = 1.0  # Inverse of regularization strength
    max_iter: int = 1000
    class_weight: str = "balanced"  # balanced, None

# A dictionary to easily access configs by name. Configs are updated by -ht flag (Optuna tuning).
PROBE_CONFIGS = {
    # Sklearn linear probe configs - primary linear probe
    "sklearn_linear_mean": SklearnLinearProbeConfig(aggregation="mean"),
    "sklearn_linear_max": SklearnLinearProbeConfig(aggregation="max"),
    "sklearn_linear_last": SklearnLinearProbeConfig(aggregation="last"),
    "sklearn_linear_softmax": SklearnLinearProbeConfig(aggregation="softmax"),
    # Default sklearn configs (for backward compatibility)
    "default_sklearn_linear": SklearnLinearProbeConfig(),
    "high_reg_sklearn_linear": SklearnLinearProbeConfig(C=0.01),
    "no_reg_sklearn_linear": SklearnLinearProbeConfig(C=100.0),
}
