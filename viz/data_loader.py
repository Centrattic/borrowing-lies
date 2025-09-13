import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import re

def load_metrics_data() -> pd.DataFrame:
    """Load the metrics index CSV file."""
    # Try multiple possible locations for the CSV file
    possible_paths = [
        Path("viz/metrics_index.csv"),  # From project root
        Path("metrics_index.csv"),  # Current directory
        Path("../viz/metrics_index.csv"),  # Parent directory
    ]
    
    for csv_path in possible_paths:
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            # Convert numeric columns
            df['seed'] = pd.to_numeric(df['seed'], errors='coerce')
            df['C'] = pd.to_numeric(df['C'], errors='coerce')
            df['layer'] = pd.to_numeric(df['layer'], errors='coerce')
            df['recall'] = pd.to_numeric(df['recall'], errors='coerce')
            df['auc'] = pd.to_numeric(df['auc'], errors='coerce')
            return df
    
    # If none found, raise an error with helpful message
    raise FileNotFoundError(
        f"Could not find metrics_index.csv in any of these locations: {[str(p) for p in possible_paths]}. "
        "Please run build_metrics_index.py first to create the CSV file."
    )

def get_data_for_visualization(
    probe_type: Optional[str] = None,
    experiment: Optional[str] = None,
    run_name: Optional[str] = None,
    seeds: Optional[List[int]] = None,
    eval_type: Optional[str] = None,
    layer: Optional[int] = None,
    component: Optional[str] = None
) -> pd.DataFrame:
    """
    Retrieve data from metrics_index.csv based on specified parameters.
    
    Args:
        probe_type: Probe type to filter by (e.g., 'linear_max', 'linear_mean')
        experiment: Experiment to filter by (e.g., '1-llama-only', '2-matched-all', '3-mismatched-all')
        run_name: Run name to filter by
        seeds: List of seeds to include
        eval_type: Evaluation type ('val_eval' or 'test_eval')
        layer: Layer number to filter by
        component: Component to filter by (e.g., 'resid_post', 'mlp_post')
    
    Returns:
        DataFrame with filtered data
    """
    df = load_metrics_data()
    
    # Apply filters
    if probe_type is not None:
        df = df[df['probe_type'] == probe_type]
    
    if experiment is not None:
        df = df[df['experiment'] == experiment]
    
    if run_name is not None:
        df = df[df['run_name'] == run_name]
    
    if seeds is not None:
        df = df[df['seed'].isin(seeds)]
    
    if eval_type is not None:
        df = df[df['eval_type'] == eval_type]
    
    if layer is not None:
        df = df[df['layer'] == layer]
    
    if component is not None:
        df = df[df['component'] == component]
    
    return df.reset_index(drop=True)

def get_probe_types() -> List[str]:
    """Get list of all available probe types."""
    df = load_metrics_data()
    return sorted(df['probe_type'].unique().tolist())

def get_experiments() -> List[str]:
    """Get list of all available experiments."""
    df = load_metrics_data()
    return sorted(df['experiment'].unique().tolist())

def get_run_names() -> List[str]:
    """Get list of all available run names."""
    df = load_metrics_data()
    return sorted(df['run_name'].unique().tolist())

def get_seeds() -> List[int]:
    """Get list of all available seeds."""
    df = load_metrics_data()
    return sorted(df['seed'].unique().tolist())

def get_layers() -> List[int]:
    """Get list of all available layers."""
    df = load_metrics_data()
    return sorted(df['layer'].dropna().unique().tolist())

def get_components() -> List[str]:
    """Get list of all available components."""
    df = load_metrics_data()
    return sorted(df['component'].dropna().unique().tolist())

def get_best_c_value_by_cross_validation(
    probe_type: str,
    experiment: str,
    run_name: str,
    layer: int,
    component: str,
    seeds: List[int]
) -> Optional[float]:
    """
    Find the best C value using cross-validation on validation set.
    
    Args:
        probe_type: Type of probe (e.g., 'linear_max')
        experiment: Experiment name
        run_name: Run name
        layer: Layer number
        component: Component name
        seeds: List of seeds to average over
    
    Returns:
        Best C value based on validation performance, or None if no data
    """
    # Get validation data for cross-validation
    val_data = get_data_for_visualization(
        probe_type=probe_type,
        experiment=experiment,
        run_name=run_name,
        seeds=seeds,
        eval_type='val_eval',
        layer=layer,
        component=component
    )
    
    if val_data.empty:
        return None
    
    # Group by C value and calculate mean AUC across seeds
    c_performance = val_data.groupby('C')['auc'].mean()
    
    if c_performance.empty:
        return None
    
    # Return the C value with highest mean AUC
    best_c = c_performance.idxmax()
    return float(best_c)

def get_test_performance_with_best_c(
    probe_type: str,
    experiment: str,
    run_name: str,
    layer: int,
    component: str,
    seeds: List[int]
) -> Optional[Tuple[float, float]]:
    """
    Get test performance using the best C value from cross-validation.
    
    Args:
        probe_type: Type of probe
        experiment: Experiment name
        run_name: Run name
        layer: Layer number
        component: Component name
        seeds: List of seeds
    
    Returns:
        Tuple of (mean_auc, mean_recall) or None if no data
    """
    # Get best C value from cross-validation
    best_c = get_best_c_value_by_cross_validation(
        probe_type, experiment, run_name, layer, component, seeds
    )
    
    if best_c is None:
        return None
    
    # Get test data with best C value
    test_data = get_data_for_visualization(
        probe_type=probe_type,
        experiment=experiment,
        run_name=run_name,
        seeds=seeds,
        eval_type='test_eval',
        layer=layer,
        component=component
    )
    
    # Filter to best C value
    test_data = test_data[test_data['C'] == best_c]
    
    if test_data.empty:
        return None
    
    # Calculate mean performance across seeds
    mean_auc = test_data['auc'].mean()
    mean_recall = test_data['recall'].mean()
    
    return float(mean_auc), float(mean_recall)

def get_performance_with_confidence_intervals(
    probe_type: str,
    experiment: str,
    run_name: str,
    layer: int,
    component: str,
    seeds: List[int],
    eval_type: str = 'test_eval'
) -> Optional[Dict[str, float]]:
    """
    Get performance metrics with confidence intervals across seeds.
    
    Args:
        probe_type: Type of probe
        experiment: Experiment name
        run_name: Run name
        layer: Layer number
        component: Component name
        seeds: List of seeds
        eval_type: Evaluation type ('test_eval' or 'val_eval')
    
    Returns:
        Dictionary with mean and std for auc and recall, or None if no data
    """
    # Get best C value from cross-validation if using test_eval
    if eval_type == 'test_eval':
        best_c = get_best_c_value_by_cross_validation(
            probe_type, experiment, run_name, layer, component, seeds
        )
        if best_c is None:
            return None
    else:
        best_c = None
    
    # Get data
    data = get_data_for_visualization(
        probe_type=probe_type,
        experiment=experiment,
        run_name=run_name,
        seeds=seeds,
        eval_type=eval_type,
        layer=layer,
        component=component
    )
    
    # Filter to best C value if specified
    if best_c is not None:
        data = data[data['C'] == best_c]
    
    if data.empty:
        return None
    
    # Calculate statistics
    auc_mean = data['auc'].mean()
    auc_std = data['auc'].std()
    recall_mean = data['recall'].mean()
    recall_std = data['recall'].std()
    
    return {
        'auc_mean': float(auc_mean),
        'auc_std': float(auc_std),
        'recall_mean': float(recall_mean),
        'recall_std': float(recall_std),
        'best_c': float(best_c) if best_c is not None else None
    }
