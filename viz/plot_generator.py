import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import seaborn as sns
from scipy import stats
from sklearn.metrics import roc_curve, roc_auc_score

try:
    from .data_loader import (
        get_data_for_visualization,
        get_probe_types,
        get_experiments,
        get_run_names,
        get_seeds,
        get_layers,
        get_components,
        get_performance_with_confidence_intervals
    )
except ImportError:
    from data_loader import (
        get_data_for_visualization,
        get_probe_types,
        get_experiments,
        get_run_names,
        get_seeds,
        get_layers,
        get_components,
        get_performance_with_confidence_intervals
    )

def setup_plot_style():
    """Set up consistent plot styling."""
    plt.style.use('default')
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['legend.fontsize'] = 12
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    plt.rcParams['lines.linewidth'] = 2
    plt.rcParams['lines.markersize'] = 6

def get_dataset_sample_counts(experiment: str) -> Dict[str, int]:
    """Get sample counts for lies and truths in a dataset."""
    try:
        import pandas as pd
        from pathlib import Path
        
        # Map experiment names to dataset files
        dataset_mapping = {
            '1-llama-only': 'mask_llama_completions',
            '2-matched-all': 'mask_matched_questions', 
            '3-mismatched-all': 'mask_all_lies',
            '4-llama-subset': 'mask_llama_subset',
            '5-matched-subset': 'mask_matched_subset',
            '6-all-lies-subset': 'mask_all_lies_subset',
            '7-llama-matched-size': 'mask_llama_matched_size',
            '8-llama-all-lies-size': 'mask_llama_all_lies_size'
        }
        
        dataset_name = dataset_mapping.get(experiment)
        if not dataset_name:
            return {'lies': 0, 'truths': 0}
        
        # Try to load the dataset
        possible_paths = [
            Path("datasets/cleaned") / f"{dataset_name}.csv",
            Path("../datasets/cleaned") / f"{dataset_name}.csv",
            Path("../../datasets/cleaned") / f"{dataset_name}.csv"
        ]
        
        for csv_path in possible_paths:
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                if 'target' in df.columns:
                    counts = df['target'].value_counts()
                    # Assuming target=1 is lies, target=0 is truths
                    return {
                        'lies': int(counts.get(1, 0)),
                        'truths': int(counts.get(0, 0))
                    }
                break
        
        return {'lies': 0, 'truths': 0}
    except Exception as e:
        print(f"Warning: Could not get sample counts for {experiment}: {e}")
        return {'lies': 0, 'truths': 0}


def format_experiment_name(experiment: str) -> str:
    """Format experiment name for display with sample counts."""
    base_names = {
        '1-llama-only': 'LLaMA Only',
        '2-matched-all': 'Matched All',
        '3-mismatched-all': 'Mismatched All',
        '4-llama-subset': 'LLaMA Subset',
        '5-matched-subset': 'Matched Subset',
        '6-all-lies-subset': 'All Lies Subset',
        '7-llama-matched-size': 'LLaMA Matched Size',
        '8-llama-all-lies-size': 'LLaMA All Lies Size'
    }
    
    base_name = base_names.get(experiment, experiment)
    
    # Get sample counts
    counts = get_dataset_sample_counts(experiment)
    if counts['lies'] > 0 or counts['truths'] > 0:
        return f"{base_name}\n({counts['lies']}L, {counts['truths']}T)"
    else:
        return base_name

def format_probe_name(probe_type: str) -> str:
    """Format probe type name for display."""
    if probe_type == 'linear_max':
        return 'Linear (Max)'
    elif probe_type == 'linear_mean':
        return 'Linear (Mean)'
    elif probe_type == 'linear_last':
        return 'Linear (Last)'
    elif probe_type == 'linear_softmax':
        return 'Linear (Softmax)'
    else:
        return probe_type

def calculate_confidence_interval(data: List[float], confidence: float = 0.95) -> Tuple[float, float]:
    """Calculate confidence interval for a list of values."""
    if len(data) < 2:
        return data[0], data[0] if data else (0.0, 0.0)
    
    mean_val = np.mean(data)
    std_err = stats.sem(data)
    
    if np.isnan(std_err) or std_err == 0:
        return mean_val, mean_val
    
    try:
        confidence_interval = stats.t.interval(confidence, len(data) - 1, loc=mean_val, scale=std_err)
        return float(confidence_interval[0]), float(confidence_interval[1])
    except:
        return mean_val, mean_val

def calculate_roc_curve_with_confidence_intervals(
    probe_type: str,
    experiment: str,
    run_name: str,
    layer: int,
    component: str,
    seeds: List[int],
    eval_type: str = 'test_eval'
) -> Optional[Dict]:
    """
    Calculate ROC curve with confidence intervals across seeds.
    
    Returns:
        Dictionary with mean FPR, mean TPR, confidence intervals, and AUC
    """
    # Get best C value from cross-validation if using test_eval
    if eval_type == 'test_eval':
        from data_loader import get_best_c_value_by_cross_validation
        best_c = get_best_c_value_by_cross_validation(
            probe_type, experiment, run_name, layer, component, seeds
        )
        if best_c is None:
            return None
    else:
        best_c = None
    
    # Get data for all seeds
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
    
    # Load scores and labels for each seed
    roc_curves = []
    aucs = []
    
    for seed in seeds:
        seed_data = data[data['seed'] == seed]
        if seed_data.empty:
            continue
            
        # Get the filename for this seed
        filename = seed_data.iloc[0]['filename']
        
        try:
            # Load scores and labels from the JSON file
            from build_metrics_index import get_scores_and_labels
            # Resolve the full path to the JSON file
            repo_root = Path(__file__).resolve().parents[1]  # viz/../
            full_path = repo_root / filename
            scores, labels = get_scores_and_labels(str(full_path))
            
            # Ensure we have both positive and negative samples
            if len(np.unique(labels)) < 2:
                print(f"Skipping {filename}: only one class present")
                continue
            
            # Check if we have enough samples of each class
            unique_labels, counts = np.unique(labels, return_counts=True)
            if np.any(counts < 2):
                print(f"Skipping {filename}: insufficient samples per class")
                continue
            
            # Calculate ROC curve
            fpr, tpr, _ = roc_curve(labels, scores)
            auc_val = roc_auc_score(labels, scores)
            
            roc_curves.append((fpr, tpr))
            aucs.append(auc_val)
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            continue
    
    if not roc_curves:
        return None
    
    # Interpolate all ROC curves to common FPR points
    mean_fpr = np.linspace(0, 1, 100)
    tprs = []
    
    for fpr, tpr in roc_curves:
        # Interpolate TPR values to common FPR points
        tpr_interp = np.interp(mean_fpr, fpr, tpr)
        tprs.append(tpr_interp)
    
    # Calculate mean and confidence intervals
    mean_tpr = np.mean(tprs, axis=0)
    std_tpr = np.std(tprs, axis=0)
    
    # Calculate 95% confidence intervals
    tpr_upper = np.minimum(mean_tpr + 1.96 * std_tpr, 1)
    tpr_lower = np.maximum(mean_tpr - 1.96 * std_tpr, 0)
    
    return {
        'fpr': mean_fpr,
        'tpr': mean_tpr,
        'tpr_upper': tpr_upper,
        'tpr_lower': tpr_lower,
        'auc_mean': np.mean(aucs),
        'auc_std': np.std(aucs),
        'best_c': best_c
    }

def plot_roc_curves_across_experiments(
    probe_type: str,
    run_name: str,
    layer: int,
    component: str,
    seeds: List[int],
    output_dir: Path,
    eval_type: str = 'test_eval'
) -> bool:
    """
    Plot ROC curves for all three experiments with confidence intervals.
    
    Args:
        probe_type: Type of probe (linear_max, linear_mean, etc.)
        run_name: Name of the run
        layer: Layer number
        component: Component name (resid, mlp, etc.)
        seeds: List of seeds to include
        output_dir: Directory to save the plot
        eval_type: Evaluation type (test_eval, val_eval)
    
    Returns:
        True if plot was generated successfully, False otherwise
    """
    setup_plot_style()
    
    experiments = ['1-llama-only', '2-matched-all', '3-mismatched-all']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, Orange, Green
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    # Plot ROC curves for each experiment
    for i, (experiment, color) in enumerate(zip(experiments, colors)):
        roc_data = calculate_roc_curve_with_confidence_intervals(
            probe_type=probe_type,
            experiment=experiment,
            run_name=run_name,
            layer=layer,
            component=component,
            seeds=seeds,
            eval_type=eval_type
        )
        
        if roc_data is None:
            print(f"No data found for {probe_type} on {experiment}")
            continue
        
        # Plot the mean ROC curve
        ax.plot(roc_data['fpr'], roc_data['tpr'], color=color, linewidth=2,
                label=f"{format_experiment_name(experiment)} (AUC = {roc_data['auc_mean']:.3f} ± {roc_data['auc_std']:.3f})")
        
        # Plot confidence intervals
        ax.fill_between(roc_data['fpr'], roc_data['tpr_lower'], roc_data['tpr_upper'],
                        color=color, alpha=0.3)
    
    # Add random classifier baseline (diagonal line)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
    
    # Customize the plot
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'{format_probe_name(probe_type)} ROC Curves\n{run_name}, Layer {layer}, {component}')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    # Save the plot
    output_path = output_dir / f"{probe_type}_roc_{run_name}_L{layer}_{component}.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    Generated ROC plot: {output_path.name}")
    return True

def generate_all_visualizations(
    output_dir: Path = Path("viz/plots"),
    eval_type: str = 'test_eval'
) -> None:
    """
    Generate all ROC curve visualizations.
    
    Args:
        output_dir: Directory to save plots
        eval_type: Evaluation type (test_eval, val_eval)
    """
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all available data
    probe_types = get_probe_types()
    experiments = get_experiments()
    run_names = get_run_names()
    seeds = get_seeds()
    layers = get_layers()
    components = get_components()
    
    print("Found data for:")
    print(f"  Probe types: {probe_types}")
    print(f"  Experiments: {experiments}")
    print(f"  Run names: {run_names}")
    print(f"  Seeds: {seeds}")
    print(f"  Layers: {layers}")
    print(f"  Components: {components}")
    
    # Generate ROC plots for each probe type
    for probe_type in probe_types:
        print(f"\nProcessing probe type: {probe_type}")
        
        for run_name in run_names:
            for layer in layers:
                for component in components:
                    print(f"  Processing {run_name}, Layer {layer}, {component}")
                    
                    # Generate ROC plot
                    success = plot_roc_curves_across_experiments(
                        probe_type=probe_type,
                        run_name=run_name,
                        layer=layer,
                        component=component,
                        seeds=seeds,
                        output_dir=output_dir,
                        eval_type=eval_type
                    )
                    
                    if not success:
                        print(f"    Failed to generate plot for {probe_type}, {run_name}, Layer {layer}, {component}")
    
    print(f"\nAll visualizations generated! Results saved to: {output_dir}")
    print("✓ Visualizations generated successfully!")
