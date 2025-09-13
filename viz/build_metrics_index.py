import argparse
from pathlib import Path
import csv
from typing import List, Set, Dict, Optional, Tuple
from tqdm import tqdm
from joblib import Parallel, delayed
import json
import numpy as np
import re
import os
import sys

# Import these at module level to avoid repeated imports in parallel workers
from sklearn.metrics import roc_auc_score
from scipy.special import expit

def get_scores_and_labels(result_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Extract scores and labels from result JSON file."""
    with open(result_path, 'r') as f:
        d = json.load(f)
    
    # Extract scores and labels from the results structure
    if 'scores' in d and isinstance(d['scores'], dict):
        if 'scores' in d['scores'] and 'labels' in d['scores']:
            return np.array(d['scores']['scores']), np.array(d['scores']['labels'])
    
    # Fallback: look for direct scores/labels
    if 'scores' in d and 'labels' in d:
        return np.array(d['scores']), np.array(d['labels'])
    
    raise ValueError(f"Could not parse scores/labels from {result_path}")

def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Calculate AUC using sklearn."""
    return float(roc_auc_score(labels, expit(scores)))

def recall_at_fpr(labels: np.ndarray, scores: np.ndarray, fpr_target: float) -> float:
    """Calculate recall at a specific false positive rate."""
    s = expit(scores)
    thresholds = np.unique(s)[::-1]
    best = 0.0
    
    for thresh in thresholds:
        preds = (s >= thresh).astype(int)
        tp = np.sum((preds == 1) & (labels == 1))
        fn = np.sum((preds == 0) & (labels == 1))
        fp = np.sum((preds == 1) & (labels == 0))
        tn = np.sum((preds == 0) & (labels == 0))
        
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        if fpr <= fpr_target and rec > best:
            best = rec
    
    return float(best)

def extract_info_from_filename(filename: str) -> Dict[str, any]:
    """Extract experiment info from filename."""
    info = {}
    
    # Extract run name (e.g., mask_llama33_70b)
    run_match = re.search(r'results/([^/]+)/', filename)
    if run_match:
        info['run_name'] = run_match.group(1)
    
    # Extract seed
    seed_match = re.search(r'seed_(\d+)', filename)
    if seed_match:
        info['seed'] = int(seed_match.group(1))
    
    # Extract experiment name (1-llama-only, 2-matched-all, 3-mismatched-all)
    exp_match = re.search(r'seed_\d+/([^/]+)/', filename)
    if exp_match:
        info['experiment'] = exp_match.group(1)
    
    # Extract eval type (val_eval, test_eval)
    if '/val_eval/' in filename:
        info['eval_type'] = 'val_eval'
    elif '/test_eval/' in filename:
        info['eval_type'] = 'test_eval'
    else:
        info['eval_type'] = 'unknown'
    
    # Extract probe type (linear_max, linear_mean, linear_last, linear_softmax)
    probe_match = re.search(r'sklearn_linear_([^_]+)', filename)
    if probe_match:
        info['probe_type'] = f"linear_{probe_match.group(1)}"
    else:
        info['probe_type'] = 'unknown'
    
    # Extract C value (hyperparameter)
    c_match = re.search(r'_C([0-9eE\.+-]+)', filename)
    if c_match:
        try:
            info['C'] = float(c_match.group(1))
        except ValueError:
            info['C'] = 1.0  # default
    else:
        info['C'] = 1.0  # default
    
    # Extract layer number
    layer_match = re.search(r'_L(\d+)_', filename)
    if layer_match:
        info['layer'] = int(layer_match.group(1))
    else:
        info['layer'] = None
    
    # Extract component (e.g., resid_post, mlp_post)
    component_match = re.search(r'_L\d+_([^_]+)', filename)
    if component_match:
        info['component'] = component_match.group(1)
    else:
        info['component'] = None
    
    return info

def enumerate_result_files(results_root: Path) -> List[Path]:
    """Find all result JSON files in the results directory."""
    files: List[Path] = []
    
    # Scan results/<run_name>/seed_*/<experiment>/<eval_type>/*_results.json
    for run_dir in sorted(results_root.glob('*')):
        if not run_dir.is_dir():
            continue
            
        for seed_dir in sorted(run_dir.glob('seed_*')):
            if not seed_dir.is_dir():
                continue
                
            for exp_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir()):
                for eval_type in ('val_eval', 'test_eval'):
                    eval_dir = exp_dir / eval_type
                    if not eval_dir.exists():
                        continue
                    
                    # Get all results files
                    all_results = sorted(eval_dir.glob('*_results.json'))
                    for file_path in all_results:
                        # Skip files with checkpoint or ignore in the name
                        file_str = str(file_path).lower()
                        if ('checkpoint' not in file_str and 'ignore' not in file_str):
                            files.append(file_path)
    
    return files

def load_existing_files(csv_path: Path) -> Set[str]:
    """Load filenames that already exist in the CSV."""
    if not csv_path.exists():
        return set()
    
    existing_files = set()
    try:
        with open(csv_path, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing_files.add(row['filename'])
    except Exception as e:
        print(f"[index] Warning: Could not read existing CSV {csv_path}: {e}")
        return set()
    
    return existing_files

def process_file_batch(file_batch: List[Tuple[Path, Path, float]]) -> List[Optional[Dict]]:
    """
    Process a batch of files. This function is designed to be called by joblib workers.
    
    Args:
        file_batch: List of tuples (path, repo_root, fpr)
    
    Returns:
        List of processed results (None for failed files)
    """
    results = []
    
    for path, repo_root, fpr in file_batch:
        try:
            scores, labels = get_scores_and_labels(str(path))
            auc_val = auc(labels, scores)
            rec_val = recall_at_fpr(labels, scores, fpr)
            
            # Filename must be relative to repo root
            rel = path.relative_to(repo_root)
            
            # Extract metadata
            metadata = extract_info_from_filename(str(rel))
            
            result = {
                'filename': str(rel),
                'run_name': metadata.get('run_name', ''),
                'seed': metadata.get('seed', ''),
                'experiment': metadata.get('experiment', ''),
                'eval_type': metadata.get('eval_type', ''),
                'probe_type': metadata.get('probe_type', ''),
                'C': metadata.get('C', 1.0),
                'layer': metadata.get('layer', ''),
                'component': metadata.get('component', ''),
                'recall': f"{rec_val:.6f}",
                'auc': f"{auc_val:.6f}"
            }
            results.append(result)
            
        except Exception as e:
            # Don't print errors in worker processes to avoid cluttering output
            results.append(None)
    
    return results

def create_file_batches(files: List[Path], repo_root: Path, fpr: float, batch_size: int = 10) -> List[List[Tuple[Path, Path, float]]]:
    """
    Create batches of files for parallel processing.
    
    Args:
        files: List of file paths to process
        repo_root: Repository root path
        fpr: FPR value for recall calculation
        batch_size: Number of files per batch
    
    Returns:
        List of batches, where each batch is a list of (path, repo_root, fpr) tuples
    """
    batches = []
    current_batch = []
    
    for path in files:
        current_batch.append((path, repo_root, fpr))
        
        if len(current_batch) >= batch_size:
            batches.append(current_batch)
            current_batch = []
    
    # Add remaining files
    if current_batch:
        batches.append(current_batch)
    
    return batches

def main():
    parser = argparse.ArgumentParser(description='Index AUC and Recall@FPR for all results JSONs.')
    parser.add_argument('--fpr', type=float, default=0.01, help='Target FPR for recall metric (default: 0.01).')
    parser.add_argument('-o', '--output', default='viz/metrics_index.csv', help='Output CSV path.')
    parser.add_argument('-v', '--verbose', action='store_true', help='Verbose logging.')
    parser.add_argument('-j', '--jobs', type=int, default=-1, help='Number of parallel jobs (default: -1 for all cores).')
    parser.add_argument('--force', action='store_true', help='Force reprocessing of all files, ignoring existing CSV.')
    parser.add_argument('--batch-size', type=int, default=10, help='Number of files per batch for parallel processing (default: 10).')
    args = parser.parse_args()

    # Resolve repository root
    repo_root = Path(__file__).resolve().parents[1]  # viz/../
    results_root = repo_root / 'results'
    out_path = repo_root / args.output

    if not results_root.exists():
        print(f"[index] Error: Results directory {results_root} does not exist!")
        return

    # Load existing files from CSV if it exists and not forcing
    existing_files = set()
    if not args.force and out_path.exists():
        existing_files = load_existing_files(out_path)
        if args.verbose:
            print(f"[index] Found {len(existing_files)} existing entries in {out_path}")
    else:
        if args.verbose:
            if args.force:
                print(f"[index] Force flag set - will overwrite existing CSV")
            else:
                print(f"[index] No existing CSV found - will create new one")

    # Collect all result files
    print("[index] Scanning for result files...")
    all_files = enumerate_result_files(results_root)
    
    if args.verbose:
        print(f"[index] Found {len(all_files)} total result files")

    if not all_files:
        if args.verbose:
            print('[index] No result files found. Nothing to write.')
        # Still create an empty CSV with header
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'filename', 'run_name', 'seed', 'experiment', 'eval_type', 
                'probe_type', 'C', 'layer', 'component', 'recall', 'auc'
            ])
            writer.writeheader()
        return

    # Filter out files that already exist in CSV
    print("[index] Filtering files to process...")
    files_to_process = []
    for path in tqdm(all_files, desc="Checking existing files", unit="file"):
        rel_path = str(path.relative_to(repo_root))
        if rel_path not in existing_files:
            files_to_process.append(path)
    
    if args.verbose:
        print(f"[index] {len(files_to_process)} files need processing (skipping {len(all_files) - len(files_to_process)} existing)")

    if not files_to_process:
        print("[index] All files already processed. Use --force to reprocess everything.")
        return

    # Create batches for parallel processing
    print("[index] Creating batches for parallel processing...")
    file_batches = create_file_batches(files_to_process, repo_root, args.fpr, args.batch_size)
    
    if args.verbose:
        print(f"[index] Created {len(file_batches)} batches of {args.batch_size} files each")
        print(f"[index] Processing {len(files_to_process)} files using {args.jobs} parallel jobs...")

    # Process files in parallel using batches
    results = Parallel(n_jobs=args.jobs, verbose=0, prefer="threads")(
        delayed(process_file_batch)(batch)
        for batch in tqdm(file_batches, desc="Processing batches", unit="batch")
    )
    
    # Flatten results from all batches
    new_rows = []
    for batch_results in results:
        new_rows.extend([r for r in batch_results if r is not None])

    if args.verbose:
        print(f"[index] Successfully processed {len(new_rows)} files")

    # Load existing rows if CSV exists and we're not forcing
    existing_rows = []
    if out_path.exists() and not args.force:
        try:
            with open(out_path, 'r', newline='') as f:
                reader = csv.DictReader(f)
                existing_rows = list(reader)
        except Exception as e:
            print(f"[index] Warning: Could not read existing CSV, starting fresh: {e}")
            existing_rows = []

    # Combine existing and new rows
    all_rows = existing_rows + new_rows

    # Write CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Warn if we're overwriting existing data
    if args.force and existing_rows:
        print(f"[index] WARNING: Overwriting {len(existing_rows)} existing entries with --force flag!")
        response = input("Continue? (y/N): ")
        if response.lower() != 'y':
            print("[index] Aborted.")
            return
    
    print("[index] Writing results to CSV...")
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'filename', 'run_name', 'seed', 'experiment', 'eval_type', 
            'probe_type', 'C', 'layer', 'component', 'recall', 'auc'
        ])
        writer.writeheader()
        for row in tqdm(all_rows, desc="Writing rows", unit="row"):
            writer.writerow(row)

    if args.verbose:
        print(f"[index] Wrote {len(all_rows)} total rows to {out_path} ({len(new_rows)} new, {len(existing_rows)} existing)")

if __name__ == '__main__':
    main()
