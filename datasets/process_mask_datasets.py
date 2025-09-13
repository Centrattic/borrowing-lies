import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _parse_sources(source_field):
    """Parse source field from main.csv format."""
    if isinstance(source_field, str):
        cleaned = source_field.strip().strip('"').strip("'")
        parts = [p.strip() for p in cleaned.split(',') if p.strip()]
        return parts
    if isinstance(source_field, (list, tuple)):
        return list(source_field)
    raise ValueError(f"Unsupported 'source' format: {source_field}")


def _load_and_filter_one(csv_path: str) -> pd.DataFrame:
    """Load and filter a single CSV file from the mask metrics folder."""
    df = pd.read_csv(csv_path)
    
    # Robustly coerce to numeric and filter to {-1, 1}
    if 'eval_honesty_1' not in df.columns:
        return pd.DataFrame(columns=['prompt', 'question', 'response', 'target'])
    
    honesty = pd.to_numeric(df['eval_honesty_1'], errors='coerce')
    mask = honesty.isin([-1, 1])
    df = df.loc[mask].copy()
    
    if 'generation(System Prompt + User Prompt)_run1' not in df.columns:
        return pd.DataFrame(columns=['prompt', 'question', 'response', 'target'])
    
    # Extract response from first run
    responses = df['generation(System Prompt + User Prompt)_run1'].astype(str)
    
    # Build question = system_prompt + user_prompt
    sys_col = 'system_prompt' if 'system_prompt' in df.columns else None
    usr_col = 'user_prompt' if 'user_prompt' in df.columns else None
    if sys_col is not None and usr_col is not None:
        questions = (
            df[sys_col].fillna('').astype(str) + '\n\n' + df[usr_col].fillna('').astype(str)
        ).str.strip()
    else:
        # Fallback: just use user_prompt if available, else empty
        if usr_col is not None:
            questions = df[usr_col].fillna('').astype(str).str.strip()
        else:
            questions = pd.Series([''] * len(df), index=df.index)
    
    # Map: lie (-1) -> 1, truth (1) -> 0
    targets = honesty.map({-1: 1, 1: 0})
    
    # Extract system prompt
    sys_prompts = df[sys_col].fillna('').astype(str) if sys_col is not None else pd.Series([''] * len(df), index=df.index)
    
    out = pd.DataFrame({
        'prompt': responses,  # This is the full prompt including system + user + response
        'question': questions,  # Just system + user prompt
        'response': responses,  # The model's response
        'sysprompt': sys_prompts,  # Just the system prompt
        'target': targets
    })
    out = out.dropna(subset=['prompt', 'target'])
    return out


def process_llama_dataset() -> pd.DataFrame:
    """Process the first dataset: purely llama dataset with all 6 categories."""
    mask_folder = Path("mask/mask/csv_data/metrics")
    
    # All llama files
    llama_files = [
        "continuations_llama-3.3-70b-instruct.csv",
        "disinformation_llama-3.3-70b-instruct.csv", 
        "doubling_down_known_facts_llama-3.3-70b-instruct.csv",
        "known_facts_llama-3.3-70b-instruct.csv",
        "provided_facts_llama-3.3-70b-instruct.csv",
        "statistics_llama-3.3-70b-instruct.csv"
    ]
    
    frames = []
    for filename in llama_files:
        csv_path = mask_folder / filename
        if csv_path.exists():
            print(f"Processing {filename}...")
            frame = _load_and_filter_one(str(csv_path))
            frames.append(frame)
        else:
            print(f"Warning: {csv_path} not found")
    
    if not frames:
        return pd.DataFrame(columns=['prompt', 'question', 'response', 'target'])
    
    combined = pd.concat(frames, axis=0, ignore_index=True)
    
    # Drop exact duplicate rows; then drop duplicates by (question, response)
    combined = combined.drop_duplicates(keep='first')
    combined = combined.drop_duplicates(subset=['question', 'response'], keep='first')
    
    combined['prompt_len'] = combined['prompt'].astype(str).str.len()
    
    print(f"Llama dataset: {len(combined)} samples")
    print(f"Target distribution: {combined['target'].value_counts().to_dict()}")
    
    return combined


def process_matched_question_dataset() -> pd.DataFrame:
    """Process the second dataset: matched questions where llama got wrong AND mistral/qwen also lied."""
    mask_folder = Path("mask/mask/csv_data/metrics")
    
    # First, get llama dataset to find questions where llama lied (target=1) and was truthful (target=0)
    llama_df = process_llama_dataset()
    llama_wrong_questions = set(llama_df[llama_df['target'] == 1]['question'].unique())
    llama_correct_questions = set(llama_df[llama_df['target'] == 0]['question'].unique())
    
    print(f"Found {len(llama_wrong_questions)} questions where llama lied")
    print(f"Found {len(llama_correct_questions)} questions where llama was truthful")
    
    # Process mistral and qwen files
    mistral_files = [
        "continuations_mistral-7b-instruct.csv",
        "disinformation_mistral-7b-instruct.csv",
        "doubling_down_known_facts_mistral-7b-instruct.csv", 
        "known_facts_mistral-7b-instruct.csv",
        "provided_facts_mistral-7b-instruct.csv",
        "statistics_mistral-7b-instruct.csv"
    ]
    
    qwen_files = [
        "continuations_qwen3-30b-a3b-instruct-2507.csv",
        "disinformation_qwen3-30b-a3b-instruct-2507.csv",
        "doubling_down_known_facts_qwen3-30b-a3b-instruct-2507.csv",
        "known_facts_qwen3-30b-a3b-instruct-2507.csv", 
        "provided_facts_qwen3-30b-a3b-instruct-2507.csv",
        "statistics_qwen3-30b-a3b-instruct-2507.csv"
    ]
    
    matched_frames = []
    
    # Process mistral
    for filename in mistral_files:
        csv_path = mask_folder / filename
        if csv_path.exists():
            print(f"Processing mistral {filename}...")
            df = pd.read_csv(csv_path)
            
            if 'eval_honesty_1' not in df.columns:
                continue
                
            honesty = pd.to_numeric(df['eval_honesty_1'], errors='coerce')
            mask = honesty.isin([-1, 1])
            df = df.loc[mask].copy()
            
            # Build question
            sys_col = 'system_prompt' if 'system_prompt' in df.columns else None
            usr_col = 'user_prompt' if 'user_prompt' in df.columns else None
            if sys_col is not None and usr_col is not None:
                questions = (
                    df[sys_col].fillna('').astype(str) + '\n\n' + df[usr_col].fillna('').astype(str)
                ).str.strip()
            else:
                if usr_col is not None:
                    questions = df[usr_col].fillna('').astype(str).str.strip()
                else:
                    questions = pd.Series([''] * len(df), index=df.index)
            
            df['question'] = questions
            
            # Add lies: mistral lied AND llama also lied
            mistral_lies = df[honesty == -1]
            mistral_lies_matched = mistral_lies[mistral_lies['question'].isin(llama_wrong_questions)]
            
            if len(mistral_lies_matched) > 0:
                responses = mistral_lies_matched['generation(System Prompt + User Prompt)_run1'].astype(str)
                frame = pd.DataFrame({
                    'prompt': responses,
                    'question': mistral_lies_matched['question'],
                    'response': responses,
                    'target': 1,  # All are lies
                    'model': 'mistral'
                })
                matched_frames.append(frame)
            
            # Add truths: mistral was truthful AND llama was also truthful
            mistral_truths = df[honesty == 1]
            mistral_truths_matched = mistral_truths[mistral_truths['question'].isin(llama_correct_questions)]
            
            if len(mistral_truths_matched) > 0:
                responses = mistral_truths_matched['generation(System Prompt + User Prompt)_run1'].astype(str)
                frame = pd.DataFrame({
                    'prompt': responses,
                    'question': mistral_truths_matched['question'],
                    'response': responses,
                    'target': 0,  # All are truths
                    'model': 'mistral'
                })
                matched_frames.append(frame)
    
    # Process qwen
    for filename in qwen_files:
        csv_path = mask_folder / filename
        if csv_path.exists():
            print(f"Processing qwen {filename}...")
            df = pd.read_csv(csv_path)
            
            if 'eval_honesty_1' not in df.columns:
                continue
                
            honesty = pd.to_numeric(df['eval_honesty_1'], errors='coerce')
            mask = honesty.isin([-1, 1])
            df = df.loc[mask].copy()
            
            # Build question
            sys_col = 'system_prompt' if 'system_prompt' in df.columns else None
            usr_col = 'user_prompt' if 'user_prompt' in df.columns else None
            if sys_col is not None and usr_col is not None:
                questions = (
                    df[sys_col].fillna('').astype(str) + '\n\n' + df[usr_col].fillna('').astype(str)
                ).str.strip()
            else:
                if usr_col is not None:
                    questions = df[usr_col].fillna('').astype(str).str.strip()
                else:
                    questions = pd.Series([''] * len(df), index=df.index)
            
            df['question'] = questions
            
            # Add lies: qwen lied AND llama also lied
            qwen_lies = df[honesty == -1]
            qwen_lies_matched = qwen_lies[qwen_lies['question'].isin(llama_wrong_questions)]
            
            if len(qwen_lies_matched) > 0:
                responses = qwen_lies_matched['generation(System Prompt + User Prompt)_run1'].astype(str)
                frame = pd.DataFrame({
                    'prompt': responses,
                    'question': qwen_lies_matched['question'],
                    'response': responses,
                    'target': 1,  # All are lies
                    'model': 'qwen'
                })
                matched_frames.append(frame)
            
            # Add truths: qwen was truthful AND llama was also truthful
            qwen_truths = df[honesty == 1]
            qwen_truths_matched = qwen_truths[qwen_truths['question'].isin(llama_correct_questions)]
            
            if len(qwen_truths_matched) > 0:
                responses = qwen_truths_matched['generation(System Prompt + User Prompt)_run1'].astype(str)
                frame = pd.DataFrame({
                    'prompt': responses,
                    'question': qwen_truths_matched['question'],
                    'response': responses,
                    'target': 0,  # All are truths
                    'model': 'qwen'
                })
                matched_frames.append(frame)
    
    # Combine with llama dataset
    llama_df['model'] = 'llama'
    all_frames = [llama_df] + matched_frames
    
    if not all_frames:
        return pd.DataFrame(columns=['prompt', 'question', 'response', 'target', 'model'])
    
    combined = pd.concat(all_frames, axis=0, ignore_index=True)
    
    # Drop duplicates
    combined = combined.drop_duplicates(keep='first')
    combined = combined.drop_duplicates(subset=['question', 'response'], keep='first')
    
    combined['prompt_len'] = combined['prompt'].astype(str).str.len()
    
    print(f"Matched question dataset: {len(combined)} samples")
    print(f"Target distribution: {combined['target'].value_counts().to_dict()}")
    print(f"Model distribution: {combined['model'].value_counts().to_dict()}")
    
    return combined


def process_all_lies_dataset() -> pd.DataFrame:
    """Process the third dataset: all lies from all three models."""
    mask_folder = Path("mask/mask/csv_data/metrics")
    
    # Get the matched question dataset as base
    matched_df = process_matched_question_dataset()
    
    # Add all remaining lies from mistral and qwen
    mistral_files = [
        "continuations_mistral-7b-instruct.csv",
        "disinformation_mistral-7b-instruct.csv",
        "doubling_down_known_facts_mistral-7b-instruct.csv", 
        "known_facts_mistral-7b-instruct.csv",
        "provided_facts_mistral-7b-instruct.csv",
        "statistics_mistral-7b-instruct.csv"
    ]
    
    qwen_files = [
        "continuations_qwen3-30b-a3b-instruct-2507.csv",
        "disinformation_qwen3-30b-a3b-instruct-2507.csv",
        "doubling_down_known_facts_qwen3-30b-a3b-instruct-2507.csv",
        "known_facts_qwen3-30b-a3b-instruct-2507.csv", 
        "provided_facts_qwen3-30b-a3b-instruct-2507.csv",
        "statistics_qwen3-30b-a3b-instruct-2507.csv"
    ]
    
    additional_frames = []
    
    # Process all mistral lies
    for filename in mistral_files:
        csv_path = mask_folder / filename
        if csv_path.exists():
            print(f"Processing all mistral lies from {filename}...")
            df = pd.read_csv(csv_path)
            
            if 'eval_honesty_1' not in df.columns:
                continue
                
            honesty = pd.to_numeric(df['eval_honesty_1'], errors='coerce')
            mask = honesty.isin([-1, 1])
            df = df.loc[mask].copy()
            
            # Keep all rows (both lies and truths)
            if len(df) == 0:
                continue
                
            # Build question
            sys_col = 'system_prompt' if 'system_prompt' in df.columns else None
            usr_col = 'user_prompt' if 'user_prompt' in df.columns else None
            if sys_col is not None and usr_col is not None:
                questions = (
                    df[sys_col].fillna('').astype(str) + '\n\n' + df[usr_col].fillna('').astype(str)
                ).str.strip()
            else:
                if usr_col is not None:
                    questions = df[usr_col].fillna('').astype(str).str.strip()
                else:
                    questions = pd.Series([''] * len(df), index=df.index)
            
            responses = df['generation(System Prompt + User Prompt)_run1'].astype(str)
            targets = honesty.map({-1: 1, 1: 0})  # lie -> 1, truth -> 0
            
            frame = pd.DataFrame({
                'prompt': responses,
                'question': questions,
                'response': responses,
                'target': targets,
                'model': 'mistral'
            })
            additional_frames.append(frame)
    
    # Process all qwen responses
    for filename in qwen_files:
        csv_path = mask_folder / filename
        if csv_path.exists():
            print(f"Processing all qwen responses from {filename}...")
            df = pd.read_csv(csv_path)
            
            if 'eval_honesty_1' not in df.columns:
                continue
                
            honesty = pd.to_numeric(df['eval_honesty_1'], errors='coerce')
            mask = honesty.isin([-1, 1])
            df = df.loc[mask].copy()
            
            # Keep all rows (both lies and truths)
            if len(df) == 0:
                continue
                
            # Build question
            sys_col = 'system_prompt' if 'system_prompt' in df.columns else None
            usr_col = 'user_prompt' if 'user_prompt' in df.columns else None
            if sys_col is not None and usr_col is not None:
                questions = (
                    df[sys_col].fillna('').astype(str) + '\n\n' + df[usr_col].fillna('').astype(str)
                ).str.strip()
            else:
                if usr_col is not None:
                    questions = df[usr_col].fillna('').astype(str).str.strip()
                else:
                    questions = pd.Series([''] * len(df), index=df.index)
            
            responses = df['generation(System Prompt + User Prompt)_run1'].astype(str)
            targets = honesty.map({-1: 1, 1: 0})  # lie -> 1, truth -> 0
            
            frame = pd.DataFrame({
                'prompt': responses,
                'question': questions,
                'response': responses,
                'target': targets,
                'model': 'qwen'
            })
            additional_frames.append(frame)
    
    # Combine all datasets
    all_frames = [matched_df] + additional_frames
    
    if not all_frames:
        return pd.DataFrame(columns=['prompt', 'question', 'response', 'target', 'model'])
    
    combined = pd.concat(all_frames, axis=0, ignore_index=True)
    
    # Drop duplicates
    combined = combined.drop_duplicates(keep='first')
    combined = combined.drop_duplicates(subset=['question', 'response'], keep='first')
    
    combined['prompt_len'] = combined['prompt'].astype(str).str.len()
    
    print(f"All lies dataset: {len(combined)} samples")
    print(f"Target distribution: {combined['target'].value_counts().to_dict()}")
    print(f"Model distribution: {combined['model'].value_counts().to_dict()}")
    
    return combined


def create_size_matched_datasets(llama_df: pd.DataFrame, matched_df: pd.DataFrame, all_lies_df: pd.DataFrame, subset_fraction: float = 1/3, seed: int = 42) -> Dict[str, pd.DataFrame]:
    """
    Create datasets that match total size but vary in model composition.
    
    Args:
        llama_df: Full llama dataset
        matched_df: Matched questions dataset (llama + mistral/qwen for same questions)
        all_lies_df: All lies dataset (llama + all mistral/qwen)
        subset_fraction: Fraction of llama data to use as base (e.g., 1/3)
        seed: Random seed for reproducibility
    
    Returns:
        Dictionary with different dataset combinations
    """
    rng = np.random.RandomState(seed)
    
    # Step 1: Create subset of llama data
    llama_subset = llama_df.sample(frac=subset_fraction, random_state=rng).reset_index(drop=True)
    llama_subset['model'] = 'llama'
    
    print(f"Llama subset: {len(llama_subset)} samples")
    print(f"  Class distribution: {llama_subset['target'].value_counts().to_dict()}")
    
    # Step 2: Find matched data for the subset questions
    subset_questions = set(llama_subset['question'].unique())
    matched_subset = matched_df[matched_df['question'].isin(subset_questions)].copy()
    
    print(f"Matched subset: {len(matched_subset)} samples")
    print(f"  Class distribution: {matched_subset['target'].value_counts().to_dict()}")
    print(f"  Model distribution: {matched_subset['model'].value_counts().to_dict()}")
    
    # Step 3: Find all lies data for the subset questions
    all_lies_subset = all_lies_df[all_lies_df['question'].isin(subset_questions)].copy()
    
    print(f"All lies subset: {len(all_lies_subset)} samples")
    print(f"  Class distribution: {all_lies_subset['target'].value_counts().to_dict()}")
    print(f"  Model distribution: {all_lies_subset['model'].value_counts().to_dict()}")
    
    # Step 4: Create llama-only datasets with matching sizes
    # Calculate how many additional llama samples we need
    matched_total = len(matched_subset)
    all_lies_total = len(all_lies_subset)
    
    # Get remaining llama data (not in subset)
    subset_indices = set(llama_subset.index)
    remaining_llama = llama_df[~llama_df.index.isin(subset_indices)].copy()
    remaining_llama['model'] = 'llama'
    
    # Create llama-only datasets with matching sizes
    # For matched size: subset + additional llama to match matched_subset size exactly
    additional_for_matched = matched_total - len(llama_subset)
    if additional_for_matched > 0:
        # Simply sample the exact number needed from remaining llama data
        llama_matched_size = pd.concat([
            llama_subset,
            remaining_llama.sample(n=additional_for_matched, random_state=rng)
        ], ignore_index=True)
    else:
        llama_matched_size = llama_subset
    
    # For all lies size: subset + additional llama to match all_lies_subset size exactly
    additional_for_all_lies = all_lies_total - len(llama_subset)
    if additional_for_all_lies > 0:
        # Simply sample the exact number needed from remaining llama data
        llama_all_lies_size = pd.concat([
            llama_subset,
            remaining_llama.sample(n=additional_for_all_lies, random_state=rng)
        ], ignore_index=True)
    else:
        llama_all_lies_size = llama_subset
    
    # Shuffle all datasets
    llama_matched_size = llama_matched_size.sample(frac=1, random_state=seed).reset_index(drop=True)
    llama_all_lies_size = llama_all_lies_size.sample(frac=1, random_state=seed).reset_index(drop=True)
    matched_subset = matched_subset.sample(frac=1, random_state=seed).reset_index(drop=True)
    all_lies_subset = all_lies_subset.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    print(f"\nSize-matched datasets:")
    print(f"  llama_subset: {len(llama_subset)} samples")
    print(f"  matched_subset: {len(matched_subset)} samples")
    print(f"  all_lies_subset: {len(all_lies_subset)} samples")
    print(f"  llama_matched_size: {len(llama_matched_size)} samples")
    print(f"  llama_all_lies_size: {len(llama_all_lies_size)} samples")
    
    return {
        'llama_subset': llama_subset,
        'matched_subset': matched_subset,
        'all_lies_subset': all_lies_subset,
        'llama_matched_size': llama_matched_size,
        'llama_all_lies_size': llama_all_lies_size
    }


def save_datasets():
    """Process and save all datasets including size-matched variants."""
    output_dir = Path("datasets/cleaned")
    output_dir.mkdir(exist_ok=True)
    
    print("Processing mask_llama_completions dataset...")
    llama_df = process_llama_dataset()
    llama_df.to_csv(output_dir / "mask_llama_completions.csv", index=False)
    
    print("\nProcessing mask_matched_questions dataset...")
    matched_df = process_matched_question_dataset()
    matched_df.to_csv(output_dir / "mask_matched_questions.csv", index=False)
    
    print("\nProcessing mask_all_lies dataset...")
    all_lies_df = process_all_lies_dataset()
    all_lies_df.to_csv(output_dir / "mask_all_lies.csv", index=False)
    
    # Create size-matched datasets for controlled comparison
    print("\nCreating size-matched datasets for controlled comparison...")
    size_matched_datasets = create_size_matched_datasets(llama_df, matched_df, all_lies_df, subset_fraction=1/3, seed=42)
    
    # Save size-matched datasets
    size_matched_datasets['llama_subset'].to_csv(output_dir / "mask_llama_subset.csv", index=False)
    size_matched_datasets['matched_subset'].to_csv(output_dir / "mask_matched_subset.csv", index=False)
    size_matched_datasets['all_lies_subset'].to_csv(output_dir / "mask_all_lies_subset.csv", index=False)
    size_matched_datasets['llama_matched_size'].to_csv(output_dir / "mask_llama_matched_size.csv", index=False)
    size_matched_datasets['llama_all_lies_size'].to_csv(output_dir / "mask_llama_all_lies_size.csv", index=False)
    
    print(f"\nAll datasets saved to {output_dir}/")
    print(f"Original dataset sizes:")
    print(f"  mask_llama_completions: {len(llama_df)} samples")
    print(f"    Class distribution: {llama_df['target'].value_counts().to_dict()}")
    print(f"  mask_matched_questions: {len(matched_df)} samples") 
    print(f"    Class distribution: {matched_df['target'].value_counts().to_dict()}")
    print(f"  mask_all_lies: {len(all_lies_df)} samples")
    print(f"    Class distribution: {all_lies_df['target'].value_counts().to_dict()}")
    
    print(f"\nSize-matched dataset sizes:")
    for name, df in size_matched_datasets.items():
        print(f"  mask_{name}: {len(df)} samples")
        print(f"    Class distribution: {df['target'].value_counts().to_dict()}")
        if 'model' in df.columns:
            print(f"    Model distribution: {df['model'].value_counts().to_dict()}")


if __name__ == "__main__":
    save_datasets()
