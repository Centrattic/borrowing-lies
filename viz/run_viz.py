#!/usr/bin/env python3
"""
Main script to run the visualization pipeline.

This script will:
1. Build the metrics index from results JSON files
2. Generate all visualizations
"""

import argparse
import sys
from pathlib import Path

# Add the viz directory to the path
sys.path.insert(0, str(Path(__file__).parent))


from plot_generator import generate_all_visualizations

def main():
    """Main function to run the visualization pipeline."""
    parser = argparse.ArgumentParser(description='Run the visualization pipeline')
    parser.add_argument('--skip-index', action='store_true', 
                       help='Skip building the metrics index (use existing CSV)')
    parser.add_argument('--skip-plots', action='store_true', 
                       help='Skip generating plots (only build index)')
    parser.add_argument('--skip-existing', action='store_true', 
                       help='Skip generating plots that already exist')
    parser.add_argument('--force', action='store_true', 
                       help='Force rebuild of metrics index')
    parser.add_argument('--fpr', type=float, default=0.01, 
                       help='Target FPR for recall metric (default: 0.01)')
    parser.add_argument('-v', '--verbose', action='store_true', 
                       help='Verbose logging')
    parser.add_argument('-j', '--jobs', type=int, default=-1, 
                       help='Number of parallel jobs for index building (default: -1 for all cores)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("VISUALIZATION PIPELINE")
    print("=" * 60)
    
    # Step 1: Build metrics index
    if not args.skip_index:
        print("\nStep 1: Building metrics index...")
        print("-" * 40)
        
        try:
            # Call build_metrics_index as a subprocess
            import subprocess
            import sys
            
            cmd = [sys.executable, 'viz/build_metrics_index.py',
                   '--fpr', str(args.fpr),
                   '-o', 'viz/metrics_index.csv',
                   '--batch-size', '20']  # Use larger batches for better performance
            
            if args.verbose:
                cmd.append('-v')
            
            if args.force:
                cmd.append('--force')
            
            if args.jobs != -1:
                cmd.extend(['-j', str(args.jobs)])
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                if args.verbose:
                    print(result.stdout)
                print("✓ Metrics index built successfully!")
            else:
                print(f"✗ Error building metrics index:")
                print(result.stderr)
                if not args.skip_plots:
                    print("Cannot generate plots without metrics index. Exiting.")
                    return
        except Exception as e:
            print(f"✗ Error building metrics index: {e}")
            if not args.skip_plots:
                print("Cannot generate plots without metrics index. Exiting.")
                return
    else:
        print("\nStep 1: Skipping metrics index build (using existing CSV)")
    
    # Step 2: Generate visualizations
    if not args.skip_plots:
        print("\nStep 2: Generating visualizations...")
        print("-" * 40)
        
        try:
            generate_all_visualizations()
            print("✓ Visualizations generated successfully!")
        except Exception as e:
            print(f"✗ Error generating visualizations: {e}")
            return
    else:
        print("\nStep 2: Skipping plot generation")
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)
    
    # Print summary
    plots_dir = Path("viz/plots")
    if plots_dir.exists():
        plot_files = list(plots_dir.glob("*.png"))
        print(f"\nGenerated {len(plot_files)} plot files in: {plots_dir}")
        
        # Show some example files
        if plot_files:
            print("\nExample plot files:")
            for i, plot_file in enumerate(plot_files[:5]):
                print(f"  {plot_file.name}")
            if len(plot_files) > 5:
                print(f"  ... and {len(plot_files) - 5} more")
    
    csv_file = Path("viz/metrics_index.csv")
    if csv_file.exists():
        print(f"\nMetrics index: {csv_file}")

if __name__ == "__main__":
    main()
