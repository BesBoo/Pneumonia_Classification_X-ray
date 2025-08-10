# run_experiments.py
"""
Automated Experiments Runner
Runs multiple experiments and compares results
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List
import argparse

# Import our main classifier
sys.path.append('.')
from advanced_xray_classifier import AdvancedXRayClassifier, setup_reproducible_environment
from quick_eval import print_quick_summary, compare_class_performance, create_executive_summary, analyze_model_reliability

class ExperimentRunner:
    """Run multiple experiments and compare results"""
    
    def __init__(self, data_dir: str, base_models_dir: str, seed: int = 42):
        self.data_dir = data_dir
        self.base_models_dir = Path(base_models_dir)
        self.seed = seed
        self.experiment_results = {}
    
    def run_experiment(self, experiment_name: str, config: Dict) -> bool:
        """Run a single experiment with given configuration"""
        
        print(f"\n EXPERIMENT: {experiment_name}")
        print("=" * 50)
        
        # Create experiment directory
        exp_dir = self.base_models_dir / f"experiment_{experiment_name}"
        exp_dir.mkdir(exist_ok=True, parents=True)
        
        try:
            # Create classifier for this experiment
            classifier = AdvancedXRayClassifier(
                data_dir=self.data_dir,
                models_dir=str(exp_dir),
                seed=self.seed
            )
            
            # Run pipeline with experiment config
            success = classifier.run_comprehensive_pipeline(
                epochs=config.get('epochs', 30),
                batch_size=config.get('batch_size', 48),
                patience=config.get('patience', 5)
            )
            
            if success:
                # Store experiment results
                results_path = exp_dir / "results_summary.json"
                with open(results_path, 'r') as f:
                    results = json.load(f)
                
                self.experiment_results[experiment_name] = {
                    'config': config,
                    'results': results,
                    'results_path': str(results_path),
                    'success': True
                }
                
                print(f" Experiment {experiment_name} completed successfully")
                return True
            else:
                print(f" Experiment {experiment_name} failed")
                return False
                
        except Exception as e:
            print(f" Experiment {experiment_name} failed with error: {e}")
            return False
    
    def run_all_experiments(self):
        """Run all predefined experiments"""
        
        experiments = {
            'baseline': {
                'epochs': 12,
                'batch_size': 48,
                'patience': 3,
                'description': 'Fast baseline training (original ultra-fast config)'
            },
            'extended': {
                'epochs': 30,
                'batch_size': 48,
                'patience': 5,
                'description': 'Extended training with early stopping'
            },
            'large_batch': {
                'epochs': 25,
                'batch_size': 64,
                'patience': 5,
                'description': 'Larger batch size experiment'
            },
            'conservative': {
                'epochs': 40,
                'batch_size': 32,
                'patience': 8,
                'description': 'Conservative training with smaller batches'
            }
        }
        
        print(f" Running {len(experiments)} experiments...")
        
        successful_experiments = []
        failed_experiments = []
        
        for exp_name, config in experiments.items():
            print(f"\n Experiment: {exp_name}")
            print(f"   Description: {config['description']}")
            print(f"   Config: {config}")
            
            success = self.run_experiment(exp_name, config)
            
            if success:
                successful_experiments.append(exp_name)
            else:
                failed_experiments.append(exp_name)
        
        print(f"\n EXPERIMENTS SUMMARY:")
        print(f"    Successful: {len(successful_experiments)} - {successful_experiments}")
        print(f"    Failed: {len(failed_experiments)} - {failed_experiments}")
        
        return successful_experiments, failed_experiments
    
    def compare_experiments(self, output_path: str = None):
        """Compare results across all experiments"""
        
        if not self.experiment_results:
            print(" No experiment results to compare")
            return
        
        print(f"\n COMPARING {len(self.experiment_results)} EXPERIMENTS")
        print("=" * 60)
        
        # Create comparison table
        comparison_data = []
        
        for exp_name, exp_data in self.experiment_results.items():
            if not exp_data['success']:
                continue
                
            results = exp_data['results']
            config = exp_data['config']
            overall = results['overall_metrics']
            
            # Find best class for this experiment
            best_class_name = None
            best_f1 = 0
            for class_name, metrics in results['per_class_metrics'].items():
                if metrics['f1_score'] > best_f1 and metrics['support'] > 10:
                    best_f1 = metrics['f1_score']
                    best_class_name = class_name
            
            comparison_data.append({
                'Experiment': exp_name,
                'Epochs': config.get('epochs', 'N/A'),
                'Batch Size': config.get('batch_size', 'N/A'),
                'Overall F1': f"{overall['f1_score']:.3f}",
                'Overall AUC': f"{overall['roc_auc']:.3f}",
                'Best Class': best_class_name,
                'Best Class F1': f"{best_f1:.3f}",
                'Reliability': f"{analyze_model_reliability(results)['reliability_score']:.3f}"
            })
        
        # Convert to DataFrame and sort by reliability
        import pandas as pd
        df = pd.DataFrame(comparison_data)
        df['Reliability_numeric'] = df['Reliability'].astype(float)
        df = df.sort_values('Reliability_numeric', ascending=False)
        df = df.drop('Reliability_numeric', axis=1)
        
        print(" EXPERIMENT COMPARISON TABLE:")
        print(df.to_string(index=False))
        
        # Save comparison
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"\n Comparison saved to: {output_path}")
        
        # Find overall best experiment
        best_exp = df.iloc[0]['Experiment']
        best_reliability = df.iloc[0]['Reliability']
        
        print(f"\n BEST OVERALL EXPERIMENT: {best_exp}")
        print(f"   Reliability Score: {best_reliability}")
        
        # Quick analysis of best experiment
        best_exp_data = self.experiment_results[best_exp]
        print(f"\n QUICK ANALYSIS OF BEST EXPERIMENT:")
        print_quick_summary(best_exp_data['results_path'])
        
        return df
    
    def create_experiment_report(self):
        """Create comprehensive experiment comparison report"""
        
        if not self.experiment_results:
            print(" No experiments to report")
            return
        
        # Compare experiments
        comparison_df = self.compare_experiments()
        
        # Create comprehensive report
        report_content = f"""# Multi-Experiment X-Ray Classification Analysis

## Overview

This report presents the results of {len(self.experiment_results)} experiments conducted to optimize X-ray pneumonia classification performance.

## Experiment Summary

"""
        
        for exp_name, exp_data in self.experiment_results.items():
            if exp_data['success']:
                config = exp_data['config']
                results = exp_data['results']
                overall = results['overall_metrics']
                
                report_content += f"""### Experiment: {exp_name}

**Configuration:**
- Epochs: {config.get('epochs', 'N/A')}
- Batch Size: {config.get('batch_size', 'N/A')}
- Patience: {config.get('patience', 'N/A')}
- Description: {config.get('description', 'No description')}

**Results:**
- Overall Accuracy: {overall['accuracy']:.3f}
- Overall F1-Score: {overall['f1_score']:.3f}
- Overall ROC AUC: {overall['roc_auc']:.3f}
- Model Reliability: {analyze_model_reliability(results)['reliability_score']:.3f}

"""
        
        # Add comparison table
        report_content += f"""## Experiment Comparison

{comparison_df.to_markdown(index=False)}

## Recommendations

Based on the comprehensive analysis:

1. **Best Configuration**: Use the {comparison_df.iloc[0]['Experiment']} experiment setup
2. **Optimal Settings**: 
   - Epochs: {comparison_df.iloc[0]['Epochs']}
   - Batch Size: {comparison_df.iloc[0]['Batch Size']}
3. **Expected Performance**: Reliability score of {comparison_df.iloc[0]['Reliability']}

## Clinical Implementation

The best performing model should be validated with additional clinical data before deployment.

*Report generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        # Save report
        report_path = self.base_models_dir / "multi_experiment_report.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f" Multi-experiment report saved to: {report_path}")
        return report_content

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Run multiple X-ray classification experiments')
    parser.add_argument('--data_dir', type=str, 
                       default='/NCKH/Do_an/data/chest_xray',
                       help='Path to data directory')
    parser.add_argument('--models_dir', type=str,
                       default='/NCKH/Do_an/models',
                       help='Path to base models directory')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--quick_only', action='store_true',
                       help='Run only the baseline experiment')
    
    args = parser.parse_args()
    
    # Setup environment
    setup_reproducible_environment(args.seed)
    
    # Create experiment runner
    runner = ExperimentRunner(
        data_dir=args.data_dir,
        base_models_dir=args.models_dir,
        seed=args.seed
    )
    
    if args.quick_only:
        # Run only baseline experiment
        config = {
            'epochs': 12,
            'batch_size': 48,
            'patience': 3,
            'description': 'Quick baseline run'
        }
        success = runner.run_experiment('quick_baseline', config)
        
        if success:
            exp_dir = Path(args.models_dir) / "experiment_quick_baseline"
            results_path = exp_dir / "results_summary.json"
            print_quick_summary(str(results_path))
    else:
        # Run all experiments
        successful, failed = runner.run_all_experiments()
        
        if successful:
            # Compare and create report
            runner.compare_experiments(
                output_path=str(Path(args.models_dir) / "experiment_comparison.csv")
            )
            runner.create_experiment_report()
        else:
            print(" No successful experiments to compare")

if __name__ == "__main__":
    main()