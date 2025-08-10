
"""
Quick Evaluation Script - Analyze results and answer key questions
Usage: python quick_eval.py --results_path /path/to/results_summary.json
"""

import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple

def load_results(results_path: str) -> Dict:
    """Load results from JSON file"""
    with open(results_path, 'r') as f:
        return json.load(f)

def find_best_performing_class(results: Dict) -> Tuple[str, Dict, str]:
    """Find the best performing class with statistical evidence"""
    
    per_class = results['per_class_metrics']
    confidence_intervals = results.get('confidence_intervals', {})
    
    # Rank classes by F1-score (considering minimum support)
    ranked_classes = []
    
    for class_name, metrics in per_class.items():
        if metrics['support'] >= 10:  # Minimum support threshold
            f1_score = metrics['f1_score']
            support = metrics['support']
            
            # Get confidence interval if available
            f1_ci = confidence_intervals.get('f1_score', {})
            ci_width = f1_ci.get('upper', f1_score) - f1_ci.get('lower', f1_score)
            
            ranked_classes.append({
                'class_name': class_name,
                'f1_score': f1_score,
                'support': support,
                'ci_width': ci_width,
                'metrics': metrics
            })
    
    # Sort by F1-score
    ranked_classes.sort(key=lambda x: x['f1_score'], reverse=True)
    
    if not ranked_classes:
        return "No class with sufficient support", {}, "Insufficient data"
    
    best_class = ranked_classes[0]
    
    # Determine confidence level
    if len(ranked_classes) > 1:
        second_best = ranked_classes[1]
        f1_diff = best_class['f1_score'] - second_best['f1_score']
        
        # Check if confidence intervals overlap
        best_ci_lower = confidence_intervals.get('f1_score', {}).get('lower', best_class['f1_score'])
        second_ci_upper = confidence_intervals.get('f1_score', {}).get('upper', second_best['f1_score'])
        
        if best_ci_lower > second_ci_upper:
            confidence = "High confidence (non-overlapping CIs)"
        elif f1_diff > 0.05:
            confidence = "Moderate confidence (substantial difference)"
        else:
            confidence = "Low confidence (overlapping performance)"
    else:
        confidence = "Single class comparison"
    
    return best_class['class_name'], best_class['metrics'], confidence

def analyze_model_reliability(results: Dict) -> Dict:
    """Analyze overall model reliability"""
    
    overall = results['overall_metrics']
    calibration = results.get('calibration', {})
    
    # Reliability score based on multiple factors
    reliability_factors = {
        'auc_score': overall.get('roc_auc', 0),
        'calibration_score': 1 - calibration.get('brier_score', 1),  # Lower Brier = better
        'precision_recall_balance': min(overall.get('precision', 0), overall.get('recall', 0)),
        'confidence_stability': 1 - np.mean([
            ci.get('std', 0) for ci in results.get('confidence_intervals', {}).values()
        ])
    }
    
    # Overall reliability (weighted average)
    weights = [0.3, 0.2, 0.3, 0.2]  # AUC, Calibration, PR balance, Stability
    reliability_score = np.average(list(reliability_factors.values()), weights=weights)
    
    return {
        'reliability_score': reliability_score,
        'factors': reliability_factors,
        'interpretation': get_reliability_interpretation(reliability_score)
    }

def get_reliability_interpretation(score: float) -> str:
    """Interpret reliability score"""
    if score >= 0.8:
        return "Excellent - Model is highly reliable for clinical use"
    elif score >= 0.7:
        return "Good - Model shows strong performance with minor areas for improvement"
    elif score >= 0.6:
        return "Fair - Model is functional but needs improvement before clinical use"
    else:
        return "Poor - Model requires significant improvement"

def create_summary_visualization(results: Dict, output_dir: str):
    """Create a summary visualization of all key metrics"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('X-Ray Classification - Performance Summary', fontsize=16, fontweight='bold')
    
    # 1. Per-class F1 scores with confidence intervals
    per_class = results['per_class_metrics']
    class_names = list(per_class.keys())
    f1_scores = [per_class[name]['f1_score'] for name in class_names]
    supports = [per_class[name]['support'] for name in class_names]
    
    bars = axes[0, 0].bar(class_names, f1_scores, alpha=0.7, 
                         color=['skyblue', 'lightcoral'][:len(class_names)])
    axes[0, 0].set_title('F1-Score by Class')
    axes[0, 0].set_ylabel('F1-Score')
    axes[0, 0].set_ylim(0, 1)
    
    # Add support numbers on bars
    for bar, support in zip(bars, supports):
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'n={support}', ha='center', va='bottom', fontsize=10)
    
    # 2. Overall metrics radar chart
    overall = results['overall_metrics']
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC', 'PR AUC']
    metrics_values = [
        overall['accuracy'], overall['precision'], overall['recall'],
        overall['f1_score'], overall['roc_auc'], overall['pr_auc']
    ]
    
    angles = np.linspace(0, 2 * np.pi, len(metrics_names), endpoint=False).tolist()
    metrics_values += metrics_values[:1]  # Complete the circle
    angles += angles[:1]
    
    axes[0, 1].plot(angles, metrics_values, 'o-', linewidth=2, color='blue')
    axes[0, 1].fill(angles, metrics_values, alpha=0.25, color='blue')
    axes[0, 1].set_xticks(angles[:-1])
    axes[0, 1].set_xticklabels(metrics_names, fontsize=10)
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].set_title('Overall Performance Metrics')
    axes[0, 1].grid(True)
    
    # 3. Confidence intervals visualization
    ci_data = results.get('confidence_intervals', {})
    if ci_data:
        metrics = []
        means = []
        lowers = []
        uppers = []
        
        for metric, ci_info in ci_data.items():
            if metric in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']:
                metrics.append(metric.replace('_', ' ').title())
                means.append(ci_info['mean'])
                lowers.append(ci_info['lower'])
                uppers.append(ci_info['upper'])
        
        y_pos = np.arange(len(metrics))
        
        # Error bars
        axes[1, 0].errorbar(means, y_pos, 
                           xerr=[np.array(means) - np.array(lowers), 
                                np.array(uppers) - np.array(means)],
                           fmt='o', capsize=5, capthick=2)
        
        axes[1, 0].set_yticks(y_pos)
        axes[1, 0].set_yticklabels(metrics)
        axes[1, 0].set_xlabel('Metric Value')
        axes[1, 0].set_title('95% Confidence Intervals')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_xlim(0, 1)
    
    # 4. Model reliability summary
    reliability = analyze_model_reliability(results)
    
    # Create reliability gauge
    score = reliability['reliability_score']
    
    # Simple reliability visualization
    colors = ['red', 'orange', 'yellow', 'lightgreen', 'green']
    bounds = [0, 0.4, 0.6, 0.7, 0.8, 1.0]
    
    for i, (lower, upper) in enumerate(zip(bounds[:-1], bounds[1:])):
        if lower <= score <= upper:
            color = colors[i]
            break
    else:
        color = 'gray'
    
    axes[1, 1].bar(['Reliability Score'], [score], color=color, alpha=0.7)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_title('Model Reliability')
    axes[1, 1].text(0, score + 0.05, f'{score:.3f}', ha='center', fontweight='bold')
    axes[1, 1].text(0, 0.02, reliability['interpretation'], ha='center', 
                   fontsize=8, wrap=True)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "performance_summary.png", dpi=150, bbox_inches='tight')
    plt.close()

def print_quick_summary(results_path: str):
    """Print quick summary to answer the main question"""
    
    results = load_results(results_path)
    
    print("\n" + "="*60)
    print(" QUICK ANALYSIS: WHICH PNEUMONIA TYPE IS PREDICTED BEST?")
    print("="*60)
    
    # Find best class
    best_class, best_metrics, confidence = find_best_performing_class(results)
    
    print(f"\n BEST PERFORMING CLASS: {best_class.upper()}")
    print(f"   F1-Score: {best_metrics.get('f1_score', 0):.3f}")
    print(f"   Precision: {best_metrics.get('precision', 0):.3f}")
    print(f"   Recall: {best_metrics.get('recall', 0):.3f}")
    print(f"   ROC AUC: {best_metrics.get('roc_auc', 0):.3f}")
    print(f"   Support: {best_metrics.get('support', 0)} samples")
    
    print(f"\n CONFIDENCE LEVEL: {confidence}")
    
    # Overall model performance
    overall = results['overall_metrics']
    print(f"\n OVERALL MODEL PERFORMANCE:")
    print(f"   Overall Accuracy: {overall.get('accuracy', 0):.3f}")
    print(f"   Overall ROC AUC: {overall.get('roc_auc', 0):.3f}")
    
    # Model reliability
    reliability = analyze_model_reliability(results)
    print(f"\n MODEL RELIABILITY: {reliability['interpretation']}")
    print(f"   Reliability Score: {reliability['reliability_score']:.3f}/1.0")
    
    # Statistical significance
    stat_tests = results.get('statistical_tests', {})
    ks_test = stat_tests.get('ks_test', {})
    if ks_test:
        print(f"\n STATISTICAL ANALYSIS:")
        print(f"   {ks_test.get('interpretation', 'No test available')}")
        print(f"   P-value: {ks_test.get('p_value', 'N/A')}")
    
    print("\n" + "="*60)
    
    return best_class, best_metrics, confidence

def create_executive_summary(results_path: str, output_dir: str):
    """Create executive summary for stakeholders"""
    
    results = load_results(results_path)
    best_class, best_metrics, confidence = find_best_performing_class(results)
    reliability = analyze_model_reliability(results)
    
    summary = f"""
# Executive Summary - X-Ray Pneumonia Classification

## Key Findings

** Best Prediction Performance**: {best_class.upper()}
- F1-Score: {best_metrics.get('f1_score', 0):.1%}
- Precision: {best_metrics.get('precision', 0):.1%} 
- Recall: {best_metrics.get('recall', 0):.1%}
- Statistical Confidence: {confidence}

** Clinical Readiness**: {reliability['interpretation']}
- Reliability Score: {reliability['reliability_score']:.1%}
- Recommended for: {'Clinical deployment with monitoring' if reliability['reliability_score'] > 0.7 else 'Further development required'}

** Sample Size**: {best_metrics.get('support', 0)} test cases analyzed

## Recommendations

{' **DEPLOY**: Model shows strong performance and reliability' if reliability['reliability_score'] > 0.8 else '⚠️ **IMPROVE**: Model needs enhancement before clinical use' if reliability['reliability_score'] > 0.6 else '❌ **REDEVELOP**: Model requires significant improvement'}

## Next Steps

1. {'Monitor performance in clinical setting' if reliability['reliability_score'] > 0.7 else 'Collect more training data'}
2. {'Set up continuous evaluation pipeline' if reliability['reliability_score'] > 0.7 else 'Implement data augmentation strategies'}
3. {'Train radiologist validation team' if reliability['reliability_score'] > 0.7 else 'Consider ensemble methods'}

*Analysis generated from: {results['evaluation_timestamp']}*
"""
    
    # Save summary
    summary_path = Path(output_dir) / "executive_summary.md"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary)
    
    print(f" Executive summary saved to: {summary_path}")
    return summary

def compare_class_performance(results: Dict) -> pd.DataFrame:
    """Create detailed comparison table of class performance"""
    
    per_class = results['per_class_metrics']
    
    # Create comparison DataFrame
    comparison_data = []
    for class_name, metrics in per_class.items():
        comparison_data.append({
            'Class': class_name,
            'Precision': f"{metrics['precision']:.3f}",
            'Recall': f"{metrics['recall']:.3f}",
            'F1-Score': f"{metrics['f1_score']:.3f}",
            'ROC AUC': f"{metrics['roc_auc']:.3f}",
            'PR AUC': f"{metrics['pr_auc']:.3f}",
            'Support': metrics['support'],
            'Rank by F1': 0  # Will be filled
        })
    
    df = pd.DataFrame(comparison_data)
    
    # Rank by F1-score
    df['F1_numeric'] = df['F1-Score'].astype(float)
    df = df.sort_values('F1_numeric', ascending=False)
    df['Rank by F1'] = range(1, len(df) + 1)
    df = df.drop('F1_numeric', axis=1)
    
    return df

def main():
    """Main function for quick evaluation"""
    parser = argparse.ArgumentParser(description='Quick evaluation of X-ray classification results')
    parser.add_argument('--results_path', type=str, required=True,
                       help='Path to results_summary.json file')
    parser.add_argument('--create_summary', action='store_true',
                       help='Create executive summary')
    parser.add_argument('--create_viz', action='store_true',
                       help='Create summary visualization')
    
    args = parser.parse_args()
    
    if not Path(args.results_path).exists():
        print(f" Results file not found: {args.results_path}")
        return
    
    # Load and analyze results
    results = load_results(args.results_path)
    output_dir = Path(args.results_path).parent
    
    # Print quick summary
    best_class, best_metrics, confidence = print_quick_summary(args.results_path)
    
    # Create detailed comparison table
    comparison_df = compare_class_performance(results)
    print(f"\n DETAILED CLASS COMPARISON:")
    print(comparison_df.to_string(index=False))
    
    # Save comparison table
    comparison_df.to_csv(output_dir / "class_performance_comparison.csv", index=False)
    print(f"\n Comparison table saved to: {output_dir / 'class_performance_comparison.csv'}")
    
    # Optional: Create executive summary
    if args.create_summary:
        create_executive_summary(args.results_path, str(output_dir))
    
    # Optional: Create visualization
    if args.create_viz:
        create_summary_visualization(results, str(output_dir))
        print(f" Summary visualization saved to: {output_dir / 'performance_summary.png'}")

if __name__ == "__main__":
    main()


# Standalone functions for notebook use
def quick_analysis(results_path: str):
    """Quick analysis function for notebook use"""
    return print_quick_summary(results_path)

def detailed_analysis(results_path: str):
    """Detailed analysis with all visualizations"""
    results = load_results(results_path)
    output_dir = Path(results_path).parent
    
    # All analyses
    print_quick_summary(results_path)
    comparison_df = compare_class_performance(results)
    print(f"\n DETAILED COMPARISON:\n{comparison_df.to_string(index=False)}")
    
    create_summary_visualization(results, str(output_dir))
    create_executive_summary(results_path, str(output_dir))
    
    return results, comparison_df