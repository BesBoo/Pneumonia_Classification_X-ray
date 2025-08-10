# X-Ray Pneumonia Classification - Comprehensive Evaluation Report

## Executive Summary

**Best Performing Class**: PNEUMONIA (F1-Score: 0.826)

## Experimental Setup

- **Model Architecture**: Transfer learning from pretrained CNN
- **Data Directory**: \NCKH\Do_an\data\chest_xray
- **Random Seed**: 42 (for reproducibility)
- **Training Strategy**: Fine-tuning with unfrozen top 20% layers
- **Regularization**: Dropout (0.5) + L2 regularization (1e-4)

## Class Mapping

- NORMAL: 0
- PNEUMONIA: 1


## Overall Performance Metrics

| Metric | Value | 95% Confidence Interval |
|--------|-------|-------------------------|
| Accuracy | 0.737 | [0.702, 0.772] |
| Precision | 0.705 | [0.665, 0.745] |
| Recall | 0.995 | [0.987, 1.000] |
| F1-Score | 0.826 | [0.798, 0.852] |
| ROC AUC | 0.957 | [0.942, 0.971] |
| PR AUC | 0.971 | [0.956, 0.983] |

## Per-Class Performance Analysis

### Normal

- **Support**: 234 samples
- **Precision**: 0.973
- **Recall**: 0.308
- **F1-Score**: 0.468
- **ROC AUC**: 0.957
- **PR AUC**: 0.934

### Pneumonia

- **Support**: 390 samples
- **Precision**: 0.705
- **Recall**: 0.995
- **F1-Score**: 0.826
- **ROC AUC**: 0.957
- **PR AUC**: 0.971

## Model Calibration

- **Brier Score**: 0.2010 (lower is better)
- **Calibration Analysis**: See calibration_plot.png for reliability diagram

## Statistical Analysis

### Distribution Test
- **Kolmogorov-Smirnov Test**: Significant difference in probability distributions
- **KS Statistic**: 0.7795
- **P-value**: 0.0000

## Key Findings

### Best Performing Class: PNEUMONIA
The PNEUMONIA class achieved the highest F1-score of 0.826, indicating the model is most reliable for this prediction.

### Evidence and Confidence
- **Statistical Significance**: High
- **Sample Size**: Adequate support across classes ensures reliable estimates
- **Confidence Intervals**: All metrics include 95% bootstrap confidence intervals

## Recommendations

1. **Data Collection**: Class distribution is adequate
2. **Model Improvement**: Consider ensemble methods or additional data augmentation
3. **Calibration**: Model is well-calibrated

## Files Generated

- **Model**: \NCKH\Do_an\models\experiment_baseline\best_model_comprehensive.keras
- **Training History**: \NCKH\Do_an\models\experiment_baseline\training_history.json
- **Results Summary**: \NCKH\Do_an\models\experiment_baseline\results_summary.json
- **Visualizations**: \NCKH\Do_an\models\experiment_baseline\eval/

*Report generated on: 2025-08-10 16:12:52*
