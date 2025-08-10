# X-Ray Pneumonia Classification - Comprehensive Evaluation Report

## Executive Summary

**Best Performing Class**: PNEUMONIA (F1-Score: 0.876)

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
| Accuracy | 0.824 | [0.793, 0.854] |
| Precision | 0.780 | [0.745, 0.818] |
| Recall | 1.000 | [1.000, 1.000] |
| F1-Score | 0.876 | [0.854, 0.900] |
| ROC AUC | 0.961 | [0.947, 0.974] |
| PR AUC | 0.974 | [0.962, 0.985] |

## Per-Class Performance Analysis

### Normal

- **Support**: 234 samples
- **Precision**: 1.000
- **Recall**: 0.530
- **F1-Score**: 0.693
- **ROC AUC**: 0.961
- **PR AUC**: 0.946

### Pneumonia

- **Support**: 390 samples
- **Precision**: 0.780
- **Recall**: 1.000
- **F1-Score**: 0.876
- **ROC AUC**: 0.961
- **PR AUC**: 0.974

## Model Calibration

- **Brier Score**: 0.1285 (lower is better)
- **Calibration Analysis**: See calibration_plot.png for reliability diagram

## Statistical Analysis

### Distribution Test
- **Kolmogorov-Smirnov Test**: Significant difference in probability distributions
- **KS Statistic**: 0.7863
- **P-value**: 0.0000

## Key Findings

### Best Performing Class: PNEUMONIA
The PNEUMONIA class achieved the highest F1-score of 0.876, indicating the model is most reliable for this prediction.

### Evidence and Confidence
- **Statistical Significance**: High
- **Sample Size**: Adequate support across classes ensures reliable estimates
- **Confidence Intervals**: All metrics include 95% bootstrap confidence intervals

## Recommendations

1. **Data Collection**: Class distribution is adequate
2. **Model Improvement**: Consider ensemble methods or additional data augmentation
3. **Calibration**: Model is well-calibrated

## Files Generated

- **Model**: \NCKH\Do_an\models\experiment_conservative\best_model_comprehensive.keras
- **Training History**: \NCKH\Do_an\models\experiment_conservative\training_history.json
- **Results Summary**: \NCKH\Do_an\models\experiment_conservative\results_summary.json
- **Visualizations**: \NCKH\Do_an\models\experiment_conservative\eval/

*Report generated on: 2025-08-10 16:46:35*
