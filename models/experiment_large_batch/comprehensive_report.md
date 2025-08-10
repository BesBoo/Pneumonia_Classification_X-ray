# X-Ray Pneumonia Classification - Comprehensive Evaluation Report

## Executive Summary

**Best Performing Class**: PNEUMONIA (F1-Score: 0.903)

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
| Accuracy | 0.867 | [0.841, 0.893] |
| Precision | 0.832 | [0.798, 0.863] |
| Recall | 0.987 | [0.975, 0.997] |
| F1-Score | 0.903 | [0.881, 0.922] |
| ROC AUC | 0.967 | [0.954, 0.978] |
| PR AUC | 0.977 | [0.964, 0.987] |

## Per-Class Performance Analysis

### Normal

- **Support**: 234 samples
- **Precision**: 0.969
- **Recall**: 0.667
- **F1-Score**: 0.790
- **ROC AUC**: 0.967
- **PR AUC**: 0.952

### Pneumonia

- **Support**: 390 samples
- **Precision**: 0.832
- **Recall**: 0.987
- **F1-Score**: 0.903
- **ROC AUC**: 0.967
- **PR AUC**: 0.977

## Model Calibration

- **Brier Score**: 0.0991 (lower is better)
- **Calibration Analysis**: See calibration_plot.png for reliability diagram

## Statistical Analysis

### Distribution Test
- **Kolmogorov-Smirnov Test**: Significant difference in probability distributions
- **KS Statistic**: 0.8179
- **P-value**: 0.0000

## Key Findings

### Best Performing Class: PNEUMONIA
The PNEUMONIA class achieved the highest F1-score of 0.903, indicating the model is most reliable for this prediction.

### Evidence and Confidence
- **Statistical Significance**: High
- **Sample Size**: Adequate support across classes ensures reliable estimates
- **Confidence Intervals**: All metrics include 95% bootstrap confidence intervals

## Recommendations

1. **Data Collection**: Class distribution is adequate
2. **Model Improvement**: Consider ensemble methods or additional data augmentation
3. **Calibration**: Model is well-calibrated

## Files Generated

- **Model**: \NCKH\Do_an\models\experiment_large_batch\best_model_comprehensive.keras
- **Training History**: \NCKH\Do_an\models\experiment_large_batch\training_history.json
- **Results Summary**: \NCKH\Do_an\models\experiment_large_batch\results_summary.json
- **Visualizations**: \NCKH\Do_an\models\experiment_large_batch\eval/

*Report generated on: 2025-08-10 16:32:48*
