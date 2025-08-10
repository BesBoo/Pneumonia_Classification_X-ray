# Dataset Validation Report

## Summary
- Dataset path: \NCKH\Do_an\data\chest_xray
- Total valid images: 5840
- Corrupted images: 0
- Duplicate groups: 30
- High-risk duplicates (cross train-test): 0
- Issues found: 4

## Class Distribution
- test/NORMAL: 234 images
- test/PNEUMONIA: 390 images
- train/NORMAL: 1341 images
- train/PNEUMONIA: 3875 images

## Image Statistics
- Average width: 1327.8px
- Average height: 970.6px
- Average file size: 0.20MB
- Most common aspect ratio: 1.42

## Duplicate Analysis
- High-risk duplicates (cross train-test): 0 groups ⚠️
- Medium-risk duplicates (cross-class): 0 groups ⚠️
- Low-risk duplicates (same split/class): 30 groups ℹ️

### Recommendations:
- **OPTIONAL**: Consider removing same-split duplicates to reduce dataset size

## Issues Found
- Duplicate files found: 30 groups
-   - Cross train-test duplicates: 0 groups (⚠️ HIGH RISK)
-   - Cross-class duplicates: 0 groups (⚠️ MEDIUM RISK)
-   - Same split duplicates: 30 groups (ℹ️ LOW RISK)

## Files Generated
- `duplicates_detailed_report.csv`: Detailed duplicate analysis
- `remove_duplicates.py`: Script to safely remove duplicates
- `data_analysis.png`: Visual analysis charts
