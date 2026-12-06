# Model comparison

All scores below are **development cross-validation** results recomputed from stored
out-of-fold predictions. The evaluation partition is not part of this table.

| Rank | Model | CV macro F1 (mean ± SD) | Accuracy | Log loss | Fit time (5 folds) | Trials |
|---|---|---|---|---|---|---|
| 1 | Feed-forward ANN (TensorFlow/Keras) | 0.695 ± 0.008 | 0.691 ± 0.008 | 0.657 | 115.351s | 4 |
| 2 | Logistic Regression **(selected)** | 0.694 ± 0.008 | 0.692 ± 0.007 | 0.651 | 3.056s | 5 |
| 3 | Support Vector Machine (RBF) | 0.693 ± 0.009 | 0.691 ± 0.008 | 0.671 | 503.635s | 2 |
| 4 | XGBoost | 0.685 ± 0.007 | 0.682 ± 0.008 | 0.674 | 69.011s | 6 |
| 5 | LightGBM | 0.676 ± 0.013 | 0.673 ± 0.014 | 0.700 | 26.004s | 6 |
| 6 | Random Forest | 0.672 ± 0.016 | 0.669 ± 0.017 | 0.710 | 203.989s | 5 |
| 7 | Gradient Boosting (scikit-learn) | 0.672 ± 0.012 | 0.670 ± 0.012 | 0.724 | 85.966s | 3 |
| 8 | Dummy (majority class) | 0.169 ± 0.000 | 0.340 ± 0.000 | 23.789 | 1.212s | 0 |


**Selection rule.** highest development CV macro F1; ties resolved by simplicity then runtime.

**Tie rule.** families within 0.005 macro F1 of the best are treated as tied and the simpler, then faster, family wins

**Champion.** `logistic_regression` (Logistic Regression).

> Folds are reused for model selection, so these means are selection estimates.
> A standard deviation across folds is not a confidence interval.
