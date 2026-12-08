# Error analysis (development out-of-fold predictions)

Model: `logistic_regression` · rows: 10,500 · misclassified: 3,233
(30.79% of development rows).

| True class | Predicted | Rows |
|---|---|---|
| High | Medium | 827 |
| Low | Medium | 801 |
| Medium | Low | 759 |
| Medium | High | 755 |
| Low | High | 46 |
| High | Low | 45 |


* Medium-class recall: 57.59% (1514 of 3570 Medium rows misclassified).
* Mean confidence on correct rows: 0.738; on wrong rows: 0.607.
* 243 wrong predictions had confidence ≥ 0.80 — confidence alone does not identify errors.
* Mistakes concentrate on the Low/Medium and Medium/High boundaries, which is expected when the
  label is a three-way discretisation of continuous attainment.

Observed associations only. These slices are descriptive and were not used to change the model
after freezing; any later change is a new experiment with a new run id.
