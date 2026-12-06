# ANN analysis

Protocol: Controlled single-fold ablations on development fold 0 with fixed partitions; each configuration rebuilds preprocessing and weights independently.

## Architectures (upgrade 21)

| Configuration | Macro F1 | Accuracy | Epochs | Best epoch | Seconds |
|---|---|---|---|---|---|
| architecture=32-16 | 0.701 | 0.701 | 49 | 37 | 15.39 |
| architecture=64-32 | 0.706 | 0.705 | 35 | 23 | 9.78 |
| architecture=128-64-32 | 0.707 | 0.706 | 21 | 9 | 7.69 |


Best architecture in this ablation: **[128, 64, 32]**
(0.7073 macro F1 on fold 0).

## Batch normalisation (upgrade 22)

| Configuration | Macro F1 | Accuracy | Epochs |
|---|---|---|---|
| batchnorm=False | 0.707 | 0.706 | 21 |
| batchnorm=True | 0.708 | 0.705 | 28 |


{'best': 'batchnorm=True', 'best_macro_f1': 0.7085, 'worst': 'batchnorm=False', 'worst_macro_f1': 0.7073, 'spread': 0.0012} — a matched architecture was used, so any difference
is attributable to normalisation only. Inference uses the saved running statistics.

## Dropout (upgrade 23)

| Configuration | Macro F1 | Accuracy | Epochs |
|---|---|---|---|
| dropout=0.0 | 0.707 | 0.705 | 15 |
| dropout=0.1 | 0.707 | 0.705 | 26 |
| dropout=0.2 | 0.704 | 0.703 | 21 |
| dropout=0.3 | 0.712 | 0.709 | 33 |


{'best': 'dropout=0.3', 'best_macro_f1': 0.7121, 'worst': 'dropout=0.2', 'worst_macro_f1': 0.7039, 'spread': 0.0081} — dropout is disabled at inference; only training is stochastic.

## Optimizers (upgrade 25)

| Configuration | Macro F1 | Accuracy | Epochs | Stopping |
|---|---|---|---|---|
| optimizer=adam | 0.707 | 0.706 | 21 | early stopping on val_loss after 12 epochs without improvement |
| optimizer=sgd | 0.703 | 0.705 | 100 | reached max_epochs=100 |
| optimizer=rmsprop | 0.710 | 0.709 | 21 | early stopping on val_loss after 12 epochs without improvement |


{'best': 'optimizer=rmsprop', 'best_macro_f1': 0.7104, 'worst': 'optimizer=sgd', 'worst_macro_f1': 0.7034, 'spread': 0.007} — each optimizer got the same epoch and patience budget.

## Learning curves and over/underfitting (upgrades 26-27)

Curves: `reports/runs/*/figures/ann_learning_curves.png`, generated from stored per-epoch histories.

| Run | Train loss at best | Validation loss at best | Gap | Diagnosis |
|---|---|---|---|---|
| architecture=32-16 | 0.6684 | 0.6685 | 0.0001 | no material gap at the selected epoch |
| architecture=64-32 | 0.6618 | 0.6671 | 0.0054 | no material gap at the selected epoch |
| architecture=128-64-32 | 0.6699 | 0.6677 | -0.0022 | no material gap at the selected epoch |
| batchnorm=False | 0.6699 | 0.6677 | -0.0022 | no material gap at the selected epoch |
| batchnorm=True | 0.6584 | 0.6785 | 0.0201 | validation gap (overfitting signal) |
| dropout=0.0 | 0.6628 | 0.6751 | 0.0123 | no material gap at the selected epoch |
| dropout=0.1 | 0.6523 | 0.6686 | 0.0163 | no material gap at the selected epoch |
| dropout=0.2 | 0.6765 | 0.6658 | -0.0107 | no material gap at the selected epoch |
| dropout=0.3 | 0.6745 | 0.6674 | -0.0071 | no material gap at the selected epoch |
| optimizer=adam | 0.6699 | 0.6677 | -0.0022 | no material gap at the selected epoch |
| optimizer=sgd | 0.6774 | 0.6661 | -0.0113 | no material gap at the selected epoch |
| optimizer=rmsprop | 0.6687 | 0.6673 | -0.0013 | no material gap at the selected epoch |


Conclusions are limited to a single development fold. Nothing here establishes that the network
eliminates overfitting, and the champion in this run is `logistic_regression`.
