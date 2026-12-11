# Diabetes Mellitus Classification with MLPs

A binary classifier that predicts a diabetes diagnosis from tabular clinical and
lifestyle data. The project is a comparison of three multilayer perceptron
architectures under two feature scalings and two optimisers, with a full
classification report for each run.

## Data

100,000 patient records and 31 columns, one of them the diagnosis:
demographics (age, gender, ethnicity, education, income, employment), lifestyle
(smoking, alcohol, physical activity, diet score, sleep, screen time), history
(family diabetes, hypertension, cardiovascular), and clinical measurements
(BMI, waist-to-hip ratio, blood pressure, heart rate, cholesterol panel, fasting
and postprandial glucose, insulin, HbA1c, risk score).

The CSV is not in this repository. Set `DataSet` in the first cell to your local
copy of `diabetes_dataset.csv`.

## Pipeline

1. A 5-fold stratified split is recorded in a `Fold` column, for reproducibility.
2. Clinical columns that cannot legitimately be zero (`glucose_fasting`,
   `glucose_postprandial`, `insulin_level`, `bmi`, `systolic_bp`,
   `diastolic_bp`) are treated as missing where they are zero or negative, then
   filled with the median of their own class, so imputation does not leak the
   label across classes.
3. Categorical columns are one-hot encoded (`drop_first`), which brings the
   table to 44 columns.
4. The target and `diabetes_stage` are dropped, leaving 41 features.
5. An 80/20 stratified split gives 80,000 training and 20,000 test rows.
6. Both a MinMax and a standard scaling are fitted on the training half only.

## Models

| Experiment | Architecture | Scaling | Optimiser |
|---|---|---|---|
| Shallow | 32 ReLU, sigmoid output | MinMax | Adam, 1e-3 |
| Deep | 128 + BatchNorm + Dropout 0.3, 64 + BatchNorm + Dropout 0.2, 32, sigmoid | Standard | Adam, 1e-3 |
| Wide | 256 + Dropout 0.4, 128 + Dropout 0.3, sigmoid | Standard | SGD, 0.01, momentum 0.9 |

All three use binary cross-entropy, 50 epochs and a batch size of 32.

## Results

| Experiment | Train acc | Test acc | Train loss | Test loss |
|---|---|---|---|---|
| Deep MLP (standard, Adam) | 91.61% | **91.56%** | 0.217 | 0.226 |
| Wide MLP (standard, SGD) | 91.66% | 91.44% | 0.213 | 0.227 |
| Shallow MLP (MinMax, Adam) | 91.09% | 90.86% | 0.227 | 0.236 |

Classification report for the deep model on the 20,000 test rows:

```
              precision  recall  f1-score  support
No diabetes        0.83    0.99      0.90     8000
Diabetes           0.99    0.86      0.92    12000
accuracy                              0.92    20000
```

Confusion matrix: 7,939 true negatives, 61 false positives, 1,627 false
negatives, 10,373 true positives.

The deep model is the most conservative of the three: it almost never calls a
healthy patient diabetic (61 false positives against 228 for the shallow model),
at the cost of missing about 14% of the positive cases. For a screening task that
trade-off is usually the right one, but it is a choice, not a free win.

## Running it

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn
jupyter notebook DiabetesMellitus.ipynb
```

The notebook runs top to bottom in a few minutes on CPU.

## Notes and next steps

- The numbers come from one stratified split. The 5-fold column is built but the
  models are not cross-validated, so expect a few tenths of a point of movement.
- `diabetes_risk_score` is kept as a feature and is very likely derived from the
  same measurements as the label, which would make the task easier than a real
  screening problem. Re-running without it is the honest next experiment.
- Class balance is 60/40, so accuracy alone is not the whole story; the recall
  and precision per class above are the numbers to read.
