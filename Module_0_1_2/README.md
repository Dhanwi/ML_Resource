# Part 2: Data Preprocessing, Complete Deep Dive

In Part 1, you learned how to load data, explore it, visualize it, split it into training and testing sets, and train a basic ML model. In Part 2, we learn how to prepare raw data before giving it to a machine learning model.

We use the Titanic dataset throughout. The objective is to predict whether a passenger survived.

## Modules

| Module | Topic |
| --- | --- |
| 2 | [Missing Values](module-02-missing-values/README.md) |
| 3 | [Outliers](module-03-outliers/README.md) |
| 4 | [Skewness and Feature Transformation](module-04-skewness-transformation/README.md) |
| 5 | [Encoding Categorical Variables](module-05-categorical-encoding/README.md) |
| 6 | [Feature Scaling](module-06-feature-scaling/README.md) |
| 7 | [Pipeline and ColumnTransformer](module-07-pipeline-columntransformer/README.md) |
| 8 | [KNN Scaling Experiment, Data Leakage and Complete ML Workflow](module-08-knn-leakage-workflow/README.md) |

## Setup

Run this before the examples in any module. Run the modules in order, because later code reuses earlier variables.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

df = sns.load_dataset("titanic")
```

## Revision reference

| Topic | Key concept | Scikit-learn / Pandas |
| --- | --- | --- |
| Missing values | Replace or remove missing data | `SimpleImputer`, `KNNImputer` |
| Mean imputation | Replace with average | `strategy="mean"` |
| Median imputation | Replace with middle value | `strategy="median"` |
| Mode imputation | Replace with most frequent value | `strategy="most_frequent"` |
| Outlier detection | Identify unusual values | Z-score, IQR |
| Outlier treatment | Limit or transform extreme values | `.clip()` |
| Skewness | Measure distribution asymmetry | `.skew()` |
| Log transformation | Compress large values | `np.log1p()` |
| Power transformation | Make distribution more symmetric | `PowerTransformer` |
| Ordinal encoding | Preserve category order | `OrdinalEncoder` |
| One-hot encoding | Separate unordered categories | `OneHotEncoder` |
| Standardization | Mean 0, standard deviation 1 | `StandardScaler` |
| Normalization | Scale to 0–1 | `MinMaxScaler` |
| Robust scaling | Use median and IQR | `RobustScaler` |
| Pipeline | Chain preprocessing and model | `Pipeline` |
| ColumnTransformer | Different processing for different columns | `ColumnTransformer` |
| Leakage prevention | Fit preprocessing on training data only | Pipeline + correct splitting |

## Knowledge check

**1. A numeric feature is highly skewed and has several extreme values. Which simple imputation strategy is a good starting point?**
A) Mean  B) Median  C) Mode  D) Drop the entire dataset
<details><summary>Answer</summary>B) Median</details>

**2. What does IQR stand for?**
A) Internal Quality Range  B) Interquartile Range  C) Input Quantile Ratio  D) Indexed Query Range
<details><summary>Answer</summary>B) Interquartile Range</details>

**3. Which transformation can handle positive, zero and negative values?**
A) Log  B) Box-Cox  C) Yeo-Johnson  D) Square root
<details><summary>Answer</summary>C) Yeo-Johnson</details>

**4. A city column contains Delhi, Mumbai and Pune. Which encoding is a sensible starting point?**
A) Ordinal encoding  B) One-hot encoding  C) StandardScaler  D) KNN imputation
<details><summary>Answer</summary>B) One-hot encoding</details>

**5. Which scaling method uses the median and IQR?**
A) StandardScaler  B) MinMaxScaler  C) RobustScaler  D) OrdinalEncoder
<details><summary>Answer</summary>C) RobustScaler</details>

**6. Why call `fit_transform` on training data but only `transform` on test data?**
A) To make the test set smaller  B) To prevent test-set information leaking into preprocessing  C) To increase the number of features  D) To remove all outliers
<details><summary>Answer</summary>B) To prevent leakage</details>

**7. What is the primary purpose of ColumnTransformer?**
A) Train multiple models  B) Apply different preprocessing to different columns  C) Split train and test data  D) Calculate accuracy
<details><summary>Answer</summary>B) Apply different preprocessing to different columns</details>

**8. Which algorithm is sensitive to feature scale because it uses distances?**
A) Decision Tree  B) Random Forest  C) KNN  D) XGBoost
<details><summary>Answer</summary>C) KNN</details>

## Learning path

| Stage | Topic | Status |
| --- | --- | --- |
| 0 | Python toolkit: NumPy, Pandas, Matplotlib, Seaborn | Covered |
| 1 | ML foundations: features, targets, supervised learning, train/test split, KNN | Covered |
| 2 | Data preprocessing: missing values, outliers, encoding, scaling, pipelines, leakage | Covered |
| 3 | Linear Regression and Gradient Descent | Next |

Before moving on, run the preprocessing notebook and experiment with the imputation strategy, outlier treatment, scaling method, encoding strategy and model. Understand how the input data changes at each stage.

These ideas (clean inputs, consistent transformations, train/test separation, reproducible pipelines) also matter when building evaluation datasets and reliable AI systems.
