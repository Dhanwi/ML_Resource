# Module 7: Pipeline and ColumnTransformer

[Previous: Scaling](../module-06-feature-scaling/README.md) | [Home](../README.md) | [Next: Leakage](../module-08-knn-leakage-workflow/README.md)

This is the most important practical section, where all the concepts come together. Doing preprocessing manually creates problems:

- You might forget to preprocess a column.
- You might apply different transformations to train and test data.
- You might leak information.
- Inference code might behave differently from training code.

Scikit-learn provides `Pipeline` and `ColumnTransformer`.

## 7.1 What is a Pipeline?

A Pipeline connects multiple processing steps into one object and manages their order.

```mermaid
flowchart TD
    A[Raw input data] --> B[Imputation: fill missing values]
    B --> C[Scaling: normalize numerical ranges]
    C --> D[Model: Logistic Regression]
    D --> E[Prediction]
```

## 7.2 What is ColumnTransformer?

Different columns need different preprocessing:

- `age` needs imputation and scaling.
- `fare` needs a log transformation and scaling.
- `sex` and `embarked` need categorical imputation and one-hot encoding.

ColumnTransformer applies different transformations to different columns.

## 7.3 The code

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    FunctionTransformer,
    StandardScaler
)
from sklearn.linear_model import LogisticRegression
from sklearn import set_config

set_config(display="diagram")
```

| Import | Purpose |
| --- | --- |
| `Pipeline` | Chains processing steps |
| `ColumnTransformer` | Applies different steps to different columns |
| `OneHotEncoder` | Encodes categories |
| `FunctionTransformer` | Wraps a Python function as a transformer |
| `LogisticRegression` | Classification model |
| `set_config` | Changes Scikit-learn display configuration |

`set_config(display="diagram")` shows estimators as visual diagrams in notebooks where supported.

### Step 1: Define column groups

```python
num_cols = ["age", "sibsp", "parch", "pclass"]
skewed_cols = ["fare"]
cat_cols = ["sex", "embarked"]
```

### Step 2: Numeric pipeline

```python
num_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])
```

Each step is a tuple `(step_name, transformer)`. This pipeline imputes with the median, then scales.

### Step 3: Skewed-feature pipeline

```python
skew_pipe = Pipeline([
    ("log", FunctionTransformer(
        np.log1p,
        feature_names_out="one-to-one"
    )),
    ("scale", StandardScaler())
])
```

It applies `np.log1p()` to fare, then scales. `FunctionTransformer` turns a normal function into a transformation step. `feature_names_out="one-to-one"` keeps the same number and names of features.

### Step 4: Categorical pipeline

```python
cat_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])
```

It fills missing categories with the most frequent one, then one-hot encodes.

### Step 5: Combine with ColumnTransformer

```python
preprocess = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("skew", skew_pipe, skewed_cols),
    ("cat", cat_pipe, cat_cols)
])
```

Each tuple is `(name, transformer, columns)`. For example, `("num", num_pipe, num_cols)` applies `num_pipe` to all columns in `num_cols`.

### How data is routed

```mermaid
flowchart TD
    I["Input DataFrame: age, sibsp, parch, pclass, fare, sex, embarked"]
    I --> N["Numeric: age, sibsp, parch, pclass"]
    I --> S["Skewed: fare"]
    I --> C["Categorical: sex, embarked"]
    N --> N1[Median imputation] --> N2[StandardScaler]
    S --> S1[log1p] --> S2[StandardScaler]
    C --> C1[Mode imputation] --> C2[One-hot encoding]
    N2 --> O[Combined transformed feature matrix]
    S2 --> O
    C2 --> O
```

## 7.4 Combine preprocessing and model

```python
clf = Pipeline([
    ("preprocess", preprocess),
    ("model", LogisticRegression(max_iter=1000))
])
```

`max_iter` sets the maximum number of optimization iterations. A larger value can help convergence; it doesn't automatically make the model more accurate.

## 7.5 Train the complete Pipeline

```python
clf.fit(X_train, y_train)
```

This single statement:

1. Learns numeric medians and scaling statistics.
2. Learns scaling statistics for fare after the log transformation.
3. Learns the most frequent categories and the one-hot categories.
4. Trains Logistic Regression on the processed data.

```python
print("Train accuracy:", round(clf.score(X_train, y_train), 3))
print("Test accuracy:", round(clf.score(X_test, y_test), 3))
```

`.score()` takes the original columns, applies the fitted preprocessing, passes the result to the model and calculates accuracy. You do not preprocess test data manually.

## 7.6 Inspect the final features

```python
names = clf.named_steps["preprocess"].get_feature_names_out()

print("\nFinal model features:", list(names))
```

- `clf.named_steps` accesses Pipeline steps by name.
- `clf.named_steps["preprocess"]` gets the ColumnTransformer.
- `.get_feature_names_out()` returns feature names after preprocessing.

One-hot encoding creates new columns, so `sex` and `embarked` may become:

```text
cat__sex_male
cat__embarked_Q
cat__embarked_S
```

Exact names and ordering depend on the data and encoder configuration.
