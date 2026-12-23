# Module 8: KNN Scaling Experiment, Data Leakage and Complete ML Workflow

[Previous: Pipelines](../module-07-pipeline-columntransformer/README.md) | [Home](../README.md)

## 8.1 Does scaling matter for KNN?

This experiment uses the imports and column lists from Module 7.

```python
from sklearn.neighbors import KNeighborsClassifier

def build(scale):
    s = [("scale", StandardScaler())] if scale else []

    n = Pipeline([
        ("impute", SimpleImputer(strategy="median"))
    ] + s)

    f = Pipeline([
        ("log", FunctionTransformer(
            np.log1p,
            feature_names_out="one-to-one"
        ))
    ] + s)

    c = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        ))
    ])

    pre = ColumnTransformer([
        ("num", n, num_cols),
        ("skew", f, skewed_cols),
        ("cat", c, cat_cols)
    ])

    return Pipeline([
        ("pre", pre),
        ("knn", KNeighborsClassifier(n_neighbors=7))
    ])
```

The conditional expression `s = [("scale", StandardScaler())] if scale else []` is equivalent to:

```python
if scale:
    s = [("scale", StandardScaler())]
else:
    s = []
```

List concatenation (`+ s`) adds the optional scaling step, so the numeric pipeline is `Impute → Scale` when `scale=True` and just `Impute` when `False`. The skewed pipeline works the same way. The function returns preprocessing followed by KNN.

### Run the experiment

```python
for flag in (False, True):
    m = build(flag).fit(X_train, y_train)

    print(
        f"KNN with scaling={flag!s:5} "
        f"-> test accuracy: {m.score(X_test, y_test):.3f}"
    )
```

The loop runs twice (`flag = False`, then `True`): it builds the model, trains it and evaluates it on the test set.

> Don't assume scaling always increases accuracy. The experiment measures whether it helps on this dataset with this model.

## 8.2 What is data leakage?

Data leakage occurs when information that should not be available during training influences training. It's a common interview question and a real production problem.

It is like giving a student the exam questions and answers before they study: a perfect score doesn't represent their ability.

## 8.3 Incorrect scaling

```python
# WRONG
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X[num_cols])

X_train_bad, X_test_bad = train_test_split(X_scaled)
```

The scaler calculated its mean and standard deviation from the whole dataset, including test data. The model hasn't seen test labels, but preprocessing has used test features.

## 8.4 Correct approach

Split first:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

Then:

```python
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train[num_cols])
X_test_scaled = scaler.transform(X_test[num_cols])
```

- `fit_transform(X_train)` learns the statistics from training data and transforms it.
- `transform(X_test)` reuses those statistics and learns nothing from test data.

```mermaid
flowchart TD
    D[Complete dataset] --> TR["Training data (80%)"]
    D --> TE["Testing data (20%)"]
    TR --> F["fit_transform(): learn statistics and transform"]
    TE --> T["transform(): reuse learned statistics"]
    F -. learned statistics .-> T
```

## 8.5 How does Pipeline prevent leakage?

`clf.fit(X_train, y_train)` fits preprocessing using `X_train` only. `clf.score(X_test, y_test)` applies the learned transformations without refitting the imputer, scaler or encoder.

## 8.6 Code corrections and practical notes

| Detail | What to know |
| --- | --- |
| `pwrch` | Correct Titanic column is `parch` |
| `deck` removal | Apply the same removal to train and test |
| KNN imputation | Distance-based; scaling and feature selection matter |
| `PowerTransformer.fit_transform()` | Fit using training data only |
| Scaling demonstration | Illustration only; the complete Pipeline is safer |
| `fare` log transformation | Ensure values are valid for `np.log1p()` |
| `max_iter=1000` | More optimization iterations, not guaranteed accuracy |

The Module 7 pipeline log-transforms `fare` without imputing it. That works only if `fare` has no missing values; for a general dataset, add an imputation step before the log.

`build()` scales numeric and skewed features but not one-hot columns. That is a valid design choice, though its effect should be evaluated rather than assumed.
