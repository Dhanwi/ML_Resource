# Module 6: Feature Scaling

[Previous: Encoding](../module-05-categorical-encoding/README.md) | [Home](../README.md) | [Next: Pipelines](../module-07-pipeline-columntransformer/README.md)

## 6.1 Why do we need scaling?

| Person | Age | Annual income |
| --- | --- | --- |
| A | 20 | 300000 |
| B | 30 | 500000 |
| C | 40 | 700000 |

Age spans 20–40 while income spans 300,000–700,000. Distance-based algorithms may give income far more influence, even if age is equally important. Scaling brings features onto comparable scales.

## 6.2 Three scaling methods

### A. StandardScaler (standardization)

```math
z=\frac{x-\mu}{\sigma}
```

The training data ends up with approximately mean 0 and standard deviation 1.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaled_data = scaler.fit_transform(X_train[["age"]])
```

With age 30, mean 40 and standard deviation 10:

```math
z=\frac{30-40}{10}=-1
```

The passenger is one standard deviation below the average age.

> StandardScaler does not guarantee values between 0 and 1.

### B. MinMaxScaler (normalization)

```math
x'=\frac{x-x_{\min}}{x_{\max}-x_{\min}}
```

Scales to a range, by default 0 to 1.

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(X_train[["age"]])
```

With minimum 20, maximum 80 and value 50:

```math
x'=\frac{50-20}{80-20}=0.5
```

**Limitation:** sensitive to outliers. An extreme value stretches the range and squeezes most observations into a small interval.

### C. RobustScaler

```math
x'=\frac{x-\text{median}}{IQR}
```

Uses the median instead of the mean and the IQR instead of the standard deviation, so it resists extreme values.

```python
from sklearn.preprocessing import RobustScaler

scaler = RobustScaler()
scaled_data = scaler.fit_transform(X_train[["fare"]])
```

## 6.3 Compare all three

| Scaler | Centre | Scale | Outlier sensitivity |
| --- | --- | --- | --- |
| StandardScaler | Mean | Standard deviation | Sensitive |
| MinMaxScaler | Minimum | Range (max − min) | Very sensitive |
| RobustScaler | Median | IQR | More robust |

## 6.4 The scaling graph

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler

cols = ["age", "fare"]

tmp = X_train[cols].fillna(X_train[cols].median())

std_scaled = pd.DataFrame(
    StandardScaler().fit_transform(tmp), columns=cols
)

mm_scaled = pd.DataFrame(
    MinMaxScaler().fit_transform(tmp), columns=cols
)
```

- `tmp` selects age and fare and fills missing values with each column's median, so the data is complete before scaling.
- `StandardScaler` learns the mean and standard deviation, then transforms.
- `MinMaxScaler` learns the minimum and maximum, then transforms.

```python
fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))

sns.boxplot(data=tmp, ax=ax[0])
ax[0].set_title("Original (fare dominates)")

sns.boxplot(data=std_scaled, ax=ax[1])
ax[1].set_title("StandardScaler")

sns.boxplot(data=mm_scaled, ax=ax[2])
ax[2].set_title("MinMaxScaler")

plt.tight_layout()
plt.show()
```

- **Original:** age and fare have very different scales.
- **StandardScaler:** both are centred and expressed in standard-deviation units.
- **MinMaxScaler:** both are mapped to 0–1 on the training data.

Further reading: [StandardScaler vs MinMaxScaler](https://pub.towardsai.net/data-scaling-101-standardscaler-vs-minmaxscaler-e8f78d77283f)

## 6.5 Which algorithms need scaling?

| Usually benefits from scaling | Usually doesn't require it |
| --- | --- |
| KNN | Decision Tree |
| K-Means | Random Forest |
| SVM | XGBoost |
| PCA | Other tree-based boosting models |
| Logistic Regression with regularization | |
| Linear Regression with regularization | |
| Neural Networks | |

- KNN and K-Means use distance.
- SVM uses distances and margins.
- PCA is sensitive to feature variance.
- Trees split on thresholds, so numerical scale is generally not a problem.

> **Interview tip:** Scaling depends on the algorithm and the features. Don't apply it blindly.
