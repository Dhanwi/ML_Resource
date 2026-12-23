# Module 4: Skewness and Feature Transformation

[Previous: Outliers](../module-03-outliers/README.md) | [Home](../README.md) | [Next: Encoding](../module-05-categorical-encoding/README.md)

## 4.1 What is skewness?

Skewness measures how asymmetric a distribution is.

1. **Symmetric:** skewness is approximately 0; both sides are roughly balanced.
2. **Right-skewed (positive):** the long tail extends toward larger values. Examples: income, house prices, transaction amounts.
3. **Left-skewed (negative):** the long tail extends toward smaller values. Example: test scores clustered near the maximum.

## 4.2 Why should we care?

```python
prices = [20, 22, 24, 25, 28, 30, 35, 500]
```

One very large value stretches the distribution. This can affect:

- Linear Regression, through extreme feature values.
- KNN, because extreme magnitudes affect neighbourhoods.
- Logistic Regression, through feature distributions and extreme values.

Transforming a feature does not automatically make a model accurate, and normality is not a universal requirement for ML. Tree-based models generally do not need skewness correction.

## 4.3 Log transformation

```python
fare = X_train["fare"]
fare_log = np.log1p(fare)
```

`np.log1p()` calculates:

```math
\log(1+x)
```

`log(0)` is undefined, but $\log(1+0)=0$, so `log1p()` works with zeros.

```python
values = np.array([0, 1, 10, 100, 1000])
print(np.log1p(values))
```

Larger values are compressed more strongly, so the gap between 100 and 1000 becomes much smaller. Large values are compressed, not deleted.

> `np.log1p()` needs values greater than -1 (exactly -1 gives negative infinity). It is most commonly used for nonnegative data.

## 4.4 Square-root transformation

```math
x'=\sqrt{x}
```

```python
values = np.array([0, 1, 4, 9, 16, 100])
transformed = np.sqrt(values)
```

Usually less aggressive than a logarithm. Requires nonnegative values.

## 4.5 Box-Cox transformation

A power transformation that estimates a suitable parameter, lambda ($\lambda$), so you don't choose the power manually.

**Limitation:** values must be strictly positive.

## 4.6 Yeo-Johnson transformation

Similar to Box-Cox, but handles positive, zero and negative values.

```python
from sklearn.preprocessing import PowerTransformer

pt = PowerTransformer(method="yeo-johnson")

fare_yj = pt.fit_transform(fare.to_frame()).ravel()
```

- **`to_frame()`:** `fare` is a Series, but transformers expect 2D input of shape `(n_samples, 1)`.
- **`fit_transform()`:** `fit()` learns the parameter and `transform()` applies it; this does both.
- **`.ravel()`:** converts the 2D output back to 1D.

## 4.7 Compare the three distributions

```python
fare_log = np.log1p(fare)

pt = PowerTransformer(method="yeo-johnson")
fare_yj = pt.fit_transform(fare.to_frame()).ravel()

print(
    "Skewness -> original:", round(fare.skew(), 2),
    "| log1p:", round(fare_log.skew(), 2),
    "| Yeo-Johnson:", round(pd.Series(fare_yj).skew(), 2)
)
```

```python
fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))

sns.histplot(fare, bins=40, ax=ax[0])
ax[0].set_title("Original")

sns.histplot(fare_log, bins=40, ax=ax[1])
ax[1].set_title("log1p")

sns.histplot(fare_yj, bins=40, ax=ax[2])
ax[2].set_title("Yeo-Johnson")

plt.tight_layout()
plt.show()
```

| Graph | What to observe |
| --- | --- |
| Original | Long right tail |
| `log1p` | Large values compressed |
| Yeo-Johnson | Distribution may become more symmetric |

`fare.skew()` is positive for right skew, negative for left skew and near zero for approximately symmetric data.

> **Production note:** `fit_transform()` on training data is for this demonstration. In a model workflow, fit on training data only and reuse it for test and future data. Module 7 does this for the log transformation.
