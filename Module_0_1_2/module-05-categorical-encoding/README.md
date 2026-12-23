# Module 5: Encoding Categorical Variables

[Previous: Skewness](../module-04-skewness-transformation/README.md) | [Home](../README.md) | [Next: Scaling](../module-06-feature-scaling/README.md)

## 5.1 Why do we need encoding?

Most traditional ML algorithms expect numerical input, but real datasets contain text.

| Name | City | Education |
| --- | --- | --- |
| A | Delhi | Bachelor |
| B | Mumbai | Master |
| C | Delhi | PhD |

A model cannot calculate distances or coefficients from the text `"Delhi"` or `"Master"`. Converting categories to numbers is called **encoding**.

## 5.2 Label / Ordinal encoding

Sizes have a natural order:

```math
S < M < L
```

| Size | Encoded |
| --- | --- |
| S | 0 |
| M | 1 |
| L | 2 |

```python
from sklearn.preprocessing import OrdinalEncoder

sizes = pd.DataFrame({"size": ["S", "L", "M", "S", "L"]})

enc = OrdinalEncoder(categories=[["S", "M", "L"]])

sizes["size_encoded"] = enc.fit_transform(
    sizes[["size"]]
).astype(int)

print(sizes)
```

- `categories=[["S", "M", "L"]]` states the exact order, preserving the real meaning instead of an arbitrary order.
- `sizes["size"]` returns a Series; `sizes[["size"]]` returns a DataFrame. Scikit-learn expects 2D features.
- `enc.fit_transform(...)` learns the mapping and transforms.
- `.astype(int)` converts to integers.

**Don't confuse the two:** `OrdinalEncoder` is for ordered input features. `LabelEncoder` is for target labels (`y`).

## 5.3 One-hot encoding

Colours have no meaningful order. Encoding Red = 0, Green = 1, Blue = 2 suggests Blue is greater than Red, a false relationship. One-hot encoding gives each category its own binary column.

| Color | Red | Green | Blue |
| --- | --- | --- | --- |
| Red | 1 | 0 | 0 |
| Green | 0 | 1 | 0 |
| Blue | 0 | 0 | 1 |
| Red | 1 | 0 | 0 |

```python
pd.get_dummies(
    X_train["embarked"],
    prefix="emb",
    drop_first=True
).head()
```

- `X_train["embarked"]`: the categorical column.
- `prefix="emb"`: adds `emb_` to column names.
- `drop_first=True`: removes the first category's column.
- `.head()`: shows the first five rows.

## 5.4 The dummy variable trap

With Red, Green and Blue, if Red = 0 and Green = 0 then Blue must be 1. For some linear models, keeping all three creates perfect multicollinearity, because one column can be derived from the others.

The solution is to use $n-1$ dummy columns for $n$ categories.

```python
colors = pd.Series(["Red", "Green", "Blue", "Red"])
pd.get_dummies(colors, drop_first=True)
```

Scikit-learn equivalent:

```python
from sklearn.preprocessing import OneHotEncoder

OneHotEncoder(drop="first")
```

Further reading: [The overlooked problem with one-hot encoding](https://blog.dailydoseofds.com/p/the-most-overlooked-problem-with)

## 5.5 OneHotEncoder in your pipeline

```python
from sklearn.preprocessing import OneHotEncoder

OneHotEncoder(drop="first", handle_unknown="ignore")
```

**`drop="first"`** drops the first category to reduce perfect multicollinearity in linear-model settings.

**`handle_unknown="ignore"`**: if training data has Delhi, Mumbai and Pune, and production data contains Chennai, transforming could fail. This setting represents the unknown category with zeros.

> With `drop="first"`, the dropped category is also all zeros, so an unknown category looks identical to it.

| Feature | Starting point |
| --- | --- |
| City | One-hot |
| Colour | One-hot |
| Education level with defined order | Ordinal |
| Size: S, M, L | Ordinal |
| Target labels | Label encoding is often suitable |
| Very high-cardinality feature | Consider frequency or target encoding |
