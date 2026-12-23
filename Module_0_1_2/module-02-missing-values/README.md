# Module 2: Missing Values

[Home](../README.md) | [Next: Outliers](../module-03-outliers/README.md)

## 2.1 First, understand the dataset

| Column | Meaning | Type |
| --- | --- | --- |
| `survived` | Whether passenger survived (0/1) | Target |
| `pclass` | Ticket class (1, 2, 3) | Numeric / ordinal |
| `sex` | Passenger's sex | Categorical |
| `age` | Passenger's age | Numeric |
| `sibsp` | Siblings/spouses aboard | Numeric |
| `parch` | Parents/children aboard | Numeric |
| `fare` | Ticket fare | Numeric |
| `embarked` | Port of embarkation | Categorical |
| `deck` | Cabin deck | Categorical |

> **Correction:** The original notebook uses `pwrch`, but the actual Seaborn Titanic column is `parch`.

```python
data = df[
    ["survived", "pclass", "sex", "age", "sibsp",
     "parch", "fare", "embarked", "deck"]
].copy()
```

### Separate features and target

```python
X = data.drop(columns="survived")
y = data["survived"]
```

- `X` contains the information given to the model.
- `y` contains the answer the model must learn to predict.

For example, the model receives a passenger's age, sex, ticket class and fare, and learns to predict whether that passenger survived.

### Split the dataset

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

- `X`, `y`: Features and target.
- `test_size=0.2`: 20% of data is reserved for testing.
- `random_state=42`: Makes the split reproducible.
- `stratify=y`: Maintains approximately the same target-class proportions in both sets.

We now have 80% training data and 20% testing data.

> **Important:** Split the dataset before learning preprocessing statistics. Otherwise, information from the test dataset can influence preprocessing (see data leakage in Module 8).

## 2.2 What are missing values?

| Passenger | Age | Fare | Sex |
| --- | --- | --- | --- |
| A | 25 | 20 | Male |
| B | 30 | 35 | Female |
| C | NaN | 50 | Male |
| D | 40 | NaN | Female |
| E | NaN | 15 | Male |

Passengers C and E have no age recorded, and passenger D has no fare recorded. `NaN` means Not a Number. In Pandas, it commonly represents missing data.

### Why do values go missing?

**1. MCAR (Missing Completely At Random):** Missingness has no relationship with other observed or unobserved variables. Example: a system randomly fails to save some passenger ages because of a temporary technical issue.

**2. MAR (Missing At Random):** Missingness depends on another observed variable. Example: younger passengers are more likely to have their age missing than older passengers, where that characteristic is recorded.

**3. MNAR (Missing Not At Random):** Missingness depends on the actual value that is missing. Example: people with very high incomes intentionally choose not to disclose their income.

| Type | Meaning |
| --- | --- |
| MCAR | Missing because of an unrelated random event |
| MAR | Missingness depends on another observed variable |
| MNAR | Missingness depends on the missing value itself |

The reason for missingness can affect which preprocessing strategy is appropriate.

## 2.3 How do we identify missing values?

```python
missing = X_train.isnull().sum().to_frame("missing_count")

missing["missing_%"] = (
    missing["missing_count"] / len(X_train) * 100
).round(1)

print(missing.sort_values("missing_%", ascending=False))
```

- `X_train.isnull()` checks every cell and returns `True` if the value is missing, `False` if present.
- `.sum()` counts the missing values in each column. It works because Python treats `True` as `1` and `False` as `0`.
- `.to_frame("missing_count")` converts the Series into a DataFrame with that column name.
- The `missing_%` line calculates the percentage of missing values.
- `.sort_values("missing_%", ascending=False)` sorts from the highest percentage to the lowest.

For example, with 700 training rows and 140 missing ages:

```math
\text{Missing percentage} = \frac{140}{700}\times100 = 20\%
```

## 2.4 Understanding the missing-value heatmap

```python
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 3))

sns.heatmap(
    X_train.isnull(),
    cbar=False,
    yticklabels=False,
    cmap="viridis"
)

plt.title("Missing-value map (yellow = missing)")
plt.show()
```

- X-axis: dataset columns.
- Y-axis: individual passenger rows.
- Each cell: whether a value is present or missing.
- Yellow/light cells: missing values. Purple/dark cells: present values.

| Argument | Meaning |
| --- | --- |
| `X_train.isnull()` | Creates the missing-value matrix |
| `cbar=False` | Hides the colour scale bar |
| `yticklabels=False` | Hides row labels |
| `cmap="viridis"` | Selects the colour palette |

**Why is this graph useful?** A yellow vertical band in `age` means many passengers have missing ages. A few scattered yellow cells mean missingness is less concentrated. If several columns are missing together in the same rows, that might indicate a pattern worth investigating.

Further reading: [Advanced Seaborn heatmap techniques](https://medium.com/%40grinberg42/beyond-correlations-hands-on-guide-to-advanced-seaborn-heatmap-techniques-0955f84392a4)

## 2.5 How do we handle missing values?

| Strategy | Example | When to use |
| --- | --- | --- |
| Drop rows | `dropna()` | Very few rows are missing |
| Drop columns | `drop(columns=...)` | A column is mostly empty |
| Mean imputation | Replace with average | Symmetric numeric data |
| Median imputation | Replace with middle value | Skewed data or outliers |
| Mode imputation | Replace with most frequent category | Categorical data |
| KNN imputation | Use similar rows | Relationships between observations are useful |
| Missing indicator | Add a flag column | Missingness itself may carry information |

### A. Drop rows

```python
df_clean = df.dropna()
```

Removes every row with at least one missing value. You might lose too much data: if 30% of rows have a missing value, dropping them significantly reduces your training data.

### B. Drop columns

```python
X_train = X_train.drop(columns="deck")
X_test = X_test.drop(columns="deck")
```

Approximately 77% of `deck` values are missing, and a mostly empty feature may not be useful, depending on the problem. Drop the same column from both sets, or their feature structures become inconsistent.

### C. Mean imputation

```python
ages = [20, 25, 30, 35, None]
```

```math
\text{Mean}=\frac{20+25+30+35}{4}=27.5
```

The missing value becomes 27.5.

```python
age_filled = X_train["age"].fillna(
    X_train["age"].mean()
)
```

`fillna()` replaces missing values. Use the mean when numeric data is reasonably symmetric without strong outliers.

```python
values = [20, 25, 30, 35, 1000]
```

Here, `1000` significantly increases the average, even though most values are between 20 and 35.

### D. Median imputation

The median is the middle value after sorting. For `[20, 25, 30, 35, 1000]`, the median is 30.

```python
age_filled = X_train["age"].fillna(
    X_train["age"].median()
)
```

The median is more resistant to extreme values than the mean. The notebook uses the median for age, a reasonable choice because age may not be symmetric.

### E. Mode imputation

The mode is the most frequent value. In `["S", "S", "C", "S", "Q", None]`, the mode is `S`.

```python
X_train["embarked"] = X_train["embarked"].fillna(
    X_train["embarked"].mode()[0]
)
```

`.mode()` returns a Series because several values can tie. `[0]` selects the first.

## 2.6 What is SimpleImputer?

Instead of manually using `fillna()`, Scikit-learn provides an imputer.

```python
from sklearn.impute import SimpleImputer

age_train = X_train[["age"]]

imputer = SimpleImputer(strategy="median")

age_train_filled = imputer.fit_transform(age_train)
```

| Method | What it does |
| --- | --- |
| `fit()` | Learns the median |
| `transform()` | Replaces missing values using the learned median |
| `fit_transform()` | Learns and transforms in one operation |

```python
imputer.fit(X_train[["age"]])

X_train_age = imputer.transform(X_train[["age"]])
X_test_age = imputer.transform(X_test[["age"]])
```

We do not calculate a new median from the test data. We reuse the training median. This is a central ML engineering principle.

## 2.7 KNN imputation

Instead of the overall median, KNN (K-Nearest Neighbours) imputation estimates a missing age from similar passengers. For a passenger with class 1, no siblings/spouses, no parents/children, fare 80 and a missing age, it looks for passengers with similar known values and uses their ages.

```python
from sklearn.impute import KNNImputer

num_for_knn = ["pclass", "age", "sibsp", "parch", "fare"]

knn_imp = KNNImputer(n_neighbors=5)

knn_filled = pd.DataFrame(
    knn_imp.fit_transform(X_train[num_for_knn]),
    columns=num_for_knn,
    index=X_train.index
)

print(
    "Missing before:",
    X_train["age"].isnull().sum(),
    "-> after KNN imputer:",
    knn_filled["age"].isnull().sum()
)
```

1. **Select numerical columns:** distances are calculated using these features.
2. **Create the imputer:** `n_neighbors=5` uses the five nearest available rows.
3. **Learn and transform:** distances are computed from available features, and missing values are estimated from neighbouring rows.
4. **Convert back to DataFrame:** `fit_transform()` returns a NumPy array, so this restores column names and row indexes.

> **Practical point:** KNN imputation is distance-based. A feature measured from 0–500 can dominate one measured from 0–5. Scaling before KNN imputation is often important, and a production pipeline needs careful design so missing values are handled correctly.

| Method | Advantage | Limitation |
| --- | --- | --- |
| Mean | Simple and fast | Sensitive to outliers |
| Median | Robust to outliers | Can reduce variance |
| KNN | Uses relationships between observations | More expensive and scale-sensitive |

## 2.8 Understand the imputation KDE graph

```python
age_orig = X_train["age"]

age_mean = age_orig.fillna(age_orig.mean())
age_median = age_orig.fillna(age_orig.median())

print("mean:", round(age_orig.mean(), 2),
      "| median:", age_orig.median())

print("std -> original:", round(age_orig.std(), 2),
      "| mean-filled:", round(age_mean.std(), 2),
      "| median-filled:", round(age_median.std(), 2))

plt.figure(figsize=(9, 4))

sns.kdeplot(age_orig.dropna(), label="original (non-missing)", lw=2)
sns.kdeplot(age_mean, label="mean-imputed", lw=2)
sns.kdeplot(age_median, label="median-imputed", lw=2)

plt.legend()
plt.title("Age distribution before and after imputation")
plt.show()
```

KDE (Kernel Density Estimation) creates a smooth estimate of how values are distributed. A histogram uses bars; a KDE uses a smooth curve.

- **Original:** only passengers whose ages were available.
- **Mean-imputed:** missing ages replaced with the mean.
- **Median-imputed:** missing ages replaced with the median.

**Why does imputation create a spike?** If the median age is 28 and 100 ages are missing, all 100 passengers receive 28. That concentration changes the distribution.

**Standard deviation** measures how spread out values are around their mean:

```math
\sigma = \sqrt{\frac{\sum(x_i-\mu)^2}{N}}
```

Higher means more spread out; lower means more concentrated. Replacing many unknown values with one constant can shrink the spread.

> **Interview takeaway:** Simple mean/median imputation can reduce variance and distort relationships between features.

Further reading: [Filling missing values with mean and median](https://tahera-firdose.medium.com/filling-missing-values-with-mean-and-median-76635d55c1bc)
