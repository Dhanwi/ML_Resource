# Module 3: Outliers

[Previous: Missing Values](../module-02-missing-values/README.md) | [Home](../README.md) | [Next: Skewness](../module-04-skewness-transformation/README.md)

## 3.1 What is an outlier?

An outlier is an observation unusually far from the other observations.

```python
prices = [20, 22, 25, 28, 30, 32, 35, 500]
```

Most houses cost 20 to 35 units, but one costs 500. It might be a data-entry error or a genuine luxury property.

**Never assume that every outlier is wrong.** In fraud detection, fraudulent transactions may be the unusual values, and removing them could destroy the information the model needs.

## 3.2 Why do outliers matter?

| Algorithm | Why outliers matter |
| --- | --- |
| Linear Regression | Extreme values can influence fitted coefficients |
| Logistic Regression | Extreme features can influence the decision boundary |
| KNN | Changes distances between observations |
| K-Means | Can pull cluster centres toward extreme observations |
| Decision Tree | Usually less sensitive to feature scale and extreme magnitudes |
| Random Forest | Usually more robust than linear/distance-based approaches |

## 3.3 Method 1: Visual detection

```python
fare = X_train["fare"]

fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))

sns.boxplot(x=fare, ax=ax[0])
ax[0].set_title("Boxplot of fare")

sns.histplot(fare, bins=40, ax=ax[1])
ax[1].set_title("Histogram of fare (long right tail)")

plt.show()
```

### Boxplot

- Middle line: median.
- Box bottom: first quartile (Q1).
- Box top: third quartile (Q3).
- Box height: interquartile range.
- Points beyond whiskers: potential outliers.

(With `x=fare` the boxplot is horizontal, so Q1 and Q3 are the left and right edges.)

### Histogram

Shows how frequently different fare values occur. Most Titanic passengers paid relatively low fares and a few paid much more, producing a long right tail.

## 3.4 Method 2: Z-score

The Z-score tells how many standard deviations a value is from the mean.

```math
z=\frac{x-\mu}{\sigma}
```

Where $x$ is the individual value, $\mu$ the mean and $\sigma$ the standard deviation.

With mean 50, standard deviation 10 and value 90:

```math
z=\frac{90-50}{10}=4
```

The value is four standard deviations above the mean.

```python
fare = X_train["fare"]

z = (fare - fare.mean()) / fare.std()

z_out = (z.abs() > 3).sum()
```

- `fare.mean()` calculates the average fare.
- `fare.std()` calculates the standard deviation.
- `z` holds every passenger's Z-score.
- `z.abs()` makes negative scores positive, because values far below or far above the mean can both be outliers.
- `z.abs() > 3` marks values more than three standard deviations away.
- `.sum()` counts them.

> The `|z| > 3` rule is a common heuristic, not a universal definition. It works best for approximately normal data.

## 3.5 Method 3: IQR method

Boxplots use the same concept.

```math
IQR=Q3-Q1
```

Q1 is the 25th percentile and Q3 is the 75th. The fences are:

```math
\text{Lower}=Q1-1.5(IQR)
```

```math
\text{Upper}=Q3+1.5(IQR)
```

Example with Q1 = 20 and Q3 = 40:

```math
IQR=40-20=20
```

```math
\text{Lower}=20-(1.5\times20)=-10
```

```math
\text{Upper}=40+(1.5\times20)=70
```

Values below -10 or above 70 are flagged.

```python
Q1 = fare.quantile(0.25)
Q3 = fare.quantile(0.75)

IQR = Q3 - Q1

low = Q1 - 1.5 * IQR
high = Q3 + 1.5 * IQR

iqr_out = ((fare < low) | (fare > high)).sum()
```

- `fare.quantile(0.25)` and `fare.quantile(0.75)` return the 25th and 75th percentiles.
- `|` means OR for Pandas Boolean Series: a value is flagged if it is below the lower fence or above the upper fence.
- `.sum()` counts flagged observations.

| Z-score | IQR |
| --- | --- |
| Uses mean and standard deviation | Uses quartiles |
| Sensitive to extreme values | More robust |
| Best for approximately normal data | Doesn't require normality |
| Common threshold: 3 | Common multiplier: 1.5 |

Further reading: [The IQR method](https://medium.com/codetodeploy/outliers-in-data-understanding-the-iqr-method-0341463f86a7)

## 3.6 How should we treat outliers?

### A. Remove

```python
upper_limit = high
clean_data = df[df["fare"] < upper_limit]
```

Only remove observations with a good reason, such as an obvious data-entry error.

### B. Capping / Winsorization

```python
fare_capped = fare.clip(lower=low, upper=high)

print("max before:", round(fare.max(), 1),
      "| max after capping:", round(fare_capped.max(), 1))
```

`.clip()` limits values to a range.

```python
values = [10, 20, 30, 40, 100]

values_clipped = pd.Series(values).clip(lower=15, upper=50)
```

Result:

```text
[15, 20, 30, 40, 50]
```

10 becomes 15, 100 becomes 50, and values inside the range are unchanged. Observations are retained while their extremes are limited.

### C. Transform

Transform the value instead of deleting or capping it. See Module 4.

### D. Keep

Keep the outlier if it is valid and useful to the model.

> **Main takeaway:** Detecting an outlier does not mean removing it. Understand the data and the problem first.
