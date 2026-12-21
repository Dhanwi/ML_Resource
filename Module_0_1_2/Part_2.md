# **Part 2 — Data Preprocessing: Complete Deep Dive**

In Part 1, you learned how to load data, explore it, visualize it, split it into training and testing sets, and train a basic ML model.

Now we'll learn something equally important: **how to prepare raw data before giving it to a machine learning model.**

We'll follow the exact order of your notebook:

1. Missing values
2. Outliers
3. Skewness and feature transformation
4. Encoding categorical variables
5. Feature scaling
6. `Pipeline` and `ColumnTransformer`
7. Data leakage and the complete ML workflow

We'll use the Titanic dataset throughout. Our objective is to predict whether a passenger survived.

# **0. First understand the problem**

Your notebook starts with:

```
data = df[    ["survived", "pclass", "sex", "age", "sibsp",     "pwrch", "fare", "embarked", "deck"]].copy()X = data.drop(columns="survived")y = data["survived"]X_train, X_test, y_train, y_test = train_test_split(    X, y, test_size=0.2, random_state=42, stratify=y)
```

Let's understand every part.

### **Step 1: Select the columns**

```
data = df[[    "survived", "pclass", "sex", "age", "sibsp",    "pwrch", "fare", "embarked", "deck"]].copy()
```

- `df` is the original Titanic DataFrame.
- `df[[...]]` selects only the specified columns.
- `.copy()` creates a separate DataFrame rather than working with a view of the original.

What do these columns represent?

| Column     | Meaning                          | Type              |
| ---------- | -------------------------------- | ----------------- |
| `survived` | Whether passenger survived (0/1) | Target            |
| `pclass`   | Ticket class (1, 2, 3)           | Numeric / ordinal |
| `sex`      | Passenger's sex                  | Categorical       |
| `age`      | Passenger's age                  | Numeric           |
| `sibsp`    | Siblings/spouses aboard          | Numeric           |
| `parch`    | Parents/children aboard          | Numeric           |
| `fare`     | Ticket fare                      | Numeric           |
| `embarked` | Port of embarkation              | Categorical       |
| `deck`     | Cabin deck                       | Categorical       |

**Important correction in your notebook:** it uses `pwrch`, but the actual Seaborn Titanic column is `parch`. Change it to:

```
data = df[    ["survived", "pclass", "sex", "age", "sibsp",     "parch", "fare", "embarked", "deck"]].copy()
```

### **Step 2: Separate features and target**

```
X = data.drop(columns="survived")y = data["survived"]
```

Remember:

- `X` = information given to the model.
- `y` = answer the model needs to learn to predict.

For example:

**Input features (X)**

age

**25**

sex

**female**

pclass

**1**

fare

**80**

sibsp

**0**

embarked

**S**

**ML model**

Learns patterns from passenger data.

**Prediction (ŷ):** Survived = 1

Illustrative example — not an actual prediction from the notebook.

### **Step 3: Split the dataset**

```
X_train, X_test, y_train, y_test = train_test_split(    X, y, test_size=0.2, random_state=42, stratify=y)
```

This separates the data into:

- 80% training data.
- 20% testing data.

The important point is that **we must split before learning preprocessing statistics**.

Why? Suppose the average age of all passengers is 30. If you calculate that average using both training and test data, information from the test set has influenced the training process.

That's a form of data leakage, which we'll revisit later.

# **1. Missing Values**

## **1.1 What are missing values?**

Suppose your dataset looks like this:

| Passenger | Age | Fare | Sex    |
| --------- | --- | ---- | ------ |
| A         | 25  | 20   | Male   |
| B         | 30  | 35   | Female |
| C         | NaN | 50   | Male   |
| D         | 40  | NaN  | Female |
| E         | NaN | 15   | Male   |

Here:

- Passenger C has no age recorded.
- Passenger D has no fare recorded.
- Passenger E has no age recorded.

`NaN` means Not a Number. In Pandas, it commonly represents missing data.

### **Why are values missing?**

Your notebook identifies three types. These are important concepts for interviews.

**1. MCAR — Missing Completely At Random**

Missingness has no relationship with other observed or unobserved variables.

Example: a system randomly fails to save some passenger ages because of a temporary technical issue.

**2. MAR — Missing At Random**

Missingness depends on another observed variable.

Example: younger passengers are more likely to have their age missing than older passengers.

Here, missingness depends on age group, which might be associated with another observed column.

**3. MNAR — Missing Not At Random**

Missingness depends on the actual value that is missing.

Example: people with very high incomes intentionally choose not to disclose their income.

**Quick comparison**

MCAR

Missing due to an unrelated random event.

MAR

Missingness depends on another observed variable.

MNAR

Missingness depends on the missing value itself.

## **1.2 How do we identify missing values?**

Your notebook:

```
missing = X_train.isnull().sum().to_frame("missing_count")missing["missing_%"] = (    missing["missing_count"] / len(X_train) * 100).round(1)print(missing.sort_values("missing_%", ascending=False))
```

Let's break it down.

**First:**

```
X_train.isnull()
```

Checks every cell and returns `True` if the value is missing, otherwise `False`.

For example:

| age   | fare  | sex   |
| ----- | ----- | ----- |
| False | False | False |
| True  | False | False |
| False | True  | False |

**Second:**

```
X_train.isnull().sum()
```

Counts the missing values in each column.

Why does `.sum()` work?

Python treats:

- `True` as 1
- `False` as 0

So adding them counts the missing values.

**Third:**

```
.to_frame("missing_count")
```

Converts the resulting Pandas Series into a DataFrame with the column name `missing_count`.

**Fourth:**

```
missing["missing_%"] = (    missing["missing_count"] / len(X_train) * 100).round(1)
```

Calculates the percentage of missing values.

Suppose you have 700 training rows and 140 missing age values:

\\[ \text{Missing percentage} = \frac{140}{700}\times100=20\\% \\]

**Finally:**

```
missing.sort_values("missing_%", ascending=False)
```

Sorts columns from the highest missing percentage to the lowest.

## **1.3 Understand the missing-value heatmap**

Your notebook generates:

```
plt.figure(figsize=(8, 3))sns.heatmap(    X_train.isnull(),    cbar=False,    yticklabels=False,    cmap="viridis")plt.title("Missing-value map (yellow = missing)")plt.show()
```

[Beyond Correlations: Hands-On Guide to Advanced Seaborn Heatmap Techniques | by Artem Grinberg | Medium](https://images.openai.com/static-rsc-4/WJDatcEcYE0FLK_7Mg9Nopp1-Nm35lqEmjKyksIkhSiBmqKVgQJNWi_I2wApMbhPCM6acPrMQdzHvsRapaIlF1oTo-zrIDn168dZtQ_xG5bXmeRunMbrRUc4LYwX7OQuKajxiebBtApikM64LUFAU2JhP-JPMzaiJWMUSIsqYjU?purpose=inline)

[medium.com](https://medium.com/%40grinberg42/beyond-correlations-hands-on-guide-to-advanced-seaborn-heatmap-techniques-0955f84392a4?utm_source=chatgpt.com)

Let's understand the graph.

- X-axis: dataset columns.
- Y-axis: individual passenger rows.
- Each cell: whether a value is present or missing.
- Yellow/light cells: missing values in the notebook's chosen colour map.
- Purple/dark cells: values that are present.

What do the arguments mean?

| Argument            | Meaning                          |
| ------------------- | -------------------------------- |
| `X_train.isnull()`  | Creates the missing-value matrix |
| `cbar=False`        | Hides the colour scale bar       |
| `yticklabels=False` | Hides row labels                 |
| `cmap="viridis"`    | Selects the colour palette       |

**Why is this graph useful?**

Imagine you see a yellow vertical band in the `age` column.

That means many passengers have missing ages.

If you see a few scattered yellow cells, missingness is less concentrated.

If several columns are missing together in the same rows, that might indicate a pattern worth investigating.

## **1.4 How do we handle missing values?**

There are several strategies.

| Strategy          | Example                             | When to use                                |
| ----------------- | ----------------------------------- | ------------------------------------------ |
| Drop rows         | `dropna()`                          | Very few rows are missing                  |
| Drop columns      | `drop(columns=...)`                 | A column is mostly empty                   |
| Mean imputation   | Replace with average                | Symmetric numeric data                     |
| Median imputation | Replace with middle value           | Skewed numeric data or outliers            |
| Mode imputation   | Replace with most frequent category | Categorical data                           |
| KNN imputation    | Use similar rows                    | When relationships between rows are useful |
| Missing indicator | Add a flag column                   | Missingness itself may carry information   |

Let's understand each.

### **A. Drop rows**

```
df_clean = df.dropna()
```

Removes every row that contains at least one missing value.

Problem: you might lose too much data.

If 30% of your dataset has at least one missing value, dropping those rows can significantly reduce your training data.

### **B. Drop columns**

Your notebook:

```
X_train = X_train.drop(columns="deck")X_test = X_test.drop(columns="deck")
```

Why drop `deck`?

Because approximately 77% of its values are missing in this dataset.

Keeping a feature that is mostly empty may not be useful, depending on the problem.

Notice that we drop the same column from both training and testing data.

### **C. Mean imputation**

Suppose ages are:

```
ages = [20, 25, 30, 35, None]
```

Mean:

\\[ \text{Mean}=\frac{20+25+30+35}{4}=27.5 \\]

The missing value becomes 27.5.

```
age_filled = X_train["age"].fillna(    X_train["age"].mean())
```

`fillna()` replaces missing values.

**When should we use mean?**

When numerical data is reasonably symmetric and does not contain strong outliers.

Why avoid mean with outliers?

Consider:

```
values = [20, 25, 30, 35, 1000]
```

That 1000 significantly increases the average, even though most values are between 20 and 35.

### **D. Median imputation**

Median is the middle value after sorting.

For:

```
values = [20, 25, 30, 35, 1000]
```

Median = 30.

```
age_filled = X_train["age"].fillna(    X_train["age"].median())
```

Median is more resistant to extreme values than mean.

**Your notebook uses median for age**, which is a reasonable choice because age may not be symmetrically distributed.

### **E. Mode imputation**

Mode means the most frequently occurring value.

Suppose:

```
embarked = ["S", "S", "C", "S", "Q", None]
```

The mode is `S`.

```
X_train["embarked"] = X_train["embarked"].fillna(    X_train["embarked"].mode()[0])
```

Why `[0]`?

Because `.mode()` returns a Series. There can be more than one mode if multiple values tie.

`[0]` selects the first returned mode.

For categorical columns, mode is a common simple imputation strategy.

## **1.5 What is&#x20;**`SimpleImputer`**?**

Instead of manually using `fillna()`, Scikit-learn provides an imputer.

```
from sklearn.impute import SimpleImputerimputer = SimpleImputer(strategy="median")
```

This creates an object that learns the median from the data it receives.

Example:

```
age_train = X_train[["age"]]imputer = SimpleImputer(strategy="median")age_train_filled = imputer.fit_transform(age_train)
```

Understand the three important methods:

| Method            | What it does                                     |
| ----------------- | ------------------------------------------------ |
| `fit()`           | Learns the median                                |
| `transform()`     | Replaces missing values using the learned median |
| `fit_transform()` | Learns and transforms in one operation           |

For example:

```
imputer.fit(X_train[["age"]])X_train_age = imputer.transform(X_train[["age"]])X_test_age = imputer.transform(X_test[["age"]])
```

Notice that we do not calculate a new median from the test data.

We reuse the training median.

This is a central ML engineering principle.

## **1.6 KNN Imputation**

Now something more interesting.

Instead of replacing missing age with the overall median, can we estimate age using similar passengers?

Yes. That's what KNN imputation attempts.

KNN = K-Nearest Neighbours.

Imagine a passenger has:

- Class = 1
- Siblings/spouses = 0
- Parents/children = 0
- Fare = 80
- Age = missing

KNN looks for passengers with similar known feature values and uses their ages to estimate the missing one.

Your notebook:

```
from sklearn.impute import KNNImputernum_for_knn = [    "pclass", "age", "sibsp", "parch", "fare"]knn_imp = KNNImputer(n_neighbors=5)knn_filled = pd.DataFrame(    knn_imp.fit_transform(X_train[num_for_knn]),    columns=num_for_knn,    index=X_train.index)print(    "Missing before:", X_train["age"].isnull().sum(),    "-> after KNN imputer:",    knn_filled["age"].isnull().sum())
```

Let's break it down.

**1. Select numerical columns**

```
num_for_knn = ["pclass", "age", "sibsp", "parch", "fare"]
```

KNN distance calculations are performed using these features.

**2. Create the imputer**

```
knn_imp = KNNImputer(n_neighbors=5)
```

`n_neighbors=5` means use five nearest available rows to estimate a missing value.

**3. Learn and transform**

```
knn_imp.fit_transform(X_train[num_for_knn])
```

The imputer calculates the distances between rows using available features and estimates missing values from neighbouring rows.

**4. Convert back to DataFrame**

```
pd.DataFrame(    ...,    columns=num_for_knn,    index=X_train.index)
```

Why do this?

`fit_transform()` returns a NumPy array. Converting it back to a DataFrame restores the column names and original row indexes.

**Important practical point**

KNN imputation is distance-based. If one feature is measured from 0–500 and another from 0–5, the large-scale feature can dominate the distance calculation.

Therefore, scaling numeric features before KNN imputation is often important. In a production pipeline, this needs to be designed carefully so missing values can be handled before scaling.

### **Mean vs Median vs KNN**

| Method | Advantage                               | Limitation                         |
| ------ | --------------------------------------- | ---------------------------------- |
| Mean   | Simple and fast                         | Sensitive to outliers              |
| Median | Robust to outliers                      | Can reduce variance                |
| KNN    | Uses relationships between observations | More expensive and scale-sensitive |

## **1.7 Understand the imputation KDE graph**

Your notebook:

```
age_orig = X_train["age"]age_mean = age_orig.fillna(age_orig.mean())age_median = age_orig.fillna(age_orig.median())print(    "mean:", round(age_orig.mean(), 2),    "| median:", age_orig.median())print(    "std -> original:", round(age_orig.std(), 2),    "| mean-filled:", round(age_mean.std(), 2),    "| median-filled:", round(age_median.std(), 2))plt.figure(figsize=(9, 4))sns.kdeplot(    age_orig.dropna(),    label="original (non-missing)",    lw=2)sns.kdeplot(    age_mean,    label="mean-imputed",    lw=2)sns.kdeplot(    age_median,    label="median-imputed",    lw=2)
```

[Filling missing values with Mean and Median | by Tahera Firdose | Medium](https://images.openai.com/static-rsc-4/ntmAdEdg31FVVZPMvM4clqE_Udyx-TyG5gyZOBM-D-2ZvKNFCIkKSX-CWozrdq3Fk4xnoTd2AN5oqboq3HHt4NBubJ64syvjtPmnRcESZx0OnWd4SNY-NxFNInGATerQQZ7W-4hGHPqMQU60r6K04yGWss30z-GAZEDI913nuMo?purpose=inline)

[tahera-firdose.medium.com](https://tahera-firdose.medium.com/filling-missing-values-with-mean-and-median-76635d55c1bc?utm_source=chatgpt.com)

First, understand KDE.

KDE stands for Kernel Density Estimation.

It creates a smooth estimate of how values are distributed.

A histogram uses bars. KDE uses a smooth curve.

**What are the three curves?**

- Original: only passengers whose ages were already available.
- Mean-imputed: missing ages replaced with the mean.
- Median-imputed: missing ages replaced with the median.

Why does imputation create a spike?

Suppose the median age is 28, and 100 passengers have missing ages.

After imputation, all 100 passengers receive age 28.

Now many observations have exactly the same value.

This creates a concentration around 28, which changes the distribution.

### **What is standard deviation?**

Standard deviation measures how spread out values are around their mean.

\\[ \sigma = \sqrt{\frac{\sum (x_i-\mu)^2}{N}} \\]

You don't need to memorize the formula yet.

Remember:

- Higher standard deviation → values are more spread out.
- Lower standard deviation → values are more concentrated.

When you replace many different unknown values with one constant, the spread can shrink.

**Interview takeaway:** Simple mean/median imputation can reduce variance and distort relationships between features.

# **2. Outliers**

## **2.1 What is an outlier?**

An outlier is an observation that is unusually far from the other observations.

Imagine these house prices:

```
prices = [20, 22, 25, 28, 30, 32, 35, 500]
```

Most houses cost between 20 and 35 units, but one costs 500.

That 500 is an outlier relative to the other observations.

However, there is an important distinction:

- It might be a data-entry error.
- It might be a genuine luxury property.

**Never assume that every outlier is wrong.**

For example, in fraud detection, fraudulent transactions may be unusual values. Removing them could destroy the information your model needs to learn.

## **2.2 Why do outliers matter?**

Some ML algorithms are sensitive to outliers.

| Algorithm           | Why outliers matter                                            |
| ------------------- | -------------------------------------------------------------- |
| Linear Regression   | Extreme values can influence fitted coefficients               |
| Logistic Regression | Extreme features can influence the decision boundary           |
| KNN                 | Changes distances between observations                         |
| K-Means             | Can pull cluster centres toward extreme observations           |
| Decision Tree       | Usually less sensitive to feature scale and extreme magnitudes |
| Random Forest       | Usually more robust than linear/distance-based approaches      |

The reason is different for each algorithm, but the general lesson is that unusual values can affect model learning.

## **2.3 Method 1 — Visual detection**

Your notebook uses two graphs:

```
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))sns.boxplot(x=fare, ax=ax[0])ax[0].set_title("Boxplot of fare")sns.histplot(fare, bins=40, ax=ax[1])ax[1].set_title("Histogram of fare (long right tail)")plt.show()
```

[Understanding Boxplots - KDnuggets](https://images.openai.com/static-rsc-4/bYZpdG5p2WCAqPP0CN5M_ZtBoWVfoV1Z5Fdw0IK-j2HEx8-T4GNvuMJvrUnJczHysl8N5co6AXG3kfqdQkMnTWnjdTjaeG86Zsh5xl-JWBGlnlPdhcfJAXNbfUBp2m9zAKGI8aeyYp3bAzHQvdjeFdgo5CbPR5RdgTc2MCqLMeo?purpose=inline)

[Analyze Data Effectively with Histograms! 📊](https://images.openai.com/static-rsc-4/bS9H1EXwpwPPoQMcqvT7ByOqnb148zWGWykwe1C5LSP28_Mp5IQJrVHvp8yuNMtmoMTYnGCHj-ebOKF7iAGnmZC61U7RHlojTdKkKbmFbBzLGHL_G2qC79m66qiXk1SE9ZxAYOq2BhGTDvqliRj1vUTNRzMqczt17BU1QNUjY70?purpose=inline)

[Box plot | Step by Step Guide for Box Plots – 360DigiTMG](https://images.openai.com/static-rsc-4/mXtNoARNrblxgc6kq9bVZpgSdu61ZNjYoVmV7apEZ_8HgFDzcYbWtcQG3dgFOM7OALuAc44q4qX-WUayg0R9FEXVEvOB7jEMFjmwvkJUZP8bfGlNIu8DhSVBOcZvVuTEetv6zxBzcZpPpn4IB3oWf-aPT21meuwNxlJtEZ6D-UQ?purpose=inline)

6

**Boxplot**

- Middle line = median.
- Box bottom = first quartile (Q1).
- Box top = third quartile (Q3).
- Box height = interquartile range.
- Points beyond whiskers = potential outliers.

**Histogram**

Shows how frequently different fare values occur.

In the Titanic fare distribution, most passengers paid relatively low fares, while a smaller number paid much higher fares.

This produces a long right tail.

## **2.4 Method 2 — Z-score**

The Z-score tells us how many standard deviations a value is away from the mean.

Formula:

\\[ z=\frac{x-\mu}{\sigma} \\]

Where:

- \\(x\\) = individual value.
- \\(\mu\\) = mean.
- \\(\sigma\\) = standard deviation.

Example:

Suppose:

- Mean = 50
- Standard deviation = 10
- Value = 90

Then:

\\[ z=\frac{90-50}{10}=4 \\]

The value is four standard deviations above the mean.

Your notebook:

```
fare = X_train["fare"]z = (fare - fare.mean()) / fare.std()z_out = (z.abs() > 3).sum()
```

Line by line:

```
fare.mean()
```

Calculates the average fare.

```
fare.std()
```

Calculates the standard deviation.

```
z = (fare - fare.mean()) / fare.std()
```

Calculates the Z-score of every passenger's fare.

```
z.abs()
```

Converts negative Z-scores to positive values.

Why?

Because values far below the mean and values far above the mean can both be outliers.

```
z.abs() > 3
```

Marks values more than three standard deviations from the mean.

```
.sum()
```

Counts how many values meet that condition.

**Important:** The `|z| > 3` rule is a common heuristic, not a universal definition. It works best when the distribution is approximately normal.

## **2.5 Method 3 — IQR method**

This is particularly important because boxplots use the same concept.

IQR = Interquartile Range.

\\[ IQR=Q3-Q1 \\]

Where:

- Q1 = 25th percentile.
- Q3 = 75th percentile.

The lower and upper fences are:

\\[ Lower=Q1-1.5(IQR) \\]

\\[ Upper=Q3+1.5(IQR) \\]

Values outside these fences are potential outliers.

### **Understand with an example**

Suppose:

- Q1 = 20
- Q3 = 40

Then:

\\[ IQR=40-20=20 \\]

Lower fence:

\\[ 20-(1.5\times20)=-10 \\]

Upper fence:

\\[ 40+(1.5\times20)=70 \\]

Therefore, values below -10 or above 70 are flagged.

### **Your notebook code**

```
Q1 = fare.quantile(0.25)Q3 = fare.quantile(0.75)IQR = Q3 - Q1low = Q1 - 1.5 * IQRhigh = Q3 + 1.5 * IQRiqr_out = ((fare < low) | (fare > high)).sum()
```

Let's understand the syntax.

```
fare.quantile(0.25)
```

Returns the 25th percentile.

```
fare.quantile(0.75)
```

Returns the 75th percentile.

```
(fare < low) | (fare > high)
```

The `|` operator means OR for Pandas boolean Series.

So a value is flagged if:

- It is less than the lower fence, OR
- It is greater than the upper fence.

`.sum()` counts the flagged observations.

**Z-score vs IQR**

| Z-score                                  | IQR                       |
| ---------------------------------------- | ------------------------- |
| Uses mean and standard deviation         | Uses quartiles            |
| Sensitive to extreme values              | More robust               |
| Best suited to approximately normal data | Doesn't require normality |
| Common threshold: 3                      | Common multiplier: 1.5    |

## **2.6 How should we treat outliers?**

Your notebook presents four options.

### **A. Remove**

```
clean_data = df[df["fare"] < upper_limit]
```

Only remove observations when you have a good reason, such as an obvious data-entry error.

### **B. Capping / Winsorization**

Your notebook:

```
fare_capped = fare.clip(    lower=low,    upper=high)print(    "max before:", round(fare.max(), 1),    "| max after capping:", round(fare_capped.max(), 1))
```

What does `.clip()` do?

It limits values to a specified range.

Example:

```
values = [10, 20, 30, 40, 100]values_clipped = pd.Series(values).clip(    lower=15,    upper=50)
```

Result:

```
[15, 20, 30, 40, 50]
```

- 10 becomes 15.
- 100 becomes 50.
- Values already inside the range remain unchanged.

This retains the observations while limiting their extreme values.

### **C. Transform**

Instead of deleting or capping an extreme value, we can transform it.

We'll cover this in the next section.

### **D. Keep**

Sometimes the outlier is a meaningful observation. Keep it if it is valid and useful to the model.

# **3. Skewness and Feature Transformation**

This is a very important topic because it connects data visualization, statistics and model performance.

## **3.1 What is skewness?**

Skewness measures how asymmetric a distribution is.

There are three common cases:

[Normal Distribution: A Practical Guide Using Python and SciPy | Proclus Academy](https://images.openai.com/static-rsc-4/RiWe7E3qQCpzs3ZAROHLkzpNGdKhNsgpGJYDFjBdMDniofVMw8P0u9e-4QIJwhmHvGcmnLWrlXj5imkvvdTro20N3bC2sVBwQzqmWDBySaNzM76-PuTQQ8sJxOVtA2BsemlPjrwKPP3vWTL96p3PgzZ9eWEFdoP1clvHxjTjH0E?purpose=inline)

[proclusacademy.com](https://proclusacademy.com/blog/practical/normal-distribution-python-scipy/?utm_source=chatgpt.com)

**1. Symmetric distribution**

Skewness is approximately 0. Both sides are roughly balanced.

[📈 Why Distribution Shape is the Personality Test of Your Data | by Gdatawell | Medium](https://images.openai.com/static-rsc-4/Z37x-nosC-NVVw71fx7XkyCJDxOIrdLYJKevlKTJ-H3EKaqJdCoNw8dCdD1_1TxxwwAEZu7zuhYeb6HQ-nou3hAdkZuNPRuLYRR1OOy_s4pRUCRi2lRk92VNTa1VK4UYqkKt3ghBreJEx0NoEyCK1Wub2HBMB69GmJ1Uawe1B2o?purpose=inline)

[medium.com](https://medium.com/%40Gayathri_krish/why-distribution-shape-is-the-personality-test-of-your-data-4f7800db953d?utm_source=chatgpt.com)

**2. Right-skewed distribution**

Positive skewness. The long tail extends toward larger values.

[📈 Why Distribution Shape is the Personality Test of Your Data | by Gdatawell | Medium](https://images.openai.com/static-rsc-4/3B1vejVrMUwFvsejzsfrKXsK0V34lQLPqIpKGoHeNzWdgKJiKnqpFFdmVQp8qJVFSaR0Q5A6YbnbyQcN0eMis9bAcpW1OGNV0_Fgu2Yw5JUb6md2R3QSgQeLkACqGgvo994ClhNcLHMExKhZeA6O2e20TcxnudQJdcgLdj0tPB0?purpose=inline)

[medium.com](https://medium.com/%40Gayathri_krish/why-distribution-shape-is-the-personality-test-of-your-data-4f7800db953d?utm_source=chatgpt.com)

**3. Left-skewed distribution**

Negative skewness. The long tail extends toward smaller values.

Examples:

- Income: often right-skewed.
- House prices: often right-skewed.
- Transaction amounts: often right-skewed.
- Test scores near a maximum: may be left-skewed.

## **3.2 Why should we care about skewness?**

Suppose your house-price data looks like:

```
prices = [20, 22, 24, 25, 28, 30, 35, 500]
```

Most values are small, but one very large value stretches the distribution.

Some models can be affected by this:

- Linear regression can be influenced by extreme feature values.
- KNN uses distances, so extreme magnitudes can affect neighbourhoods.
- Logistic regression can be affected by feature distributions and extreme values.

A transformation can sometimes make the distribution more symmetric.

Important distinction: transforming a feature does not automatically make the model accurate, and normality is not a universal requirement for ML.

Tree-based models generally do not need skewness correction.

## **3.3 Log transformation**

Your notebook:

```
fare_log = np.log1p(fare)
```

What is `np.log1p()`?

It calculates:

\\[ \log(1+x) \\]

Why not simply use `np.log(x)`?

Because:

\\[ \log(0) \\]

is undefined.

But:

\\[ \log(1+0)=0 \\]

So `log1p()` works with zero values.

Example:

```
import numpy as npvalues = np.array([0, 1, 10, 100, 1000])print(np.log1p(values))
```

The larger values are compressed more strongly than the smaller values.

This reduces the influence of a long right tail.

**Intuition**

Original:

`10, 20, 30, 100, 1000`

After log transformation, the gap between 100 and 1000 becomes much smaller relative to the original scale.

It compresses large values without simply deleting them.

Important: `np.log1p()` requires values greater than or equal to -1, and the resulting transformation is most commonly used for nonnegative data.

## **3.4 Square-root transformation**

Formula:

\\[ x'=\sqrt{x} \\]

Example:

```
values = np.array([0, 1, 4, 9, 16, 100])transformed = np.sqrt(values)
```

This also compresses larger values, but usually less aggressively than a logarithm.

It requires nonnegative values.

## **3.5 Box-Cox transformation**

Box-Cox is a power transformation that finds a suitable power parameter, commonly called lambda (\\(\lambda\\)).

You don't need to manually choose the power.

The algorithm estimates a transformation that can make the data more symmetric.

Limitation: original values must be strictly positive.

## **3.6 Yeo-Johnson transformation**

Yeo-Johnson is similar in spirit to Box-Cox but can handle:

- Positive values.
- Zero values.
- Negative values.

Your notebook imports:

```
from sklearn.preprocessing import PowerTransformer
```

Then:

```
pt = PowerTransformer(method="yeo-johnson")
```

This creates a transformer that uses Yeo-Johnson.

```
fare_yj = pt.fit_transform(    fare.to_frame()).ravel()
```

Let's understand the syntax.

**Why&#x20;**`to_frame()`**?**

`fare` is a Pandas Series, but Scikit-learn transformers expect a two-dimensional feature matrix.

`to_frame()` converts it into a DataFrame with shape:

```
(n_samples, 1)
```

**Why&#x20;**`fit_transform()`**?**

- `fit()` learns the transformation parameter.
- `transform()` applies the transformation.
- `fit_transform()` performs both.

**Why&#x20;**`.ravel()`**?**

It converts the two-dimensional output back into a one-dimensional array.

## **3.7 Compare the three distributions**

Your notebook:

```
fare_log = np.log1p(fare)pt = PowerTransformer(method="yeo-johnson")fare_yj = pt.fit_transform(    fare.to_frame()).ravel()print(    "Skewness -> original:", round(fare.skew(), 2),    "| log1p:", round(fare_log.skew(), 2),    "| Yeo-Johnson:", round(pd.Series(fare_yj).skew(), 2))
```

Then:

```
fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))sns.histplot(fare, bins=40, ax=ax[0])ax[0].set_title("Original")sns.histplot(fare_log, bins=40, ax=ax[1])ax[1].set_title("log1p")sns.histplot(fare_yj, bins=40, ax=ax[2])ax[2].set_title("Yeo-Johnson")plt.tight_layout()plt.show()
```

[(EDA Part-3) Univariate Analysis — Understanding Every Feature One at a Time - DEV Community](https://images.openai.com/static-rsc-4/iE_Ucobo0GvvmmBjh85Jh88MmUVOOrICSP0koSbW_N2627Bf-6nJQEeUf-KRQCHlc1sj_xkE9Z3yCi5m92aN3y-Nr4M9IHmSftq8wDCa-yeUx_uI8WYJaPGT8aDiU-SJIhvkwlltjsrZeqVkeCJ06jlaBt0QkWgdk1_f6pFLVhk?purpose=inline)

[(EDA Part-3) Univariate Analysis — Understanding Every Feature One at a Time - DEV Community](https://images.openai.com/static-rsc-4/9zbKtkgVm2HTKVIzUUlvh60OyhTneZlPg1vuwDZjZu5z0vUUUnZCmxZMyG-cYhp688HSLAjqIdxlgLKybAqR__hCCC-QrB3KdHwCasR_LgHYZfPeElGi8IHd8TsgrqLt-oyAiapLdmJ2pPSaIYrwZIBX0q-v4hjnVc4VofwtbyI?purpose=inline)

[Yeo-Johnson transformation](https://images.openai.com/static-rsc-4/dZqxwqHuvi3uCNjiEEIaGZPzlUisXY6gRnv40gbyMp2U41m_0MBwAz773O4CXTQXRGp6YeUyzzeAaMU7drEKjH_McwZvUO-gwbU4rzcmTHwCkwbqh4-_Cy_0M9zS9_AbNadnJpDyordDxtg7gCBvz6GFkSjE4D7qqu6c1TiUJi8?purpose=inline)

How to read the graphs:

| Graph       | What you should observe                |
| ----------- | -------------------------------------- |
| Original    | Long right tail                        |
| `log1p`     | Large values compressed                |
| Yeo-Johnson | Distribution may become more symmetric |

The `fare.skew()` method calculates the skewness.

- Positive result → right skew.
- Negative result → left skew.
- Near zero → approximately symmetric.

**Important improvement for production:** the notebook uses `fit_transform()` on the training data for this demonstration. In a proper model workflow, fit the transformation on training data only, then reuse it for test and future data. The Pipeline section does this for the log transformation.

# **4. Encoding Categorical Variables**

This is one of the most important practical preprocessing topics.

## **4.1 Why do we need encoding?**

Most traditional ML algorithms expect numerical input.

But real datasets contain text:

| Name | City   | Education |
| ---- | ------ | --------- |
| A    | Delhi  | Bachelor  |
| B    | Mumbai | Master    |
| C    | Delhi  | PhD       |

A model cannot directly calculate distances or coefficients using the text `"Delhi"` or `"Master"`.

We convert categories into numbers.

This process is called **encoding**.

## **4.2 Label Encoding / Ordinal Encoding**

Consider:

```
sizes = ["S", "M", "L"]
```

These categories have a natural order:

\\[ S < M < L \\]

We can encode them as:

| Size | Encoded |
| ---- | ------- |
| S    | 0       |
| M    | 1       |
| L    | 2       |

Your notebook:

```
from sklearn.preprocessing import OrdinalEncodersizes = pd.DataFrame({    "size": ["S", "L", "M", "S", "L"]})enc = OrdinalEncoder(    categories=[["S", "M", "L"]])sizes["size_encoded"] = enc.fit_transform(    sizes[["size"]]).astype(int)print(sizes)
```

Let's understand it.

```
OrdinalEncoder(    categories=[["S", "M", "L"]])
```

This tells the encoder the exact order you want.

Why provide the order explicitly?

Because the encoding should preserve the actual meaning of the categories, rather than relying on an arbitrary order.

```
sizes[["size"]]
```

Notice the double brackets.

- `sizes["size"]` returns a Series.
- `sizes[["size"]]` returns a DataFrame.

Scikit-learn expects a 2D feature structure.

```
enc.fit_transform(...)
```

Learns the mapping and transforms the values.

```
.astype(int)
```

Converts encoded values to integers.

### **Important: Label encoding vs ordinal encoding**

They are related concepts, but don't confuse their use.

- `OrdinalEncoder` is designed for input features with an order.
- `LabelEncoder` is commonly used for target labels (`y`).

## **4.3 One-Hot Encoding**

Now consider a column:

```
colors = ["Red", "Green", "Blue"]
```

Does Red come before Green? Does Green come before Blue?

No meaningful order exists.

If we encode them as:

```
Red = 0Green = 1Blue = 2
```

A model may interpret Blue as numerically greater than Red.

That creates a false relationship.

One-hot encoding solves this.

Original:

| Color |
| ----- |
| Red   |
| Green |
| Blue  |
| Red   |

After one-hot encoding:

| Red | Green | Blue |
| --- | ----- | ---- |
| 1   | 0     | 0    |
| 0   | 1     | 0    |
| 0   | 0     | 1    |
| 1   | 0     | 0    |

Each category gets its own binary column.

### **Your notebook's Pandas example**

```
pd.get_dummies(    X_train["embarked"],    prefix="emb",    drop_first=True).head()
```

Understand the arguments:

- `X_train["embarked"]`: select the categorical column.
- `prefix="emb"`: add `emb_` to the generated column names.
- `drop_first=True`: remove the first category's dummy column.
- `.head()`: show the first five rows.

## **4.4 What is the Dummy Variable Trap?**

Suppose you have three categories:

- Red
- Green
- Blue

Full one-hot encoding produces three columns.

But if you know that:

```
Red = 0
Green = 0
```

then Blue must be 1.

You don't need all three columns to represent the information.

For some linear models, keeping all three creates perfect multicollinearity because one column can be represented using the others.

This is called the dummy variable trap.

Solution:

Use only \\(n-1\\) dummy columns for \\(n\\) categories.

For example:

```
pd.get_dummies(    df["color"],    drop_first=True)
```

Scikit-learn equivalent:

```
OneHotEncoder(drop="first")
```

## **4.5 OneHotEncoder in your pipeline**

Your notebook uses:

```
OneHotEncoder(    drop="first",    handle_unknown="ignore")
```

Two important arguments:

`drop="first"`

Drops the first category to reduce perfect multicollinearity in applicable linear-model settings.

`handle_unknown="ignore"`

Suppose your training dataset has:

```
Delhi, Mumbai, Pune
```

But production data contains:

```
Delhi, Mumbai, Pune, Chennai
```

The encoder hasn't seen Chennai.

Without suitable handling, transforming this new data could fail.

`handle_unknown="ignore"` prevents that failure by representing an unknown category with zeros in the one-hot encoded feature block.

**Which encoding should you use?**

| Feature                            | Recommended starting point            |
| ---------------------------------- | ------------------------------------- |
| City                               | One-hot                               |
| Colour                             | One-hot                               |
| Education level with defined order | Ordinal                               |
| Size: S, M, L                      | Ordinal                               |
| Target labels                      | Label encoding is often suitable      |
| Very high-cardinality feature      | Consider frequency or target encoding |

# **5. Feature Scaling**

This is another extremely important concept.

## **5.1 Why do we need scaling?**

Imagine a dataset:

| Person | Age | Annual income |
| ------ | --- | ------------- |
| A      | 20  | 300000        |
| B      | 30  | 500000        |
| C      | 40  | 700000        |

Look at the scales:

- Age: 20–40.
- Income: 300,000–700,000.

Income has much larger numerical values.

Algorithms that calculate distances may give income far more influence than age, even if age is equally important.

Feature scaling brings features onto comparable numerical scales.

## **5.2 Three important scaling methods**

Your notebook covers:

1. StandardScaler
2. MinMaxScaler
3. RobustScaler

### **A. StandardScaler — Standardization**

Formula:

\\[ z=\frac{x-\mu}{\sigma} \\]

It transforms the feature so that the training data has approximately:

- Mean = 0
- Standard deviation = 1

Example:

```
from sklearn.preprocessing import StandardScalerscaler = StandardScaler()scaled_data = scaler.fit_transform(X_train[["age"]])
```

What happens?

Suppose:

- Age = 30
- Mean age = 40
- Standard deviation = 10

Then:

\\[ z=\frac{30-40}{10}=-1 \\]

The transformed value is -1.

Interpretation: the passenger is one standard deviation below the average age.

**Important:** StandardScaler does not guarantee that all values lie between 0 and 1.

### **B. MinMaxScaler — Normalization**

Formula:

\\[ x'=\frac{x-x\_{\min}}{x\_{\max}-x\_{\min}} \\]

It scales values to a specified range, by default 0 to 1.

Example:

```
from sklearn.preprocessing import MinMaxScalerscaler = MinMaxScaler()scaled_data = scaler.fit_transform(X_train[["age"]])
```

Suppose:

- Minimum = 20
- Maximum = 80
- Value = 50

Then:

\\[ x'=\frac{50-20}{80-20}=0.5 \\]

The transformed value is 0.5.

**Limitation:** MinMaxScaler is sensitive to outliers. An extreme value can stretch the range and squeeze most observations into a small interval.

### **C. RobustScaler**

Formula:

\\[ x'=\frac{x-\text{median}}{IQR} \\]

It uses:

- Median instead of mean.
- IQR instead of standard deviation.

This makes it more resistant to extreme values.

```
from sklearn.preprocessing import RobustScalerscaler = RobustScaler()scaled_data = scaler.fit_transform(X_train[["fare"]])
```

## **5.3 Compare all three**

| Scaler         | Centre  | Scale              | Outlier sensitivity |
| -------------- | ------- | ------------------ | ------------------- |
| StandardScaler | Mean    | Standard deviation | Sensitive           |
| MinMaxScaler   | Minimum | Maximum range      | Very sensitive      |
| RobustScaler   | Median  | IQR                | More robust         |

## **5.4 Understand your notebook's scaling graph**

Your notebook:

```
from sklearn.preprocessing import StandardScaler, MinMaxScalercols = ["age", "fare"]tmp = X_train[cols].fillna(    X_train[cols].median())std_scaled = pd.DataFrame(    StandardScaler().fit_transform(tmp),    columns=cols)mm_scaled = pd.DataFrame(    MinMaxScaler().fit_transform(tmp),    columns=cols)
```

First:

```
tmp = X_train[cols].fillna(    X_train[cols].median())
```

Selects age and fare, then fills missing values using each column's median.

Why?

Scalers generally cannot process missing values themselves in this simple workflow.

Next:

```
StandardScaler().fit_transform(tmp)
```

Learns the mean and standard deviation, then transforms the data.

And:

```
MinMaxScaler().fit_transform(tmp)
```

Learns minimum and maximum, then transforms the data.

The graph:

```
fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))sns.boxplot(data=tmp, ax=ax[0])ax[0].set_title("Original (fare dominates)")sns.boxplot(data=std_scaled, ax=ax[1])ax[1].set_title("StandardScaler")sns.boxplot(data=mm_scaled, ax=ax[2])ax[2].set_title("MinMaxScaler")plt.tight_layout()plt.show()
```

[Medium](https://images.openai.com/static-rsc-4/VutKYV1Ea1aR0ud_hTx2RHKCDP920OOlyf5w-8pFjY_h0HnTNZm9YbT4xTKixq3YlPKH8NS9csMDmCI-gZDBePCR69IRzKwQj7UTlSLWykqiCOE7qyzzIbLOOYiwj8iFI13o75fDJSGt008dJC8Ok5fTZuUjlnz1-hdF-QPT1Oo?purpose=inline)

[Normalization vs Standardization Scaling | MetricGate](https://images.openai.com/static-rsc-4/axd7l0uDeA4OLjhxAXf_1fuuunkxSGDHFPf2HT5_SNYtsuMdGlqybwRHi7Tgwb4G7UUNCuEFMKcTyrFr4Fhm0mFhNdA9leSafJYP4po8HaArY351nre4rWdnBZ7LAgJD_e8tZaMXA55xG_67_vFmtv1xlFZWjY_BXVoLFgznERg?purpose=inline)

[Feature Engineering – Data Cleansing, Transformation and Selection - my notes](https://images.openai.com/static-rsc-4/62hUUng3d_DwKM1RIX2HE4UTd6_tmKmYOTK_rmX4xOIcM7OmW3TiMQ0WkugMNrHvai4OJ2aQTvpMJ7s7lNnB9Ngt8G8xWN2cxVkDq25QAl_eqnoQA-XyANdmRES6TO70WFcdEdHFO7378KUd7CrRbG7Gl3KQk9KEoueDr8_M8rs?purpose=inline)

7

How to read it:

**Original**

Age and fare have very different numerical scales.

**StandardScaler**

Both features are centred and expressed in standard-deviation units.

**MinMaxScaler**

Both features are mapped to a range from 0 to 1 on the training data.

The graphs help you see how scaling changes numerical ranges and distributions.

## **5.5 Which algorithms need scaling?**

Your notebook gives this comparison:

| Usually benefits from scaling           | Usually doesn't require scaling  |
| --------------------------------------- | -------------------------------- |
| KNN                                     | Decision Tree                    |
| K-Means                                 | Random Forest                    |
| SVM                                     | XGBoost                          |
| PCA                                     | Other tree-based boosting models |
| Logistic Regression with regularization |                                  |
| Linear Regression with regularization   |                                  |
| Neural Networks                         |                                  |

Why?

KNN uses distance. K-Means uses distance. SVM uses distances and margins. PCA is sensitive to feature variance.

Tree algorithms split based on thresholds, so the numerical scale itself is generally not a problem.

**Interview tip:** Scaling is not something you blindly apply to every dataset. It depends on the algorithm and the features.

# **6. Pipeline and ColumnTransformer**

Most important practical section

This is where all the concepts come together.

Until now, we've performed preprocessing steps separately.

In real ML projects, doing everything manually creates problems:

- You might forget to preprocess a column.
- You might apply different transformations to train and test data.
- You might accidentally leak information.
- Your production inference code might behave differently from training code.

Scikit-learn provides two useful tools:

- `Pipeline`
- `ColumnTransformer`

## **6.1 What is a Pipeline?**

A Pipeline connects multiple processing steps into one object.

Imagine this sequence:

**Raw input data**

**Imputation**

Fill missing values.

**Scaling**

Normalize numerical ranges.

**Model**

Logistic Regression.

**Prediction**

Instead of manually executing each operation, the Pipeline manages the sequence.

## **6.2 What is ColumnTransformer?**

Suppose your input has these columns:

```
age       # numericfare      # numeric but skewedsex       # categoricalembarked  # categorical
```

Should we apply the same preprocessing to all columns?

No.

- `age` needs missing-value imputation and scaling.
- `fare` needs a log transformation and scaling.
- `sex` needs categorical imputation and one-hot encoding.
- `embarked` needs categorical imputation and one-hot encoding.

This is exactly what ColumnTransformer does.

It allows different transformations for different columns.

## **6.3 Let's understand your actual code**

First, imports:

```
from sklearn.pipeline import Pipelinefrom sklearn.compose import ColumnTransformerfrom sklearn.preprocessing import (    OneHotEncoder,    FunctionTransformer)from sklearn.linear_model import LogisticRegressionfrom sklearn import set_configset_config(display="diagram")
```

What are these?

| Import                | Purpose                                               |
| --------------------- | ----------------------------------------------------- |
| `Pipeline`            | Chains processing steps                               |
| `ColumnTransformer`   | Applies different steps to different columns          |
| `OneHotEncoder`       | Encodes categories                                    |
| `FunctionTransformer` | Wraps a Python function as a Scikit-learn transformer |
| `LogisticRegression`  | Classification model                                  |
| `set_config`          | Changes Scikit-learn display configuration            |

```
set_config(display="diagram")
```

Makes notebook estimators display as visual diagrams where supported.

### **Step 1: Define column groups**

```
num_cols = ["age", "sibsp", "parch", "pclass"]skewed_cols = ["fare"]cat_cols = ["sex", "embarked"]
```

We separate columns according to the preprocessing they require.

### **Step 2: Build the numeric pipeline**

```
num_pipe = Pipeline([    ("impute", SimpleImputer(strategy="median")),    ("scale", StandardScaler())])
```

Understand this syntax:

```
("impute", SimpleImputer(strategy="median"))
```

This is a tuple:

```
(step_name, transformer)
```

- `impute` = name of the step.
- `SimpleImputer(...)` = actual transformer.

The Pipeline first imputes missing values using the median, then scales the result.

### **Step 3: Build the skewed-feature pipeline**

```
skew_pipe = Pipeline([    (        "log",        FunctionTransformer(            np.log1p,            feature_names_out="one-to-one"        )    ),    ("scale", StandardScaler())])
```

This pipeline:

1. Applies `np.log1p()` to fare.
2. Applies StandardScaler to the transformed fare.

What is `FunctionTransformer`?

It allows us to use a normal Python function as a Scikit-learn transformation step.

For example:

```
FunctionTransformer(np.log1p)
```

means: when the transformer receives data, apply `np.log1p()`.

`feature_names_out="one-to-one"` indicates that the transformation keeps the same number and names of features.

### **Step 4: Build the categorical pipeline**

```
cat_pipe = Pipeline([    (        "impute",        SimpleImputer(strategy="most_frequent")    ),    (        "onehot",        OneHotEncoder(            drop="first",            handle_unknown="ignore"        )    )])
```

This performs:

1. Fill missing categorical values with the most frequent category.
2. Convert categorical values into one-hot encoded columns.

### **Step 5: Combine everything with ColumnTransformer**

```
preprocess = ColumnTransformer([    ("num", num_pipe, num_cols),    ("skew", skew_pipe, skewed_cols),    ("cat", cat_pipe, cat_cols)])
```

This is a very important piece.

Each tuple has three elements:

```
(name, transformer, columns)
```

For example:

```
("num", num_pipe, num_cols)
```

Means:

Apply `num_pipe` to all columns in `num_cols`.

Similarly:

```
("skew", skew_pipe, skewed_cols)
```

Apply the log transformation and scaling to fare.

And:

```
("cat", cat_pipe, cat_cols)
```

Apply categorical preprocessing to sex and embarked.

## **6.4 Combine preprocessing and model**

Your notebook:

```
clf = Pipeline([    ("preprocess", preprocess),    ("model", LogisticRegression(max_iter=1000))])
```

This creates the final ML workflow.

It contains:

1. Preprocessing.
2. Logistic Regression.

What is `max_iter=1000`?

Logistic Regression uses an optimization algorithm to learn its model parameters.

`max_iter` sets the maximum number of iterations allowed for that optimization.

A larger value can help the algorithm converge when the default number of iterations is insufficient. It doesn't mean the model automatically becomes more accurate.

## **6.5 Train the complete Pipeline**

```
clf.fit(X_train, y_train)
```

This single statement performs several operations:

1. **Numeric preprocessing**

   Learns age and other numeric medians, then learns scaling statistics.
2. **Fare preprocessing**

   Learns scaling statistics after the log transformation.
3. **Categorical preprocessing**

   Learns the most frequent categories and the one-hot encoding categories.
4. **Model training**

   Logistic Regression learns its parameters using the processed training data.

Now evaluate:

```
print(    "Train accuracy:",    round(clf.score(X_train, y_train), 3))print(    "Test accuracy:",    round(clf.score(X_test, y_test), 3))
```

What happens when `.score()` is called?

The Pipeline automatically:

1. Takes the original input columns.
2. Applies the already-fitted preprocessing steps.
3. Passes the transformed data to Logistic Regression.
4. Calculates the accuracy.

You do not manually preprocess test data.

That is one of the biggest advantages of a Pipeline.

## **6.6 How do we inspect the final features?**

Your notebook:

```
names = clf.named_steps[    "preprocess"].get_feature_names_out()print("\nFinal model features:", list(names))
```

Let's understand this.

```
clf.named_steps
```

Accesses individual steps inside the Pipeline using their names.

```
clf.named_steps["preprocess"]
```

Gets the ColumnTransformer.

```
.get_feature_names_out()
```

Returns the feature names after preprocessing.

Why is this useful?

One-hot encoding creates new columns.

For example, your original columns:

```
sex
embarked
```

May become something like:

```
cat__sex_male
cat__embarked_S
cat__embarked_Q
```

The exact names and category ordering depend on the data and encoder configuration.

This helps you understand exactly what features the model receives.

# **7. Does Scaling Actually Matter for KNN?**

Your notebook contains an experiment to demonstrate this.

First:

```
from sklearn.neighbors import KNeighborsClassifier
```

Then:

```
def build(scale):    s = [("scale", StandardScaler())] if scale else []    n = Pipeline([        ("impute", SimpleImputer(strategy="median"))    ] + s)    f = Pipeline([        (            "log",            FunctionTransformer(                np.log1p,                feature_names_out="one-to-one"            )        )    ] + s)    c = Pipeline([        (            "impute",            SimpleImputer(strategy="most_frequent")        ),        (            "onehot",            OneHotEncoder(                drop="first",                handle_unknown="ignore"            )        )    ])    pre = ColumnTransformer([        ("num", n, num_cols),        ("skew", f, skewed_cols),        ("cat", c, cat_cols)    ])    return Pipeline([        ("pre", pre),        ("knn", KNeighborsClassifier(n_neighbors=7))    ])
```

This function builds a complete KNN model.

The interesting part:

```
s = [("scale", StandardScaler())] if scale else []
```

This is a Python conditional expression.

Equivalent to:

```
if scale:    s = [("scale", StandardScaler())]else:    s = []
```

So:

- `scale=True` → include StandardScaler.
- `scale=False` → don't include StandardScaler.

Then:

```
n = Pipeline([    ("impute", SimpleImputer(strategy="median"))] + s)
```

Python list concatenation joins the imputation step with the optional scaling step.

When `scale=True`, the pipeline becomes:

```
Impute → Scale
```

When `scale=False`, it becomes:

```
Impute
```

The same concept is used for the skewed feature pipeline.

Finally:

```
return Pipeline([    ("pre", pre),    ("knn", KNeighborsClassifier(n_neighbors=7))])
```

Returns a Pipeline containing preprocessing followed by KNN.

### **Run the experiment**

```
for flag in (False, True):    m = build(flag).fit(X_train, y_train)    print(        f"KNN with scaling={flag!s:5} "        f"-> test accuracy: {m.score(X_test, y_test):.3f}"    )
```

Understand the syntax:

```
for flag in (False, True):
```

Runs the experiment twice.

First:

```
flag = False
```

Then:

```
flag = True
```

```
build(flag)
```

Creates the model configuration.

```
.fit(X_train, y_train)
```

Trains it.

```
m.score(X_test, y_test)
```

Evaluates it.

The output will compare test accuracy with and without scaling.

**Don't assume scaling will always increase accuracy.** The point of the experiment is to measure whether it helps on this dataset with this model.

# **8. Data Leakage — The Most Important Rule**

Let's understand this carefully because it is a common interview question and a real production problem.

## **8.1 What is data leakage?**

Data leakage occurs when information that should not be available during training influences the training process.

Imagine you are preparing a student for an exam.

You give the student the exam questions and answers before they study.

The student gets a perfect score, but that score doesn't represent their actual ability.

That is the intuition behind data leakage.

In ML, the model gets access to information that it would not legitimately have at prediction time.

## **8.2 Example: Incorrect scaling**

Suppose you do this:

```
scaler = StandardScaler()X_scaled = scaler.fit_transform(X)
```

Then split the data:

```
X_train, X_test = train_test_split(X_scaled)
```

What's wrong?

The scaler calculated its mean and standard deviation using the entire dataset, including the test data.

Therefore, the training transformation has been influenced by test-set information.

The model hasn't directly seen test labels, but the preprocessing has still used information from the test features.

This is a leakage risk.

## **8.3 Correct approach**

Split first:

```
X_train, X_test, y_train, y_test = train_test_split(    X, y, test_size=0.2, random_state=42)
```

Then:

```
scaler = StandardScaler()X_train_scaled = scaler.fit_transform(X_train)X_test_scaled = scaler.transform(X_test)
```

Why use two different operations?

**Training data:**

```
scaler.fit_transform(X_train)
```

- Learn the mean and standard deviation from training data.
- Transform training data using those learned statistics.

**Testing data:**

```
scaler.transform(X_test)
```

- Reuse the statistics learned from training data.
- Do not learn anything new from test data.

Correct workflow

**Complete dataset**

**Training data**

# **80%**

**Testing data**

# **20%**

**Fit preprocessing on training data only**

Apply the same learned transformations to training and testing data.

## **8.4 How does Pipeline prevent leakage?**

Remember:

```
clf.fit(X_train, y_train)
```

When you call `.fit()` on the complete Pipeline, the preprocessing steps are fitted using `X_train` only.

Later:

```
clf.score(X_test, y_test)
```

The Pipeline uses the already-learned preprocessing transformations on `X_test`.

It does not fit the imputer, scaler or encoder again.

This makes Pipelines extremely useful in real ML systems.

# **9. Important code corrections and practical notes**

A few details are worth remembering when you run the notebook.

| Notebook code or detail            | What to know                                                                    |
| ---------------------------------- | ------------------------------------------------------------------------------- |
| `pwrch`                            | Correct Titanic column is `parch`                                               |
| `deck` removal                     | Apply the same column removal to train and test                                 |
| KNN imputation                     | Distance-based; scaling and feature selection matter                            |
| `PowerTransformer.fit_transform()` | Fit using training data only                                                    |
| Scaling demonstration              | It is an illustration; the complete Pipeline is the safer workflow              |
| `fare` log transformation          | Ensure input values are valid for `np.log1p()`                                  |
| `max_iter=1000`                    | Gives Logistic Regression more optimization iterations, not guaranteed accuracy |

One more point: in the notebook's Pipeline, `fare` receives a log transformation before scaling, but no explicit imputer. This works only if `fare` has no missing values. For a more general dataset, add an imputation step before the log transformation.

Also, the notebook's `build()` function uses `StandardScaler` for numeric and skewed features, but not for one-hot categorical columns. That's a valid design choice, although the effect of scaling categorical indicators should be evaluated rather than assumed.

# **10. What you should remember from Part 2**

Here is the entire module compressed into one reference table.

| Topic                | Key concept                                | Scikit-learn / Pandas         |
| -------------------- | ------------------------------------------ | ----------------------------- |
| Missing values       | Replace or remove missing data             | `SimpleImputer`, `KNNImputer` |
| Mean imputation      | Replace with average                       | `strategy="mean"`             |
| Median imputation    | Replace with middle value                  | `strategy="median"`           |
| Mode imputation      | Replace with most frequent value           | `strategy="most_frequent"`    |
| Outlier detection    | Identify unusual values                    | Z-score, IQR                  |
| Outlier treatment    | Limit or transform extreme values          | `.clip()`                     |
| Skewness             | Measure distribution asymmetry             | `.skew()`                     |
| Log transformation   | Compress large values                      | `np.log1p()`                  |
| Power transformation | Make distribution more symmetric           | `PowerTransformer`            |
| Ordinal encoding     | Preserve category order                    | `OrdinalEncoder`              |
| One-hot encoding     | Separate unordered categories              | `OneHotEncoder`               |
| Standardization      | Mean 0, standard deviation 1               | `StandardScaler`              |
| Normalization        | Scale to 0–1                               | `MinMaxScaler`                |
| Robust scaling       | Use median and IQR                         | `RobustScaler`                |
| Pipeline             | Chain preprocessing and model              | `Pipeline`                    |
| ColumnTransformer    | Different processing for different columns | `ColumnTransformer`           |
| Leakage prevention   | Fit preprocessing on training data only    | Pipeline + correct splitting  |

# **11. Practice: Check your understanding**

Try these questions before looking at the answers. They cover the most important concepts from this module.

**Part 2 knowledge check**

8 / 8 answered

**1. A numeric feature has a highly skewed distribution and several extreme values. Which simple imputation strategy is generally a good starting point?**

Mean

Median

Mode

Drop the entire dataset

Correct answer: Median

Median is resistant to extreme values and is commonly used for skewed numeric features.

**2. What does IQR stand for?**

Internal Quality Range

Interquartile Range

Input Quantile Ratio

Indexed Query Range

Correct

IQR = Q3 − Q1. It measures the spread of the middle 50% of observations.

**3. Which transformation can handle positive, zero and negative values?**

Log transform

Box-Cox

Yeo-Johnson

Square root

Correct

Yeo-Johnson supports negative, zero and positive values.

**4. You have a city column containing Delhi, Mumbai and Pune. Which encoding is a sensible starting point?**

Ordinal encoding

One-hot encoding

StandardScaler

KNN imputation

Correct

Cities are nominal categories without a natural order, so one-hot encoding is appropriate.

**5. Which scaling method uses the median and IQR?**

StandardScaler

MinMaxScaler

RobustScaler

OrdinalEncoder

Correct

RobustScaler uses the median and interquartile range, making it less sensitive to outliers.

**6. Why should you call fit_transform on training data but only transform on test data?**

To make the test set smaller

To prevent test-set information leaking into preprocessing

To increase the number of features

To remove all outliers

Correct

fit learns statistics such as medians, means and scaling parameters. Those must be learned from training data only.

**7. What is the primary purpose of ColumnTransformer?**

Train multiple models

Apply different preprocessing to different columns

Split train and test data

Calculate model accuracy

Correct

ColumnTransformer routes different column groups through their own preprocessing pipelines.

**8. Which algorithm is generally sensitive to feature scale because it uses distances?**

Decision Tree

Random Forest

KNN

XGBoost

Correct

KNN calculates distances between observations, so large-scale features can dominate if features are not scaled.

# **Your score: 7/8**

Try again

# **12. What comes next in your ML learning path?**

You have now covered the first three modules:

1. **Module 0 — Python toolkit**

   Covered

   NumPy, Pandas, Matplotlib and Seaborn.
2. **Module 1 — ML foundations**

   Covered

   Features, targets, supervised learning, train/test split, KNN.
3. **Module 2 — Data preprocessing**

   Covered

   Missing values, outliers, encoding, scaling, pipelines and leakage.
4. **Module 3 — Linear Regression and Gradient Descent**

   Next

   Learn how a model learns weights, makes numerical predictions and minimizes errors.

**My recommendation:** Before moving to Module 3, run the preprocessing notebook yourself and experiment with changing the imputation strategy, scaling method and model. Don't just memorize the definitions — understand how the input data changes at each stage.

For your longer-term GenAI engineering goals, preprocessing is useful beyond traditional ML: the same ideas of clean inputs, consistent transformations, train/test separation and reproducible pipelines also matter when building evaluation datasets and reliable AI systems.