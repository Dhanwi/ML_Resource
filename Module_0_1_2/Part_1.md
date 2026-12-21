I've gone through your complete ML revision notebook. It covers three important stages:

1. **Part 0 – Python Toolkit:** NumPy, Pandas, Matplotlib and Seaborn.
2. **Part 1 – ML Foundations:** What ML is, its types, features, targets, training, testing and your first ML model.
3. **Part 2 – Data Preprocessing:** Missing values, outliers, skewness, encoding, scaling, pipelines and data leakage.

I would divide this into **two learning parts** so that we don't rush through the concepts.

**Our learning plan**

Part 1

**Python toolkit + ML foundations**

NumPy → Pandas → Visualization → ML concepts → Iris dataset → Train/test split → KNN model

Part 2

**Complete data preprocessing**

Missing values → Outliers → Skewness → Encoding → Scaling → Pipelines → Data leakage

One important thing about how I'll teach you:

For every code example, we'll understand:

- What each line does.
- What each function and argument means.
- What data goes into the function.
- What comes out of it.
- Why we use it in machine learning.
- What the generated graph actually tells us.
- What happens if we change the code or its parameters.

I'll also point out a few coding mistakes in the original notebook rather than letting you learn incorrect syntax.

# **PART 1 — Python Toolkit + ML Foundations**

# **Module 0: Python Toolkit**

Before training an ML model, we need to understand how to work with data.

In practical ML development, three libraries are particularly important.

| Library              | Main responsibility                     |
| -------------------- | --------------------------------------- |
| NumPy                | Numerical calculations and arrays       |
| Pandas               | Working with structured data and tables |
| Matplotlib / Seaborn | Visualizing data through graphs         |

Think of a typical ML project:

**Raw dataset**

CSV, database, API, etc.

**Pandas**

Load, inspect, filter and clean data

**NumPy**

Numerical operations and matrix calculations

**Matplotlib / Seaborn**

Understand patterns through visualization

**Machine Learning Model**

Train, predict and evaluate

Let's understand them one by one.

## **0.1 NumPy — Numerical computing**

### **A. Importing libraries**

Your notebook starts with:

```
import numpy as npimport pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsimport warningswarnings.filterwarnings("ignore")
```

Let's understand every line.

**1.&#x20;**`import numpy as np`

- `import` is a Python keyword used to load a library.
- `numpy` is the library name.
- `as np` creates a short alias.

Instead of writing:

```
numpy.array([1, 2, 3])
```

We can write:

```
np.array([1, 2, 3])
```

**2.&#x20;**`import pandas as pd`

Imports Pandas.

`pd` is simply its conventional alias.

**3.&#x20;**`import matplotlib.pyplot as plt`

Matplotlib is a visualization library.

`pyplot` is its plotting interface, and `plt` is the conventional alias.

You'll use it for:

- Creating graphs.
- Setting graph dimensions.
- Adding titles.
- Displaying graphs.

**4.&#x20;**`import seaborn as sns`

Seaborn is built on top of Matplotlib.

It makes statistical graphs easier and provides attractive defaults.

For example:

```
sns.histplot(data)sns.boxplot(data=data)sns.heatmap(data)
```

**5.&#x20;**`import warnings`

Imports Python's warnings module.

**6.&#x20;**`warnings.filterwarnings("ignore")`

Suppresses warning messages.

Important: A warning is not necessarily an error. Suppressing every warning can hide useful information during ML development. It's better to understand warnings rather than always ignore them.

### **B. Configuring visualization**

```
sns.set_theme(style="whitegrid")pd.set_option("display.max_columns", 30)print("Setup done")
```

`sns.set_theme(style="whitegrid")`

Sets the default visual theme for Seaborn graphs.

`whitegrid` means:

- White background.
- Grid lines behind the graph.
- Easier comparison of values.

`pd.set_option("display.max_columns", 30)`

Controls how many DataFrame columns Pandas displays.

For example, if your dataset has 100 columns, Pandas may truncate its display. This setting allows up to 30 columns to be shown.

**Why do we need this setup?**

These commands configure our working environment. They don't train any ML model or modify the actual dataset.

## **0.2 NumPy — Arrays and vectorization**

You have already seen NumPy basics, so let's connect them to ML.

### **A. What is an array?**

```
a = np.array([1, 2, 3, 4, 5])print(a)print(a.shape)print(a.dtype)
```

An array is a data structure that stores numerical values.

Output:

```
[1 2 3 4 5]
(5,)
int64
```

Three important concepts:

- `a`: The actual data.
- `shape`: The dimensions of the data.
- `dtype`: The data type of its elements.

For ML, `shape` is especially important.

Suppose you have a dataset containing 1,000 houses and 4 features:

```
X = np.array([    [1000, 2, 5, 2015],    [1500, 3, 7, 2018],    [2000, 4, 8, 2020]])
```

Here:

- Each row represents one house.
- Each column represents a feature.
- Each house is one sample.

The shape is `(3, 4)`.

In ML, we generally represent feature data as:

\\[ X = (n\\\_samples,\ n\\\_features) \\]

For example:

\\[ X.shape = (1000,4) \\]

means 1,000 houses and 4 features.

### **B. Vectorization**

Your code:

```
a = np.array([1, 2, 3, 4, 5])print(a * 2)
```

Output:

```
[ 2  4  6  8 10]
```

Why does this happen?

Normally, with a Python list, you cannot directly multiply every element by 2 using `list * 2`.

```
numbers = [1, 2, 3]print(numbers * 2)
```

Output:

```
[1, 2, 3, 1, 2, 3]
```

It repeats the list.

But NumPy understands mathematical operations on arrays.

```
a * 2
```

means:

\\[ [1,2,3,4,5]\times 2 \\]

\\[ =[2,4,6,8,10] \\]

This is called **vectorization**.

Compare:

```
# Traditional Pythonresult = []for x in a:    result.append(x * 2)# NumPyresult = a * 2
```

Both produce the same result, but NumPy performs the operation using optimized numerical routines, usually much faster for large numerical arrays.

**Why does this matter in ML?**

Imagine you have one million data points and need to normalize them.

Instead of manually looping through every value, NumPy lets you perform operations on entire arrays.

This is one of the foundations of numerical ML computing.

### **C. Mean and standard deviation**

Your code:

```
print("mean / std =", a.mean(), "/", round(a.std(), 3))
```

**Mean**

Mean is the average of all values.

\\[ Mean = \frac{\sum x_i}{n} \\]

For your array:

\\[ Mean = \frac{1+2+3+4+5}{5}=3 \\]

**Standard deviation (**`std`**)**

Standard deviation measures how spread out values are around the mean.

For your data:

```
1, 2, 3, 4, 5
```

Mean = 3.

The values are relatively close to the mean.

Now consider:

```
1, 2, 3, 4, 100
```

Mean = 22.

The values are much more spread out.

Standard deviation helps quantify this spread.

`round(a.std(), 3)`

The `round()` function rounds a number.

- First argument: Number to round.
- Second argument: Decimal places.

Output:

```
mean / std = 3.0 / 1.414
```

One technical detail: NumPy's `std()` defaults to population standard deviation (`ddof=0`), whereas Pandas' `.std()` defaults to sample standard deviation (`ddof=1`). This difference matters when comparing results.

### **D. Two-dimensional arrays and matrices**

Your notebook:

```
M = np.array([    [1, 2, 3],    [4, 5, 6]])print(M.shape)print(M.T.shape)print(M[:, 1])print(M.mean(axis=0))
```

First, understand the matrix:

\\[ M = \begin{bmatrix} 1&2&3\\\ 4&5&6 \end{bmatrix} \\]

It has:

- 2 rows.
- 3 columns.
- 6 elements.

**1.&#x20;**`M.shape`

Returns:

```
(2, 3)
```

The first number represents rows, the second represents columns.

**2.&#x20;**`M.T`**&#x20;— Transpose**

Transpose exchanges rows and columns.

Original:

\\[ \begin{bmatrix} 1&2&3\\\ 4&5&6 \end{bmatrix} \\]

Transposed:

\\[ \begin{bmatrix} 1&4\\\ 2&5\\\ 3&6 \end{bmatrix} \\]

So:

```
M.T.shape
```

returns:

```
(3, 2)
```

**3.&#x20;**`M[:, 1]`**&#x20;— Slicing**

General syntax:

```
array[rows, columns]
```

- `:` means select everything.
- `1` means select the second column because Python indexing starts at zero.

Result:

```
[2, 5]
```

**4.&#x20;**`M.mean(axis=0)`

This calculates the mean of each column.

\\[ \begin{bmatrix} 1&2&3\\\ 4&5&6 \end{bmatrix} \\]

Results:

- First column: (1+4)/2 = 2.5
- Second column: (2+5)/2 = 3.5
- Third column: (3+6)/2 = 4.5

Output:

```
[2.5, 3.5, 4.5]
```

Remember:

| Axis     | Operation                                    |
| -------- | -------------------------------------------- |
| `axis=0` | Calculate down rows, one result per column   |
| `axis=1` | Calculate across columns, one result per row |

### **E. Measuring NumPy performance**

Your notebook also has this code:

```
import timebig = np.arange(1_000_000)t = time.time()_ = [x * 2 for x in big]loop_time = time.time() - tt = time.time()_ = big * 2np_time = time.time() - tprint(f"Python loop: {loop_time:.3f}s | NumPy vectorized: {np_time:.4f}s")
```

Let's understand this carefully.

**1.&#x20;**`import time`

Imports Python's time module.

We need it to measure execution time.

**2.&#x20;**`np.arange(1_000_000)`

Creates an array of numbers starting from 0 up to (but excluding) 1,000,000.

Equivalent to:

```
[0, 1, 2, 3, 4, ..., 999999]
```

Unlike `np.array()`, which takes existing data, `np.arange()` generates a sequence of numbers.

**3.&#x20;**`t = time.time()`

Returns the current time in seconds.

We store the starting time in `t`.

**4.&#x20;**`_ = [x * 2 for x in big]`

This is a Python list comprehension.

Equivalent to:

```
result = []for x in big:    result.append(x * 2)
```

What is `_`?

It is a valid Python variable name commonly used when we don't need to use the resulting value.

**5.&#x20;**`loop_time = time.time() - t`

Calculates how long the Python loop took.

**6.&#x20;**`np_time = time.time() - t`

Measures the NumPy vectorized multiplication time.

**7. f-string formatting**

```
f"Python loop: {loop_time:.3f}s"
```

An f-string lets us insert variable values inside strings.

`.3f` means display a floating-point number with 3 decimal places.

Example:

```
x = 1.234567print(f"{x:.3f}")
```

Output:

```
1.235
```

ML connection

This experiment demonstrates why NumPy is useful for large-scale numerical operations. The exact speedup depends on your computer, Python version, data type and operation. For rigorous benchmarking, repeat the measurement rather than relying on a single run.

## **0.3 Pandas — Working with datasets**

Now we move to one of the most important libraries in practical ML.

NumPy is excellent for numerical arrays, but real-world datasets usually look like Excel tables.

For example:

| Passenger | Age | Sex    | Fare  | Survived |
| --------- | --- | ------ | ----- | -------- |
| 1         | 22  | Male   | 7.25  | 0        |
| 2         | 38  | Female | 71.28 | 1        |
| 3         | 26  | Female | 7.92  | 1        |
| 4         | 35  | Male   | 53.10 | 0        |

Pandas makes working with such data easy.

### **A. Series vs DataFrame**

There are two important Pandas data structures.

**Series:** A single column of data.

```
ages = pd.Series([22, 38, 26, 35])
```

**DataFrame:** A complete table containing multiple columns.

```
data = {    "age": [22, 38, 26, 35],    "sex": ["male", "female", "female", "male"],    "fare": [7.25, 71.28, 7.92, 53.10]}df = pd.DataFrame(data)
```

Output:

|   | age | sex    | fare  |
| - | --- | ------ | ----- |
| 0 | 22  | male   | 7.25  |
| 1 | 38  | female | 71.28 |
| 2 | 26  | female | 7.92  |
| 3 | 35  | male   | 53.10 |

Here:

- Each row is one observation.
- Each column is one variable or feature.
- The numbers 0, 1, 2, 3 are row indexes.

**Important:** In ML, we commonly convert a DataFrame into feature data `X` and target data `y`.

### **B. Loading the Titanic dataset**

Your notebook:

```
df = sns.load_dataset("titanic")
```

What is happening?

- `sns` → Seaborn library.
- `load_dataset()` → Loads one of Seaborn's example datasets.
- `"titanic"` → Name of the dataset.
- `df` → Variable storing the resulting DataFrame.

The Titanic dataset contains information about passengers, including age, sex, passenger class, fare and whether they survived.

It is commonly used for learning classification and data preprocessing.

Note: Seaborn may need an internet connection the first time it downloads this dataset.

### **C. Understanding the dataset**

**1.&#x20;**`df.shape`

```
print(df.shape)
```

Returns:

```
(number_of_rows, number_of_columns)
```

This tells us how large our dataset is.

**2.&#x20;**`df.head()`

```
df.head()
```

Displays the first five rows by default.

You can also specify:

```
df.head(10)
```

This displays the first ten rows.

Why use it?

To quickly inspect the actual data and understand its structure.

**3.&#x20;**`df.info()`

```
df.info()
```

This is particularly important for ML.

It displays:

- Column names.
- Number of non-null values.
- Data types.
- Memory usage.

For example:

```
age          714 non-null float64
sex          891 non-null object
fare         891 non-null float64
survived     891 non-null int64
```

Notice:

`age` has only 714 non-null values, while the dataset has 891 rows.

That means:

\\[ 891-714=177 \\]

There are 177 missing age values.

This is one way to detect missing data.

**4.&#x20;**`df.describe()`

```
df.describe()
```

Generates statistical summaries of numerical columns.

For example:

| Statistic | Meaning                      |
| --------- | ---------------------------- |
| count     | Number of non-missing values |
| mean      | Average                      |
| std       | Standard deviation           |
| min       | Minimum                      |
| 25%       | First quartile               |
| 50%       | Median                       |
| 75%       | Third quartile               |
| max       | Maximum                      |

Let's understand quartiles.

Suppose ages are:

```
10, 20, 30, 40, 50
```

- Minimum = 10
- Median (50%) = 30
- Maximum = 50

The quartiles divide ordered data into four portions.

Why is this important?

Later, when we study outliers, we use the 25% and 75% values to calculate the IQR.

### **D. Important Pandas operations**

These operations will be used repeatedly in ML projects.

**1.&#x20;**`value_counts()`**&#x20;— Count categories**

```
print(df["sex"].value_counts())
```

First:

```
df["sex"]
```

Selects the `sex` column.

Then:

```
.value_counts()
```

Counts the frequency of each unique value.

Example:

```
male      577
female    314
```

Why is this useful?

Suppose you're building a classification model. You want to understand whether your dataset has balanced or imbalanced categories.

For example:

```
Spam       950
Not Spam    50
```

This is an imbalanced dataset.

**2.&#x20;**`loc`**&#x20;— Filter using labels or conditions**

Your code:

```
df.loc[    df["age"] > 60,    ["sex", "age", "survived"]].head()
```

Let's break it down.

```
df["age"] > 60
```

Creates a Boolean condition.

For each passenger:

- `True` if age is greater than 60.
- `False` otherwise.

Example:

```
[False, False, True, False, True]
```

Next:

```
df.loc[condition, columns]
```

The first argument selects rows.

The second argument selects columns.

So:

```
df.loc[df["age"] > 60, ["sex", "age", "survived"]]
```

Means:

Find passengers older than 60 and display only their sex, age and survival status.

Finally:

```
.head()
```

Displays the first five matching records.

**3.&#x20;**`groupby()`**&#x20;— Group and aggregate**

Your code:

```
df.groupby("sex")["survived"].mean()
```

This is an important operation.

Imagine these records:

| Sex    | Survived |
| ------ | -------- |
| Male   | 0        |
| Female | 1        |
| Female | 1        |
| Male   | 0        |
| Female | 0        |

First:

```
df.groupby("sex")
```

Groups passengers by sex.

Then:

```
["survived"]
```

Selects the survival column from each group.

Finally:

```
.mean()
```

Calculates the average survival value in each group.

Because survival is represented as 0 or 1:

- 0 = Did not survive.
- 1 = Survived.

The mean becomes the survival rate.

For example:

\\[ Female\ survival\ rate = \frac{1+1+0}{3}=0.667 \\]

\\[ Male\ survival\ rate = \frac{0+0}{2}=0 \\]

This is a powerful technique for understanding relationships in your data.

**4.&#x20;**`pivot_table()`**&#x20;— Two-dimensional aggregation**

Your notebook:

```
df.pivot_table(    values="survived",    index="pclass",    columns="sex",    aggfunc="mean")
```

This creates a summary table.

Understand the arguments:

| Argument  | Meaning                          |
| --------- | -------------------------------- |
| `values`  | Which column to calculate        |
| `index`   | Which variable forms the rows    |
| `columns` | Which variable forms the columns |
| `aggfunc` | What calculation to perform      |

Here:

- Rows = Passenger class.
- Columns = Sex.
- Values = Survival.
- Aggregation = Mean.

Conceptually, the output looks like:

| Passenger class | Female survival rate | Male survival rate |
| --------------- | -------------------- | ------------------ |
| 1               | High                 | Lower              |
| 2               | High                 | Lower              |
| 3               | Higher than male     | Lower              |

The actual numbers come from the dataset.

Why is this useful?

It helps us understand multiple features together.

For example, survival may depend on both passenger class and sex, not just one variable.

### **E.&#x20;**`loc`**&#x20;vs&#x20;**`iloc`

This is a frequently asked Python/Pandas interview question.

```
df.loc[0:5, ["age", "sex"]]
```

Selects using row labels and column names.

```
df.iloc[0:5, 0:3]
```

Selects using integer positions.

Remember:

- `loc` = label-based selection.
- `iloc` = integer-position-based selection.

One small but important difference: `.loc[0:5]` includes label 5, whereas `.iloc[0:5]` excludes position 5, just like normal Python slicing.

# **0.4 Data Visualization — Understanding graphs**

This is one of the most important sections for ML.

**Why do we need graphs before training a model?**

Imagine someone gives you a dataset with 10,000 rows.

You cannot understand all the patterns by simply printing the entire dataset.

Graphs help us identify:

- Distribution of values.
- Missing values.
- Outliers.
- Relationships between features.
- Imbalanced classes.
- Correlations.

Your notebook introduces four main types of graphs and one correlation heatmap.

Let's understand all of them.

## **Graph 1: Histogram — Understanding distribution**

Your code:

```
fig, ax = plt.subplots(2, 2, figsize=(13, 9))sns.histplot(    df["age"].dropna(),    bins=30,    kde=True,    ax=ax[0, 0])ax[0, 0].set_title("Histogram: Age distribution")
```

First, understand the purpose of a histogram.

A histogram tells us how frequently different numerical values occur.

For example, suppose we have these ages:

```
10, 12, 15, 18, 20, 21, 22, 25, 30, 35, 40
```

A histogram groups these ages into intervals and counts how many values fall into each interval.

[Exploratory Data Analysis (EDA) with Pandas, Matplotlib, and Seaborn | by Dhruv Parmar | Medium](https://images.openai.com/static-rsc-4/X0-0EF45NGucItp6xRQp7AUQm063iV3uLMJRNQPKS5SCCK9tQvG7hpJud-9OhXnkmwMLNDILpQaWjsn6iLd1bngTNb1196WYqTJPidddy4Q8hNxWAY5kJHCfn0Snex16yoRg7hRPiaef344bHgf3igqqplRjR3N6SNEiWXeMsXE?purpose=inline)

[dhruv4218.medium.com](https://dhruv4218.medium.com/exploratory-data-analysis-eda-with-pandas-matplotlib-and-seaborn-27769f0fe5f7?utm_source=chatgpt.com)

### **Let's understand every line.**

**1.&#x20;**`plt.subplots(2, 2, figsize=(13, 9))`

This creates a figure containing multiple plotting areas.

```
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
```

Arguments:

- `2` → Two rows of plots.
- `2` → Two columns of plots.
- `figsize=(13, 9)` → Overall figure width and height in inches.

Therefore:

\\[ 2 \times 2 = 4\ plots \\]

What are `fig` and `ax`?

- `fig` = The entire figure or canvas.
- `ax` = The individual plotting areas (axes).

Think of `fig` as a page and `ax` as four separate spaces on that page.

**2.&#x20;**`sns.histplot()`

This creates a histogram.

```
sns.histplot(    df["age"].dropna(),    bins=30,    kde=True,    ax=ax[0, 0])
```

Arguments:

- `df["age"]` → Select age column.
- `.dropna()` → Remove missing values for this visualization.
- `bins=30` → Divide the age range into 30 intervals.
- `kde=True` → Overlay a smooth density curve.
- `ax=ax[0, 0]` → Draw the graph in the first row, first column.

What is KDE?

KDE stands for **Kernel Density Estimation**.

It creates a smooth estimate of the distribution of data.

Think of it as a smoothed version of the histogram.

The histogram uses bars; KDE uses a continuous curve.

**3.&#x20;**`ax[0, 0].set_title()`

Sets the title of that particular graph.

The indexing works like:

| Position   | Graph        |
| ---------- | ------------ |
| `ax[0, 0]` | Top-left     |
| `ax[0, 1]` | Top-right    |
| `ax[1, 0]` | Bottom-left  |
| `ax[1, 1]` | Bottom-right |

**How to read a histogram:**

- X-axis = Numerical value (age).
- Y-axis = Frequency (number of passengers).
- Taller bar = More observations in that interval.
- Shorter bar = Fewer observations.

**ML application:**

Histograms help us understand whether a feature is normally distributed, skewed, or contains unusual values.

For example, income often has a long right tail because a small number of people earn much more than the majority.

This becomes important when we study transformations in Part 2.

## **Graph 2: Countplot — Counting categories**

Your code:

```
sns.countplot(    data=df,    x="sex",    hue="survived",    ax=ax[0, 1])ax[0, 1].set_title("Countplot: Survival by sex")
```

[Automated Target Variable Analysis - AutoGluon 0.8.2 documentation](https://images.openai.com/static-rsc-4/eqIoOnzpY-OOea_7dCoZSHjIe_jNPnFsvoVY4SRkG4Jilhlgmg_laO_rIDHgMwcwblLXTY_35JaNFjUvNJblHOgJCpBWu8UR0bA6ICJvAkU1VMQLkMMlhVrzLLYKVEQcd0SWAoaQlmLwLU6Yeffx67gykMh8Kv8r1LrSGL7p50I?purpose=inline)

[auto.gluon.ai](https://auto.gluon.ai/0.8.2/tutorials/eda/eda-auto-target-analysis.html?utm_source=chatgpt.com)

Let's understand it.

**1.&#x20;**`data=df`

Tells Seaborn which DataFrame contains the data.

**2.&#x20;**`x="sex"`

The X-axis represents the sex category.

**3.&#x20;**`hue="survived"`

This is particularly interesting.

`hue` adds another categorical dimension using different colors.

Here:

- One color represents survived = 0.
- Another color represents survived = 1.

**4.&#x20;**`ax=ax[0, 1]`

Draws the graph in the top-right plotting area.

### **What does this graph tell us?**

It displays the number of male and female passengers in each survival category.

We can compare:

- How many males survived?
- How many females survived?
- How many males did not survive?
- How many females did not survive?

**Why is this useful in ML?**

It helps us understand the relationship between categorical features and the target variable.

Here, `survived` is our target.

We can visually identify whether `sex` appears to be predictive of survival.

Important distinction: A countplot shows counts, not percentages. If group sizes differ, a higher bar does not automatically mean a higher survival probability.

## **Graph 3: Boxplot — Understanding outliers**

Your code:

```
sns.boxplot(    data=df,    x="pclass",    y="fare",    ax=ax[1, 0])ax[1, 0].set_title("Boxplot: Fare by class")
```

[Understanding Boxplots - KDnuggets](https://images.openai.com/static-rsc-4/bYZpdG5p2WCAqPP0CN5M_ZtBoWVfoV1Z5Fdw0IK-j2HEx8-T4GNvuMJvrUnJczHysl8N5co6AXG3kfqdQkMnTWnjdTjaeG86Zsh5xl-JWBGlnlPdhcfJAXNbfUBp2m9zAKGI8aeyYp3bAzHQvdjeFdgo5CbPR5RdgTc2MCqLMeo?purpose=inline)

[kdnuggets.com](https://www.kdnuggets.com/2019/11/understanding-boxplots.html?utm_source=chatgpt.com)

This graph is extremely important because we'll use it when studying outliers.

A boxplot displays five important statistical concepts.

1. Minimum non-outlier value.
2. First quartile (Q1).
3. Median (Q2).
4. Third quartile (Q3).
5. Maximum non-outlier value.

Let's understand them.

Suppose we have:

```
10, 20, 30, 40, 50, 60, 70
```

- Q1 = 20
- Median = 40
- Q3 = 60

The Interquartile Range is:

\\[ IQR=Q3-Q1 \\]

\\[ IQR=60-20=40 \\]

The box represents Q1 to Q3.

The line inside the box represents the median.

The whiskers extend to the most extreme observations within the usual IQR fences.

Values outside the fences are displayed as individual points.

### **Understanding your code**

**1.&#x20;**`data=df`

The DataFrame.

**2.&#x20;**`x="pclass"`

Passenger class is on the X-axis.

**3.&#x20;**`y="fare"`

Ticket fare is on the Y-axis.

**4.&#x20;**`ax=ax[1, 0]`

Draws it in the bottom-left position.

### **What can we learn?**

We can compare ticket fares across passenger classes.

We can also identify unusually expensive tickets.

**ML application:**

Outliers can affect:

- Linear regression.
- KNN.
- K-Means.
- Distance-based algorithms.

We'll learn how to detect and handle them in Part 2.

## **Graph 4: Scatterplot — Relationship between two numerical features**

Your code:

```
sns.scatterplot(    data=df,    x="age",    y="fare",    hue="survived",    ax=ax[1, 1])ax[1, 1].set_title("Scatter: Age vs Fare")
```

[Seaborn for Data Analysis | Resagratia Data Analytics And Data Science Bootcamp](https://images.openai.com/static-rsc-4/zq2CvozSNrhqRPMG3vhqEAaY1QdK1jEvAOreX-ijWu3JEwUuV2FLYzXc6PGzE14ZurRSVM-e6xpTvBqQvAkpRwHODFe3pfLE5bRCHyuM42nCPT-AeHPWmDBxl0gUWE4SO0C07tzGcU0uJkQEQPGVA5JnqYGqYZtW4R7RLdTHKT8?purpose=inline)

[resagratia.com](https://resagratia.com/resources/blog/seaborn-for-data-analysis?utm_source=chatgpt.com)

A scatterplot displays individual observations as points.

Each point represents one passenger.

- X-axis = Age.
- Y-axis = Fare.
- Color = Survival status.

For example:

```
Passenger A:
Age = 25
Fare = 50
Survived = 1
```

This passenger is represented by a point at:

\\[ (25,50) \\]

### **What can we understand?**

We can examine:

- Whether fare increases with age.
- Whether survivors are distributed differently.
- Whether certain groups overlap.
- Whether there are unusual observations.

### **Understanding scatterplot patterns**

**Positive relationship**

[Lesson 9 — Correlation | High School Statistics Textbook](https://images.openai.com/static-rsc-4/8c3HCxHSR70HTYUFOxq03PqwxJbZ7HHeOXun7DKrsyHj6cX7eyClolBbjzxhGGOjyvrpWMNJzhxneejNbIzEpa92saV7ZhZE01m8AlzPq85eO2ez8-SwedUr0S2c0PXkrTqj7w-xRsmCcyxsTP5WtGX_DkfWrZ92gu5l96_0iX4?purpose=inline)

As X increases, Y generally increases.

**Negative relationship**

[Graphiques de dispersion: Maths, Sciences | StudySmarter](https://images.openai.com/static-rsc-4/HSXo8-SJ94kxI3cOpp1Y5RruyHgtcQ49OvvjpF5BlFYMsVSG1vhrr-e7sxUNwJ90-13HNdLofkUWH3zQ8xH4_hyZR_yh9EMPvOeXSnrRLGgpWR6shB6Dw48Hu46PYlXYjP5RfiDaSb89c0psFtacnCoLEyjAQbj4GfiUewkIdyw?purpose=inline)

As X increases, Y generally decreases.

**No clear linear relationship**

[What is Diversification and How Does it Work? — Financial IQ by Susie Q](https://images.openai.com/static-rsc-4/REsd1A0tFnc3IFfoBj5WL7PFgWcevvVJJ6ispo0OLA8IFG4nTdhrbYk-6L3Cd2sp9GAnF4hizQ6iWR0RqqS-Phgj9EbOtQPPLi7cyFI3ubw-iPw3caJ_NNHYcTHmah5-bIwV6JAMfiIlYI1Gx6rQTrxrB8V9izNRVDeup-XlQKk?purpose=inline)

No clear upward or downward linear pattern.

Scatterplots are especially useful for understanding feature relationships before training a model.

## **Putting the four graphs together**

Your notebook uses:

```
plt.tight_layout()plt.show()
```

`plt.tight_layout()`

Adjusts spacing between the four graphs so that titles and labels don't overlap.

`plt.show()`

Displays the complete figure.

So the first visualization section generates one figure containing:

## **Titanic dataset — Four visualizations**

[The Ultimate Guide to Data Distributions: Skewness, Centering, and Spread Made Simple | by Vikash Singh | Medium](https://images.openai.com/static-rsc-4/5Y2Qc4NjRdTmMKN62Tkj7IC7Dby1mxyHZTEE8PprKMPvNZAQIRf-Fzve9ff9D4_5MIZYyqnSBVR1fGfQPwkw00InyVOvi6CBaJrZ9eRccXUN_kx9ffwJHGDlHHdXdPifFydQxocyTH7UUITevzDKnnniYPTNU8NHGEYKkJFhFNI?purpose=inline)

**Top-left**

Age distribution

[Titanic Survival Prediction — A Complete Data Science Project | by Christos Papakostas | Medium](https://images.openai.com/static-rsc-4/wfRlVFQ_o79b_bxIaPtUNs_7s9w7i1BUtXrQwnp9jPomCJkJ1GyfIawddbWgp8B1FrPdHj8L8K_QN1xQNec2kTK28xAWhTlImuOK61fHvKqj5IQNcxiduE4sxGHh6sYBwG-t47EK5rxoCiuIiZK38So3uXyN96fvWbho2cZ4LAI?purpose=inline)

**Top-right**

Survival by sex

[Titanic Dataset - David Burn](https://images.openai.com/static-rsc-4/PvjwwGqt6mFwV08fFlNhsToNwxEpi88qyVRMlMgkYhIZGQzEhF4yaFC_rzlbrA-gwkbf4K0qjZdwnqtENuo9dIh0geucHJgesxmDyGvdEJm-NGxaZqe3WiyX8a9p2RuQIPTPCDnAYQRDFWykpgpQrj9DkBlbLLrQ3dLgxYlP8LI?purpose=inline)

**Bottom-left**

Fare outliers by class

[5  Descriptive Statistics – ABC of Statistics for Data Science and Machine Learning](https://images.openai.com/static-rsc-4/zEAlRHAzvo336aazJAkCwI5Al2CrGW7kYMVg4W5uUzIiywpbW_Uzw1M3fJgW6radOD3yTouM_7QZdv0U7ZXsLXTdMphDCa6nOVGxP0krgLMQjmHHry6iExRQWiI6_uHtFZiRM5ymDGJPCroalWaI_am-a3zDxZGDLHbWglfAHvU?purpose=inline)

**Bottom-right**

Age vs fare

These are illustrative examples of the four plot types, not the exact output generated by running your notebook.

## **0.5 Correlation heatmap**

Now comes another important graph.

Your notebook:

```
corr = df[    ["survived", "pclass", "age", "sibsp", "parch", "fare"]].corr()plt.figure(figsize=(7, 5))sns.heatmap(    corr,    annot=True,    cmap="coolwarm",    center=0,    fmt=".2f")plt.title("Correlation heatmap")plt.show()
```

First, what is correlation?

Correlation measures the strength and direction of a linear relationship between two numerical variables.

Its value ranges from:

\\[ -1 \leq r \leq +1 \\]

| Correlation | Interpretation                       |
| ----------- | ------------------------------------ |
| +1          | Perfect positive linear relationship |
| +0.8        | Strong positive relationship         |
| 0           | No linear correlation                |
| -0.8        | Strong negative relationship         |
| -1          | Perfect negative linear relationship |

### **A.&#x20;**`df[[...]]`

```
df[["survived", "pclass", "age", "sibsp", "parch", "fare"]]
```

Selects only the specified columns.

Why?

Because we want to calculate correlations between these numerical features.

### **B.&#x20;**`.corr()`

```
corr = selected_columns.corr()
```

Calculates the pairwise Pearson correlation coefficients by default.

For example:

- Age vs Fare.
- Age vs Survival.
- Fare vs Survival.
- Passenger class vs Fare.

The result is a correlation matrix.

### **C.&#x20;**`plt.figure(figsize=(7, 5))`

Creates a new figure of width 7 inches and height 5 inches.

### **D.&#x20;**`sns.heatmap()`

```
sns.heatmap(    corr,    annot=True,    cmap="coolwarm",    center=0,    fmt=".2f")
```

Let's understand every argument.

| Argument          | Meaning                               |
| ----------------- | ------------------------------------- |
| `corr`            | Correlation matrix to visualize       |
| `annot=True`      | Display numbers inside cells          |
| `cmap="coolwarm"` | Color scheme                          |
| `center=0`        | Center the color scale at zero        |
| `fmt=".2f"`       | Display numbers with 2 decimal places |

[Pandas & Seaborn - A guide to handle & visualize data in Python | Tryolabs](https://images.openai.com/static-rsc-4/8Hc818hjeFsa1Vo_re4Jo_jU62TweViD8Tka9oGcOyMP7DhFue16Nod2P6EIOv21xOrh1on_-9UbN3rHeyKP_cLwUIoDflSf50qWKJOoZUwWSlO0pL8_P9E4zgc0fEWKkfCQhNGQpnWeda0JfN6bG1MRoudQ36VhZxDaCWG6Xyc?purpose=inline)

[tryolabs.com](https://tryolabs.com/blog/2017/03/16/pandas-seaborn-a-guide-to-handle-visualize-data-elegantly?utm_source=chatgpt.com)

### **E. How to read the heatmap**

- Every row and column represents a feature.
- Each cell represents the correlation between two features.
- The diagonal is always 1 because each feature is perfectly correlated with itself.
- Colors help distinguish positive and negative correlations.

For example:

**Pclass vs Fare**

Passenger classes are numbered:

- 1 = First class.
- 2 = Second class.
- 3 = Third class.

As the class number increases, fares generally decrease.

Therefore, their correlation is negative.

**Important: Correlation does not mean causation.**

If two variables are correlated, it does not prove that one causes the other.

Also, correlation close to zero does not necessarily mean there is no relationship at all. There may be a nonlinear relationship that Pearson correlation cannot capture.

### **Why correlation matters in ML**

Correlation helps us:

- Understand relationships between features.
- Identify highly correlated features.
- Detect possible multicollinearity.
- Understand how features relate to a numerical target.

However, don't blindly remove features just because their correlation is high or low. A feature with low linear correlation can still be useful to a nonlinear model.

# **Module 1: Machine Learning Foundations**

Now that we understand how to load, inspect and visualize data, let's understand what machine learning actually does.

## **1.1 What is Machine Learning?**

Machine Learning is a way of teaching computers to learn patterns from data instead of manually writing every rule.

Let's compare traditional programming and machine learning.

### **Traditional programming**

Suppose we want to identify spam emails.

We manually write rules:

```
if "win money" in email:    result = "spam"elif "lottery" in email:    result = "spam"else:    result = "not spam"
```

We provide:

\\[ Rules + Data \rightarrow Answers \\]

The problem?

Real-world spam emails can use thousands of different patterns. Writing every rule manually becomes difficult.

### **Machine Learning**

Instead, we provide:

- Thousands of emails.
- Their correct labels (spam or not spam).

The model learns patterns from the examples.

\\[ Data + Correct\ Answers \rightarrow Learned\ Rules \\]

After training, the model can predict whether a new email is spam.

**Traditional programming**

Rules + Data

Output

**Machine learning**

Training data + Correct labels

Learning algorithm

Trained model

Predictions on new data

## **1.2 AI vs ML vs Deep Learning**

Your notes contain:

\\[ AI \supset ML \supset Deep\ Learning \\]

This means:

- AI is the broadest field.
- ML is a subset of AI.
- Deep Learning is a subset of ML.

[AI、マシンラーニング、およびディープラーニングの違い | iSUS](https://images.openai.com/static-rsc-4/O-nMOunQHYsEEjy4ub9yIF86SkLzqrP8Zb8FuDKLry70MlDyj2J7MHG7RxWFsk-AeRsEOJzIgbXCyzBHYWn6b6M6AgDvqbiRM4jm3TQGUVeiRMDTtjtsKEnXbQCJ5cYr-jz6bFRqMIhXeaVK6RPQiWWu-5sPQsJTWkUhKoeqU6A?purpose=inline)

[isus.jp](https://www.isus.jp/machine-learning/difference-between-ai-ml-dl/?utm_source=chatgpt.com)

**Artificial Intelligence (AI)**

Making machines perform tasks that generally require human-like intelligence.

Examples:

- Planning.
- Reasoning.
- Language understanding.
- Decision-making.

**Machine Learning (ML)**

A subset of AI where systems learn patterns from data.

Examples:

- Predicting house prices.
- Fraud detection.
- Customer churn prediction.

**Deep Learning (DL)**

A subset of ML based on multi-layer neural networks.

Examples:

- Image recognition.
- Speech recognition.
- Large language models.

Your current focus on GenAI also connects to this hierarchy: modern LLMs are generally based on deep learning architectures, particularly Transformers.

## **1.3 Important ML vocabulary**

This is probably the most important conceptual section in Module 1.

Let's use one common example: house-price prediction.

Suppose we have this dataset:

| Size (sq ft) | Bedrooms | Age of house | Price    |
| ------------ | -------- | ------------ | -------- |
| 1000         | 2        | 10           | ₹40 lakh |
| 1500         | 3        | 5            | ₹65 lakh |
| 2000         | 4        | 2            | ₹90 lakh |
| 1200         | 2        | 8            | ₹48 lakh |

### **A. Sample / Row / Observation**

One row represents one observation.

For example:

```
1000, 2, 10, 40 lakh
```

This represents one house.

So:

- 1 row = 1 sample.
- 1,000 rows = 1,000 samples.

### **B. Feature (X)**

Features are the input variables used to make a prediction.

In our example:

```
Size
Bedrooms
Age of house
```

These are the features.

We represent them as:

\\[ X = \begin{bmatrix} 1000&2&10\\\ 1500&3&5\\\ 2000&4&2\\\ 1200&2&8 \end{bmatrix} \\]

Notice that the target price is not included in X.

### **C. Target (y)**

The target is the value we want the model to predict.

In this example:

```
Price
```

We represent it as:

\\[ y = \begin{bmatrix} 40\\\ 65\\\ 90\\\ 48 \end{bmatrix} \\]

Therefore:

- X = Input features.
- y = Correct answers / target values.

### **D. Model**

A model is a mathematical function that learns the relationship between X and y.

We can represent it as:

\\[ \hat{y}=f(X) \\]

Here:

- \\(X\\) = Input.
- \\(f\\) = Learned function.
- \\(\hat y\\) = Predicted output.

For example:

Input:

```
Size = 1500
Bedrooms = 3
Age = 5
```

Prediction:

```
Price = ₹63 lakh
```

The model is estimating the price using the patterns it learned during training.

### **E. Parameters vs Hyperparameters**

These two concepts are frequently confused.

**Parameters**

These are learned by the model during training.

For example, in linear regression:

\\[ y = wx+b \\]

- `w` = Weight / slope.
- `b` = Bias / intercept.

The model learns these values from the training data.

**Hyperparameters**

These are settings selected by us before training.

Examples:

| Algorithm      | Hyperparameter            |
| -------------- | ------------------------- |
| KNN            | Number of neighbors (`k`) |
| Decision Tree  | Maximum depth             |
| Random Forest  | Number of trees           |
| Neural Network | Learning rate, batch size |

Remember:

- Parameters = Learned by the model.
- Hyperparameters = Configured by us.

### **F. Training (**`fit`**)**

Training means allowing the model to learn patterns from the training data.

```
model.fit(X_train, y_train)
```

The model uses the inputs and their correct answers to learn.

### **G. Inference / Prediction (**`predict`**)**

After training, we provide new data.

```
model.predict(X_new)
```

The model produces predictions for previously unseen inputs.

This is called inference.

## **1.4 Types of Machine Learning**

There are three major categories.

### **A. Supervised Learning**

Labeled data

In supervised learning, the dataset contains both:

- Input features (X).
- Correct output (y).

Example:

| House size | Bedrooms | Price   |
| ---------- | -------- | ------- |
| 1000       | 2        | 40 lakh |
| 1500       | 3        | 65 lakh |
| 2000       | 4        | 90 lakh |

We already know the correct prices.

The model learns the relationship between house details and price.

There are two main types.

**1. Regression**

Used when the output is a continuous numerical value.

Examples:

- House price prediction.
- Salary prediction.
- Temperature prediction.

**2. Classification**

Used when the output is a category.

Examples:

- Spam / Not spam.
- Fraud / Not fraud.
- Disease / No disease.
- Cat / Dog.

Classification can be:

- Binary classification: Two classes.
- Multiclass classification: Three or more classes.

**Regression vs Classification**

[What Is Regression Analysis? | Sigma](https://images.openai.com/static-rsc-4/k7dGMMyWByMQYBW2BlcjUpWHSy44NY8n-dHYZ4yX4mrGBMK9vL4dg9a338flw62hYedL7oVO2nYFXd22dWsjnFFHFI2rAWKLv23N4WYCTe7fn3xRscGv0hfy0RCauNk1PEOonrgSuuvFiyGv8jg0giiHmFGxlslkHozuX2Dl4UM?purpose=inline)

**Regression**

Predict a numerical value.

[Plotting the decision boundary of a logistic regression model](https://images.openai.com/static-rsc-4/gZBvn2zWkIpg55qzB2xO_0aJxMqp9gnmlkykp3RMw8bYX1WJ_oWuA4Arz_WEHeVMpUzG_xT6yn9sLmRJMed7adzE8oE8ykHodCXhmI-VjTYTqHQMZB2l9F4LU4oGEjr6uR5NYnECGuoK1USgw-tj4Ccr36nf57NleYGTUVX7Zug?purpose=inline)

**Classification**

Predict a class/category.

### **B. Unsupervised Learning**

Unlabeled data

Here, we provide only input data (X).

There are no correct answers (y) provided to the algorithm.

The model tries to discover hidden structures or patterns.

Example:

Suppose an e-commerce company has customer data:

| Customer | Monthly spending | Purchases |
| -------- | ---------------- | --------- |
| A        | 500              | 2         |
| B        | 600              | 3         |
| C        | 5000             | 20        |
| D        | 5500             | 25        |

We don't provide customer groups.

An unsupervised algorithm may discover:

- Low-spending customers.
- High-spending customers.

This is called clustering.

Two important techniques:

**1. Clustering**

Groups similar data points together.

Examples:

- K-Means.
- DBSCAN.

**2. Dimensionality Reduction**

Reduces the number of features while preserving as much useful information as possible.

Example:

\- PCA (Principal Component Analysis).

### **C. Reinforcement Learning**

Reward-based learning

Here, an agent learns through interaction with an environment.

The agent performs actions and receives rewards or penalties.

Important vocabulary:

| Term        | Meaning                  |
| ----------- | ------------------------ |
| Agent       | Learner / decision-maker |
| Environment | Where the agent operates |
| State       | Current situation        |
| Action      | Decision taken           |
| Reward      | Feedback received        |

Example: A game-playing AI.

1. Agent observes the current game state.
2. Agent takes an action.
3. Environment changes.
4. Agent receives a reward or penalty.
5. Agent improves its decision-making over time.

[Markov Decision Processes and Value Functions](https://images.openai.com/static-rsc-4/7-foAgJIfBomSJeOSC3cA0K_5g73L5v3IeGt6R_jxeMTCm1sbc13hmw8SJF_02Hjdcrog7LKggqKUGjc23x-sdWw5DI5NlicJBAjQLhOzJEkPvEqkgKJQ6QwIMbJA-b3BINbOWZ-owI6vsKRYT44mh_z9RTp-DUyqrEPSPI6HkU?purpose=inline)

[dailydoseofds.com](https://www.dailydoseofds.com/rl-course-part-2/?utm_source=chatgpt.com)

## **1.5 Standard ML workflow**

Your notebook:

```
1. Define problem
2. Collect data
3. EDA (explore)
4. Clean / preprocess
5. Split train / test
6. Train model
7. Evaluate
8. Tune
9. Deploy & monitor
```

Let's understand the complete process.

1. **Define problem**

   Decide what you want to predict or discover.
2. **Collect data**

   Gather data from databases, APIs, CSV files, etc.
3. **EDA (Exploratory Data Analysis)**

   Understand the data using statistics and graphs.
4. **Preprocessing**

   Handle missing values, outliers, encoding and scaling.
5. **Train/test split**

   Separate data for training and final evaluation.
6. **Train model**

   Let the algorithm learn from training data.
7. **Evaluate**

   Measure how well the model performs.
8. **Tune**

   Improve performance by adjusting hyperparameters and other choices.
9. **Deploy and monitor**

   Put the model into production and monitor its performance.

For an AI Software Engineer, the final stages are especially important because a model that works in a notebook must still be converted into a reliable production system.

## **1.6 Train/Test Split — A critical ML concept**

Let's understand why we need to split our data.

Suppose you have 100 questions for an exam.

You study all 100 questions and then take a test containing exactly those same questions.

You may score 100%, but does that prove you understand the subject?

Not necessarily. You may have memorized the answers.

The same problem occurs in machine learning.

If we train and evaluate a model on the same data, it may simply memorize the training examples.

We need unseen data to estimate how well it generalizes.

### **Training set**

The data used by the model to learn.

Usually around 70–80%.

### **Test set**

Data kept separate from training and used for final evaluation.

Usually around 20–30%.

### **Validation set**

A separate dataset used during model development for choosing hyperparameters and comparing models.

A common approach:

**Example: 1,000 observations**

**Training 70%**

**Validation**

**Test**

700 rows

150 rows

150 rows

Illustrative three-way split. Your notebook initially uses a simpler 80% training / 20% test split.

### **Understanding&#x20;**`train_test_split()`

Your notebook:

```
from sklearn.model_selection import train_test_splitX_train, X_test, y_train, y_test = train_test_split(    X,    y,    test_size=0.2,    random_state=42,    stratify=y)
```

Let's break this down.

**1. Importing the function**

```
from sklearn.model_selection import train_test_split
```

- `sklearn` = Scikit-learn library.
- `model_selection` = Module containing tools for splitting data and model selection.
- `train_test_split` = Function that divides data into subsets.

**2.&#x20;**`X`**&#x20;and&#x20;**`y`

Remember:

- `X` = Features.
- `y` = Target.

We must split them together so that each feature row remains associated with its correct target.

**3.&#x20;**`test_size=0.2`

Means 20% of the data is reserved for testing.

The remaining 80% is used for training.

**4.&#x20;**`random_state=42`

The splitting process involves randomness.

`random_state` fixes the random seed so that the split can be reproduced.

Why 42?

There is nothing special about 42. You could use 10, 100 or 123.

The important thing is to use the same seed when you want to reproduce the same split.

**5.&#x20;**`stratify=y`

This is especially important for classification.

Suppose your dataset contains:

```
Class 0: 80%
Class 1: 20%
```

We want the training and testing sets to maintain approximately the same class proportions.

Without stratification, random splitting might produce an unrepresentative test set, particularly with smaller or imbalanced datasets.

`stratify=y` helps preserve those proportions.

**6. Four output variables**

```
X_train, X_test, y_train, y_test
```

| Variable  | Contains          |
| --------- | ----------------- |
| `X_train` | Training features |
| `X_test`  | Testing features  |
| `y_train` | Training labels   |
| `y_test`  | Testing labels    |

### **Why do we split X and y together?**

Consider:

| House | Size | Actual price |
| ----- | ---- | ------------ |
| A     | 1000 | 40 lakh      |
| B     | 1500 | 65 lakh      |
| C     | 2000 | 90 lakh      |

If the first feature row belongs to House A, its target must also belong to House A.

If we independently shuffle X and y, their relationship gets destroyed.

`train_test_split(X, y)` handles the splitting together.

## **1.7 First ML dataset — Iris**

Now we finally train an actual ML model.

The Iris dataset is a classic beginner dataset.

It contains:

- 150 flower samples.
- 4 numerical features.
- 3 flower species.

Our task is to predict the flower species using its measurements.

### **A. Loading the dataset**

```
from sklearn.datasets import load_irisiris = load_iris(as_frame=True)
```

`load_iris`

Imports Scikit-learn's built-in Iris dataset loader.

`as_frame=True`

Requests the dataset in Pandas DataFrame format rather than only NumPy arrays.

`iris`

Stores the complete dataset object.

It contains:

- Feature data.
- Target labels.
- Target names.
- Feature names.
- Dataset description.

### **B. Separating X and y**

```
X, y = iris.data, iris.target
```

This is Python's multiple assignment.

Equivalent to:

```
X = iris.datay = iris.target
```

`X` contains four features:

1. Sepal length.
2. Sepal width.
3. Petal length.
4. Petal width.

`y` contains the target species encoded as numbers.

| Encoded target | Species    |
| -------------- | ---------- |
| 0              | Setosa     |
| 1              | Versicolor |
| 2              | Virginica  |

The model learns to predict 0, 1 or 2.

### **C. Inspecting the data**

```
print("X shape:", X.shape)print("y shape:", y.shape)print("Classes:", list(iris.target_names))X.head()
```

Expected shapes:

```
X shape: (150, 4)
y shape: (150,)
```

Why?

- 150 flower samples.
- 4 input features.
- 150 corresponding target labels.

`list(iris.target_names)` converts the target-name array into a regular Python list.

`X.head()` shows the first five flower records.

### **D. Understanding the pairplot**

Your notebook:

```
plot_df = iris.frame.copy()plot_df["species"] = plot_df["target"].map(    dict(enumerate(iris.target_names)))sns.pairplot(    plot_df.drop(columns="target"),    hue="species",    palette="viridis",    height=2.2)plt.suptitle(    "Iris: setosa is easy to separate, the other two overlap a bit",    y=1.02)plt.show()
```

This is one of the most useful visualizations for understanding multiple features together.

[Bài 7: Trực quan hoá dữ liệu với Matplotlib và Seaborn](https://images.openai.com/static-rsc-4/XB1s5Yz-emJKaOyEJCEJkJEcT0sMDDAE1UKxubnm4d7w1_jNjWH5yJc4VGfbZf-rANO1wgMMRKBc9-DgX6nz6R_FBEx5tX43XvRJoaROxLCAETjAxKX79uwySAaoy_Xpyr4tlbDrVuHSSwJfxlgUlXcQ3_MbnKNZNpnaZDcP-0E?purpose=inline)

[zootopi.dev](https://www.zootopi.dev/docs/tutorial/python/09.visualization?utm_source=chatgpt.com)

Let's understand every line.

**1.&#x20;**`plot_df = iris.frame.copy()`

- `iris.frame` contains features and target in one DataFrame.
- `.copy()` creates an independent copy.

Why copy?

Because we want to modify the visualization DataFrame without changing the original dataset.

**2. Creating readable species names**

```
plot_df["species"] = plot_df["target"].map(    dict(enumerate(iris.target_names)))
```

First:

```
enumerate(iris.target_names)
```

Produces pairs:

```
(0, 'setosa')
(1, 'versicolor')
(2, 'virginica')
```

Then:

```
dict(...)
```

Converts them into a dictionary:

```
{    0: "setosa",    1: "versicolor",    2: "virginica"}
```

Finally:

```
plot_df["target"].map(dictionary)
```

Replaces numerical labels with readable species names.

For example:

```
0 -> setosa
1 -> versicolor
2 -> virginica
```

This makes the visualization easier to understand.

**3.&#x20;**`drop(columns="target")`

Removes the original numerical target column from the DataFrame passed to the plotting function.

We already have a readable `species` column, so we don't need both.

**4.&#x20;**`sns.pairplot()`

A pairplot creates multiple plots showing relationships between pairs of features.

Arguments:

- First argument = DataFrame to visualize.
- `hue="species"` = Use species to distinguish observations by color.
- `palette="viridis"` = Color scheme.
- `height=2.2` = Height of each subplot in inches.

### **How to read a pairplot**

There are two kinds of graphs inside it.

**Diagonal graphs**

These are histograms or distributions for individual features.

For example:

- Sepal length distribution.
- Sepal width distribution.
- Petal length distribution.
- Petal width distribution.

**Off-diagonal graphs**

These are scatterplots comparing two features.

For example:

- Sepal length vs Sepal width.
- Petal length vs Petal width.
- Sepal length vs Petal width.

### **What should you observe?**

The Setosa species is relatively easy to separate from the other two using petal measurements.

Versicolor and Virginica overlap more.

This gives us an intuition that:

- Some features are more informative than others.
- Some classes are easier to distinguish.
- Classification boundaries may not be equally easy for every class.

**Why is this important?**

Before training a model, visualizations help us understand whether the features contain useful information for the prediction task.

### **E. Splitting Iris into train and test**

```
from sklearn.model_selection import train_test_splitX_train, X_test, y_train, y_test = train_test_split(    X,    y,    test_size=0.2,    random_state=42,    stratify=y)
```

This is the same splitting function we discussed earlier.

Here:

\\[ 150 \times 0.8 = 120 \\]

Training samples = 120.

\\[ 150 \times 0.2 = 30 \\]

Testing samples = 30.

Because the dataset has 50 samples per species, stratification maintains approximately:

| Set      | Setosa | Versicolor | Virginica |
| -------- | ------ | ---------- | --------- |
| Training | 40     | 40         | 40        |
| Testing  | 10     | 10         | 10        |

### **F. Inspecting the split**

```
print("Train:", X_train.shape)print("Test:", X_test.shape)print(    "Class counts in train:",    y_train.value_counts().sort_index().to_dict())print(    "Class counts in test:",    y_test.value_counts().sort_index().to_dict())
```

Let's understand the additional methods.

- `value_counts()` → Counts the number of occurrences of each class.
- `sort_index()` → Sorts the class labels in ascending order.
- `to_dict()` → Converts the result into a Python dictionary.

Expected output:

```
Train: (120, 4)
Test: (30, 4)

Class counts in train:
{0: 40, 1: 40, 2: 40}

Class counts in test:
{0: 10, 1: 10, 2: 10}
```

This confirms that our split is balanced.

## **1.8 ML in four lines — Scikit-learn pattern**

This is probably the most important coding pattern to remember.

Almost all standard Scikit-learn estimators follow this structure:

```
model = Model(hyperparameters)model.fit(X_train, y_train)predictions = model.predict(X_test)score = model.score(X_test, y_test)
```

Let's understand each step.

### **Step 1: Create the model**

```
model = Model(hyperparameters)
```

We create an instance of the algorithm.

For example:

```
from sklearn.neighbors import KNeighborsClassifiermodel = KNeighborsClassifier(n_neighbors=5)
```

Here:

- `KNeighborsClassifier` = Classification algorithm.
- `n_neighbors=5` = Hyperparameter.
- `model` = Object containing the configured estimator.

### **Step 2: Train the model**

```
model.fit(X_train, y_train)
```

This is where learning happens.

We give the model:

- Training features.
- Their correct labels.

The model stores the information it needs to make predictions.

One important distinction: KNN is a lazy-learning algorithm. Unlike linear regression, it doesn't learn a set of fitted weights through optimization. It stores the training observations and uses their distances when predicting.

### **Step 3: Make predictions**

```
predictions = model.predict(X_test)
```

The model receives previously unseen feature rows.

It predicts their classes.

For Iris, the outputs are:

```
[0, 1, 2, 1, 0, ...]
```

These represent:

- 0 = Setosa.
- 1 = Versicolor.
- 2 = Virginica.

### **Step 4: Evaluate**

```
model.score(X_test, y_test)
```

For a classifier, `.score()` returns accuracy.

\\[ Accuracy = \frac{Correct\ Predictions}{Total\ Predictions} \\]

Suppose:

- 27 predictions are correct.
- 30 predictions are made.

\\[ Accuracy = \frac{27}{30}=0.9 \\]

Accuracy = 90%.

For regressors, `.score()` usually returns the coefficient of determination, \\(R^2\\), rather than accuracy.

## **1.9 Understanding the KNN algorithm**

Your notebook uses:

```
from sklearn.neighbors import KNeighborsClassifiermodel = KNeighborsClassifier(n_neighbors=5)model.fit(X_train, y_train)print("Train accuracy:", round(model.score(X_train, y_train), 3))print("Test accuracy:", round(model.score(X_test, y_test), 3))print(    "Prediction for a new flower:",    iris.target_names[        model.predict([[5.0, 3.4, 1.5, 0.2]])[0]    ])
```

We need to understand what KNN actually does.

KNN stands for **K-Nearest Neighbors**.

The basic idea:

When a new observation comes in, find the K closest training observations and use their labels to decide the prediction.

### **Example**

Suppose we have these training observations:

[Machine Learning Algorithms: Top 10 Types and How They Work](https://images.openai.com/static-rsc-4/YqtDHT46wrv0Wbk-ecvg5xvxd58-oj2negiV340obM6MVK5yyXRY9am-MfTMXzyWkOyc3WRYHxR5rhpoUb-qXfc4ff10TL7k_ubRqmOAl7f-ZywMU6LIpmDuDTBLVheHP1T000Ey_PIJjODtYvXI5pqAMMS7P2FWXwRySQpWJmE?purpose=inline)

[quantinsti.com](https://www.quantinsti.com/articles/top-10-machine-learning-algorithms-beginners/?utm_source=chatgpt.com)

A new flower arrives.

The algorithm:

1. Calculates the distance between the new flower and existing training flowers.
2. Finds the 5 nearest flowers.
3. Checks their species.
4. Selects the majority class.

Suppose the nearest five flowers are:

```
Setosa
Setosa
Setosa
Versicolor
Versicolor
```

Then:

```
Setosa = 3 votes
Versicolor = 2 votes
```

Prediction = Setosa.

### **Understanding&#x20;**`n_neighbors=5`

```
model = KNeighborsClassifier(n_neighbors=5)
```

This means the model considers five nearest neighbors.

What if we use:

```
n_neighbors=1
```

Only the closest neighbor determines the prediction.

What if we use:

```
n_neighbors=15
```

The model considers 15 nearest neighbors.

The choice of K affects how sensitive the model is to individual observations.

A very small K can overfit. A very large K can underfit.

### **Understanding the prediction code**

```
model.predict([[5.0, 3.4, 1.5, 0.2]])
```

The input represents one flower.

The four values correspond to:

| Feature      | Value |
| ------------ | ----- |
| Sepal length | 5.0   |
| Sepal width  | 3.4   |
| Petal length | 1.5   |
| Petal width  | 0.2   |

Why are there double square brackets?

Because Scikit-learn expects a 2D feature matrix, even when predicting just one observation.

Shape:

```
(1, 4)
```

One sample, four features.

The prediction might return:

```
array([0])
```

Then:

```
[0]
```

Extracts the first predicted class.

Finally:

```
iris.target_names[0]
```

Converts numerical class 0 into its species name:

```
setosa
```

### **Train accuracy vs test accuracy**

Your code:

```
model.score(X_train, y_train)model.score(X_test, y_test)
```

These are two different measurements.

**Training accuracy**

How well the model performs on the data it learned from.

**Testing accuracy**

How well the model performs on unseen data.

Consider:

| Situation | Train accuracy | Test accuracy | Interpretation        |
| --------- | -------------- | ------------- | --------------------- |
| A         | 99%            | 65%           | Possible overfitting  |
| B         | 60%            | 58%           | Possible underfitting |
| C         | 95%            | 93%           | Good generalization   |

These are illustrative numbers, not the actual Iris results.

### **What is overfitting?**

The model memorizes training examples but struggles with new examples.

### **What is underfitting?**

The model is too simple or poorly configured to learn the underlying patterns.

[The Ultimate Machine Learning Cheat Sheet for Non-Specialists | ML4Industry energy Blog | ML4Industry](https://images.openai.com/static-rsc-4/ddb7muQVDihWfGScH--e_Uw7EA8kjAQHhyms6MkgE7qkR_kzMNxFAhfSNMWpRkl4UZ7YBuAlaTt4qtw-Qtz0NzW9ZsTbZw1XCa1A5RnVYq-yaVABtEw8KIKR5sPiIQiuga8baG8WVcjO59Up_06RSKtIfGR6gQVL1GCO_OC3cvs?purpose=inline)

[ml4industry.com](https://www.ml4industry.com/energy/blog/ultimate-machine-learning-cheat-sheet-for-non-specialists?utm_source=chatgpt.com)

This is a very important concept. We'll study it in greater depth when we reach model evaluation and regularization.

# **Part 1 — What you should remember**

Before moving to preprocessing, make sure these concepts are clear.

| Concept           | What you should understand                          |
| ----------------- | --------------------------------------------------- |
| NumPy             | Arrays, shapes, axes, vectorization                 |
| Pandas            | Series, DataFrames, filtering, grouping             |
| Visualization     | Histogram, countplot, boxplot, scatterplot, heatmap |
| ML basics         | Features, targets, models, parameters               |
| ML types          | Supervised, unsupervised, reinforcement             |
| Problem types     | Regression vs classification                        |
| Data splitting    | Train, validation, test, stratification             |
| Scikit-learn      | `fit()`, `predict()`, `score()`                     |
| KNN               | Neighbors, distance, majority voting                |
| Model performance | Overfitting vs underfitting                         |

## **Important corrections in your original notebook**

I noticed two variable-name mistakes in the uploaded code:

**1. NumPy matrix variable**

Your file has:

```
whM = np.array([[1, 2, 3],                [4, 5, 6]])print(M.shape)
```

You create `whM` but subsequently use `M`.

Correct version:

```
M = np.array([[1, 2, 3],              [4, 5, 6]])
```

**2. Titanic dataset column**

Your file uses `pwrch` in one place. The correct Titanic column name is:

```
parch
```

It represents the number of parents or children aboard.

These corrections are important because otherwise the notebook will produce errors.

## **Practice before Part 2**

Try these questions. They will help you check whether you understood the concepts rather than just read them.

**Part 1 knowledge check**

6/6 answered

**1. Your dataset has 5,000 rows and 8 features. What is X.shape?**

(8, 5000)

(5000, 8)

(5000,)

Correct! Rows represent samples; columns represent features.

**2. Which graph helps identify outliers using quartiles?**

Histogram

Scatterplot

Boxplot

Correct! A boxplot uses Q1, Q3 and IQR to identify potential outliers.

**3. You want to predict a house price. Which ML problem is this?**

Classification

Regression

Clustering

Correct! House price is a continuous numerical target.

**4. What does stratify=y do?**

Scales numerical features

Maintains class proportions during splitting

Removes missing values

Correct! It preserves approximately the same class distribution in train and test.

**5. What does model.fit(X_train, y_train) do?**

Makes predictions

Evaluates accuracy

Trains the model

Correct! It uses training features and labels to fit the model.

**6. What does n_neighbors=5 mean in KNN?**

Uses 5 features

Uses 5 nearest training observations

Creates 5 classes

Correct! KNN considers the five closest observations when making a prediction.

**Score: 6/6**

Reset quiz

# **Part 2 — What comes next**

The next section is arguably one of the most important parts of practical ML engineering.

We'll cover your complete preprocessing module, including the actual code and graphs:

1. Missing values — MCAR, MAR, MNAR, mean/median/mode and KNN imputation.
2. Outliers — Z-score, IQR, boxplots and capping.
3. Skewness — Log transformation, Box-Cox and Yeo-Johnson.
4. Encoding — Label encoding, ordinal encoding, one-hot encoding and dummy variable trap.
5. Scaling — StandardScaler, MinMaxScaler and RobustScaler.
6. Pipelines — `Pipeline`, `ColumnTransformer` and how everything connects.
7. Data leakage — Why preprocessing must be fitted on training data only.

We'll also explain the three important preprocessing graphs in your notebook:

- Missing-value heatmap.
- Imputation KDE graph.
- Original vs transformed distribution histograms.
- Before/after scaling boxplots.

**One recommendation:** Don't rush into the next section until you understand `X`, `y`, `fit()`, `predict()`, `shape` and the four visualization types. These concepts will keep appearing throughout your ML journey.

When you're ready, just say **"Continue Part 2"** and we'll pick up exactly from missing values.