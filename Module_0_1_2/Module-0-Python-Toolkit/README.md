# Module 0 --- Python Toolkit for Machine Learning

> **Purpose:** Learn how to load, inspect, manipulate and visualize data
> before training a machine-learning model.

This module covers the practical Python data stack used throughout the
rest of the ML learning path:

-   **NumPy:** numerical arrays, vectorization and matrix operations.
-   **pandas:** tabular data, filtering, grouping and aggregation.
-   **Matplotlib:** figures, axes and plot layout.
-   **Seaborn:** statistical visualizations built on Matplotlib.
-   **Titanic dataset:** a realistic beginner dataset used to practise
    exploratory data analysis (EDA).

## Learning path

1.  Set up the Python data-science environment.
2.  Understand NumPy arrays and vectorization.
3.  Work with pandas Series and DataFrames.
4.  Load and inspect the Titanic dataset.
5.  Filter, group and summarize data.
6.  Understand histograms, countplots, boxplots and scatterplots.
7.  Read a correlation matrix and heatmap.
8.  Complete the exercises.

------------------------------------------------------------------------
![alt text](image.png)
## 0.1 Setting up the Python toolkit

### A. Importing the libraries

``` python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")
```

Understand each import:

  -------------------------------------------------------------------------------------
  Code                                  Meaning                 Why we use it
  ------------------------------------- ----------------------- -----------------------
  `import numpy as np`                  Imports NumPy and gives Arrays and numerical
                                        it the alias `np`       calculations

  `import pandas as pd`                 Imports pandas as `pd`  DataFrames and data
                                                                manipulation

  `import matplotlib.pyplot as plt`     Imports Matplotlib's    Creating and formatting
                                        plotting interface      figures

  `import seaborn as sns`               Imports Seaborn as      Statistical plots with
                                        `sns`                   convenient defaults

  `import warnings`                     Imports Python's        Inspecting or
                                        warnings module         configuring warning
                                                                messages

  `warnings.filterwarnings("ignore")`   Suppresses warnings     Keeps notebook output
                                                                quieter
  -------------------------------------------------------------------------------------

#### What does `as np` mean?

`as` creates an alias---a shorter name for the imported module.

Without an alias:

``` python
import numpy
array = numpy.array([1, 2, 3])
```

With the conventional alias:

``` python
import numpy as np
array = np.array([1, 2, 3])
```

Both use the same NumPy library. `np` is simply shorter and is the
convention used in almost every NumPy example.

The same convention applies to pandas (`pd`), Matplotlib pyplot (`plt`)
and Seaborn (`sns`).

#### What is Matplotlib's `pyplot`?

Matplotlib is the visualization library. `pyplot` is its commonly used
interface for creating figures, adding plots, setting titles and labels,
and displaying the result.

#### What is Seaborn?

Seaborn is built on top of Matplotlib. It provides convenient functions
for statistical plots such as histograms, boxplots, countplots,
scatterplots and heatmaps.

For example:

``` python
sns.histplot(data)
sns.boxplot(data=data)
sns.heatmap(data)
```

#### Should we always ignore warnings?

No. A warning is not necessarily an error, but it can indicate that an
operation may behave differently in a future version, that a value is
unusual, or that a library detected a potential issue.

During learning and development, it is better to understand warnings
rather than suppress all of them. Suppressing them can hide useful
information. The `filterwarnings("ignore")` line is shown because it
appeared in the learning notebook, not because it should always be used
in production code.

### B. Configuring visualization and pandas output

``` python
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 30)

print("Setup done")
```

**`sns.set_theme(style="whitegrid")`**

Sets Seaborn's default plotting theme.

-   `style` selects the visual style.
-   `"whitegrid"` uses a white background with grid lines.
-   Grid lines can make it easier to compare values against the axes.

**`pd.set_option("display.max_columns", 30)`**

Controls how many DataFrame columns pandas displays in notebook output.

For example, a dataset might contain 100 columns. Without a display
setting, pandas may abbreviate the printed table. This setting allows up
to 30 columns to be displayed before truncation.

**Important:** These commands configure the notebook environment. They
do not train a model or change the underlying dataset values.

------------------------------------------------------------------------

## 0.2 NumPy --- arrays and vectorization

NumPy is a core numerical-computing library in Python. ML datasets are
commonly represented as arrays or matrices, and many algorithms rely on
numerical operations over those structures.

### A. What is a NumPy array?

``` python
a = np.array([1, 2, 3, 4, 5])

print(a)
print(a.shape)
print(a.dtype)
```

Expected output (the exact integer dtype name can depend on the
platform):

``` text
[1 2 3 4 5]
(5,)
int64
```

Let's understand the three important pieces:

-   `a` stores the actual array values.
-   `a.shape` tells us the dimensions of the array.
-   `a.dtype` tells us the data type used for its elements.

The shape `(5,)` means a one-dimensional array containing five elements.
It is not the same as a two-dimensional array with five rows and one
column, whose shape would be `(5, 1)`.

### B. Why shape matters in ML

Suppose we have a dataset containing house information:

``` python
X = np.array([
    [1000, 2, 5, 2015],
    [1500, 3, 7, 2018],
    [2000, 4, 8, 2020]
])

print(X.shape)
```

Output:

``` text
(3, 4)
```

Interpretation:

-   Each row represents one house.
-   Each column represents one feature.
-   There are 3 samples.
-   There are 4 features.

In machine learning, the feature matrix is conventionally represented
as:

$$
X \in \mathbb{R}^{n_{\text{samples}}\times n_{\text{features}}}
$$

For example:

$$
X.shape=(1000,4)
$$

means 1,000 observations and 4 input features.

This is why checking `X.shape` is one of the first things to do when
preparing a dataset. Many ML errors are caused by an unexpected number
of rows or columns, or by passing a one-dimensional array where a
two-dimensional matrix is expected.

### C. Vectorization

Consider:

``` python
a = np.array([1, 2, 3, 4, 5])
print(a * 2)
```

Output:

``` text
[ 2  4  6  8 10]
```

NumPy applies multiplication to every element.

Compare this with a regular Python list:

``` python
numbers = [1, 2, 3]
print(numbers * 2)
```

Output:

``` text
[1, 2, 3, 1, 2, 3]
```

A Python list multiplied by an integer is repeated. It does not multiply
every numeric element.

To multiply each list element, we would write a loop:

``` python
numbers = [1, 2, 3]
result = []

for value in numbers:
    result.append(value * 2)

print(result)
```

With NumPy:

``` python
a = np.array([1, 2, 3])
result = a * 2
print(result)
```

The NumPy expression performs the operation over the whole array.

This is called **vectorization**: expressing an operation over an entire
array rather than manually writing a Python loop for every element.

![NumPy vectorization illustration](../images/numpy-vectorization.png)

**Why does vectorization matter in ML?**

Imagine a dataset containing one million numerical values. We may need
to multiply, normalize, compare or transform all of them. NumPy performs
many such operations in optimized compiled numerical routines, which are
usually much faster than a Python-level loop for large numerical arrays.

Vectorization also makes code shorter and easier to read.

### D. Mean and standard deviation

The notebook uses:

``` python
print("mean / std =", a.mean(), "/", round(a.std(), 3))
```

#### Mean

The mean is the arithmetic average:

$$
\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i
$$

For:

``` text
1, 2, 3, 4, 5
```

we get:

$$
\bar{x}=\frac{1+2+3+4+5}{5}=3
$$

In NumPy:

``` python
a.mean()
```

#### Standard deviation

Standard deviation measures how spread out values are around their mean.

For example:

``` text
1, 2, 3, 4, 5
```

has mean 3, and the values are relatively close to that mean.

Compare it with:

``` text
1, 2, 3, 4, 100
```

The second dataset has a much larger spread because 100 is far from the
other values.

The population standard deviation formula is:

$$
\sigma=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_i-\mu)^2}
$$

NumPy's `a.std()` uses population standard deviation by default
(`ddof=0`).

One technical detail worth remembering: pandas' `.std()` defaults to
sample standard deviation (`ddof=1`). Therefore, NumPy and pandas
standard-deviation results can differ slightly for the same values
unless you specify the same `ddof`.

#### What does `round(a.std(), 3)` do?

`round()` is a built-in Python function:

``` python
round(number, decimal_places)
```

Example:

``` python
value = 1.234567
print(round(value, 3))
```

Output:

``` text
1.235
```

The second argument (`3`) asks for three decimal places.

### E. Two-dimensional arrays and matrices

A two-dimensional NumPy array can represent a table or matrix.

``` python
M = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

print("Matrix:")
print(M)

print("Shape:", M.shape)
print("Transpose shape:", M.T.shape)
print("Second column:", M[:, 1])
print("Column means:", M.mean(axis=0))
```

The matrix is:

$$
M=
\begin{bmatrix}
1&2&3\\
4&5&6
\end{bmatrix}
$$

It has 2 rows, 3 columns and 6 elements.

#### 1. `M.shape`

``` python
M.shape
```

Output:

``` text
(2, 3)
```

The first number is the number of rows; the second is the number of
columns.

#### 2. `M.T` --- transpose

Transpose exchanges rows and columns.

Original:

$$
\begin{bmatrix}
1&2&3\\
4&5&6
\end{bmatrix}
$$

Transposed:

$$
M^T=
\begin{bmatrix}
1&4\\
2&5\\
3&6
\end{bmatrix}
$$

Therefore:

``` python
M.T.shape
```

returns:

``` text
(3, 2)
```

#### 3. `M[:, 1]` --- slicing

General two-dimensional indexing syntax:

``` python
array[rows, columns]
```

In:

``` python
M[:, 1]
```

-   `:` means select every row.
-   `1` means select the column at index 1.
-   Python indexing starts at zero, so index 1 is the second column.

Output:

``` text
[2 5]
```

#### 4. `M.mean(axis=0)` --- column means

``` python
M.mean(axis=0)
```

`axis=0` collapses the row direction. It calculates one result for each
column.

-   First column: `(1 + 4) / 2 = 2.5`
-   Second column: `(2 + 5) / 2 = 3.5`
-   Third column: `(3 + 6) / 2 = 4.5`

Output:

``` text
[2.5 3.5 4.5]
```

Compare:

``` python
M.mean(axis=1)
```

This calculates one result per row:

-   First row: `(1 + 2 + 3) / 3 = 2`
-   Second row: `(4 + 5 + 6) / 3 = 5`

Output:

``` text
[2. 5.]
```

Remember:

  Axis       Meaning for a 2D array         Result
  ---------- ------------------------------ -----------------------
  `axis=0`   Aggregate down the rows        One result per column
  `axis=1`   Aggregate across the columns   One result per row

A useful mental model: the axis you specify is the direction being
collapsed.

![NumPy matrix axes](../images/numpy-matrix-axes.png)

### F. Measuring NumPy performance

The notebook compares a Python list comprehension with NumPy
vectorization.

``` python
import time

big = np.arange(1_000_000)

t = time.time()
_ = [x * 2 for x in big]
loop_time = time.time() - t

t = time.time()
_ = big * 2
np_time = time.time() - t

print(
    f"Python loop: {loop_time:.3f}s | "
    f"NumPy vectorized: {np_time:.4f}s"
)
```

Line-by-line:

1.  `import time` imports Python's time module.
2.  `np.arange(1_000_000)` creates values from 0 through 999,999. The
    upper limit is excluded.
3.  `t = time.time()` records the starting time.
4.  `[x * 2 for x in big]` loops over the values and creates a Python
    list of doubled values.
5.  `time.time() - t` calculates elapsed time.
6.  `big * 2` performs vectorized NumPy multiplication.
7.  The second elapsed-time calculation measures the NumPy operation.

#### What is `np.arange()`?

``` python
np.arange(5)
```

Output:

``` text
[0 1 2 3 4]
```

It generates a sequence of evenly spaced values. The stop value is
excluded, just like the stop value in Python's `range()`.

#### What is `_`?

``` python
_ = [x * 2 for x in big]
```

`_` is a valid Python variable name. It is commonly used when a result
is intentionally not needed later.

The result is still computed and assigned to `_`; the underscore does
not make the operation disappear.

#### What does `.3f` mean in the f-string?

``` python
f"{loop_time:.3f}"
```

-   `f"..."` creates an f-string.
-   `{loop_time}` inserts the variable's value.
-   `:.3f` formats it as a floating-point number with three digits after
    the decimal point.

The exact timing depends on hardware, Python version, array size, data
type and system load. A single timing is only an illustration; rigorous
benchmarking should repeat measurements.

**ML connection:** NumPy is useful because ML algorithms perform many
numerical operations on feature matrices. Vectorized operations make
those calculations efficient and readable.

------------------------------------------------------------------------

## 0.3 pandas --- working with datasets

NumPy is excellent for numerical arrays, but real-world data usually
arrives as a table: CSV files, database query results, spreadsheets or
API responses.

pandas provides labelled data structures that make this kind of data
easier to inspect and manipulate.

### A. Series vs DataFrame

A **Series** represents one labelled column:

``` python
ages = pd.Series([22, 38, 26, 35])
print(ages)
```

A **DataFrame** represents a complete table with multiple columns:

``` python
data = {
    "age": [22, 38, 26, 35],
    "sex": ["male", "female", "female", "male"],
    "fare": [7.25, 71.28, 7.92, 53.10]
}

df = pd.DataFrame(data)
print(df)
```

Conceptual output:

    Index   age sex         fare
  ------- ----- -------- -------
        0    22 male        7.25
        1    38 female     71.28
        2    26 female      7.92
        3    35 male       53.10

Here:

-   Each row is one observation.
-   Each column is one variable or feature.
-   `0, 1, 2, 3` are row index labels.

In ML, we commonly separate a DataFrame into feature data `X` and target
data `y`.

![Pandas DataFrame structure](../images/pandas-dataframe-structure.png)

### B. Loading the Titanic dataset

The notebook uses:

``` python
df = sns.load_dataset("titanic")
```

Understand each part:

-   `sns` is the Seaborn module alias.
-   `load_dataset()` is a Seaborn helper for loading one of its example
    datasets.
-   `"titanic"` is the dataset name.
-   `df` is the variable in which we store the resulting DataFrame.

The Titanic dataset contains passenger information such as age, sex,
passenger class, ticket fare and survival status. It is commonly used to
practise classification and data preprocessing.

**Environment note:** Seaborn may need an internet connection the first
time it downloads this example dataset. If the dataset cannot be loaded,
check your internet access and Seaborn installation.

### C. Inspecting the dataset

#### 1. `df.shape`

``` python
print(df.shape)
```

Returns a tuple:

``` text
(number_of_rows, number_of_columns)
```

It tells us how many observations and columns are in the dataset.

#### 2. `df.head()`

``` python
df.head()
```

Displays the first five rows by default.

To display ten rows:

``` python
df.head(10)
```

This is useful for quickly checking column names, values, data types as
represented in the table and whether the data looks as expected.

#### 3. `df.info()`

``` python
df.info()
```

Displays:

-   Column names.
-   Non-null counts.
-   Data types (`dtype`).
-   Approximate memory usage.

For example, imagine this excerpt:

``` text
age          714 non-null float64
sex          891 non-null object
fare         891 non-null float64
survived     891 non-null int64
```

If the DataFrame has 891 rows but `age` has only 714 non-null values:

$$
891-714=177
$$

There are 177 missing age values.

This is a quick way to spot columns that may need missing-value
handling. We will study missing values in the preprocessing module.

#### 4. `df.describe()`

``` python
df.describe()
```

Generates statistical summaries for numerical columns.

  Statistic   Meaning
  ----------- ------------------------------
  `count`     Number of non-missing values
  `mean`      Arithmetic average
  `std`       Standard deviation
  `min`       Minimum value
  `25%`       First quartile (Q1)
  `50%`       Median (Q2)
  `75%`       Third quartile (Q3)
  `max`       Maximum value

Quartiles divide sorted data into four portions.

For example, for:

``` text
10, 20, 30, 40, 50
```

-   Minimum = 10.
-   Median = 30.
-   Maximum = 50.

The first and third quartiles describe the lower and upper parts of the
distribution. They will be important when we study the interquartile
range (IQR) and outlier detection.

### D. Important pandas operations

These operations appear repeatedly in data analysis and ML preparation.

#### 1. `value_counts()` --- count categories

``` python
print(df["sex"].value_counts())
```

First:

``` python
df["sex"]
```

selects the `sex` column.

Then:

``` python
.value_counts()
```

counts how often each unique value occurs.

For example, the Titanic dataset's sex column has male and female
categories. The counts help us understand the composition of the
dataset.

**ML connection:** category counts can reveal class imbalance. Imagine a
classification dataset with:

``` text
Spam        950
Not Spam     50
```

A model that predicts `Spam` for every observation would achieve 95%
accuracy but would completely fail to identify the minority class. This
is why inspecting class distributions matters.

#### 2. `.loc` --- filter using labels or conditions

Notebook example:

``` python
df.loc[
    df["age"] > 60,
    ["sex", "age", "survived"]
].head()
```

Break it down:

``` python
df["age"] > 60
```

creates a Boolean condition. It evaluates each row:

-   `True` if the age is greater than 60.
-   `False` otherwise.

Conceptually:

``` text
[False, False, True, False, True, ...]
```

Then:

``` python
df.loc[condition, columns]
```

uses:

-   First argument: which rows to select.
-   Second argument: which columns to return.

Therefore:

``` python
df.loc[
    df["age"] > 60,
    ["sex", "age", "survived"]
]
```

means: select passengers older than 60 and show only their sex, age and
survival status.

Finally, `.head()` displays the first five matching rows.

#### 3. `groupby()` --- group and aggregate

Notebook example:

``` python
df.groupby("sex")["survived"].mean()
```

Suppose the data looks like this:

  Sex        Survived
  -------- ----------
  Male              0
  Female            1
  Female            1
  Male              0
  Female            0

Step 1:

``` python
df.groupby("sex")
```

groups rows by sex.

Step 2:

``` python
["survived"]
```

selects the survival column within each group.

Step 3:

``` python
.mean()
```

calculates the mean survival value in each group.

Because survival is encoded as 0 or 1:

-   `0` means did not survive.
-   `1` means survived.

The average becomes the fraction of rows with value 1:

$$
\text{Female survival rate}=\frac{1+1+0}{3}=0.667
$$

$$
\text{Male survival rate}=\frac{0+0}{2}=0
$$

So the female survival rate in this small example is about 66.7%, and
the male survival rate is 0%.

This illustrates a powerful idea: a group mean can represent a rate when
the underlying variable is binary and encoded as 0/1.

#### 4. `pivot_table()` --- two-dimensional aggregation

Notebook example:

``` python
df.pivot_table(
    values="survived",
    index="pclass",
    columns="sex",
    aggfunc="mean"
)
```

Understand each argument:

  Argument    Meaning
  ----------- -------------------------------
  `values`    Column to aggregate
  `index`     Variable used to form rows
  `columns`   Variable used to form columns
  `aggfunc`   Aggregation function

Here:

-   Rows represent passenger class.
-   Columns represent sex.
-   Values are survival values.
-   `mean` calculates survival rates.

The result allows us to compare survival rates across two categorical
dimensions at once. It helps reveal patterns that may not be obvious
from looking at only one variable.

### E. `.loc` vs `.iloc`

This is a common pandas interview question.

Label-based selection:

``` python
df.loc[0:5, ["age", "sex"]]
```

Integer-position-based selection:

``` python
df.iloc[0:5, 0:3]
```

Remember:

-   `.loc` selects by labels (and can use Boolean conditions).
-   `.iloc` selects by integer positions.

One important difference:

-   `.loc[0:5]` includes the ending label 5 when that label exists.
-   `.iloc[0:5]` excludes position 5, following normal Python slicing
    behavior.

------------------------------------------------------------------------

## 0.4 Data visualization --- understanding graphs

Before training an ML model, we should understand the data. Printing
thousands of rows is not a practical way to identify every pattern.

Graphs help us investigate:

-   Distribution of values.
-   Missing values.
-   Potential outliers.
-   Relationships between features.
-   Class imbalance.
-   Correlations.

The notebook creates four plots in a 2 × 2 layout and then a separate
correlation heatmap.

### A. Creating a 2 × 2 figure

``` python
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
```

This creates a figure containing four plotting areas.

Arguments:

-   First `2`: number of rows of plots.
-   Second `2`: number of columns of plots.
-   `figsize=(13, 9)`: overall figure width and height in inches.

Therefore:

$$
2\times2=4\text{ plotting areas}
$$

What are `fig` and `ax`?

-   `fig` is the entire figure or canvas.
-   `ax` contains the individual axes (plotting areas).

Think of `fig` as a page and `ax` as the four spaces on that page.

The positions are:

  Position     Location
  ------------ --------------
  `ax[0, 0]`   Top-left
  `ax[0, 1]`   Top-right
  `ax[1, 0]`   Bottom-left
  `ax[1, 1]`   Bottom-right

![Four plot layout](../images/titanic-eda-dashboard.png)

### Graph 1 --- Histogram: understanding a numerical distribution
![alt text](image-1.png)
Notebook code:

``` python
sns.histplot(
    df["age"].dropna(),
    bins=30,
    kde=True,
    ax=ax[0, 0]
)

ax[0, 0].set_title("Histogram: Age distribution")
```

A histogram tells us how frequently different numerical values occur.

Suppose ages are:

``` text
10, 12, 15, 18, 20, 21, 22, 25, 30, 35, 40
```

A histogram divides the numerical range into intervals (bins) and counts
how many values fall into each interval.

Understand each argument:

-   `df["age"]`: selects the age column.
-   `.dropna()`: excludes missing age values from this visualization. It
    does not modify the original DataFrame.
-   `bins=30`: divides the data range into 30 intervals.
-   `kde=True`: overlays a smooth density curve.
-   `ax=ax[0, 0]`: draws the histogram in the top-left plotting area.

#### What is KDE?

KDE stands for **Kernel Density Estimation**. It estimates a smooth
distribution curve from observed values.

A histogram represents frequency with bars. KDE represents the estimated
distribution with a continuous curve.

#### How to read a histogram

-   X-axis: numerical value (age).
-   Y-axis: frequency, or number of observations in a bin.
-   Taller bar: more observations in that interval.
-   Shorter bar: fewer observations.

**ML application:** Histograms help identify whether a feature is
roughly symmetric, skewed, concentrated in certain ranges or contains
unusual values.

For example, income often has a long right tail because a small number
of people earn much more than the majority. We will revisit skewness and
transformations in preprocessing.

![Age histogram](../images/histogram-age-distribution.png)

### Graph 2 --- Countplot: counting categories

Notebook code:

``` python
sns.countplot(
    data=df,
    x="sex",
    hue="survived",
    ax=ax[0, 1]
)

ax[0, 1].set_title("Countplot: Survival by sex")
```
![alt text](image-2.png)
Understand each argument:

-   `data=df`: tells Seaborn which DataFrame contains the data.
-   `x="sex"`: puts the sex category on the X-axis.
-   `hue="survived"`: adds another categorical variable and
    distinguishes its values using different colors.
-   `ax=ax[0, 1]`: draws the graph in the top-right plotting area.

Here, the bars distinguish:

-   `survived = 0`: did not survive.
-   `survived = 1`: survived.

#### What does the graph tell us?

It displays the number of male and female passengers in each survival
category. We can compare the counts of survivors and non-survivors
across the two sex categories.

**ML application:** A countplot helps investigate how a categorical
feature relates to a categorical target.

**Important:** A countplot shows counts, not percentages or
probabilities. If two groups have different total sizes, comparing raw
bar heights alone can be misleading. To compare survival rates,
calculate a normalized proportion or group mean as well.

![Countplot survival by sex](../images/countplot-survival-by-sex.png)

### Graph 3 --- Boxplot: understanding spread and potential outliers

Notebook code:

``` python
sns.boxplot(
    data=df,
    x="pclass",
    y="fare",
    ax=ax[1, 0]
)

ax[1, 0].set_title("Boxplot: Fare by class")
```
![alt text](image-3.png)
A boxplot summarizes a numerical distribution using quartiles and
potential outliers.

The five commonly discussed values are:

1.  Lower whisker endpoint.
2.  First quartile (Q1).
3.  Median (Q2).
4.  Third quartile (Q3).
5.  Upper whisker endpoint.

The whisker endpoints are not necessarily the absolute minimum and
maximum. In a standard Tukey-style boxplot, whiskers extend to the most
extreme observations within the IQR fences; values beyond them are
plotted individually.

Suppose the ordered values are:

``` text
10, 20, 30, 40, 50, 60, 70
```

For this simple example:

-   Q1 = 20.
-   Median = 40.
-   Q3 = 60.

The interquartile range is:

$$
IQR=Q_3-Q_1
$$

$$
IQR=60-20=40
$$

The box extends from Q1 to Q3. The line inside the box represents the
median. The whiskers show the range of non-outlier observations under
the boxplot rule. Individual points beyond the whiskers are potential
outliers.

Understand the plotting arguments:

-   `data=df`: the source DataFrame.
-   `x="pclass"`: passenger class is on the X-axis.
-   `y="fare"`: fare is on the Y-axis.
-   `ax=ax[1, 0]`: bottom-left plotting area.

#### What can we learn?

We can compare ticket-fare distributions across passenger classes and
identify unusually expensive fares.

**ML application:** Outliers can affect models such as linear
regression, KNN and K-Means. Distance-based algorithms can be especially
sensitive to large-scale or extreme values. We will study outlier
detection and treatment in preprocessing.

![Fare boxplot by passenger class](../images/boxplot-fare-by-class.png)

### Graph 4 --- Scatterplot: relationship between two numerical features

Notebook code:

``` python
sns.scatterplot(
    data=df,
    x="age",
    y="fare",
    hue="survived",
    ax=ax[1, 1]
)

ax[1, 1].set_title("Scatter: Age vs Fare")
```
![alt text](image-4.png)
A scatterplot displays individual observations as points. Each point
represents one passenger.

-   X-axis: age.
-   Y-axis: fare.
-   Color (`hue`): survival status.

For example, a passenger with:

``` text
Age = 25
Fare = 50
Survived = 1
```

is represented at the coordinate:

$$
(25,50)
$$

#### What can we understand?

We can inspect:

-   Whether fare tends to increase with age.
-   Whether survivors appear distributed differently.
-   Whether groups overlap.
-   Whether there are unusual observations.
-   Whether there is a visible relationship between the two numerical
    features.

#### Common scatterplot patterns

**Positive relationship:** as X increases, Y generally increases.
![alt text](image-5.png)
**Negative relationship:** as X increases, Y generally decreases.
![alt text](image-6.png)
**No clear linear relationship:** there is no obvious upward or downward
straight-line pattern.
![alt text](image-7.png)
A lack of linear pattern does not prove that two variables are
completely unrelated; the relationship could be nonlinear.

Scatterplots are useful before training because they help us understand
relationships between numerical features and identify potential
structure.

![Age versus fare scatterplot](../images/scatterplot-age-vs-fare.png)

### B. Finishing the 2 × 2 figure

``` python
plt.tight_layout()
plt.show()
```

`plt.tight_layout()` adjusts spacing so titles and labels do not
overlap.

`plt.show()` displays the figure.

The complete figure contains:

  -----------------------------------------------------------------------
  Position                Plot                    Question it helps
                                                  answer
  ----------------------- ----------------------- -----------------------
  Top-left                Age histogram           How are passenger ages
                                                  distributed?

  Top-right               Survival countplot      How do survival counts
                                                  differ by sex?

  Bottom-left             Fare boxplot by class   How do fares vary by
                                                  passenger class? Are
                                                  there potential
                                                  outliers?

  Bottom-right            Age vs fare scatterplot Is there a visible
                                                  relationship between
                                                  age and fare?
  -----------------------------------------------------------------------

The named image files in this README are visual references. If you
generate the plots by running the code, your exact chart appearance will
depend on the dataset version and plotting-library versions.
![alt text](image-9.png)
------------------------------------------------------------------------

## 0.5 Correlation heatmap

A correlation heatmap visualizes the pairwise correlations between
numerical variables.

Notebook code:

``` python
corr = df[
    ["survived", "pclass", "age", "sibsp", "parch", "fare"]
].corr()

plt.figure(figsize=(7, 5))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    center=0,
    fmt=".2f"
)

plt.title("Correlation heatmap")
plt.show()
```

### A. What is correlation?

Correlation measures the strength and direction of a **linear
relationship** between two numerical variables.

The Pearson correlation coefficient ranges from -1 to +1:

$$
-1\leq r\leq+1
$$

    Correlation Interpretation
  ------------- --------------------------------------
             +1 Perfect positive linear relationship
           +0.8 Strong positive linear relationship
              0 No linear correlation
           -0.8 Strong negative linear relationship
             -1 Perfect negative linear relationship

A positive value means the variables tend to increase together. A
negative value means that as one tends to increase, the other tends to
decrease.

### B. Selecting columns

``` python
df[
    ["survived", "pclass", "age", "sibsp", "parch", "fare"]
]
```

Double square brackets select multiple DataFrame columns.

We select these numerical columns because we want to calculate
correlations between them.

### C. `.corr()`

``` python
corr = selected_columns.corr()
```

`.corr()` calculates pairwise correlation coefficients. Pearson
correlation is the default.

For the selected columns, pandas calculates values such as:

-   Age vs fare.
-   Age vs survival.
-   Fare vs survival.
-   Passenger class vs fare.

The output is a correlation matrix: a table in which rows and columns
represent variables and each cell contains the correlation between a
pair.

### D. Creating the figure

``` python
plt.figure(figsize=(7, 5))
```

Creates a new figure with width 7 inches and height 5 inches.

### E. Understanding `sns.heatmap()`

``` python
sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    center=0,
    fmt=".2f"
)
```

  -----------------------------------------------------------------------
  Argument                            Meaning
  ----------------------------------- -----------------------------------
  `corr`                              Correlation matrix to visualize

  `annot=True`                        Writes the numerical value inside
                                      each cell

  `cmap="coolwarm"`                   Selects a diverging color palette

  `center=0`                          Centers the color scale at zero

  `fmt=".2f"`                         Displays values with two digits
                                      after the decimal point
  -----------------------------------------------------------------------
![alt text](image-10.png)
![Titanic correlation
heatmap](../images/correlation-heatmap-titanic.png)

### F. How to read the heatmap

-   Every row and column represents a feature.
-   Each cell represents the correlation between two features.
-   The diagonal is 1 because every variable is perfectly correlated
    with itself.
-   Colors distinguish positive and negative correlations.
-   Values closer to +1 or -1 represent stronger linear relationships.

#### Example: passenger class vs fare

Titanic passenger classes are numbered:

-   1 = First class.
-   2 = Second class.
-   3 = Third class.

As the class number increases, fares generally decrease. This produces a
negative association between the numerical `pclass` value and fare.

### G. Correlation does not mean causation

If two variables are correlated, that does not prove that one causes the
other.

Also, correlation near zero does not prove that there is no relationship
at all. Pearson correlation measures linear association; a nonlinear
relationship may still exist.

### H. Why correlation matters in ML

Correlation can help us:

-   Understand relationships between features.
-   Identify highly correlated feature pairs.
-   Investigate possible multicollinearity.
-   Understand how features relate linearly to a numerical target.

Do not blindly remove features just because their correlation is high or
low. A feature with low linear correlation may still be useful to a
nonlinear model.

------------------------------------------------------------------------

## 0.6 Module 0 --- Complete code recap

This compact script brings the main operations together. Run it after
installing the required libraries and ensuring the Titanic example
dataset can be loaded.

``` python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 30)

# NumPy
a = np.array([1, 2, 3, 4, 5])
print("Array:", a)
print("Shape:", a.shape)
print("Mean:", a.mean())
print("Standard deviation:", a.std())

M = np.array([[1, 2, 3], [4, 5, 6]])
print("Matrix shape:", M.shape)
print("Transpose:\n", M.T)
print("Second column:", M[:, 1])
print("Column means:", M.mean(axis=0))
print("Row means:", M.mean(axis=1))

# pandas
df = sns.load_dataset("titanic")
print("Dataset shape:", df.shape)
df.info()
print(df.describe())

print(df["sex"].value_counts())
print(df.loc[df["age"] > 60, ["sex", "age", "survived"]].head())
print(df.groupby("sex")["survived"].mean())

print(
    df.pivot_table(
        values="survived",
        index="pclass",
        columns="sex",
        aggfunc="mean"
    )
)

# Four visualizations
fig, ax = plt.subplots(2, 2, figsize=(13, 9))

sns.histplot(
    df["age"].dropna(), bins=30, kde=True, ax=ax[0, 0]
)
ax[0, 0].set_title("Age distribution")

sns.countplot(
    data=df, x="sex", hue="survived", ax=ax[0, 1]
)
ax[0, 1].set_title("Survival by sex")

sns.boxplot(
    data=df, x="pclass", y="fare", ax=ax[1, 0]
)
ax[1, 0].set_title("Fare by passenger class")

sns.scatterplot(
    data=df, x="age", y="fare", hue="survived", ax=ax[1, 1]
)
ax[1, 1].set_title("Age vs fare")

plt.tight_layout()
plt.show()

# Correlation heatmap
corr = df[
    ["survived", "pclass", "age", "sibsp", "parch", "fare"]
].corr()

plt.figure(figsize=(7, 5))
sns.heatmap(
    corr, annot=True, cmap="coolwarm", center=0, fmt=".2f"
)
plt.title("Correlation heatmap")
plt.show()
```

------------------------------------------------------------------------

## 0.7 Exercises --- Module 0

Try these before looking up solutions.

1.  Find the average `fare` for each `embark_town`.
2.  Count passengers with `age < 12`.
3.  Calculate the fraction of passengers under 12 who survived.
4.  Draw a histogram of `fare`. Describe its shape. Is it symmetric or
    skewed?
5.  Create 20 random numbers using `np.random.randn(20)`.
6.  Reshape those values into a `(4, 5)` matrix.
7.  Find the maximum value in each row.
8.  Compare `df.loc[0:5, ["age", "sex"]]` with `df.iloc[0:5, 0:2]`.
9.  Explain the difference between `df.isnull().sum()` and
    `df.isnull().sum(axis=1)`.
10. Explain why a countplot and a group mean can tell different stories
    when class sizes are unequal.

Starter code:

``` python
# 1. Average fare by embarkation town
df.groupby("embark_town")["fare"].mean()

# 2. Number of children under 12
children = df[df["age"] < 12]
len(children)

# 3. Survival fraction among children
children["survived"].mean()

# 5–7. NumPy random matrix
random_values = np.random.randn(20)
random_matrix = random_values.reshape(4, 5)
row_maxima = random_matrix.max(axis=1)

print(random_matrix)
print(row_maxima)
```

------------------------------------------------------------------------

## 0.8 What you should remember

  -----------------------------------------------------------------------
  Concept                             What you should understand
  ----------------------------------- -----------------------------------
  NumPy                               Arrays, shape, dtype, vectorization

  NumPy axes                          `axis=0` gives one result per
                                      column; `axis=1` gives one result
                                      per row

  NumPy matrix                        Transpose, slicing and aggregation

  pandas                              Series vs DataFrame

  Dataset inspection                  `shape`, `head()`, `info()`,
                                      `describe()`

  Filtering                           `loc` and `iloc`

  Aggregation                         `value_counts()`, `groupby()`,
                                      `pivot_table()`

  Visualization                       Histogram, countplot, boxplot and
                                      scatterplot

  Correlation                         Direction and strength of linear
                                      association

  EDA                                 Explore data before trusting it or
                                      training a model
  -----------------------------------------------------------------------

## 0.9 Important corrections from the original notebook

**1. Matrix variable typo**

The original notebook created a variable named `whM` but then referred
to `M`.

Incorrect:

``` python
whM = np.array([[1, 2, 3], [4, 5, 6]])
print(M.shape)
```

Correct:

``` python
M = np.array([[1, 2, 3], [4, 5, 6]])
print(M.shape)
```

**2. Titanic column typo**

The correct column name is `parch`, not `pwrch`.

`parch` represents the number of parents or children aboard.

------------------------------------------------------------------------

**Next:** [Module 1 --- Machine Learning
Foundations](../Module-1-ML-Foundations/README.md).
