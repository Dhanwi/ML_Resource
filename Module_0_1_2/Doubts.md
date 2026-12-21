Q.
“Why does .sum() work? Python treats: True as 1 False as 0 So adding them counts the missing values. Third:......
(Part_1.md)

here I have a doubt, like since data is missing from each column, and u are calculating missing count for each column, then if we add a new column for missing count in dataframe, then like how we gonaa tell that let's say 12 data is missing from "age" column, 14 from "income", isn't it be like since these are sum from each column, so missing_count must be a row, at below, calculating the sum.

like i want you to show it through a pictorial diagram or table to what u have said here


Answer:
Your doubt is absolutely valid! The confusing part is that `.sum()`**&#x20;calculates a separate sum for every column, but it does not add those sums as new rows to the original dataset.**

The key is to understand that `X_train.isnull().sum()` returns a **Pandas Series**, not a row inside your original DataFrame.

Let's visualise it step by step.

## **1. Imagine your original DataFrame**

Suppose `X_train` contains the following data:

| Row | age | income | fare |
| --- | --- | ------ | ---- |
| 0   | 25  | 40000  | 100  |
| 1   | NaN | 50000  | 200  |
| 2   | 30  | NaN    | 150  |
| 3   | NaN | 60000  | NaN  |
| 4   | 40  | NaN    | 300  |
| 5   | 35  | 70000  | 250  |

Here:

- `age` has 2 missing values.
- `income` has 2 missing values.
- `fare` has 1 missing value.

## **2. First operation:&#x20;**`X_train.isnull()`

```
X_train.isnull()
```

This checks every cell and returns `True` or `False`.

| Row | age   | income | fare  |
| --- | ----- | ------ | ----- |
| 0   | False | False  | False |
| 1   | True  | False  | False |
| 2   | False | True   | False |
| 3   | True  | False  | True  |
| 4   | False | True   | False |
| 5   | False | False  | False |

## **3. Second operation:&#x20;**`.sum()`

```
X_train.isnull().sum()
```

Here's the important part.

By default, Pandas uses `axis=0` for `.sum()`, which means it adds values **vertically, column by column**.

**Visualise how the sum happens**

**age**

0 + 1 + 0 + 1 + 0 + 0

# **2**

Missing values

**income**

0 + 0 + 1 + 0 + 1 + 0

# **2**

Missing values

**fare**

0 + 0 + 0 + 1 + 0 + 0

# **1**

Missing values

**Result of&#x20;**`.sum()`

| Column name (index) | Sum (value) |
| ------------------- | ----------- |
| age                 | 2           |
| income              | 2           |
| fare                | 1           |

This is a Series, not a DataFrame row

Notice something important:

The result has the **column names as its index** and the missing counts as its values.

So Pandas already knows that 2 belongs to `age`, 2 belongs to `income`, and 1 belongs to `fare`.

It hasn't lost the column information!

## **4. Third operation:&#x20;**`.to_frame("missing_count")`

```
missing = X_train.isnull().sum().to_frame("missing_count")
```

Now we convert that Series into a DataFrame.

The result looks like this:

| Index  | missing_count |
| ------ | ------------- |
| age    | 2             |
| income | 2             |
| fare   | 1             |

**See the difference?**

- `age`, `income`, and `fare` are now the row indexes.
- `missing_count` is the actual DataFrame column.

This is why the counts don't get mixed up.

## **5. Fourth operation: Add the percentage column**

```
missing["missing_%"] = (    missing["missing_count"] / len(X_train) * 100).round(1)
```

Our DataFrame has 6 rows, so:

- Age: \\(2/6 \times 100 = 33.3\\%\\)
- Income: \\(2/6 \times 100 = 33.3\\%\\)
- Fare: \\(1/6 \times 100 = 16.7\\%\\)

The final result:

**Final&#x20;**`missing`**&#x20;DataFrame**

| Index  | missing_count | missing\_% |
| ------ | ------------- | ---------- |
| age    | 2             | 33.3       |
| income | 2             | 33.3       |
| fare   | 1             | 16.7       |

Each row represents one original feature/column, not one passenger.

## **6. Finally: Sort the DataFrame**

```
missing.sort_values("missing_%", ascending=False)
```

This sorts the rows according to the `missing_%` column, from highest to lowest.

For our example:

| Index  | missing_count | missing\_% |
| ------ | ------------- | ---------- |
| age    | 2             | 33.3       |
| income | 2             | 33.3       |
| fare   | 1             | 16.7       |

The order happens to remain the same because age and income have equal percentages.

## **7. One more important concept:&#x20;**`axis=0`**&#x20;vs&#x20;**`axis=1`

This is worth understanding now because you'll use it frequently in Pandas.

Using our Boolean missing-value DataFrame:

```
X_train.isnull().sum(axis=0)
```



axis=0

&#x20;Adds vertically, giving missing counts for each column.



```
X_train.isnull().sum(axis=1)
```



axis=1

&#x20;Adds horizontally, giving missing counts for each row.



For our example:

| Row | age   | income | fare  | Missing count (`axis=1`) |
| --- | ----- | ------ | ----- | ------------------------ |
| 0   | False | False  | False | 0                        |
| 1   | True  | False  | False | 1                        |
| 2   | False | True   | False | 1                        |
| 3   | True  | False  | True  | 2                        |
| 4   | False | True   | False | 1                        |
| 5   | False | False  | False | 0                        |

**Remember this simple rule:**

- `axis=0` → calculate down each column.
- `axis=1` → calculate across each row.

### **Quick check**

Suppose you execute:

```
X_train.isnull().sum(axis=1)
```

What will the result tell you?

Missing values in each column

Missing values in each row

Total missing values in the entire dataset

Check answer

**&#x20;Correct!**

It calculates horizontally across each row, telling you how many values are missing for each individual observation.

The main takeaway: `.sum()`**&#x20;doesn't decide whether the result should be a row or a column in your original DataFrame. It returns a Series indexed by the columns (with the default&#x20;**`axis=0`**), and&#x20;**`.to_frame()`**&#x20;converts that Series into a DataFrame.**