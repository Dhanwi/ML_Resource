# Module 1 --- Machine Learning Foundations

> **Purpose:** Understand what machine learning actually does, the
> vocabulary used in ML, the main learning paradigms, how datasets are
> split, and how to train your first classifier using scikit-learn.

This module follows the Titanic data exploration in Module 0 and moves
to a first ML task using the Iris dataset.

## Learning path

1.  What machine learning is.
2.  AI vs ML vs Deep Learning.
3.  Samples, features, targets, models and parameters.
4.  Supervised, unsupervised and reinforcement learning.
5.  Regression vs classification.
6.  The end-to-end ML workflow.
7.  Training, validation and test datasets.
8.  The Iris dataset and pairplot.
9.  The scikit-learn `fit → predict → score` pattern.
10. K-Nearest Neighbors (KNN).
11. Overfitting, underfitting and generalization.
12. Practice and knowledge check.

------------------------------------------------------------------------

## 1.1 What is Machine Learning?

**Machine Learning (ML)** is a way of teaching computers to learn
patterns from data instead of manually writing every rule.

Let's compare traditional programming with machine learning.

### Traditional programming

Suppose we want to identify spam emails. We might manually write rules:

``` python
if "win money" in email:
    result = "spam"
elif "lottery" in email:
    result = "spam"
else:
    result = "not spam"
```

The traditional programming idea is:

$$
\text{Rules}+\text{Data}\rightarrow\text{Answers}
$$

The problem is that real-world spam messages can contain thousands of
different patterns. Writing and maintaining every possible rule becomes
difficult.

### Machine Learning

Instead, we provide the algorithm with:

-   Many example emails.
-   The correct labels for those emails (spam or not spam).

The learning algorithm uses those examples to learn patterns.

$$
\text{Data}+\text{Correct Answers}
\rightarrow
\text{Learned Model}
$$

After training, the model can receive a new email and predict whether it
is spam.

Conceptually:

``` text
Traditional programming:
Rules + Data
     |
     v
  Answers

Machine learning:
Training examples + Correct labels
     |
     v
 Learning algorithm
     |
     v
 Trained model
     |
     v
 Predictions for new examples
```
![alt text](image.png)
The important distinction is that in ML, the model learns a mapping from
examples rather than relying only on rules manually written by a
developer.

------------------------------------------------------------------------

## 1.2 AI vs ML vs Deep Learning

The relationship is commonly represented as:

$$
\text{AI}\supset\text{ML}\supset\text{Deep Learning}
$$

This means:

-   Artificial Intelligence (AI) is the broadest field.
-   Machine Learning is one approach within AI.
-   Deep Learning is a subset of ML based on multi-layer neural
    networks.

![AI ML Deep Learning hierarchy](../images/ai-ml-dl-hierarchy.png)
![alt text](image-1.png)
### Artificial Intelligence (AI)

AI is the broad field of making machines perform tasks that generally
require human-like intelligence.

Examples include:

-   Planning.
-   Reasoning.
-   Language understanding.
-   Decision-making.

### Machine Learning (ML)

ML is a subset of AI in which systems learn patterns from data.

Examples:

-   House-price prediction.
-   Fraud detection.
-   Customer-churn prediction.
-   Spam classification.

### Deep Learning (DL)

Deep Learning is a subset of ML based on neural networks with multiple
layers.

Examples:

-   Image recognition.
-   Speech recognition.
-   Large language models.

**Connection to GenAI:** Modern large language models are generally
built using deep-learning architectures, particularly Transformer-based
neural networks. Understanding the ML foundations in this module helps
make later GenAI concepts easier to reason about.

------------------------------------------------------------------------

## 1.3 Important ML vocabulary

This is one of the most important conceptual sections. Let's use
house-price prediction as a consistent example.

Suppose we have this dataset:

    Size (sq ft)   Bedrooms   Age of house      Price
  -------------- ---------- -------------- ----------
            1000          2             10   ₹40 lakh
            1500          3              5   ₹65 lakh
            2000          4              2   ₹90 lakh
            1200          2              8   ₹48 lakh

### A. Sample / row / observation

One row represents one observation.

For example:

``` text
1000, 2, 10, 40 lakh
```

represents one house.

Therefore:

-   1 row = 1 sample.
-   1,000 rows = 1,000 samples.

The terms *sample*, *row* and *observation* are often used
interchangeably in this context.

### B. Feature (`X`)

Features are the input variables used to make a prediction.

In our example:

-   Size.
-   Number of bedrooms.
-   Age of the house.

These are the features. We commonly represent the feature matrix using
uppercase `X`.

$$
X=
\begin{bmatrix}
1000&2&10\\
1500&3&5\\
2000&4&2\\
1200&2&8
\end{bmatrix}
$$

Notice that the target price is not included in `X`.

The shape is:

$$
X.shape=(4,3)
$$

That means 4 observations and 3 features.

### C. Target (`y`)

The target is the value we want the model to predict. It is also called
the label or dependent variable in many supervised-learning contexts.

Here, the target is `Price`:

$$
y=
\begin{bmatrix}
40\\
65\\
90\\
48
\end{bmatrix}
$$

Therefore:

-   `X` = input features.
-   `y` = correct answers / target values.

For classification, `y` contains class labels. For regression, `y`
contains numerical values.

### D. Model

A model is a learned function that maps inputs to predicted outputs.

We can write:

$$
\hat{y}=f(X)
$$

Here:

-   `X` is the input.
-   `f` is the learned function.
-   (`\hat `{=tex}y) is the predicted output.
-   `y` is the actual target.

For example, the model receives:

``` text
Size = 1500
Bedrooms = 3
Age = 5
```

and might predict:

``` text
Price = ₹63 lakh
```

The prediction is an estimate based on patterns learned during training.
It does not have to equal the actual price.

### E. Parameters vs hyperparameters

These concepts are frequently confused.

**Parameters** are values learned by the model during training.

For example, a simple linear model may have:

$$
\hat{y}=wx+b
$$

-   `w` is a weight or slope.
-   `b` is a bias or intercept.

The training algorithm learns these values from data.

**Hyperparameters** are configuration choices made by the developer
before or around training. They control how an algorithm behaves.

  Algorithm        Example hyperparameter
  ---------------- ------------------------------
  KNN              Number of neighbors (`k`)
  Decision Tree    Maximum depth
  Random Forest    Number of trees
  Neural Network   Learning rate and batch size

Remember:

-   Parameters = learned by the model.
-   Hyperparameters = configured by us.

Some hyperparameters are selected through a validation process or
cross-validation rather than chosen only once by intuition.

### F. Training --- `fit()`

Training means allowing the model to learn patterns from training data.

``` python
model.fit(X_train, y_train)
```

The model receives:

-   Training features.
-   Their corresponding correct target values.

The algorithm uses them to construct or store what it needs for future
predictions.

The exact learning behavior depends on the algorithm. For example,
linear regression estimates coefficients, while KNN stores the training
examples and uses distances at prediction time.

### G. Inference / prediction --- `predict()`

After training, we provide new feature rows:

``` python
model.predict(X_new)
```

The model returns predictions for those inputs.

This process is called prediction or inference. In a deployed system,
inference is the stage where a trained model is used to respond to
incoming data.

------------------------------------------------------------------------

## 1.4 Types of Machine Learning

There are three major learning paradigms:

1.  Supervised learning.
2.  Unsupervised learning.
3.  Reinforcement learning.

![Three major machine learning
paradigms](../images/three-types-of-machine-learning.png)

### A. Supervised learning

Supervised learning uses labelled data. Each training example contains:

-   Input features (`X`).
-   The correct output (`y`).

Example:

    House size   Bedrooms      Price
  ------------ ---------- ----------
          1000          2   ₹40 lakh
          1500          3   ₹65 lakh
          2000          4   ₹90 lakh

We already know the correct prices in the training examples. The model
learns the relationship between house details and price.

Supervised learning has two major problem types.

#### 1. Regression

Regression predicts a continuous numerical value.

Examples:

-   House-price prediction.
-   Salary prediction.
-   Temperature prediction.
-   Delivery-time estimation.

The output is a number on a numerical scale.

#### 2. Classification

Classification predicts a category or class.

Examples:

-   Spam / not spam.
-   Fraud / not fraud.
-   Cat / dog.
-   Disease / no disease.

Classification can be:

-   **Binary classification:** exactly two classes.
-   **Multiclass classification:** three or more classes.

![Regression versus
classification](../images/regression-vs-classification.png)
![alt text](image-2.png)
### B. Unsupervised learning

Unsupervised learning uses data without a supplied target label.

We provide input features (`X`) but no correct output column (`y`) for
the algorithm to learn from.

The algorithm tries to discover hidden structure or patterns.

Example: an e-commerce company has customer data:

  Customer     Monthly spending   Purchases
  ---------- ------------------ -----------
  A                         500           2
  B                         600           3
  C                        5000          20
  D                        5500          25

We do not provide customer-group labels. An unsupervised algorithm may
discover groups such as lower-spending and higher-spending customers.

This is called **clustering**.

Two important unsupervised techniques:

#### 1. Clustering

Groups similar data points together.

Examples:

-   K-Means.
-   DBSCAN.

#### 2. Dimensionality reduction

Reduces the number of features while preserving as much useful
information as possible.

Example:

-   PCA (Principal Component Analysis).

### C. Reinforcement learning

Reinforcement learning is based on reward-driven learning through
interaction with an environment.

An agent takes actions, observes what happens and receives rewards or
penalties.

Important vocabulary:

  Term          Meaning
  ------------- ---------------------------------------
  Agent         Learner or decision-maker
  Environment   The world in which the agent operates
  State         The current situation
  Action        A decision taken by the agent
  Reward        Feedback received after an action

Example: a game-playing AI.

1.  The agent observes the current game state.
2.  It chooses an action.
3.  The environment changes.
4.  The agent receives a reward or penalty.
5.  It uses feedback to improve future decisions.

![Reinforcement learning agent environment
loop](../images/reinforcement-learning-loop.png)
![alt text](image-3.png)
### D. Quick comparison

  -----------------------------------------------------------------------
  Learning type     What              Main goal         Examples
                    data/feedback is                    
                    available?                          
  ----------------- ----------------- ----------------- -----------------
  Supervised        Features and      Learn             Regression,
                    known labels      input-to-output   classification
                                      mapping           

  Unsupervised      Features without  Discover          Clustering,
                    target labels     structure         dimensionality
                                                        reduction

  Reinforcement     Rewards from      Learn actions     Games, robotics
                    interaction       that maximize     
                                      reward            
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 1.5 Standard machine-learning workflow

A typical ML project follows a repeatable lifecycle:

``` text
1. Define problem
       |
2. Collect data
       |
3. EDA (explore)
       |
4. Clean / preprocess
       |
5. Split train / validation / test
       |
6. Train model
       |
7. Evaluate
       |
8. Tune
       |
9. Deploy and monitor
```

Let's understand every stage.

1.  **Define the problem:** Decide what you want to predict or discover.
    Identify the target, constraints and success metric.
2.  **Collect data:** Gather data from databases, APIs, CSV files, logs
    or other sources.
3.  **EDA (Exploratory Data Analysis):** Understand the data using
    statistics, tables and graphs.
4.  **Preprocessing:** Handle missing values, outliers, categorical
    encoding and scaling when needed.
5.  **Split the data:** Separate training data from data used for
    validation and final testing.
6.  **Train the model:** Let the algorithm learn from the training
    examples.
7.  **Evaluate:** Measure how well the model performs on data it did not
    train on.
8.  **Tune:** Improve performance by selecting hyperparameters and
    comparing model choices using validation or cross-validation.
9.  **Deploy and monitor:** Put the model into a real system and monitor
    its quality, latency, reliability and changes in incoming data.

For an AI Software Engineer, the last stages matter especially: a model
that works in a notebook still needs to become a reliable production
system.

------------------------------------------------------------------------

## 1.6 Train, validation and test split

This is a critical ML concept.

Imagine you have 100 questions for an exam. You study all 100 questions
and then take a test containing exactly those same questions. You may
score 100%, but that does not necessarily prove that you understand the
subject. You may have memorized the answers.

The same problem occurs in ML. If we train and evaluate a model using
the same data, the evaluation can be overly optimistic. We need examples
that the model did not use for training to estimate how well it
generalizes.

### A. Training set

The training set is the data used by the model to learn.

A common starting point is around 70--80% of the dataset, although the
right proportion depends on the amount of data and the task.

### B. Validation set

The validation set is used during model development to compare models
and choose hyperparameters.

It helps answer questions such as:

-   Which value of `k` works better for KNN?
-   Which model configuration performs better?
-   Should we use a different feature set?

The validation set should not be treated as the final unbiased test set
if we repeatedly make decisions based on it.

### C. Test set

The test set is held aside and used for final evaluation after
model-development choices are complete.

It estimates performance on unseen data. It should not be repeatedly
used to tune the model.

### D. Example three-way split

For 1,000 observations, an illustrative split could be:

  Dataset        Percentage   Number of rows Purpose
  ------------ ------------ ---------------- ------------------
  Training              70%              700 Fit the model
  Validation            15%              150 Compare and tune
  Test                  15%              150 Final evaluation

![Train validation test
split](../images/train-validation-test-split.png)
![alt text](image-4.png)
Your first notebook exercise uses the simpler 80% training and 20% test
split. A validation set is introduced here to explain the broader
workflow.

### E. Understanding `train_test_split()`

``` python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

#### 1. Importing the function

``` python
from sklearn.model_selection import train_test_split
```

-   `sklearn` is the scikit-learn library.
-   `model_selection` is the module containing tools for splitting data
    and selecting models.
-   `train_test_split` is the function that divides arrays or DataFrames
    into subsets.

#### 2. `X` and `y`

Remember:

-   `X` = feature matrix.
-   `y` = target values.

We split them together so that each feature row remains paired with its
correct target.

#### 3. `test_size=0.2`

This reserves 20% of the data for testing. The remaining 80% is used for
training.

For 1,000 observations:

$$
1000\times0.8=800\text{ training rows}
$$

$$
1000\times0.2=200\text{ test rows}
$$

#### 4. `random_state=42`

The split uses randomness. `random_state` fixes the random seed so the
split can be reproduced.

There is nothing mathematically special about 42. You could use 10, 100
or 123. The important thing is to keep the seed fixed when you want to
reproduce the same split.

#### 5. `stratify=y`

This is particularly useful for classification.

Suppose the full dataset contains:

``` text
Class 0: 80%
Class 1: 20%
```

We want both training and test sets to maintain approximately the same
class proportions.

`stratify=y` asks scikit-learn to preserve the target-class proportions
during splitting. This helps avoid an unrepresentative split,
particularly for smaller or imbalanced datasets.

Stratification is not a universal setting for every problem. For
time-series data, for example, random splitting may violate chronology;
a time-aware split is more appropriate.

#### 6. Understanding the four outputs

  Variable    Contains
  ----------- ---------------------------
  `X_train`   Training features
  `X_test`    Testing features
  `y_train`   Training targets / labels
  `y_test`    Testing targets / labels

### F. Why split `X` and `y` together?

Consider:

  House     Size   Actual price
  ------- ------ --------------
  A         1000        40 lakh
  B         1500        65 lakh
  C         2000        90 lakh

The first feature row belongs to House A, so its target must also belong
to House A.

If we independently shuffle `X` and `y`, their relationship gets
destroyed. `train_test_split(X, y)` handles the split together and
preserves the matching rows.

------------------------------------------------------------------------

## 1.7 First ML dataset --- Iris

Now we train an actual ML model.

The Iris dataset is a classic beginner dataset included with
scikit-learn.

It contains:

-   150 flower observations.
-   4 numerical features.
-   3 flower species.

Our task is to predict a flower's species from its measurements.

### A. Loading the dataset

``` python
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
```

Understand the code:

-   `load_iris` imports scikit-learn's built-in Iris dataset loader.
-   `as_frame=True` asks scikit-learn to provide the data in
    pandas-friendly DataFrame/Series form.
-   `iris` stores the returned dataset object.

The dataset object contains:

-   Feature data.
-   Target labels.
-   Target names.
-   Feature names.
-   Dataset description.

### B. Separating `X` and `y`

``` python
X, y = iris.data, iris.target
```

This is Python multiple assignment. It is equivalent to:

``` python
X = iris.data
y = iris.target
```

`X` contains four measurements:

1.  Sepal length.
2.  Sepal width.
3.  Petal length.
4.  Petal width.

`y` contains the target species encoded as numbers.

    Encoded target Species
  ---------------- ------------
                 0 Setosa
                 1 Versicolor
                 2 Virginica

The model learns to predict 0, 1 or 2.

### C. Inspecting the data

``` python
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Classes:", list(iris.target_names))

X.head()
```

Expected shapes:

``` text
X shape: (150, 4)
y shape: (150,)
```

Why?

-   There are 150 flower samples.
-   Each sample has 4 input features.
-   There are 150 corresponding target labels.

`list(iris.target_names)` converts the target-name array into a regular
Python list.

`X.head()` displays the first five feature rows.

### D. Understanding the Iris pairplot

Notebook code:

``` python
plot_df = iris.frame.copy()

plot_df["species"] = plot_df["target"].map(
    dict(enumerate(iris.target_names))
)

sns.pairplot(
    plot_df.drop(columns="target"),
    hue="species",
    palette="viridis",
    height=2.2
)

plt.suptitle(
    "Iris: setosa is easy to separate, the other two overlap a bit",
    y=1.02
)

plt.show()
```
![alt text](image-6.png)
A pairplot creates a collection of plots showing individual feature
distributions and relationships between pairs of features.

#### 1. `plot_df = iris.frame.copy()`

-   `iris.frame` contains the features and target in one DataFrame.
-   `.copy()` creates an independent copy.

We make a copy so that adding a column for visualization does not change
the original dataset object.

#### 2. Convert numerical targets into species names

``` python
plot_df["species"] = plot_df["target"].map(
    dict(enumerate(iris.target_names))
)
```

First:

``` python
enumerate(iris.target_names)
```

produces index/name pairs conceptually:

``` text
(0, "setosa")
(1, "versicolor")
(2, "virginica")
```

Then:

``` python
dict(enumerate(iris.target_names))
```

creates a dictionary:

``` python
{
    0: "setosa",
    1: "versicolor",
    2: "virginica"
}
```

Finally:

``` python
plot_df["target"].map(dictionary)
```

maps each numerical label to its readable species name.

For example:

``` text
0 -> setosa
1 -> versicolor
2 -> virginica
```

This makes the plot legend easier to understand.

#### 3. `.drop(columns="target")`

Removes the original numerical target column from the DataFrame passed
to the pairplot.

We already created a readable `species` column, so we do not need both
columns in the visualization.

#### 4. `sns.pairplot()`

``` python
sns.pairplot(
    plot_df.drop(columns="target"),
    hue="species",
    palette="viridis",
    height=2.2
)
```

  Argument              Meaning
  --------------------- ----------------------------------------------
  First argument        DataFrame to visualize
  `hue="species"`       Distinguishes species using different colors
  `palette="viridis"`   Selects the color palette
  `height=2.2`          Sets the height of each subplot in inches

#### 5. `plt.suptitle()`

``` python
plt.suptitle(
    "Iris: setosa is easy to separate, the other two overlap a bit",
    y=1.02
)
```

Adds a title for the overall pairplot figure.

`y=1.02` positions the title slightly above the normal top boundary so
it does not overlap the subplots.

#### How to read a pairplot

There are two kinds of plots inside it.

**Diagonal plots:** show the distribution of one feature at a time, such
as sepal length or petal width.

**Off-diagonal plots:** show scatterplots comparing pairs of features,
such as petal length vs petal width.

![Iris pairplot](../images/iris-pairplot.png)
![alt text](image-5.png)
#### What should you observe?

-   Setosa is relatively easy to separate from the other two species
    using petal measurements.
-   Versicolor and Virginica overlap more.
-   Some features are more informative than others.
-   Some classes are easier to distinguish than others.

**Why is this useful?** Before training a classifier, visualizations
help us understand whether the features contain useful information for
the prediction task.

### E. Splitting Iris into training and test sets

``` python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

The Iris dataset has 150 samples.

Training samples:

$$
150\times0.8=120
$$

Test samples:

$$
150\times0.2=30
$$

There are 50 samples in each species class. Stratification maintains the
class proportions:

  Set          Setosa   Versicolor   Virginica   Total
  ---------- -------- ------------ ----------- -------
  Training         40           40          40     120
  Testing          10           10          10      30

### F. Inspecting the split

``` python
print("Train:", X_train.shape)
print("Test:", X_test.shape)

print(
    "Class counts in train:",
    y_train.value_counts().sort_index().to_dict()
)

print(
    "Class counts in test:",
    y_test.value_counts().sort_index().to_dict()
)
```

Understand the additional methods:

-   `.value_counts()` counts occurrences of each class.
-   `.sort_index()` sorts the class labels in ascending order.
-   `.to_dict()` converts the result into a regular Python dictionary.

Expected output:

``` text
Train: (120, 4)
Test: (30, 4)

Class counts in train:
{0: 40, 1: 40, 2: 40}

Class counts in test:
{0: 10, 1: 10, 2: 10}
```

This confirms that the split preserved the class distribution.

------------------------------------------------------------------------

## 1.8 ML in four lines --- the scikit-learn pattern

This is one of the most important coding patterns to remember.

Most scikit-learn estimators follow this general structure:

``` python
model = Model(hyperparameters)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
score = model.score(X_test, y_test)
```

Let's understand each step.

### Step 1 --- Create the model

``` python
from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier(n_neighbors=5)
```

-   `KNeighborsClassifier` is a classification estimator.
-   `n_neighbors=5` is a hyperparameter.
-   `model` is the object containing the configured estimator.

We have created the model object, but have not trained it yet.

### Step 2 --- Train the model

``` python
model.fit(X_train, y_train)
```

This is where the estimator is fitted using the training examples.

We provide:

-   Training features.
-   Their corresponding correct labels.

The exact behavior depends on the algorithm.

For KNN, `fit()` stores the training observations and their labels. It
does not learn a set of coefficients in the same way that linear
regression does. This is why KNN is often called a **lazy-learning**
algorithm.

### Step 3 --- Make predictions

``` python
predictions = model.predict(X_test)
```

The model receives feature rows it did not use during fitting and
predicts their classes.

For Iris, predictions are numerical class labels such as:

``` text
[0, 1, 2, 1, 0, ...]
```

They represent:

-   0 = Setosa.
-   1 = Versicolor.
-   2 = Virginica.

### Step 4 --- Evaluate

``` python
model.score(X_test, y_test)
```

For a classifier, `.score()` returns accuracy.

$$
\text{Accuracy}
=
\frac{\text{Number of correct predictions}}
{\text{Total number of predictions}}
$$

Suppose:

-   27 predictions are correct.
-   30 predictions are made.

Then:

$$
\text{Accuracy}=\frac{27}{30}=0.9
$$

Accuracy = 90%.

For scikit-learn regressors, `.score()` commonly returns the coefficient
of determination, (R\^2), rather than accuracy. Always check the
estimator's documentation to confirm the metric.

------------------------------------------------------------------------

## 1.9 Understanding the K-Nearest Neighbors algorithm

KNN stands for **K-Nearest Neighbors**.

The basic idea:

> When a new observation arrives, find the K closest training
> observations and use their labels to decide the prediction.

The notebook uses:

``` python
from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

print(
    "Train accuracy:",
    round(model.score(X_train, y_train), 3)
)

print(
    "Test accuracy:",
    round(model.score(X_test, y_test), 3)
)

print(
    "Prediction for a new flower:",
    iris.target_names[
        model.predict([[5.0, 3.4, 1.5, 0.2]])[0]
    ]
)
```

### A. How KNN works --- majority voting

Suppose a new flower arrives. KNN:

1.  Calculates the distance between the new flower and the stored
    training flowers.
2.  Finds the five nearest observations.
3.  Checks their species labels.
4.  Selects the class with the majority of votes.

Imagine the five nearest flowers are:

``` text
Setosa
Setosa
Setosa
Versicolor
Versicolor
```

Votes:

``` text
Setosa      = 3 votes
Versicolor  = 2 votes
```

Prediction:

``` text
Setosa
```

![KNN nearest-neighbor voting](../images/knn-nearest-neighbors.png)
![alt text](image-7.png)
### B. What does `n_neighbors=5` mean?

``` python
model = KNeighborsClassifier(n_neighbors=5)
```

It tells KNN to consider five nearest training observations when
deciding a class.

If we use:

``` python
n_neighbors=1
```

only the closest neighbor determines the prediction.

If we use:

``` python
n_neighbors=15
```

the model considers 15 neighbors.

The choice of K affects how sensitive the classifier is to individual
training observations:

-   A very small K can be sensitive to noise and may overfit.
-   A very large K can smooth away useful local patterns and may
    underfit.

The best value should be selected using validation or cross-validation,
not by looking at test performance repeatedly.

### C. What distance does KNN use?

KNN commonly uses Euclidean distance for numerical features.

For two points with (n) features:

$$
d(\mathbf{x},\mathbf{z})
=
\sqrt{\sum_{j=1}^{n}(x_j-z_j)^2}
$$

For two features:

$$
d((x_1,x_2),(z_1,z_2))
=
\sqrt{(x_1-z_1)^2+(x_2-z_2)^2}
$$

The algorithm computes distances from the new observation to training
observations and selects the nearest ones.

**Important practical note:** KNN is distance-based. If one feature has
a much larger numerical scale than another, it can dominate the distance
calculation. This is why scaling is often important for KNN. We will
study StandardScaler, MinMaxScaler and RobustScaler in the preprocessing
module.

### D. Understanding the new-flower prediction

``` python
model.predict([[5.0, 3.4, 1.5, 0.2]])
```

The four values represent:

  Feature          Value
  -------------- -------
  Sepal length       5.0
  Sepal width        3.4
  Petal length       1.5
  Petal width        0.2

Why are there double square brackets?

Scikit-learn expects a two-dimensional feature matrix even when
predicting only one observation.

The input shape is:

``` text
(1, 4)
```

That means one sample and four features.

The prediction might return:

``` python
array([0])
```

The `[0]` after the prediction extracts the first predicted class:

``` python
model.predict([[5.0, 3.4, 1.5, 0.2]])[0]
```

Then:

``` python
iris.target_names[0]
```

converts class number 0 into the readable name:

``` text
setosa
```

The full expression:

``` python
iris.target_names[
    model.predict([[5.0, 3.4, 1.5, 0.2]])[0]
]
```

therefore returns the predicted species name.

### E. Train accuracy vs test accuracy

The notebook compares:

``` python
model.score(X_train, y_train)
model.score(X_test, y_test)
```

These are different measurements.

**Training accuracy:** how well the model predicts the examples it was
fitted on.

**Testing accuracy:** how well the model predicts the held-out examples
it did not use during fitting.

Consider these illustrative situations:

  Situation     Train accuracy   Test accuracy Interpretation
  ----------- ---------------- --------------- ------------------------------------
  A                        99%             65% Possible overfitting
  B                        60%             58% Possible underfitting
  C                        95%             93% Good generalization may be present

These are examples to explain the concepts, not the actual Iris model
results.

### F. Overfitting

Overfitting happens when a model learns the training examples too
specifically, including noise or accidental patterns. It performs very
well on training data but struggles with new examples.

### G. Underfitting

Underfitting happens when a model is too simple, too constrained or
poorly configured to learn the underlying patterns. It performs poorly
even on training data.
![alt text](image-8.png)
### H. Generalization

Generalization is the ability of a model to perform well on data it has
not seen during training.

A model with a strong training score but a much weaker test score may be
overfitting. Similar, strong training and test results are encouraging,
but you should also inspect the choice of metric, class balance, leakage
and the amount of available test data.

![KNN decision regions](../images/knn-decision-boundary.png)

------------------------------------------------------------------------

## 1.10 Complete Iris + KNN example

This combines the key steps into one runnable script.

``` python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# 1. Load data
iris = load_iris(as_frame=True)

# 2. Separate features and target
X = iris.data
y = iris.target

# 3. Inspect shapes and class names
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Classes:", list(iris.target_names))

# 4. Visualize feature relationships
plot_df = iris.frame.copy()
plot_df["species"] = plot_df["target"].map(
    dict(enumerate(iris.target_names))
)

sns.pairplot(
    plot_df.drop(columns="target"),
    hue="species",
    palette="viridis",
    height=2.2
)
plt.show()

# 5. Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)
print("Train class counts:", y_train.value_counts().sort_index().to_dict())
print("Test class counts:", y_test.value_counts().sort_index().to_dict())

# 6. Create and fit KNN
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# 7. Evaluate
train_accuracy = model.score(X_train, y_train)
test_accuracy = model.score(X_test, y_test)

print("Train accuracy:", round(train_accuracy, 3))
print("Test accuracy:", round(test_accuracy, 3))

# 8. Predict a new flower
new_flower = [[5.0, 3.4, 1.5, 0.2]]
predicted_class = model.predict(new_flower)[0]
predicted_species = iris.target_names[predicted_class]

print("Predicted species:", predicted_species)
```

**Important note about this first model:** this is an introductory KNN
demonstration. Because KNN relies on distances, a more careful practical
experiment should put feature scaling inside a pipeline and choose
`n_neighbors` using cross-validation. That will be covered when we
connect preprocessing with models.

------------------------------------------------------------------------

## 1.11 Module 1 --- What you should remember

  -----------------------------------------------------------------------
  Concept                             What you should understand
  ----------------------------------- -----------------------------------
  Machine learning                    Learning patterns from data rather
                                      than writing every rule

  AI / ML / DL                        AI is broad; ML is within AI; DL is
                                      within ML

  Sample                              One observation or row

  Feature (`X`)                       Input variable

  Target (`y`)                        Value or class to predict

  Model                               Learned mapping from inputs to
                                      predictions

  Parameter                           Value learned by the model

  Hyperparameter                      Setting configured by us

  Supervised learning                 Learns from labelled examples

  Unsupervised learning               Finds structure without target
                                      labels

  Reinforcement learning              Learns from actions and rewards

  Regression                          Predicts a continuous number

  Classification                      Predicts a category

  Train set                           Used to fit the model

  Validation set                      Used to compare/tune models

  Test set                            Used for final evaluation

  `fit()`                             Fits the estimator on training data

  `predict()`                         Produces predictions

  `score()`                           Returns the estimator's default
                                      score

  KNN                                 Predicts from nearby training
                                      observations

  Overfitting                         Fits training data too specifically

  Underfitting                        Fails to learn important patterns

  Generalization                      Performs well on unseen examples
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 1.12 Practice before moving to preprocessing

Try these questions without immediately looking at the answers.

1.  Your dataset has 5,000 rows and 8 features. What is `X.shape`?
2.  Which graph helps identify potential outliers using quartiles?
3.  You want to predict a house price. Is this regression or
    classification?
4.  What does `stratify=y` do?
5.  What does `model.fit(X_train, y_train)` do?
6.  What does `n_neighbors=5` mean in KNN?
7.  Why do we use separate training and test data?
8.  What is the difference between a parameter and a hyperparameter?
9.  Why does KNN often benefit from feature scaling?
10. What does the double-bracket input `[[5.0, 3.4, 1.5, 0.2]]`
    represent?
11. What is the difference between training accuracy and test accuracy?
12. What is the difference between overfitting and underfitting?

### Knowledge check --- answers

**1. Your dataset has 5,000 rows and 8 features. What is `X.shape`?**

Answer:

``` text
(5000, 8)
```

Rows represent samples; columns represent features.

**2. Which graph helps identify potential outliers using quartiles?**

Answer: Boxplot. It uses Q1, median, Q3 and the IQR-based whisker rule.

**3. Predicting a house price is which ML problem?**

Answer: Regression. The target is a continuous numerical value.

**4. What does `stratify=y` do?**

Answer: It maintains approximately the same class proportions in the
training and test subsets.

**5. What does `model.fit(X_train, y_train)` do?**

Answer: Fits/trains the estimator using the training features and their
corresponding target values.

**6. What does `n_neighbors=5` mean?**

Answer: KNN considers the five nearest training observations when making
a prediction.

### Suggested score interpretation

Use the quiz to identify concepts that need another pass. The goal is
not merely to memorize the answers; it is to be able to explain why each
answer is correct and demonstrate it in code.

------------------------------------------------------------------------

## 1.13 What comes next --- Data preprocessing

The next module covers a major part of practical ML engineering:
preparing imperfect real-world data.

Topics:

1.  **Missing values:** MCAR, MAR, MNAR, mean/median/mode imputation and
    KNN imputation.
2.  **Outliers:** Z-score, IQR, boxplots and capping.
3.  **Skewness:** log transformation, Box-Cox and Yeo-Johnson.
4.  **Encoding:** label encoding, ordinal encoding, one-hot encoding and
    the dummy-variable trap.
5.  **Scaling:** StandardScaler, MinMaxScaler and RobustScaler.
6.  **Pipelines:** `Pipeline`, `ColumnTransformer` and how preprocessing
    connects to a model.
7.  **Data leakage:** why preprocessing must be fitted on training data
    only.

We will also examine the preprocessing graphs:

-   Missing-value heatmap.
-   Imputation KDE graph.
-   Original vs transformed distribution histograms.
-   Before/after scaling boxplots.

**Recommendation:** Before moving on, make sure you can explain `X`,
`y`, `shape`, `fit()`, `predict()`, `score()`, the four main
visualization types and why train/test splitting matters.

**Next:** [Module 2 --- Data
Preprocessing](../Module-2-Data-Preprocessing/README.md).
