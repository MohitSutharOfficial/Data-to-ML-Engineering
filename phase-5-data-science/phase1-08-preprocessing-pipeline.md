---
title: "Data Preprocessing Pipelines"
phase: "Phase 1: Data Science Foundations — Module 8 of 10"
prerequisites: "Data Literacy (Module 1), Mathematics & Statistics (Module 2), Python/NumPy/Pandas/Data Cleaning (Module 3), SQL (Module 4), Data Visualization (Module 5), EDA (Module 6), Feature Engineering: Encoding & Scaling (Module 7a), Feature Engineering: Creating & Selecting Features (Module 7b)"
estimated_read_time: "1–2 weeks"
learning_objectives:
  - "8.1 — Build a scikit-learn Pipeline that chains imputation, encoding, scaling, and feature engineering into a single, leak-proof object"
  - "8.2 — Use ColumnTransformer to apply different preprocessing steps to different column types in a single pipeline"
  - "8.3 — Explain why preprocessing must happen inside cross-validation folds — not before — and implement this correctly"
  - "8.4 — Choose the right data splitting strategy (holdout, k-fold, stratified, time-series) for a given problem and justify the choice"
  - "8.5 — Serialize and reload a fitted pipeline for deployment, understanding what 'production-ready preprocessing' means in practice"
---

# Module 8 — Data Preprocessing Pipelines

---

# Table of Contents

- [8.1 Why This Module Exists](#81-why-this-module-exists)
  - [8.1.1 The Problem with Manual Preprocessing](#811-the-problem-with-manual-preprocessing)
  - [8.1.2 What a Pipeline Actually Is](#812-what-a-pipeline-actually-is)
- [8.2 The Anatomy of a scikit-learn Pipeline](#82-the-anatomy-of-a-scikit-learn-pipeline)
  - [8.2.1 Your First Pipeline — Three Lines That Change Everything](#821-your-first-pipeline--three-lines-that-change-everything)
  - [8.2.2 How fit, transform, and predict Flow Through a Pipeline](#822-how-fit-transform-and-predict-flow-through-a-pipeline)
  - [8.2.3 Why This Prevents Leakage](#823-why-this-prevents-leakage)
- [8.3 ColumnTransformer — Different Columns, Different Rules](#83-columntransformer--different-columns-different-rules)
  - [8.3.1 The Problem It Solves](#831-the-problem-it-solves)
  - [8.3.2 Building Your First ColumnTransformer](#832-building-your-first-columntransformer)
  - [8.3.3 The remainder Parameter](#833-the-remainder-parameter)
  - [8.3.4 Nesting ColumnTransformer Inside a Pipeline](#834-nesting-columntransformer-inside-a-pipeline)
- [8.4 Pipeline Components — Building Blocks](#84-pipeline-components--building-blocks)
  - [8.4.1 Handling Missing Values in a Pipeline](#841-handling-missing-values-in-a-pipeline)
  - [8.4.2 Encoding in a Pipeline](#842-encoding-in-a-pipeline)
  - [8.4.3 Scaling in a Pipeline](#843-scaling-in-a-pipeline)
  - [8.4.4 Feature Engineering in a Pipeline](#844-feature-engineering-in-a-pipeline)
  - [8.4.5 The Full Preprocessing Pipeline — Putting It All Together](#845-the-full-preprocessing-pipeline--putting-it-all-together)
- [8.5 Data Splitting — Train, Validate, Test](#85-data-splitting--train-validate-test)
  - [8.5.1 Why Split At All](#851-why-split-at-all)
  - [8.5.2 Holdout Split (Train/Test)](#852-holdout-split-traintest)
  - [8.5.3 The Validation Set — Why Two Splits Aren't Enough](#853-the-validation-set--why-two-splits-arent-enough)
  - [8.5.4 Cross-Validation — The Right Way to Evaluate](#854-cross-validation--the-right-way-to-evaluate)
  - [8.5.5 Stratified Splits — When Class Balance Matters](#855-stratified-splits--when-class-balance-matters)
  - [8.5.6 Time-Series Splits — When Order Matters](#856-time-series-splits--when-order-matters)
  - [8.5.7 The Splitting Decision Framework](#857-the-splitting-decision-framework)
- [8.6 Cross-Validation × Pipelines — Where It All Comes Together](#86-cross-validation--pipelines--where-it-all-comes-together)
  - [8.6.1 Why the Pipeline Must Live Inside the CV Loop](#861-why-the-pipeline-must-live-inside-the-cv-loop)
  - [8.6.2 cross_val_score with a Pipeline](#862-cross_val_score-with-a-pipeline)
  - [8.6.3 GridSearchCV with a Pipeline](#863-gridsearchcv-with-a-pipeline)
- [8.7 Saving and Loading Pipelines](#87-saving-and-loading-pipelines)
  - [8.7.1 Why This Matters](#871-why-this-matters)
  - [8.7.2 joblib — The Standard Approach](#872-joblib--the-standard-approach)
- [8.8 Full Worked Example — End-to-End Pipeline for the Titanic](#88-full-worked-example--end-to-end-pipeline-for-the-titanic)
- [8.9 Common Mistakes](#89-common-mistakes)
- [8.10 Practice & Projects](#810-practice--projects)
- [8.11 Interview Questions](#811-interview-questions)
- [Key Takeaways](#key-takeaways)
- [Concept Map — How It All Connects](#concept-map--how-it-all-connects)
- [What's Coming Next](#whats-coming-next)
- [Carry Forward to Next Module](#carry-forward-to-next-module)

---

You've spent the last two modules making careful, deliberate decisions about how to preprocess data. You've learned *which* encoding to use for which feature. *Which* scaler for which model. *Which* features to engineer, and *which* to select. You've written the code to do each step — impute, encode, scale, engineer, select — one at a time, in separate code cells, tracking variables like `X_train_encoded`, `X_train_scaled`, `X_train_final`.

It works. But let me show you how it breaks.

You build a preprocessing notebook for a credit risk model. You fit a `StandardScaler` on `X_train`, transform `X_train` and `X_test`, then train your model. Accuracy: 88%. You're happy.

Six months later, a colleague needs to add a feature. They open your notebook, add the feature, but accidentally call `scaler.fit_transform()` on the full dataset instead of just the training set. No error message. The scaler now knows the test set's mean and standard deviation. The test accuracy jumps to 91%. Everyone celebrates. In production, the model performs at 82%. Nobody understands why the offline number doesn't match. Three weeks of debugging later, someone finds the leakage.

Or: you ship the model. A new batch of data arrives. You need to preprocess it *exactly* the same way — same imputation strategy, same encoding, same scaler parameters learned from training. But the preprocessing was scattered across 14 notebook cells. Which cell computed the median age? Which cell fitted the encoder? You try to reproduce it, get slightly different results, and now you can't tell if the model is broken or the preprocessing is.

Or: you want to try a Random Forest instead of logistic regression. But the Random Forest doesn't need scaling. You need to restructure your entire preprocessing code. You change six cells, miss one, and now the pipeline is inconsistent.

Every one of these scenarios has the same root cause: **preprocessing as scattered, manual, ad-hoc code instead of a single, automated, reproducible object.**

This module solves that. You'll learn to build a scikit-learn `Pipeline` — a single object that chains every preprocessing step together, guarantees the right fit/transform order, prevents leakage by construction, and can be saved, loaded, and applied to new data identically. It's the difference between a recipe scribbled on napkins and a recipe tested, sealed, and handed to a kitchen that reproduces your dish perfectly every time.

> **Callback to Module 1 (Data Literacy), section 1.4.4:** You met the concept of a *data pipeline* early on — an automated system that moves data from raw to ready, transforming it along the way. "Like a water treatment plant," we said. That was the idea in the abstract. This module is the idea made concrete: a scikit-learn `Pipeline` that takes raw features in and outputs model-ready features, automatically and reproducibly.

---

# 8.1 Why This Module Exists

---

## 8.1.1 The Problem with Manual Preprocessing

Here's a typical preprocessing workflow from your Module 7a and 7b notebooks, written as manual code:

```python
# Step 1: Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 2: Impute missing values
imputer = SimpleImputer(strategy='median')
X_train[numeric_cols] = imputer.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = imputer.transform(X_test[numeric_cols])

# Step 3: Encode categoricals
ohe = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
X_train_cat = ohe.fit_transform(X_train[cat_cols])
X_test_cat = ohe.transform(X_test[cat_cols])

# Step 4: Scale numerics
scaler = StandardScaler()
X_train_num = scaler.fit_transform(X_train[numeric_cols])
X_test_num = scaler.transform(X_test[numeric_cols])

# Step 5: Combine
X_train_final = np.hstack([X_train_num, X_train_cat])
X_test_final = np.hstack([X_test_num, X_test_cat])

# Step 6: Train
model = LogisticRegression()
model.fit(X_train_final, y_train)
```

This code is *correct*. But it has five problems:

**1. It's fragile.** Change one step — add a column, remove an encoder, switch from StandardScaler to MinMaxScaler — and you need to trace through the entire chain to make sure nothing breaks. The more complex the preprocessing, the more likely a silent error.

**2. It leaks if you make one wrong call.** The difference between `imputer.fit_transform(X_train)` (correct) and `imputer.fit_transform(X)` (leaks) is a single variable name. No error, no warning, just silently inflated test metrics.

**3. It can't be used for cross-validation correctly.** If you do preprocessing *before* cross-validation, the scaler and encoder are fitted on data that includes validation folds. That's leakage. To do it correctly, you'd need to re-fit all preprocessing inside every fold — which means duplicating this code inside a manual loop.

**4. It can't be saved as one object.** You need to save the imputer, the encoder, the scaler, and the model separately. In production, you load four objects, apply them in the right order, and hope nothing changed.

**5. It doesn't compose.** Want to try a different model? You re-run the same preprocessing code. Want to grid-search over both preprocessing parameters *and* model hyperparameters? You can't — they're separate objects.

A `Pipeline` solves all five problems.

---

## 8.1.2 What a Pipeline Actually Is

A **pipeline** is a sequence of preprocessing steps followed by a model, packaged into a single scikit-learn object. You call `fit()` on it once, and it fits every step in order. You call `predict()` on it, and it transforms the data through every step before predicting. You pass it to `cross_val_score()`, and it correctly re-fits the preprocessing inside every fold.

```mermaid
flowchart LR
    RAW["Raw Data"] --> S1["Step 1:\nImpute"]
    S1 --> S2["Step 2:\nEncode"]
    S2 --> S3["Step 3:\nScale"]
    S3 --> S4["Step 4:\nModel"]
    S4 --> PRED["Predictions"]

    subgraph PIPELINE["Pipeline (one object)"]
        S1
        S2
        S3
        S4
    end

    style PIPELINE fill:#1A237E,color:#fff,stroke:#fff
    style RAW fill:#E65100,color:#fff
    style PRED fill:#2E7D32,color:#fff
```

Think of it as a factory assembly line. Raw materials (raw data) enter one end. Each station performs one operation: clean, encode, scale, model. The finished product (predictions) comes out the other end. The entire line is one machine — you don't disassemble it to move it, you don't manually carry parts between stations.

The key insight: **the pipeline enforces the right order of operations and the right fit/transform separation, by design, not by discipline.** You can't accidentally fit-transform on the wrong data because the pipeline handles it internally.

---

# 8.2 The Anatomy of a scikit-learn Pipeline

---

## 8.2.1 Your First Pipeline — Three Lines That Change Everything

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

# Build the pipeline: impute → scale → model
pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),   # Step 1: fill missing values
    ('scaler',  StandardScaler()),                    # Step 2: standardize
    ('model',   LogisticRegression(max_iter=1000))    # Step 3: classify
])

# Use it exactly like a single model
pipe.fit(X_train, y_train)          # fits imputer, then scaler, then model — all on X_train
accuracy = pipe.score(X_test, y_test)  # transforms X_test through imputer+scaler, then predicts
```

That's it. Three steps, one object. No intermediate variables. No manual `fit_transform` on train, `transform` on test. The pipeline does this automatically.

**What each argument means:**

The `Pipeline` constructor takes a list of `(name, estimator)` tuples:

- `name` — a string you choose. Used to access individual steps later (e.g., `pipe['scaler']` returns the fitted `StandardScaler`).
- `estimator` — any scikit-learn transformer (has `fit` + `transform`) or, for the last step only, a model (has `fit` + `predict`).

The names must be unique. The order matters — steps execute left-to-right.

**Shorthand with `make_pipeline`:**

If you don't need custom names, `make_pipeline` auto-generates them from the class names:

```python
from sklearn.pipeline import make_pipeline

pipe = make_pipeline(
    SimpleImputer(strategy='median'),
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)
# Step names auto-generated: 'simpleimputer', 'standardscaler', 'logisticregression'
```

---

## 8.2.2 How fit, transform, and predict Flow Through a Pipeline

This is the most important mental model in the entire module. Understand this, and everything else is details.

**When you call `pipe.fit(X_train, y_train)`:**

```
Step 1 (imputer):   fit on X_train → transform X_train → output X_train_imputed
Step 2 (scaler):    fit on X_train_imputed → transform X_train_imputed → output X_train_scaled
Step 3 (model):     fit on X_train_scaled, y_train
```

Each step fits on the *output* of the previous step. The imputer learns medians from the raw training data. The scaler learns means and standard deviations from the imputed training data. The model trains on the scaled training data.

**When you call `pipe.predict(X_test)`:**

```
Step 1 (imputer):   transform X_test (using parameters learned during fit) → X_test_imputed
Step 2 (scaler):    transform X_test_imputed (using parameters learned during fit) → X_test_scaled
Step 3 (model):     predict on X_test_scaled → predictions
```

No re-fitting. The imputer uses the medians it learned from training data. The scaler uses the mean and std it learned from training data. The model uses the weights it learned from training data. Every step *transforms* the test data using *training-data parameters*.

```
                    fit()                                predict()
                    ─────                                ─────────
X_train ─→ [fit_transform] ─→ [fit_transform] ─→ [fit]    X_test ─→ [transform] ─→ [transform] ─→ [predict]
            Imputer              Scaler          Model                 Imputer         Scaler         Model
             (learns              (learns        (learns               (applies         (applies       (uses
              medians)             μ, σ)          weights)              medians)         μ, σ)         weights)
```

> **Think About It:** Before reading on, answer this: if you call `pipe.fit(X_train, y_train)` and then `pipe.predict(X_train)`, will the imputer re-learn medians from X_train? No — `predict` only *transforms*. The medians were learned once during `fit` and are stored inside the imputer. `predict` applies the stored medians, scales with the stored μ and σ, and predicts with the stored model weights.

---

## 8.2.3 Why This Prevents Leakage

> **Callback to Module 7a, section 7a.8:** You learned the cardinal rule — fit on train, transform both. And the specific leakage risks: target encoding leakage, scaling leakage, and unknown category handling.

The pipeline enforces this rule automatically:

1. **You can't accidentally fit on the full dataset.** The pipeline calls `fit` only during `pipe.fit()`, which you call only on training data. When you call `pipe.predict(X_test)` or `pipe.score(X_test, y_test)`, no fitting happens — only transforming.

2. **Cross-validation refits correctly.** When you pass the pipeline to `cross_val_score()`, scikit-learn creates fresh copies of the pipeline for each fold. Each copy fits its imputer, scaler, and model *only* on that fold's training data. The validation fold is only transformed, never fitted on.

3. **Production preprocessing is identical.** The fitted pipeline is one object. Save it, load it in production, call `pipe.predict(new_data)`. The exact same imputation, encoding, and scaling from training is applied. No chance of a parameter mismatch.

Without a pipeline, leakage prevention depends on *your discipline* — remembering to call `transform` instead of `fit_transform` on test data, in every cell, for every preprocessor. With a pipeline, leakage prevention is *structural* — the pipeline's API makes it impossible to accidentally fit on test data.

> **Common Mistake:** Building a pipeline but then calling `pipe.fit(X, y)` on the full dataset before splitting, and evaluating with `pipe.score(X_test, y_test)`. The pipeline is no longer leak-proof because *you* fitted it on data that includes the test set. The pipeline prevents leakage *within* its steps — it doesn't prevent you from passing in the wrong data. Always split first, then fit the pipeline on training data only.

---

# 8.3 ColumnTransformer — Different Columns, Different Rules

---

## 8.3.1 The Problem It Solves

The simple pipeline from Section 8.2 has a limitation: every step applies to *all* columns. But real datasets have different column types that need different preprocessing:

- **Numeric columns** → impute with median, then scale
- **Categorical columns (low cardinality)** → impute with mode, then one-hot encode
- **Categorical columns (high cardinality)** → impute with mode, then target encode
- **Binary columns** → pass through as-is

You can't put `StandardScaler` and `OneHotEncoder` in the same pipeline — the scaler would choke on string data, and the encoder would choke on numeric data. You need a way to route different columns through different preprocessing paths and reassemble them at the end.

That's what `ColumnTransformer` does. It's a **parallel router** — it sends different columns through different pipelines, then concatenates the results.

```mermaid
flowchart TD
    INPUT["Raw DataFrame\n(numeric + categorical + binary)"]
    
    INPUT --> NUM["Numeric Pipeline\nImpute (median) → Scale"]
    INPUT --> CAT["Categorical Pipeline\nImpute (mode) → One-Hot"]
    INPUT --> BIN["Binary Columns\nPassthrough"]
    
    NUM --> CONCAT["ColumnTransformer\nconcatenates outputs"]
    CAT --> CONCAT
    BIN --> CONCAT
    
    CONCAT --> MODEL["Model"]

    style INPUT fill:#E65100,color:#fff
    style CONCAT fill:#1565C0,color:#fff
    style MODEL fill:#2E7D32,color:#fff
```

---

## 8.3.2 Building Your First ColumnTransformer

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Define which columns get which treatment
numeric_features = ['age', 'fare', 'sibsp', 'parch']
categorical_features = ['embarked', 'pclass']

# Build separate pipelines for each column type
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler())
])

categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
])

# ColumnTransformer: route columns to the right pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_pipeline, numeric_features),       # (name, pipeline, columns)
        ('cat', categorical_pipeline, categorical_features)
    ]
)
```

**What each argument means:**

The `transformers` parameter takes a list of `(name, transformer, columns)` triples:

- `name` — a string label (used for accessing steps and naming output columns)
- `transformer` — a single transformer *or* a pipeline of transformers to apply to these columns
- `columns` — which columns to route here. Can be a list of column names, a list of indices, or a callable that selects columns dynamically

The ColumnTransformer processes each group of columns *independently and in parallel*, then concatenates the results horizontally (column-wise). The output has columns from all transformers, in the order they're listed.

---

## 8.3.3 The remainder Parameter

What happens to columns that aren't listed in any transformer? By default, **they're dropped.** This is a common source of confusion — you list 6 columns, and your other 3 columns silently disappear.

```python
# Option 1 (default): Drop unlisted columns
preprocessor = ColumnTransformer(transformers=[...])  # remainder='drop'

# Option 2: Pass unlisted columns through unchanged
preprocessor = ColumnTransformer(
    transformers=[...],
    remainder='passthrough'  # keeps unlisted columns as-is
)

# Option 3: Apply a transformer to unlisted columns
preprocessor = ColumnTransformer(
    transformers=[...],
    remainder=StandardScaler()  # scales any unlisted numeric columns
)
```

**The practical default:** Use `remainder='passthrough'` when you have columns (like binary features or already-processed features) that need no further transformation. Use `remainder='drop'` when you've explicitly listed every column you want — which is the safer approach because it forces you to think about every column.

> **Think About It:** You build a ColumnTransformer with numeric and categorical pipelines. You forget to list the `sex_binary` column. With `remainder='drop'` (the default), that feature silently disappears from your model. With `remainder='passthrough'`, it's included unchanged. Which is safer? `'drop'` is safer in development — it forces you to account for every column. `'passthrough'` is pragmatic in exploration — nothing gets lost by accident. Choose based on your stage: explicit in production, lenient in exploration.

---

## 8.3.4 Nesting ColumnTransformer Inside a Pipeline

The ColumnTransformer is a transformer — it has `fit` and `transform`. So you can nest it inside a Pipeline as a preprocessing step, followed by a model:

```python
from sklearn.linear_model import LogisticRegression

# Full pipeline: preprocessing (ColumnTransformer) → model
full_pipeline = Pipeline([
    ('preprocessor', preprocessor),              # the ColumnTransformer from above
    ('model',        LogisticRegression(max_iter=1000))
])

# Now use it as a single object
full_pipeline.fit(X_train, y_train)
full_pipeline.score(X_test, y_test)
```

This single object takes a raw DataFrame with mixed types, routes columns through the right preprocessing, and trains a model — all in one `fit()` call. This is the pattern you'll use for every ML project going forward.

---

# 8.4 Pipeline Components — Building Blocks

---

Now let's look at each preprocessing step as a pipeline component, covering the details that matter when you chain them together.

## 8.4.1 Handling Missing Values in a Pipeline

> **Callback to Module 3c (Data Cleaning):** You learned imputation strategies — mean, median, mode, constant, and more advanced techniques. Here, you wrap those strategies into pipeline steps so they're applied automatically and consistently.

```python
from sklearn.impute import SimpleImputer

# Numeric: fill with median (robust to outliers)
numeric_imputer = SimpleImputer(strategy='median')

# Categorical: fill with most frequent value (mode)
categorical_imputer = SimpleImputer(strategy='most_frequent')

# Or fill with a constant (useful for "missing" as a category)
categorical_imputer_constant = SimpleImputer(strategy='constant', fill_value='Unknown')
```

**Why imputation must be inside the pipeline:**

If you impute *before* splitting, the median you compute includes test data values. In a pipeline, the imputer is fitted inside `pipe.fit(X_train)`, so the median comes from training data only. When `pipe.predict(X_test)` is called, the imputer applies the *training median* to fill test missing values. This is exactly the behavior you want.

**Imputation order matters.** The imputer must be the *first* step in any column's pipeline. Encoders and scalers can't handle NaN values — they'll error or produce garbage. Impute first, then encode/scale.

---

## 8.4.2 Encoding in a Pipeline

> **Callback to Module 7a:** Encoding decisions — one-hot for low-cardinality nominal features, ordinal for ordinal features and tree models, target encoding for high-cardinality features.

```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

# One-hot encoding — for nominal, low-cardinality features
ohe = OneHotEncoder(
    drop='first',                # avoid multicollinearity for linear models
    handle_unknown='ignore',     # new categories at inference → all zeros
    sparse_output=False          # return dense array (easier to work with in pipelines)
)

# Ordinal encoding — for ordinal features or tree models with nominal data
oe = OrdinalEncoder(
    handle_unknown='use_encoded_value',
    unknown_value=-1             # unseen categories → -1
)

# Target encoding — for high-cardinality features
te = TargetEncoder(
    smooth='auto'                # automatic regularization
)
```

**The target encoding nuance:** `TargetEncoder` needs `y` during fitting. When you put it inside a pipeline and call `pipe.fit(X_train, y_train)`, scikit-learn passes `y_train` through to the `TargetEncoder.fit()` method. This just works — the pipeline propagates `y` to steps that need it.

**Multiple encoding strategies on different columns:** This is where ColumnTransformer shines. You can have one transformer for one-hot columns, another for ordinal columns, and a third for target-encoded columns:

```python
preprocessor = ColumnTransformer([
    ('onehot',  ohe_pipeline,     ['color', 'city']),        # low-cardinality nominal
    ('ordinal', oe_pipeline,      ['education', 'size']),    # ordinal features
    ('target',  te_pipeline,      ['zip_code', 'employer']), # high-cardinality
    ('numeric', numeric_pipeline, ['age', 'income', 'fare']) # numeric features
])
```

Each group of columns gets exactly the encoding strategy you decided on in Module 7a — but now it's encoded in the pipeline definition, not scattered across notebook cells.

---

## 8.4.3 Scaling in a Pipeline

> **Callback to Module 7a, section 7a.7:** Standardization for most models, normalization for neural networks and bounded features, neither for tree-based models.

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Standardization (z-score): mean=0, std=1
scaler = StandardScaler()

# Normalization (min-max): [0, 1]
normalizer = MinMaxScaler()
```

**Scaling goes *after* encoding in the pipeline.** If you one-hot encode first, the resulting binary columns (0/1) pass through the scaler. StandardScaler will center them around their mean — which makes one-hot columns take values like -0.3 and 0.7 instead of clean 0s and 1s. Is this a problem?

For **linear models**: it's fine — the model works with any numeric values.
For **interpretability**: it's ugly — encoded "yes/no" columns now have non-obvious values.
For **tree models**: scaling doesn't happen at all (you shouldn't be scaling for trees).

**Practical recommendation:** In most pipelines, put the scaler inside the *numeric* sub-pipeline only — don't scale one-hot encoded columns. The ColumnTransformer naturally achieves this by routing numeric and categorical columns through separate sub-pipelines.

---

## 8.4.4 Feature Engineering in a Pipeline

> **Callback to Module 7b:** Polynomial features, interaction features, and custom transformations.

Scikit-learn's `PolynomialFeatures` and other transformers can go directly into a pipeline:

```python
from sklearn.preprocessing import PolynomialFeatures

# Add degree-2 polynomial features after scaling
numeric_pipeline_with_poly = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler()),
    ('poly',    PolynomialFeatures(degree=2, include_bias=False))
])
```

**Custom transformers with FunctionTransformer:**

For feature engineering that doesn't have a built-in scikit-learn class — like computing `lot_area = lot_length × lot_width` or extracting `day_of_week` from a timestamp — you can write a custom transformer:

```python
from sklearn.preprocessing import FunctionTransformer
import numpy as np

# Log transform (for skewed features like fare)
log_transformer = FunctionTransformer(np.log1p, validate=True)

# Custom feature engineering function
def add_engineered_features(X):
    """Add domain-specific features. X is a DataFrame."""
    X = X.copy()
    X['lot_area'] = X['lot_length'] * X['lot_width']
    X['house_age'] = X['year_sold'] - X['year_built']
    X['bedrooms_per_room'] = X['bedrooms'] / X['total_rooms'].clip(lower=1)
    return X

# Wrap it in a FunctionTransformer for pipeline compatibility
feature_engineer = FunctionTransformer(add_engineered_features, validate=False)
```

`FunctionTransformer` wraps any function into a scikit-learn transformer with `fit` and `transform` methods. The `fit` method does nothing (the function is stateless). The `transform` method calls your function. This lets you insert arbitrary feature engineering into a pipeline.

**When you need a stateful custom transformer** — one that learns something from training data (like computing the mean price per neighborhood) — you need to write a proper scikit-learn transformer class:

```python
from sklearn.base import BaseEstimator, TransformerMixin

class NeighborhoodPriceEncoder(BaseEstimator, TransformerMixin):
    """Encode neighborhoods by their mean target value (fitted on training data only)."""
    
    def fit(self, X, y=None):
        # Learn the mean target per neighborhood from training data
        self.means_ = X.groupby('neighborhood')['price'].mean().to_dict()
        self.global_mean_ = X['price'].mean()
        return self
    
    def transform(self, X):
        X = X.copy()
        X['neighborhood_mean_price'] = X['neighborhood'].map(self.means_).fillna(self.global_mean_)
        return X
```

This is the same pattern as scikit-learn's built-in transformers: `fit` learns parameters from training data, `transform` applies them. The pipeline ensures `fit` is called on training data and `transform` is called on both train and test.

---

## 8.4.5 The Full Preprocessing Pipeline — Putting It All Together

Let's build the complete pipeline for a dataset with mixed types:

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression

# ━━━ Define column groups ━━━
numeric_features = ['age', 'fare', 'sibsp', 'parch']
nominal_features = ['embarked']
ordinal_features = ['pclass']               # 1st, 2nd, 3rd class — ordinal
binary_features = ['sex_binary']            # already 0/1

# ━━━ Build sub-pipelines for each column type ━━━
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler())
])

nominal_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
])

ordinal_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder())
])

# ━━━ ColumnTransformer: route columns to sub-pipelines ━━━
preprocessor = ColumnTransformer([
    ('num',     numeric_pipeline,  numeric_features),
    ('nominal', nominal_pipeline,  nominal_features),
    ('ordinal', ordinal_pipeline,  ordinal_features),
    ('binary',  'passthrough',     binary_features)   # 'passthrough' = don't transform
])

# ━━━ Full pipeline: preprocessing → model ━━━
full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model',        LogisticRegression(max_iter=1000))
])

# ━━━ Use it ━━━
full_pipeline.fit(X_train, y_train)
print(f"Train accuracy: {full_pipeline.score(X_train, y_train):.3f}")
print(f"Test accuracy:  {full_pipeline.score(X_test, y_test):.3f}")
```

**What this pipeline does, step by step:**

1. When `fit(X_train, y_train)` is called:
   - `age`, `fare`, `sibsp`, `parch` → imputed with training medians, then standardized using training mean/std
   - `embarked` → imputed with training mode, then one-hot encoded (learning the categories from training data)
   - `pclass` → imputed with training mode, then ordinal encoded
   - `sex_binary` → passed through unchanged
   - All outputs concatenated → fed into logistic regression for training

2. When `score(X_test, y_test)` is called:
   - Every step *transforms* using parameters learned from training data
   - No re-fitting, no leakage

**Inspecting the pipeline:**

```python
# Access individual steps
preprocessor_fitted = full_pipeline['preprocessor']
model_fitted = full_pipeline['model']

# Get feature names after transformation
feature_names = full_pipeline['preprocessor'].get_feature_names_out()
print(feature_names)
# ['num__age', 'num__fare', 'num__sibsp', 'num__parch',
#  'nominal__embarked_Q', 'nominal__embarked_S',
#  'ordinal__pclass',
#  'binary__sex_binary']

# Check model coefficients with meaningful feature names
import pandas as pd
coef_df = pd.Series(model_fitted.coef_[0], index=feature_names).sort_values()
print(coef_df)
```

The `get_feature_names_out()` method is invaluable — it tells you exactly which columns the model sees after all transformations, with prefixed names that trace back to the original columns.

---

# 8.5 Data Splitting — Train, Validate, Test

---

## 8.5.1 Why Split At All

You've been splitting data since Module 3c. But this module is where we explain the *why* deeply enough that you never get it wrong, even in tricky situations.

Imagine you're studying for an exam. You have 100 practice questions. You study all 100 and then test yourself on the *same 100 questions*. You score 95%. Are you actually good at the subject, or did you just memorize the answers?

You'd only know your *real* ability if you tested yourself on questions you'd *never seen before* — questions that weren't part of your study material.

Machine learning models have the same problem. A model trained on 10,000 rows and evaluated on those *same* 10,000 rows will always look good — it had a chance to memorize patterns in that specific data, including the noise. The only honest evaluation is on data the model has never seen.

**Splitting creates that honesty.** You set aside some data that the model never trains on, and you use it exclusively for evaluation. The model's performance on this unseen data is your best estimate of how it'll perform in the real world.

---

## 8.5.2 Holdout Split (Train/Test)

The simplest split: divide the data into two parts.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,          # 80% train, 20% test
    random_state=42,         # reproducible split
    stratify=y               # preserve class proportions (for classification)
)
```

**Typical ratios:**

| Dataset size | Recommended split | Reasoning |
|---|---|---|
| Small (< 5,000 rows) | 70/30 or 80/20 | Need enough test data for reliable evaluation |
| Medium (5,000–100,000) | 80/20 | Standard default |
| Large (100,000+) | 90/10 or even 95/5 | Even 5% is thousands of rows — plenty for evaluation |

**The `random_state` parameter:** Setting `random_state=42` (or any fixed integer) ensures the same split every time you run the code. Without it, you'd get a different split on each run, making results non-reproducible. Always set it during development. The specific number doesn't matter — 42 is a convention, not magic.

**The `stratify` parameter:** For classification problems, `stratify=y` ensures each class appears in train and test in the same proportion as the full dataset. If your dataset has 10% positive and 90% negative, both train and test will maintain that 10/90 ratio. Without stratification, a random split might put 12% positives in training and 6% in test — giving the model a skewed view of the class distribution.

---

## 8.5.3 The Validation Set — Why Two Splits Aren't Enough

Here's a scenario that trips up nearly every beginner.

You build a logistic regression pipeline. Test accuracy: 84%. You try a Random Forest. Test accuracy: 87%. You try XGBoost. Test accuracy: 89%. You try XGBoost with 20 different hyperparameter settings. Best test accuracy: 91%.

You deploy the 91% model. In production, it performs at 85%.

What happened? You used the test set to *make decisions* — which model to pick, which hyperparameters to use. Each time you checked the test accuracy and adjusted your approach, the test set stopped being "unseen." You effectively optimized for this specific test set. Your 91% was partly real performance and partly overfitting to the particular quirks of this test set.

The fix: **three-way split.**

```
Full data → Train (60–70%) + Validation (15–20%) + Test (15–20%)
```

- **Train:** Fit the model.
- **Validation:** Evaluate and compare different models/hyperparameters. Make decisions based on this.
- **Test:** Evaluate *once*, at the very end, after all decisions are final. This is your honest estimate.

```python
# Three-way split
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.18, random_state=42, stratify=y_temp)
# 0.18 of 0.85 ≈ 0.15 of the full dataset

# Use val for model selection
pipe_lr = Pipeline([...])
pipe_lr.fit(X_train, y_train)
print(f"LR validation accuracy: {pipe_lr.score(X_val, y_val):.3f}")

pipe_rf = Pipeline([...])
pipe_rf.fit(X_train, y_train)
print(f"RF validation accuracy: {pipe_rf.score(X_val, y_val):.3f}")

# Pick the best model based on validation, then evaluate ONCE on test
best_pipe = pipe_rf  # suppose RF won on validation
print(f"Final test accuracy: {best_pipe.score(X_test, y_test):.3f}")  # the honest number
```

The test set is your "sealed envelope." You open it once. If you keep opening it and adjusting your model, it stops being honest.

> **Interview Insight:** "Why do we need a validation set?" → "To prevent information leakage through model selection. If I use the test set to choose between models or tune hyperparameters, I'm implicitly fitting to the test set's quirks. The validation set absorbs that selection pressure, keeping the test set truly unseen for final evaluation."

---

## 8.5.4 Cross-Validation — The Right Way to Evaluate

Three-way splitting wastes data. You set aside 30–35% of your data for validation and testing — data your model never learns from. With small datasets, this hurts.

**K-fold cross-validation** is the solution. Instead of one fixed validation set, you create *k* different validation sets by rotating through the data:

```
Fold 1: [VAL][TRAIN][TRAIN][TRAIN][TRAIN]    → train on folds 2-5, validate on fold 1
Fold 2: [TRAIN][VAL][TRAIN][TRAIN][TRAIN]    → train on folds 1,3-5, validate on fold 2
Fold 3: [TRAIN][TRAIN][VAL][TRAIN][TRAIN]    → train on folds 1-2,4-5, validate on fold 3
Fold 4: [TRAIN][TRAIN][TRAIN][VAL][TRAIN]    → train on folds 1-3,5, validate on fold 4
Fold 5: [TRAIN][TRAIN][TRAIN][TRAIN][VAL]    → train on folds 1-4, validate on fold 5
```

Each row of data appears in the validation set exactly once. You get 5 accuracy scores — one per fold. The mean is your performance estimate; the standard deviation tells you how stable it is.

```python
from sklearn.model_selection import cross_val_score

pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('model', LogisticRegression(max_iter=1000))
])

# 5-fold cross-validation
scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='accuracy')
print(f"CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}")
# e.g., "CV accuracy: 0.847 ± 0.012"
```

**What happens inside each fold:**

1. Data is split into 80% train fold + 20% validation fold
2. The *entire pipeline* — imputer, encoder, scaler, model — is freshly fitted on the 80% train fold
3. The pipeline transforms + predicts on the 20% validation fold
4. Accuracy is recorded
5. Repeat for all 5 folds

This is critical: **the pipeline refits from scratch on each fold's training data.** The imputer learns new medians. The scaler learns new means/stds. The model learns new weights. Nothing leaks from the validation fold.

**Choosing k:**

| k | Trade-off | When to use |
|---|---|---|
| 5 | Good balance of speed and reliability | **Default for most problems** |
| 10 | More reliable estimates, slower | When you need tighter confidence intervals |
| 3 | Fast, noisier estimates | Very large datasets where training is expensive |
| n (Leave-One-Out) | Maximum data utilization, very slow | Very small datasets (< 100 rows); rarely used in practice |

**The combined strategy — cross-validation + holdout test:**

The best practice for most projects:

1. Split data into train (80%) and test (20%)
2. Use k-fold cross-validation on the *train set* for model selection and hyperparameter tuning
3. Evaluate the final model *once* on the test set

This gives you the data-efficiency of cross-validation for decision-making, plus an honest held-out test score for final reporting.

```python
# Step 1: Hold out the test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 2: Cross-validate on training set for model selection
scores_lr = cross_val_score(pipe_lr, X_train, y_train, cv=5, scoring='accuracy')
scores_rf = cross_val_score(pipe_rf, X_train, y_train, cv=5, scoring='accuracy')
print(f"LR CV: {scores_lr.mean():.3f} ± {scores_lr.std():.3f}")
print(f"RF CV: {scores_rf.mean():.3f} ± {scores_rf.std():.3f}")

# Step 3: Pick the best model, refit on full training set
best_pipe = pipe_rf  # suppose RF won
best_pipe.fit(X_train, y_train)

# Step 4: Final evaluation on test set
print(f"Final test accuracy: {best_pipe.score(X_test, y_test):.3f}")
```

---

## 8.5.5 Stratified Splits — When Class Balance Matters

For classification problems with imbalanced classes (e.g., 5% fraud, 95% legitimate), a random split might accidentally put 8% fraud in training and 1% in test, or even zero fraud cases in a small fold.

**Stratified k-fold** ensures each fold has approximately the same class distribution as the full dataset:

```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring='accuracy')
```

When you pass `cv=5` (an integer) to `cross_val_score` with a classifier, scikit-learn automatically uses `StratifiedKFold`. This is a sensible default — you rarely need to override it for classification. For regression, it uses regular `KFold` (stratification doesn't apply to continuous targets).

---

## 8.5.6 Time-Series Splits — When Order Matters

Not all data can be shuffled. If your data has a time dimension — stock prices, daily sales, sensor readings — you cannot train on future data and predict the past. A random shuffle would let the model see tomorrow's prices to predict today's, which is leakage.

**TimeSeriesSplit** ensures the training set always comes *before* the validation set:

```
Fold 1: [TRAIN]          [VAL]
Fold 2: [TRAIN     TRAIN][VAL]
Fold 3: [TRAIN     TRAIN     TRAIN][VAL]
Fold 4: [TRAIN     TRAIN     TRAIN     TRAIN][VAL]
```

Each fold uses all data *up to* a cutoff point for training, and the data *just after* the cutoff for validation. The training set grows with each fold.

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
scores = cross_val_score(pipe, X_train, y_train, cv=tscv, scoring='neg_mean_squared_error')
```

> **Common Mistake:** Using regular `KFold` on time-series data. This shuffles the data, allowing the model to train on December data and predict October — information leakage through time. Always use `TimeSeriesSplit` for chronologically ordered data.

---

## 8.5.7 The Splitting Decision Framework

```mermaid
flowchart TD
    START["What kind of data?"] --> TIME{"Is it time-ordered?"}
    
    TIME -- "Yes" --> TS["TimeSeriesSplit\n(train on past, predict future)"]
    TIME -- "No" --> CLASS{"Classification\nor Regression?"}
    
    CLASS -- "Classification" --> IMBAL{"Classes\nimbalanced?"}
    IMBAL -- "Yes" --> STRAT["StratifiedKFold\n(preserves class proportions)"]
    IMBAL -- "No / Mild" --> REG_STRAT["StratifiedKFold\n(still the safe default)"]
    
    CLASS -- "Regression" --> KFOLD["KFold\n(standard cross-validation)"]
    
    TS --> SIZE{"Dataset size?"}
    STRAT --> SIZE
    REG_STRAT --> SIZE
    KFOLD --> SIZE
    
    SIZE -- "Small (< 5K)" --> FOLDS_10["Use k=10 folds\nfor more reliable estimates"]
    SIZE -- "Medium (5K–100K)" --> FOLDS_5["Use k=5 folds\n(default)"]
    SIZE -- "Large (100K+)" --> FOLDS_3["Use k=3 folds\nor holdout only"]

    style TS fill:#E65100,color:#fff
    style STRAT fill:#1565C0,color:#fff
    style REG_STRAT fill:#1565C0,color:#fff
    style KFOLD fill:#2E7D32,color:#fff
```

---

# 8.6 Cross-Validation × Pipelines — Where It All Comes Together

---

## 8.6.1 Why the Pipeline Must Live Inside the CV Loop

This is the single most important insight in the entire module. It's worth teaching in three passes.

**Pass 1 — Plain language (the study group analogy):**

Imagine 5 students form a study group. They want to test how well their study method works. They give each person a practice test they haven't seen.

The *wrong* way: All 5 students study together using *all* the practice questions, including the ones they'll be tested on. They score 95%. But they saw the answers during study. Useless evaluation.

The *right* way: Each student is tested on questions they *never studied*. The other 4 students' questions are fair game for studying. Each student gets a genuine score, and the average represents real learning.

The pipeline is the "study method." If you fit the pipeline (study) on all data including the validation fold (the test questions), the evaluation is compromised. The pipeline must be freshly fitted on each fold's training data — the student must study only the questions they *won't* be tested on.

**Pass 2 — Technical:**

When you write:

```python
# WRONG: preprocessing before CV
preprocessor.fit_transform(X_train)  # fits on ALL of X_train
scores = cross_val_score(model, X_train_preprocessed, y_train, cv=5)
```

The scaler's mean and std were computed from all of `X_train`, including whichever rows end up in each validation fold. The model's "validation" performance benefits from this leaked information. The CV score is optimistically biased.

When you write:

```python
# RIGHT: preprocessing inside CV via pipeline
pipe = Pipeline([('preprocessor', preprocessor), ('model', model)])
scores = cross_val_score(pipe, X_train, y_train, cv=5)
```

Each fold creates a fresh copy of the pipeline. The scaler computes mean and std from *only that fold's training rows*. The validation rows are transformed using those training-only statistics. No leakage.

**Pass 3 — Production reality:**

The difference between these two approaches is often small in practice — a few tenths of a percent in accuracy. But in competitive settings (Kaggle, production ML with tight margins), it matters. More importantly, the habit of putting preprocessing inside the CV loop prevents a *class* of errors that are invisible during development and only surface when you deploy. The gap between "offline metric" and "production metric" is one of the most frustrating problems in applied ML. Correct pipeline + CV discipline eliminates one major source of that gap.

---

## 8.6.2 cross_val_score with a Pipeline

```python
from sklearn.model_selection import cross_val_score

# The pipeline handles everything — just pass raw data
pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('model', LogisticRegression(max_iter=1000))
])

# Cross-validate: each fold refits the entire pipeline
scores = cross_val_score(
    pipe,
    X_train,                    # raw, unprocessed training data
    y_train,
    cv=5,                       # 5-fold (StratifiedKFold for classifiers)
    scoring='accuracy'          # metric to evaluate
)

print(f"CV Accuracy: {scores.mean():.3f} ± {scores.std():.3f}")
print(f"Per-fold scores: {scores}")
```

**Available scoring metrics:**

| Task | Common metrics | `scoring` parameter |
|---|---|---|
| **Classification** | Accuracy, Precision, Recall, F1, AUC-ROC | `'accuracy'`, `'precision'`, `'recall'`, `'f1'`, `'roc_auc'` |
| **Regression** | RMSE, MAE, R² | `'neg_root_mean_squared_error'`, `'neg_mean_absolute_error'`, `'r2'` |

Note the `neg_` prefix for error metrics. Scikit-learn maximizes scores internally. Since lower error = better, the metric is negated so that maximizing the negative error equals minimizing the actual error. To get the real RMSE, negate the result: `rmse = -scores.mean()`.

---

## 8.6.3 GridSearchCV with a Pipeline

The pipeline's power truly shines when combined with hyperparameter tuning. You can search over *both* preprocessing parameters and model hyperparameters in one search:

```python
from sklearn.model_selection import GridSearchCV

pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('model', LogisticRegression(max_iter=1000))
])

# Define the parameter grid
# Step names + __ + parameter name
param_grid = {
    'model__C': [0.01, 0.1, 1, 10],                            # model regularization
    'model__penalty': ['l1', 'l2'],                              # model penalty type
    'model__solver': ['saga'],                                    # solver that supports L1
    'preprocessor__num__imputer__strategy': ['mean', 'median'],  # imputation strategy
}

# GridSearchCV: searches all combinations, using CV to evaluate each
grid = GridSearchCV(
    pipe,
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,          # use all CPU cores
    verbose=1
)

grid.fit(X_train, y_train)

print(f"Best CV accuracy: {grid.best_score_:.3f}")
print(f"Best parameters: {grid.best_params_}")
print(f"Test accuracy: {grid.score(X_test, y_test):.3f}")
```

**How parameter names work:**

The parameter name `'preprocessor__num__imputer__strategy'` traces through the nested object:

```
pipe
 └── 'preprocessor'  (ColumnTransformer)
      └── 'num'      (numeric Pipeline)
           └── 'imputer'  (SimpleImputer)
                └── strategy  (the parameter to search over)
```

Each `__` descends one level into the nested structure. This lets you tune any parameter in any step of any sub-pipeline, from a single `GridSearchCV` call.

**What happens during GridSearchCV:**

1. For each combination of parameters (e.g., `C=0.1, penalty='l1', imputer_strategy='mean'`):
   - Set those parameters on a fresh copy of the pipeline
   - Run 5-fold cross-validation: fit the entire pipeline on each fold's training data, evaluate on each fold's validation data
   - Record the mean CV score for this combination
2. Pick the combination with the highest mean CV score
3. Refit the pipeline with the best parameters on all of `X_train`
4. The resulting `grid` object is a fitted pipeline — call `grid.predict(X_test)` and it preprocesses + predicts

This is extraordinarily powerful. You're simultaneously optimizing how you preprocess the data *and* how the model uses it — all with correct, leak-free cross-validation.

> **Interview Insight:** "How do you ensure your preprocessing doesn't leak into validation during hyperparameter tuning?" → "I put all preprocessing inside a scikit-learn Pipeline and pass it to GridSearchCV. This way, each parameter combination is evaluated via cross-validation where the preprocessing is refit from scratch on each fold's training data. The validation fold is only ever transformed, never fitted on. This prevents leakage from imputation statistics, scaler parameters, and encoder mappings."

---

# 8.7 Saving and Loading Pipelines

---

## 8.7.1 Why This Matters

You've built and fitted a pipeline. It contains learned parameters: the imputer's medians, the encoder's category mappings, the scaler's means and standard deviations, the model's weights. All of these need to be preserved exactly for production use.

Without saving the pipeline, you'd need to:
1. Re-fit the imputer, encoder, scaler, and model every time you want to make predictions
2. Ensure the new fitting uses the *original* training data (not new data with different statistics)
3. Maintain separate saved objects for each preprocessing step and load them in the right order

With a saved pipeline, you:
1. Load one file
2. Call `pipe.predict(new_data)`
3. Done. Every preprocessing step applies with the parameters learned during training.

---

## 8.7.2 joblib — The Standard Approach

```python
import joblib

# ━━━ Save the fitted pipeline ━━━
joblib.dump(full_pipeline, 'credit_risk_pipeline.joblib')

# ━━━ Load it later (different script, different machine, production server) ━━━
loaded_pipeline = joblib.load('credit_risk_pipeline.joblib')

# Use it exactly like the original
predictions = loaded_pipeline.predict(new_data)
probabilities = loaded_pipeline.predict_proba(new_data)
```

`joblib` serializes Python objects to disk. It's optimized for NumPy arrays and scikit-learn objects — faster and more compact than Python's built-in `pickle` for these use cases.

**What gets saved:** Every fitted parameter in every step — the imputer's statistics, the encoder's categories, the scaler's mean/std, the model's weights. Plus the pipeline structure itself (which steps, in which order, with which hyperparameters).

**What doesn't get saved:** The training data itself. The pipeline stores only the *learned parameters*, not the data it was trained on. This is important for privacy (the training data might be confidential) and efficiency (the parameters are much smaller than the data).

**Version compatibility warning:** A pipeline saved with scikit-learn 1.3 may not load correctly in scikit-learn 1.5 if the internal class structure changed. Always record the scikit-learn version alongside the saved pipeline. In production systems, this is managed through containerization (Docker) or dependency pinning.

```python
import sklearn
print(f"scikit-learn version: {sklearn.__version__}")
# Save this alongside the .joblib file
```

> **Common Mistake:** Saving only the model and re-computing preprocessing on new data using different code. If the new code computes the median differently (different pandas version, different data), the preprocessing won't match what the model was trained on, and predictions will be wrong. Always save and load the *entire pipeline* as one object.

---

# 8.8 Full Worked Example — End-to-End Pipeline for the Titanic

---

Let's build a production-ready pipeline from scratch — the kind you'd submit in a take-home assignment or deploy in a real project.

```python
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

# ━━━ 1. Load data ━━━
df = sns.load_dataset('titanic')
print(f"Dataset: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Target distribution:\n{df['survived'].value_counts(normalize=True)}")

# ━━━ 2. Define features and target ━━━
# Drop columns that are redundant or too sparse
drop_cols = ['alive', 'who', 'adult_male', 'class', 'embark_town', 'alone', 'deck']
target = 'survived'

X = df.drop(columns=[target] + drop_cols)
y = df[target]

# ━━━ 3. Split FIRST — before any preprocessing ━━━
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape[0]} rows")
print(f"Test:  {X_test.shape[0]} rows")
```

```python
# ━━━ 4. Define column groups ━━━
numeric_features = ['age', 'fare', 'sibsp', 'parch']
nominal_features = ['embarked', 'sex']
ordinal_features = ['pclass']

# ━━━ 5. Build sub-pipelines ━━━
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler())
])

nominal_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
])

ordinal_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    # pclass is already 1, 2, 3 — ordinal encoding preserves this
    ('encoder', OrdinalEncoder())
])

# ━━━ 6. Assemble the ColumnTransformer ━━━
preprocessor = ColumnTransformer([
    ('num',     numeric_pipeline,  numeric_features),
    ('nom',     nominal_pipeline,  nominal_features),
    ('ord',     ordinal_pipeline,  ordinal_features),
], remainder='drop')  # explicitly drop any unlisted columns
```

```python
# ━━━ 7. Build full pipeline with model ━━━
pipe_lr = Pipeline([
    ('preprocessor', preprocessor),
    ('model',        LogisticRegression(max_iter=1000, random_state=42))
])

pipe_rf = Pipeline([
    ('preprocessor', preprocessor),
    ('model',        RandomForestClassifier(n_estimators=200, random_state=42))
])

# ━━━ 8. Cross-validate both models on training data ━━━
scores_lr = cross_val_score(pipe_lr, X_train, y_train, cv=5, scoring='accuracy')
scores_rf = cross_val_score(pipe_rf, X_train, y_train, cv=5, scoring='accuracy')

print(f"Logistic Regression CV: {scores_lr.mean():.3f} ± {scores_lr.std():.3f}")
print(f"Random Forest CV:       {scores_rf.mean():.3f} ± {scores_rf.std():.3f}")
```

```python
# ━━━ 9. Hyperparameter tuning on the better model ━━━
param_grid = {
    'model__n_estimators': [100, 200, 500],
    'model__max_depth': [5, 10, None],
    'model__min_samples_split': [2, 5, 10],
}

grid = GridSearchCV(
    pipe_rf,
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=0
)

grid.fit(X_train, y_train)
print(f"\nBest CV accuracy: {grid.best_score_:.3f}")
print(f"Best params: {grid.best_params_}")
```

```python
# ━━━ 10. Final evaluation on test set (ONCE) ━━━
test_accuracy = grid.score(X_test, y_test)
print(f"\nFinal test accuracy: {test_accuracy:.3f}")

# ━━━ 11. Inspect the pipeline ━━━
print(f"\nFeature names after preprocessing:")
feature_names = grid.best_estimator_['preprocessor'].get_feature_names_out()
for name in feature_names:
    print(f"  {name}")

# ━━━ 12. Save the pipeline ━━━
joblib.dump(grid.best_estimator_, 'titanic_pipeline.joblib')
print(f"\nPipeline saved. Scikit-learn version: {__import__('sklearn').__version__}")
```

```python
# ━━━ 13. Simulate production: load and predict on new data ━━━
loaded_pipe = joblib.load('titanic_pipeline.joblib')

# A new passenger (never seen during training)
new_passenger = pd.DataFrame({
    'pclass': [2],
    'sex': ['female'],
    'age': [28.0],
    'sibsp': [1],
    'parch': [0],
    'fare': [26.0],
    'embarked': ['S']
})

prediction = loaded_pipe.predict(new_passenger)
probability = loaded_pipe.predict_proba(new_passenger)
print(f"Prediction: {'Survived' if prediction[0] == 1 else 'Did not survive'}")
print(f"Probability: {probability[0][1]:.2%} chance of survival")
```

**What this pipeline guarantees:**

1. ✅ **No leakage.** Preprocessing is fitted on training data only — enforced by the pipeline structure.
2. ✅ **Correct cross-validation.** Each CV fold refits all preprocessing from scratch.
3. ✅ **Reproducible.** The same pipeline, applied to the same data, produces the same results.
4. ✅ **Deployable.** Save one file, load it anywhere, predict on new data with identical preprocessing.
5. ✅ **Searchable.** GridSearchCV tunes model hyperparameters while keeping preprocessing leak-proof.

---

# 8.9 Common Mistakes

---

| Mistake | Why It Hurts | The Fix |
|---|---|---|
| Preprocessing *before* the train/test split | Scaler/imputer/encoder statistics include test data → leakage. Offline metrics are optimistically biased. | Always split first, then fit pipeline on training data only. |
| Preprocessing *before* cross-validation | Same leakage problem — the scaler "sees" validation folds during fitting. CV scores are unreliable. | Put preprocessing inside a Pipeline and pass the Pipeline to `cross_val_score` or `GridSearchCV`. |
| Forgetting `remainder='drop'` or `'passthrough'` | With `remainder='drop'` (default), unlisted columns silently disappear. You lose features without any error. | Explicitly list every column you want, or use `remainder='passthrough'` and verify the output columns. |
| Using `fit_transform` on test data outside the pipeline | Defeats the pipeline's purpose. The test set gets new statistics instead of the training statistics. | Never call `fit_transform` on test data. The pipeline's `predict` and `score` methods handle transformation automatically. |
| Saving only the model, not the pipeline | Preprocessing in production uses different statistics than training → predictions are wrong. | Always `joblib.dump` the entire pipeline (including preprocessing), not just the model. |
| Not setting `random_state` in the splitter | Different runs produce different splits → results aren't reproducible. You can't compare experiments. | Set `random_state` in `train_test_split`, `KFold`, and the model. |
| Using random `KFold` on time-series data | Training on future data to predict the past → massive leakage. Model looks great offline, fails in production. | Use `TimeSeriesSplit` for chronologically ordered data. |
| Looking at test accuracy during model selection | Implicitly optimizes for this specific test set → the "final" test metric is biased. | Use cross-validation on training data for model selection. Evaluate the test set only once, at the very end. |
| Applying `StandardScaler` inside a Random Forest pipeline | Doesn't hurt (trees ignore scaling), but adds unnecessary computation and complexity. | Don't scale for tree-based models. Build a separate ColumnTransformer without a scaler for tree pipelines. |

---

# 8.10 Practice & Projects

---

## Tiny Practice — Pipeline Instincts

Answer without running code:

1. You build a pipeline with `SimpleImputer → StandardScaler → LogisticRegression` and call `pipe.fit(X_train, y_train)`. What does the scaler receive as input — the original `X_train` or the imputed `X_train`?
2. You call `pipe.predict(X_test)`. Does the imputer re-learn medians from `X_test`?
3. You pass the pipeline to `cross_val_score(pipe, X_train, y_train, cv=5)`. How many times is the scaler fitted?
4. You have 3 numeric and 2 categorical columns but your `ColumnTransformer` only lists the 3 numeric. What happens to the categoricals with `remainder='drop'`? With `remainder='passthrough'`?

> **Answers:** 1. The imputed `X_train` — the scaler fits on the *output* of the imputer. 2. No — `predict` only transforms, using the medians learned during `fit`. 3. Five times — once per fold, on the fold's training split. 4. With `'drop'`, the categoricals are silently removed. With `'passthrough'`, they're included as-is (which will crash if the model can't handle strings).

---

## Level 1 — Basic Pipelines (5 problems)

1. Build a pipeline with `SimpleImputer(strategy='mean') → StandardScaler → LinearRegression`. Fit on a dataset with missing values. Verify the pipeline handles NaNs without errors.
2. Build the same pipeline using `make_pipeline` (auto-generated names). Print the step names.
3. Access the fitted scaler from inside the pipeline. Print its `mean_` and `scale_` attributes to verify it learned from training data.
4. Use `cross_val_score` with the pipeline. Compare the CV score to the score from a manually preprocessed version (impute → scale → train outside the pipeline). They should be different if the manual version leaks.
5. Save the fitted pipeline with `joblib.dump`. Load it in a new script and verify it produces the same predictions on `X_test`.

## Level 2 — ColumnTransformer (5 problems)

6. Build a ColumnTransformer with separate numeric and categorical sub-pipelines. Verify the output has the right number of columns (numeric columns + one-hot columns).
7. Use `get_feature_names_out()` to get the transformed column names. Match each name to the original column it came from.
8. Add a `remainder='passthrough'` option and verify that binary columns appear in the output unchanged.
9. Build a ColumnTransformer with *three* groups: numeric (impute + scale), nominal (impute + one-hot), and ordinal (impute + ordinal encode). Fit and inspect the output.
10. Nest the ColumnTransformer inside a Pipeline with a model. Verify that `pipe.predict(X_test)` works end-to-end.

## Level 3 — Cross-Validation and Tuning (5 problems)

11. Run 5-fold cross-validation with the pipeline on a classification dataset. Report mean and std of accuracy.
12. Run the same cross-validation with `StratifiedKFold(n_splits=5, shuffle=True)`. Compare results to the default.
13. Use `GridSearchCV` to search over both model hyperparameters and preprocessing parameters (e.g., imputation strategy). Report the best combination.
14. Compare the CV score of a pipeline that preprocesses correctly (inside CV) versus one where you preprocess *before* CV. Demonstrate the leakage gap.
15. Use `TimeSeriesSplit` with a pipeline on a time-ordered dataset. Explain why the scores might trend upward across folds (more training data in later folds).

## Level 4 — Custom Transformers (5 problems)

16. Write a `FunctionTransformer` that adds `lot_area = lot_length × lot_width`. Insert it into a pipeline before the model.
17. Write a custom scikit-learn transformer (using `BaseEstimator` and `TransformerMixin`) that computes the z-score of `price` relative to the neighborhood mean — fitting the neighborhood means on training data.
18. Insert a `PolynomialFeatures(degree=2)` step after scaling in the numeric sub-pipeline. Compare model performance with and without polynomial features.
19. Build a pipeline that includes feature selection (`SelectKBest`) as a step between preprocessing and the model. Use `GridSearchCV` to search over `k`.
20. Build a complete pipeline with custom feature engineering, encoding, scaling, feature selection, and a model. Save it, load it, and predict on new data.

---

## Portfolio Project — End-to-End Preprocessing Pipeline

Take a real Kaggle dataset (House Prices, Titanic, or Customer Churn) and build a complete, production-ready pipeline:

1. **EDA → Feature engineering → Pipeline design:** Document your encoding, scaling, and engineering decisions with justification for each (callbacks to Module 7a and 7b reasoning).
2. **ColumnTransformer:** At least 3 column groups with different preprocessing.
3. **Model comparison:** Cross-validate at least 3 different models (Logistic Regression, Random Forest, and one other) using the same pipeline. Report CV scores.
4. **Hyperparameter tuning:** Use `GridSearchCV` on the best model.
5. **Final evaluation:** One test-set evaluation. No peeking before this step.
6. **Serialization:** Save the fitted pipeline and demonstrate loading + predicting on new data.

Deliverable: A clean notebook with markdown explanations, a comparison table of model performance, and the saved pipeline file.

---

## Industry-Style Project — Fraud Detection Pipeline

You work at a payments company. You have:
- A transactions table: `amount`, `merchant_category`, `transaction_hour`, `is_international`, `device_type`, `days_since_account_creation`, `num_transactions_last_24h`
- The target: `is_fraud` (binary, ~1.5% positive)

Build a pipeline that:
1. Handles the class imbalance (stratified splits, appropriate evaluation metrics — F1, precision-recall)
2. Engineers features: `amount_to_avg_ratio` (current transaction amount ÷ user's average), `is_night_transaction` (hour between 22–6)
3. Applies different preprocessing to different column types
4. Cross-validates with proper stratification
5. Tunes hyperparameters for a gradient boosting model (no scaling needed — but the pipeline should still handle imputation and encoding)
6. Reports precision, recall, and F1 — not just accuracy (accuracy is misleading with 98.5% negative class)
7. Saves the pipeline for deployment

This project tests your ability to build a pipeline for a real-world, imbalanced classification problem — the kind of challenge that shows up constantly in production ML.

---

# 8.11 Interview Questions

---

## Beginner

**Q: What is a scikit-learn Pipeline, and why would you use one?**
> A Pipeline chains multiple preprocessing steps and a model into a single object. When I call `fit`, it runs each step in order — fitting the imputer, then the scaler, then the model — on the training data. When I call `predict`, it transforms new data through each step using the parameters learned during training, then makes predictions. I use it for three reasons: (1) it prevents data leakage by ensuring preprocessing is fitted only on training data, (2) it makes cross-validation correct — the pipeline is refitted from scratch inside each fold, and (3) it makes deployment simple — I save one object and load it in production for identical preprocessing.

**Q: What is the difference between `fit_transform` and `transform`?**
> `fit_transform` learns parameters from the data AND applies the transformation — used on training data. `transform` only applies a previously learned transformation — used on test/new data. In a pipeline, the distinction is handled automatically: `pipe.fit()` calls `fit_transform` on training data for each step, and `pipe.predict()` calls only `transform`. This prevents accidentally re-learning parameters from test data.

## Intermediate

**Q: How does ColumnTransformer work, and when do you need it?**
> ColumnTransformer routes different columns through different preprocessing pipelines. I need it whenever my dataset has mixed types — for example, numeric columns that need imputation and scaling, and categorical columns that need imputation and one-hot encoding. I define a sub-pipeline for each column type, and ColumnTransformer applies each sub-pipeline to its designated columns in parallel, then concatenates the results. I nest it inside a Pipeline as the first step, followed by the model. This gives me a single object that handles all preprocessing for all column types.

**Q: You're evaluating a model using 5-fold cross-validation. Where should preprocessing happen — before or inside the CV loop?**
> Inside. If I preprocess before CV, the scaler computes mean and standard deviation from all of X_train, including the rows that end up in each validation fold. The validation fold is then scaled using statistics that include its own data — that's leakage. The correct approach: put preprocessing inside a Pipeline and pass the Pipeline to `cross_val_score`. Each fold gets a fresh pipeline copy that fits preprocessing *only* on that fold's training split. The impact of preprocessing leakage is often small, but it's a systematic bias that inflates CV scores, and in production-sensitive applications, even small biases matter.

**Q: How would you tune both preprocessing parameters and model hyperparameters at the same time?**
> I'd use `GridSearchCV` with a Pipeline. The parameter grid uses double-underscore notation to address nested parameters — for example, `'preprocessor__num__imputer__strategy': ['mean', 'median']` tunes the imputation strategy inside the numeric sub-pipeline, while `'model__C': [0.1, 1, 10]` tunes the model's regularization. GridSearchCV tries all combinations, evaluating each with cross-validation where the entire pipeline is refitted per fold. This is powerful because preprocessing choices (like imputation strategy) interact with model choices (like regularization strength), and joint tuning captures those interactions.

## Senior / System Design

**Q: How would you deploy a preprocessing pipeline to a production API that serves real-time predictions?**
> The trained pipeline is serialized with `joblib` and loaded into the serving application at startup. When a prediction request arrives, the raw input is formatted as a DataFrame with the same column names as training data, and `pipeline.predict()` is called. The pipeline applies the exact imputation, encoding, and scaling learned during training, then produces predictions. Key production concerns: (1) version the pipeline file alongside the scikit-learn version — deserialization can break across versions, so I'd pin the library version using Docker or virtual environments. (2) Handle missing or unexpected columns in the input — add validation before the pipeline. (3) Handle unknown categories — the encoder should use `handle_unknown='ignore'` to avoid crashes on categories not seen during training. (4) Monitor for data drift — if the incoming data distribution shifts from training, the preprocessing parameters (means, medians, category mappings) may become stale, and the model's accuracy will degrade silently. I'd log prediction inputs and set up drift detection alerts.

**Q: A junior data scientist reports that their model's CV accuracy is 92%, but production accuracy is 84%. What are the most likely causes, and what do you check?**
> The 8% gap usually comes from one or more of: (1) **Preprocessing leakage** — they fit the scaler or encoder on the full dataset before cross-validation. Check whether preprocessing is inside a Pipeline or done manually before CV. (2) **Feature leakage** — a feature that's available during training but not at prediction time (e.g., computing `days_since_last_login` from the current date during training, which uses information from the "future"). Check each feature's availability at prediction time. (3) **Test set contamination** — they used the test set to select models or tune hyperparameters, then reported the test accuracy as if it were an honest evaluation. Check how many times the test set was used. (4) **Distribution shift** — the production data has different characteristics than training data (different user demographics, seasonality, new products). Check distributions of key features between training and production data. (5) **Train/serving skew** — the production preprocessing code differs from the training code. This is why I serialize the entire pipeline — same object in training and serving, no room for code divergence.

---

# Key Takeaways

1. **A Pipeline is a single object that chains preprocessing + model.** It fits all steps on training data, transforms new data with learned parameters, and prevents leakage by construction.

2. **ColumnTransformer routes different columns through different sub-pipelines.** Numeric columns get imputation + scaling. Categorical columns get imputation + encoding. The results are concatenated automatically.

3. **Preprocessing must live inside the cross-validation loop.** Put preprocessing in a Pipeline, pass the Pipeline to `cross_val_score` or `GridSearchCV`. Each fold refits preprocessing from scratch. Preprocessing *before* CV leaks validation data into the fitting.

4. **Three-level data splitting:** Train (for learning), Validation (for model selection), Test (for final honest evaluation). Cross-validation replaces the fixed validation set and is more data-efficient.

5. **Stratified splits** preserve class proportions across folds — essential for imbalanced datasets. **Time-series splits** ensure no future data leaks into training — essential for temporal data.

6. **GridSearchCV + Pipeline** searches over preprocessing *and* model parameters simultaneously, with correct cross-validation. This is the standard approach for hyperparameter tuning.

7. **Save the entire pipeline with joblib**, not just the model. This guarantees identical preprocessing in production. Always record the scikit-learn version for compatibility.

8. **The pipeline enforces good practices structurally.** Leakage prevention doesn't depend on remembering to call `transform` instead of `fit_transform` — the pipeline's API handles it. Build the pipeline correctly once, and it's correct forever.

---

## Concept Map — How It All Connects

```
  Module 3c (Data Cleaning)    Module 7a (Encoding/Scaling)    Module 7b (Feature Eng.)
  ─────────────────────────    ────────────────────────────    ────────────────────────
  Imputation mechanics         Which encoding for which        Polynomial, interaction,
  Outlier handling              model, scaling decisions        selection methods (Lasso,
  Encoding/scaling basics      Leakage prevention rule         permutation importance)
          │                            │                              │
          └────────────────────────────┼──────────────────────────────┘
                                       │
                                Module 8 (This Module)
                                ─────────────────────
                                AUTOMATION LAYER:
                                All decisions from 3c/7a/7b
                                wrapped into Pipeline +
                                ColumnTransformer
                                       │
                      ┌────────────────┼────────────────┐
                      │                │                │
                Pipeline         Data Splitting     Serialization
                (chaining steps,  (holdout, k-fold,  (joblib save/load
                 preventing       stratified,        for deployment)
                 leakage)         time-series)
                      │                │                │
                      └────────────────┼────────────────┘
                                       │
                      ┌────────────────┼────────────────┐
                      ▼                ▼                ▼
                Module 9:        Phase 2:          Production:
                Statistics       Machine            Deploy the
                for ML           Learning           pipeline as
                (hypothesis      (models train      one object
                 testing,        on pipeline
                 significance)   outputs)
```

---

## What's Coming Next

**Module 9: Statistics for Machine Learning** — You now have a complete preprocessing pipeline that takes raw data and produces model-ready features, leak-free and reproducible. But how do you know your results are *real* and not random luck? Module 9 gives you the statistical tools to answer that: hypothesis testing (is the difference between Model A and Model B statistically significant, or just noise?), p-values (how confident should you be in your result?), and A/B testing (the framework for making data-driven decisions in production). These tools complement the pipeline — the pipeline ensures correct preprocessing, and statistics ensures correct interpretation.

---

### Carry forward to next module

New terms defined in this chapter: Pipeline (a scikit-learn object that chains multiple preprocessing steps and a model into a single fit/predict interface — ensures preprocessing is fitted on training data only and prevents leakage by construction), ColumnTransformer (a scikit-learn object that routes different columns through different sub-pipelines in parallel, then concatenates the results — enables applying different preprocessing to numeric, categorical, and other column types), fit vs transform (fit learns parameters from data — medians, means, category mappings; transform applies learned parameters to new data — the pipeline calls fit_transform during training and transform-only during prediction), Cross-validation / k-fold CV (evaluating a model by rotating through k different train/validation splits — each data point is validated exactly once; produces a mean score and standard deviation that estimate generalization performance), StratifiedKFold (a variant of k-fold that preserves class proportions in each fold — essential for imbalanced classification where random splits might produce folds with no positive examples), TimeSeriesSplit (a cross-validation strategy for time-ordered data where training always precedes validation — prevents future-data leakage in temporal problems), GridSearchCV (exhaustive search over a parameter grid using cross-validation to evaluate each combination — when combined with a Pipeline, it searches over preprocessing and model parameters simultaneously), Holdout set / test set (data reserved exclusively for final evaluation — never used for model selection or hyperparameter tuning; the "sealed envelope" that provides an honest performance estimate), Validation set (data used for model selection and hyperparameter tuning — absorbs the selection pressure so the test set remains uncontaminated), FunctionTransformer (a wrapper that turns any Python function into a scikit-learn transformer with fit/transform methods — used to insert custom feature engineering into a Pipeline), joblib serialization (saving a fitted Pipeline to disk and loading it later for production predictions — preserves all learned parameters from preprocessing and modeling), Train/serving skew (the gap between offline metrics and production performance caused by differences between training-time and serving-time preprocessing — eliminated by using the same serialized Pipeline in both environments), remainder parameter (ColumnTransformer setting that controls what happens to columns not listed in any transformer — 'drop' removes them, 'passthrough' includes them unchanged).
Notation established: `Pipeline([('name', estimator), ...])` for defining sequential pipelines, `make_pipeline(step1, step2, ...)` for auto-named pipelines, `ColumnTransformer([('name', transformer, columns), ...])` for parallel column routing, `'step__substep__param'` double-underscore notation for accessing nested parameters in GridSearchCV, `cross_val_score(pipe, X, y, cv=5, scoring='accuracy')` for cross-validated evaluation, `GridSearchCV(pipe, param_grid, cv=5)` for hyperparameter search, `joblib.dump(pipe, 'filename.joblib')` / `joblib.load('filename.joblib')` for serialization, `FunctionTransformer(func, validate=False)` for wrapping custom functions as transformers, `BaseEstimator, TransformerMixin` as base classes for custom stateful transformers.
