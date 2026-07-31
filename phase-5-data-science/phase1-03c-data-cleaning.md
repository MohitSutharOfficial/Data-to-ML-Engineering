---
title: "Data Cleaning with Pandas"
phase: "Phase 1: Data Science Foundations — Module 3c of 10 (Python: Data Cleaning)"
prerequisites: "Data Literacy (Module 1), Mathematics (Module 2), NumPy (Module 3a), Pandas (Module 3b)"
estimated_read_time: "1–2 weeks"
learning_objectives:
  - "Detect, classify, and handle missing values using the right strategy for each data type — and avoid data leakage while doing it"
  - "Identify and remove duplicates intelligently, distinguishing genuine repeated data from errors"
  - "Detect outliers using IQR and Z-score methods — and decide when to remove, cap, or keep them"
  - "Apply label encoding, one-hot encoding, and ordinal encoding to convert categories into numbers a model can use"
  - "Scale features using normalization and standardization — and explain why unscaled features break distance-based algorithms"
  - "Clean strings, dates, and mixed-format columns into consistent, analysis-ready formats"
  - "Build a repeatable end-to-end cleaning pipeline that can be applied to any new dataset"
---

# Module 3c — Data Cleaning with Pandas

---

You can now load a dataset, inspect it, filter it, merge it, group it, and reshape it. You know the tools.

But here's what nobody tells you until you're deep into a real project: **the data is wrong.**

Not wrong in a dramatic way — no error messages, no crashes. Wrong in a quiet, corrosive way. Twelve columns have missing values. The "Age" column has a string `"twenty-five"` hiding in row 47,382. The "City" column has "Mumbai", "mumbai", "MUMBAI", and " Mumbai " (with trailing spaces) — four entries that should be one. There's a salary of ₹9,999,999,999 that's clearly a data entry error but sits there silently inflating every average. And 3,000 rows are exact duplicates because the data was loaded twice.

If you feed this into a model, the model won't complain. It will train happily on garbage and produce predictions that look plausible but are wrong. You won't discover the problem until production — when real decisions get made on bad outputs.

A commonly cited figure: data scientists spend **60–80% of their time** cleaning data. That number sounds discouraging until you realize that cleaning *is* the work. The model is the easy part. Getting the data right is where the real skill lives.

This chapter turns cleaning from an ad-hoc scramble into a **repeatable, systematic skill**. By the end, you'll have a pipeline you can apply to any new dataset.

---

# 3.3 Missing Values

---

## 3.3.1 Detection

Missing values in Pandas are represented as `NaN` (Not a Number) for numeric data and `None` or `NaT` (Not a Time) for datetime data. They're contagious — any arithmetic involving NaN produces NaN — and they're invisible in printed output unless you look for them.

```python
import pandas as pd
import numpy as np

# Detect missing values
print(df.isnull().sum())            # count of NaN per column
print(df.isnull().mean() * 100)     # percentage missing per column

# Visual summary
print(df.info())                     # non-null counts are right there
```

**Example output:**

```
Name         0       0.0%
Age          12      2.4%
City         3       0.6%
Salary       47      9.4%
Department   0       0.0%
Join_Date    156    31.2%
```

This tells you immediately: Name and Department are clean. Age and City have a few missing values. Salary has a moderate amount. Join_Date is missing for almost a third of rows — that needs a different strategy.

---

## 3.3.2 Why Values Go Missing

Not all missing values are created equal. The *reason* data is missing determines how you should handle it. Getting this wrong introduces bias.

**Three types of missingness:**

| Type | What it means | Example | Impact if ignored |
|------|-------------|---------|-------------------|
| **MCAR** — Missing Completely At Random | The missingness has no pattern. It's truly random. | A sensor battery dies at random intervals | Safe to drop rows — no bias introduced |
| **MAR** — Missing At Random | The missingness depends on *other observed* columns, not the missing column itself | Higher-income customers skip the "income" field on a survey (income missing depends on a "premium member" flag you *can* see) | Dropping rows biases the dataset — impute instead, using the related columns |
| **MNAR** — Missing Not At Random | The missingness depends on the *missing value itself* | People with very high debt don't report their debt. The missingness tells you something about the value. | The hardest case — no simple fix. May need domain knowledge or special modeling |

You don't need to formally test for MCAR/MAR/MNAR on every project. But you should *think* about why data is missing before choosing a strategy. A knee-jerk `df.dropna()` on MAR data silently skews your dataset.

> **Think About It:** A health survey has a "weight" column that's missing for 15% of respondents. Is it MCAR (random non-response), MAR (older respondents tend to skip it), or MNAR (people who weigh more tend to skip it)? Each scenario leads to a different cleaning strategy.

---

## 3.3.3 Handling Missing Values — The Decision Framework

```mermaid
flowchart TD
    A["Missing Values Detected"] --> B{"How much is missing?"}
    B -- "> 50% of column" --> C["Drop the column<br/>df.drop(columns=['col'])"]
    B -- "< 5% of rows" --> D["Drop the rows<br/>df.dropna(subset=['col'])"]
    B -- "5–50%" --> E{"What type of data?"}
    E -- "Numerical" --> F{"Distribution shape?"}
    F -- "Symmetric" --> G["Fill with mean"]
    F -- "Skewed" --> H["Fill with median"]
    E -- "Categorical" --> I["Fill with mode"]
    E -- "Time series" --> J["Forward/backward fill"]

    style C fill:#F44336,color:#fff
    style G fill:#4CAF50,color:#fff
    style H fill:#4CAF50,color:#fff
    style I fill:#2196F3,color:#fff
    style J fill:#FF9800,color:#fff
```

### Strategy 1: Drop the Column

If a column is missing more than 50% of its values, the remaining data is unlikely to be representative. Imputing 50%+ of a column is essentially making up data.

```python
# Drop columns with > 50% missing
threshold = 0.5
cols_to_drop = df.columns[df.isnull().mean() > threshold]
print(f"Dropping columns: {list(cols_to_drop)}")
df = df.drop(columns=cols_to_drop)
```

### Strategy 2: Drop the Rows

If only a small percentage of rows have missing values (< 5%), dropping them rarely introduces meaningful bias — especially if the missingness is MCAR.

```python
# Drop rows with any NaN
df_clean = df.dropna()

# Drop rows where a specific column is NaN
df_clean = df.dropna(subset=["Salary"])

# Drop rows where ALL values are NaN (empty rows from bad data loading)
df_clean = df.dropna(how="all")
```

### Strategy 3: Fill (Impute)

When dropping would lose too much data, fill the gaps with a reasonable value.

**Numeric columns — median vs mean:**

```python
# Mean — use when distribution is roughly symmetric
df["Score"] = df["Score"].fillna(df["Score"].mean())

# Median — use when distribution is skewed (resistant to outliers)
df["Salary"] = df["Salary"].fillna(df["Salary"].median())
```

Why median over mean for skewed data? If salaries are [30K, 35K, 40K, 45K, 500K], the mean is 130K — way higher than what most people earn. The median is 40K — much more representative. One extreme value drags the mean but barely touches the median.

**Categorical columns — mode:**

```python
# Mode = most frequent value
df["City"] = df["City"].fillna(df["City"].mode()[0])
```

The `[0]` is needed because `mode()` returns a Series (there could be ties), and you want the first value.

**Time series — forward/backward fill:**

```python
# Forward fill — carry the last known value forward
df["Temperature"] = df["Temperature"].fillna(method="ffill")

# Backward fill — carry the next known value backward
df["Temperature"] = df["Temperature"].fillna(method="bfill")
```

Forward fill makes sense for data that changes slowly (temperature, stock prices). It assumes "the value is probably still what it was last time I checked."

**Group-specific imputation — smarter than global fill:**

```python
# Fill missing salary with the median salary of that person's department
df["Salary"] = df.groupby("Department")["Salary"].transform(
    lambda x: x.fillna(x.median())
)
```

This is much better than a global median. An engineer's missing salary should be estimated from other engineers, not from a global average that includes interns and executives.

### The Data Leakage Trap

This is the single most important warning in this entire section.

```python
# ❌ WRONG — computes median from entire dataset (including test data)
df["Salary"] = df["Salary"].fillna(df["Salary"].median())

# ✅ RIGHT — compute from training data only, apply to both
train_median = X_train["Salary"].median()
X_train["Salary"] = X_train["Salary"].fillna(train_median)
X_test["Salary"] = X_test["Salary"].fillna(train_median)   # same value!
```

If you compute the fill value using the entire dataset, information from your test set leaks into your training process. Your model's accuracy will look better during development but perform worse in production — because in production, you don't have future data to peek at.

> **Common Mistake:** Imputing before splitting into train/test sets. Always split first, then compute imputation values from the training set only, then apply those values to both train and test.

---

# 3.4 Removing Duplicates

---

## 3.4.1 Detection

```python
# Count exact duplicate rows
print(df.duplicated().sum())           # e.g., 342 duplicates

# View the duplicate rows
print(df[df.duplicated()])

# Check duplicates based on specific columns
print(df.duplicated(subset=["Name", "Email"]).sum())
```

`duplicated()` returns a boolean Series — `True` for each row that is a duplicate of an *earlier* row. The first occurrence is marked `False` (not a duplicate).

## 3.4.2 Not All Duplicates Are Errors

Before deleting, ask: **is this duplicate real data or a loading artifact?**

| Scenario | Duplicate type | Action |
|----------|---------------|--------|
| Same file loaded twice into the database | Error — remove | `df.drop_duplicates()` |
| A customer placed two identical orders on the same day | Real data — keep | Don't remove |
| Same customer, same email, but different addresses | Partial duplicate — investigate | Deduplicate on key columns, keep latest |
| Event log where same event fires twice due to a bug | Error — remove | `df.drop_duplicates(subset=["event_id", "timestamp"])` |

## 3.4.3 Removal

```python
# Remove exact duplicate rows (keep first occurrence)
df = df.drop_duplicates()

# Remove duplicates based on specific columns
df = df.drop_duplicates(subset=["Name", "City"])

# Keep the LAST occurrence instead of first
df = df.drop_duplicates(keep="last")

# Drop ALL occurrences (including the first) — useful for investigation
suspicious = df[df.duplicated(keep=False)]
print(f"Rows involved in duplication: {len(suspicious)}")
```

> **Always check the row count before and after:**
> ```python
> before = len(df)
> df = df.drop_duplicates()
> print(f"Removed {before - len(df)} duplicates ({(before - len(df))/before*100:.1f}%)")
> ```

---

# 3.5 Outlier Detection

---

## 3.5.1 What Is an Outlier?

An **outlier** is a data point that lies far outside the normal range of values. A salary of ₹50 lakhs in a dataset where everyone else earns ₹3–8 lakhs. A temperature reading of 200°C from a room sensor. An age of 999.

Some outliers are **errors** (data entry mistakes, sensor malfunctions). Others are **genuine extremes** (a CEO's salary in a company-wide dataset, a viral tweet in an engagement dataset). The distinction matters enormously: you should fix errors but keep genuine extremes — or at least handle them consciously.

> **Think About It:** If you're building a fraud detection model, the fraudulent transactions *are* the outliers. Removing them would remove the very thing you're trying to detect. Context determines whether an outlier is noise or signal.

## 3.5.2 The IQR Method

The **IQR (Interquartile Range)** method defines outliers as values that fall below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR.

```
  ◄────── 1.5 × IQR ──────►◄──── IQR ────►◄────── 1.5 × IQR ──────►
  
         Lower bound         Q1      Q3         Upper bound
  ──────────┤─────────────────┤──────┤─────────────────┤──────────────
            ↑                                          ↑
       Outlier if              Normal range        Outlier if
       below this                                  above this
```

> **Callback to Statistics (Module 2b):** Q1 is the 25th percentile, Q3 is the 75th percentile, and IQR = Q3 − Q1. The IQR captures the middle 50% of data. The 1.5 × IQR fences are a standard convention that catches roughly the most extreme 0.7% of data if it's normally distributed.

```python
Q1 = df["Salary"].quantile(0.25)
Q3 = df["Salary"].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Flag outliers
outliers = df[(df["Salary"] < lower_bound) | (df["Salary"] > upper_bound)]
print(f"Found {len(outliers)} outliers out of {len(df)} rows ({len(outliers)/len(df)*100:.1f}%)")

# Option 1: Remove outliers
df_clean = df[(df["Salary"] >= lower_bound) & (df["Salary"] <= upper_bound)]

# Option 2: Cap outliers (Winsorization) — replace extremes with the boundary values
df["Salary"] = df["Salary"].clip(lower=lower_bound, upper=upper_bound)
```

**When to use IQR:** Works well for skewed data (it doesn't assume normality). Robust to extreme values because Q1 and Q3 are resistant to outliers themselves.

## 3.5.3 The Z-Score Method

A **Z-score** measures how many standard deviations a value is from the mean. Values with |Z| > 3 are commonly flagged as outliers (they're more than 3 standard deviations away).

```python
from scipy.stats import zscore

z_scores = zscore(df["Salary"].dropna())
outliers = df[abs(z_scores) > 3]
print(f"Found {len(outliers)} outliers by Z-score")
```

Or manually:

```python
mean = df["Salary"].mean()
std = df["Salary"].std()
z = (df["Salary"] - mean) / std

outliers = df[abs(z) > 3]
```

> **Callback to Statistics (Module 2b):** The Z-score is the same standardization formula you learned: z = (x − μ) / σ. For normally distributed data, 99.7% of values fall within 3 standard deviations (the 68-95-99.7 rule). So |Z| > 3 catches the most extreme ~0.3%.

**When to use Z-score:** Works best when the data is roughly normally distributed. For heavily skewed data, the mean and std are themselves distorted by outliers, making Z-scores less reliable. In that case, prefer IQR.

| Method | Assumes normality? | Robust to existing outliers? | Best for |
|--------|-------------------|----------------------------|----------|
| **IQR** | No | Yes (Q1, Q3 are resistant) | Skewed data, general-purpose |
| **Z-score** | Yes (works best with Normal data) | No (mean and std are sensitive) | Roughly symmetric data |

## 3.5.4 What to Do With Outliers

| Action | When to use |
|--------|------------|
| **Remove** | The outlier is clearly an error (age = 999, negative salary) |
| **Cap (Winsorize)** | You want to limit extreme influence without losing the row entirely |
| **Transform** | Apply log transform to compress the range — useful for right-skewed data (income, prices) |
| **Keep** | The outlier is genuine and valuable (fraud detection, rare disease diagnosis) |
| **Investigate** | Before any action — understand *why* the outlier exists |

> **Common Mistake:** Blindly removing all statistical outliers without investigation. A salary of ₹50 lakhs might be the CEO — removing it would bias your analysis. A temperature of −40°C might be a real Arctic reading, not a sensor error. Always look at the outlier before deciding.

---

# 3.6 Encoding

---

Models need numbers. "Mumbai", "Delhi", "Bangalore" are strings. You need to convert them. This section teaches the *mechanics* of how — Module 7 (Feature Engineering) will cover *which* encoding to use for *which* model.

## 3.6.1 Label Encoding — Categories → Integers

Each unique category gets a unique integer.

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df["City_encoded"] = le.fit_transform(df["City"])

# Bangalore → 0, Delhi → 1, Mumbai → 2
print(dict(zip(le.classes_, le.transform(le.classes_))))
# {'Bangalore': 0, 'Delhi': 1, 'Mumbai': 2}
```

**The problem:** The model sees 2 > 1 > 0 and may interpret this as an ordering — Mumbai > Delhi > Bangalore. For **ordinal** data (Low < Medium < High), that's correct. For **nominal** data (cities, colors, departments), it introduces a fake relationship.

**Use when:** The categories have a natural order (education level, size, rating).

**Don't use when:** The categories have no order (cities, colors, product names).

## 3.6.2 One-Hot Encoding — Categories → Binary Columns

Each category becomes its own column. A row gets 1 in the column of its category and 0 in all others.

```python
df_encoded = pd.get_dummies(df, columns=["City"], drop_first=True)
print(df_encoded)
#    Age  Salary  City_Delhi  City_Mumbai
# 0   25   50000           0            1
# 1   30   70000           1            0
# 2   22   45000           0            1
# 3   28   65000           0            0     ← Bangalore (the dropped "first")
```

**`drop_first=True`** removes one column to avoid the **dummy variable trap**: if you know City_Delhi=0 and City_Mumbai=0, the city *must* be Bangalore. The dropped column is fully determined by the others. Keeping it introduces perfect multicollinearity, which breaks some models (linear regression, logistic regression).

**Using scikit-learn (for pipelines):**

```python
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(sparse_output=False, drop="first")
encoded = ohe.fit_transform(df[["City"]])
```

**The high-cardinality problem:** A column with 10,000 unique categories (product IDs, zip codes) creates 10,000 new columns. This explodes memory and often hurts model performance. Solutions exist (target encoding, hashing, embeddings) but belong in Module 7 — Feature Engineering.

**Use when:** Nominal data with a manageable number of categories (< 20–30).

**Don't use when:** High-cardinality columns (thousands of unique values).

## 3.6.3 Ordinal Encoding — Categories → Ordered Integers

Like label encoding, but you *specify* the order explicitly.

```python
from sklearn.preprocessing import OrdinalEncoder

# Define the order explicitly
oe = OrdinalEncoder(categories=[["Low", "Medium", "High"]])
df["Priority_encoded"] = oe.fit_transform(df[["Priority"]])
# Low → 0, Medium → 1, High → 2
```

The key difference from label encoding: you control the mapping. `LabelEncoder` assigns integers alphabetically (High=0, Low=1, Medium=2 — wrong order). `OrdinalEncoder` lets you define the correct order.

**Use when:** Categories have a meaningful order that you can define.

**Summary:**

| Method | How it works | Use for | Watch out |
|--------|-------------|---------|-----------|
| **Label Encoding** | Each category → unique integer | Ordinal data (but OrdinalEncoder is safer) | Implies false ordering for nominal data |
| **One-Hot Encoding** | Each category → binary column | Nominal data (cities, colors) | Explodes column count with high cardinality |
| **Ordinal Encoding** | Each category → integer with specified order | Ordinal data (Low < Med < High) | Must specify order correctly |

> **Forward reference:** Module 7 (Feature Engineering) will add target encoding, frequency encoding, and the decision framework for *which* encoding to use with *which* model. Here, you've learned the mechanics — how to actually do it.

---

# 3.7 Scaling

---

## 3.7.1 Why Scale?

Two columns: Age (range 18–65) and Income (range ₹20,000–₹50,00,000). Feed them raw into a distance-based algorithm (KNN, K-Means, SVM). What happens?

The algorithm computes distances between data points. The distance in the Income dimension (differences of hundreds of thousands) completely overwhelms the distance in the Age dimension (differences of tens). Income dominates every decision, and Age is effectively ignored — even though Age might be the more predictive feature.

Scaling puts all features on a comparable range so that no single feature dominates just because of its units.

```
  Before scaling:                   After scaling:

  Age: 18 ─────── 65               Age: 0.0 ─────── 1.0
  Income: 20K ───────── 5,000K     Income: 0.0 ─────── 1.0

  Income dominates distance         Both contribute equally
```

> **Important nuance:** Not all models need scaling. **Tree-based models** (Decision Trees, Random Forest, XGBoost) make decisions based on *thresholds* within each feature, not distances. Scaling doesn't change the thresholds, so it doesn't affect their performance. **Linear models, SVMs, KNN, K-Means, neural networks** all use distances or gradients — they need scaling.

## 3.7.2 Normalization (Min-Max Scaling)

Squeezes values into the range [0, 1].

**Intuition:** The smallest value becomes 0, the largest becomes 1, and everything else is proportionally spread between them.

**Formula:**

```
x_scaled = (x - x_min) / (x_max - x_min)
```

**Worked example:**

```
Ages: [22, 25, 28, 30, 35]

x_min = 22, x_max = 35, range = 13

22 → (22-22)/13 = 0.00
25 → (25-22)/13 = 0.23
28 → (28-22)/13 = 0.46
30 → (30-22)/13 = 0.62
35 → (35-22)/13 = 1.00
```

**Code:**

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

# Fit on training data, transform both train and test
scaler.fit(X_train[["Age", "Salary"]])
X_train[["Age", "Salary"]] = scaler.transform(X_train[["Age", "Salary"]])
X_test[["Age", "Salary"]] = scaler.transform(X_test[["Age", "Salary"]])
```

**When to use:** When you need a bounded range — neural networks with sigmoid or tanh activations often expect inputs in [0, 1] or [-1, 1]. Image pixel values (0–255) are commonly normalized to [0, 1].

**Weakness:** Sensitive to outliers. If your salary data has one value of ₹10 crore, everything else gets squished near 0. One extreme value compresses the entire rest of the range.

## 3.7.3 Standardization (Z-Score Scaling)

Centers data around mean = 0 with standard deviation = 1.

**Intuition:** Each value becomes "how many standard deviations away from the mean is this?"

**Formula:**

```
x_scaled = (x - mean) / std
```

> **Callback to Statistics (Module 2b) and NumPy (Module 3a):** This is the same Z-score formula you've seen twice already. Standardization literally *is* Z-score transformation applied to every feature.

**Worked example:**

```
Salaries: [30K, 35K, 40K, 45K, 50K]

mean = 40K, std = 7.07K

30K → (30-40)/7.07 = -1.41
35K → (35-40)/7.07 = -0.71
40K → (40-40)/7.07 =  0.00
45K → (45-40)/7.07 =  0.71
50K → (50-40)/7.07 =  1.41
```

**Code:**

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

# Fit on training data ONLY
scaler.fit(X_train[["Age", "Salary"]])

# Transform both sets using train statistics
X_train[["Age", "Salary"]] = scaler.transform(X_train[["Age", "Salary"]])
X_test[["Age", "Salary"]] = scaler.transform(X_test[["Age", "Salary"]])
```

**When to use:** When the algorithm assumes normally-distributed features (linear regression, logistic regression, SVM, PCA) or when you're using gradient-based optimization (neural networks — standardized features help gradients converge faster).

**Advantage over normalization:** Less sensitive to outliers. The outlier affects the mean and std, but not as drastically as it affects the min/max.

## 3.7.4 Normalization vs Standardization

| | Normalization (Min-Max) | Standardization (Z-Score) |
|---|---|---|
| **Output range** | [0, 1] (bounded) | Unbounded (centered at 0) |
| **Formula** | (x − min) / (max − min) | (x − mean) / std |
| **Sensitive to outliers?** | Very — one extreme value compresses everything | Less so — but mean/std are still affected |
| **Best for** | Neural networks, image data, bounded activations | Linear models, SVM, PCA, gradient-based optimization |
| **When NOT to use** | Data with many outliers | When you specifically need bounded [0, 1] output |

> **The leakage rule applies here too:** Always `fit` the scaler on the training set and `transform` both train and test. Never fit on the full dataset — that lets test set statistics leak into training.

```python
# ❌ WRONG — fits on entire dataset
scaler.fit_transform(df[["Age", "Salary"]])

# ✅ RIGHT — fit on train, transform both
scaler.fit(X_train[["Age", "Salary"]])
X_train[["Age", "Salary"]] = scaler.transform(X_train[["Age", "Salary"]])
X_test[["Age", "Salary"]] = scaler.transform(X_test[["Age", "Salary"]])
```

> **Forward reference:** Module 7 (Feature Engineering) will cover which scaler to pair with which model, and Module 8 (Preprocessing Pipeline) will show how to automate this with scikit-learn Pipelines so you never accidentally leak.

---

# 3.8 String Cleaning

---

Real-world string columns are a mess: trailing spaces, inconsistent casing, typos, encoded characters, and multiple representations of the same value.

```python
# Before cleaning:
# "Mumbai", " Mumbai", "mumbai", "MUMBAI", "  Mumbai  " — five versions of one city

# Stripping whitespace
df["City"] = df["City"].str.strip()                 # remove leading/trailing spaces

# Consistent casing
df["City"] = df["City"].str.title()                 # "mumbai" → "Mumbai"
# or
df["City"] = df["City"].str.lower()                 # everything to lowercase

# Collapse multiple internal spaces
df["City"] = df["City"].str.replace(r'\s+', ' ', regex=True)
```

**Common string cleaning patterns:**

```python
# Remove special characters
df["Name"] = df["Name"].str.replace(r'[^a-zA-Z\s]', '', regex=True)

# Extract patterns with regex
df["Area_Code"] = df["Phone"].str.extract(r'(\d{3})')          # first 3 digits
df["Email_Domain"] = df["Email"].str.extract(r'@(.+)')         # domain from email

# Replace known variants
city_corrections = {
    "bombay": "mumbai",
    "calcutta": "kolkata",
    "madras": "chennai",
    "bengaluru": "bangalore"
}
df["City"] = df["City"].str.lower().replace(city_corrections)
```

> **Tip:** A common workflow is: `strip()` → `lower()` → `replace()` known variants → `title()` for final display format. Do the normalization *before* you look for duplicates — "Mumbai" and " mumbai " are duplicates that `drop_duplicates()` will miss if you haven't cleaned the strings first.

---

# 3.9 Date Cleaning

---

Dates arrive in every imaginable format: "2024-01-15", "15/01/2024", "Jan 15, 2024", "01-15-2024", "15-Jan-24". Some cells have timestamps, others don't. Some use American month-first, others use day-first.

```python
# Convert string to datetime
df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
# errors="coerce" → unparseable dates become NaT (Not a Time) instead of crashing

# When dates are in mixed formats — let Pandas guess
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")

# Check for failed conversions
print(df["Date"].isnull().sum())   # any NaT values = dates that couldn't be parsed
```

**`errors="coerce"` is critical.** Without it, one badly formatted date in 100,000 rows crashes the entire conversion. With it, bad dates become NaT, and you can find and fix them:

```python
# Find rows where date parsing failed
bad_dates = df[df["Date"].isnull()]
print(bad_dates[["original_date_string"]])   # inspect what went wrong
```

**Extract useful features after parsing:**

```python
df["Year"]       = df["Date"].dt.year
df["Month"]      = df["Date"].dt.month
df["DayOfWeek"]  = df["Date"].dt.dayofweek      # 0=Monday, 6=Sunday
df["IsWeekend"]  = df["Date"].dt.dayofweek >= 5  # True for Saturday/Sunday
df["Quarter"]    = df["Date"].dt.quarter
```

> **Where this shows up:** In production ML systems, date columns are almost never used as raw dates. They're split into components (year, month, day of week, is_weekend, days_since_event) that capture temporal patterns the model can learn from.

---

# 3.10 Data Validation

---

After cleaning, you need to verify the result. Data validation is the safety net that catches problems your cleaning missed.

```python
# Assert expected ranges
assert df["Age"].between(0, 120).all(), "Invalid age values found!"
assert df["Salary"].ge(0).all(), "Negative salary found!"

# Check for remaining missing values
assert df.isnull().sum().sum() == 0, f"Still {df.isnull().sum().sum()} missing values!"

# Check data types
assert df["Age"].dtype in [np.int64, np.float64], "Age should be numeric!"
assert pd.api.types.is_datetime64_any_dtype(df["Date"]), "Date should be datetime!"

# Check for unexpected categories
valid_cities = {"Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad"}
actual_cities = set(df["City"].unique())
unexpected = actual_cities - valid_cities
if unexpected:
    print(f"⚠️ Unexpected cities found: {unexpected}")

# Check uniqueness of ID columns
assert df["customer_id"].is_unique, "Duplicate customer IDs found!"

# Check row count is reasonable
assert len(df) > 1000, "Too few rows — data may be incomplete"
assert len(df) < 10_000_000, "Too many rows — possible duplication"
```

These assertions act as **guardrails**. In a production pipeline, they catch problems early — before bad data reaches a model. In a notebook, they give you confidence that your cleaning actually worked.

> **Production reality:** Libraries like Great Expectations and Pandera formalize data validation with reusable "expectation suites" that run automatically in pipelines. The assert pattern above is the same concept, just simpler.

---

# 3.11 The Complete Cleaning Pipeline

---

Here's an end-to-end cleaning function that combines everything. This isn't a one-size-fits-all template — it's a starting point that you adapt for each dataset.

```python
import pandas as pd
import numpy as np

def clean_dataset(filepath):
    """
    End-to-end cleaning pipeline for a raw CSV.
    Returns a cleaned DataFrame ready for analysis or modeling.
    """

    # ━━━ 1. Load ━━━
    df = pd.read_csv(filepath, na_values=["NA", "N/A", "", "null", "None", "-"])
    print(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # ━━━ 2. First inspection ━━━
    print("\n--- Missing values ---")
    missing = df.isnull().mean() * 100
    print(missing[missing > 0].sort_values(ascending=False))

    # ━━━ 3. Drop columns with > 50% missing ━━━
    high_missing = df.columns[df.isnull().mean() > 0.5]
    if len(high_missing) > 0:
        print(f"\nDropping {len(high_missing)} columns (>50% missing): {list(high_missing)}")
        df = df.drop(columns=high_missing)

    # ━━━ 4. Remove duplicates ━━━
    n_before = len(df)
    df = df.drop_duplicates()
    n_dupes = n_before - len(df)
    if n_dupes > 0:
        print(f"\nRemoved {n_dupes:,} duplicate rows ({n_dupes/n_before*100:.1f}%)")

    # ━━━ 5. Fix data types ━━━
    # Identify column types
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # Parse any date-like columns
    for col in categorical_cols:
        if "date" in col.lower() or "time" in col.lower():
            df[col] = pd.to_datetime(df[col], errors="coerce")
            categorical_cols.remove(col)
            print(f"Parsed '{col}' as datetime")

    # ━━━ 6. Handle missing values ━━━
    for col in numeric_cols:
        n_missing = df[col].isnull().sum()
        if n_missing > 0:
            fill_value = df[col].median()
            df[col] = df[col].fillna(fill_value)
            print(f"Filled {n_missing} missing in '{col}' with median ({fill_value:.2f})")

    for col in categorical_cols:
        n_missing = df[col].isnull().sum()
        if n_missing > 0:
            fill_value = df[col].mode()[0]
            df[col] = df[col].fillna(fill_value)
            print(f"Filled {n_missing} missing in '{col}' with mode ('{fill_value}')")

    # ━━━ 7. Clean strings ━━━
    for col in categorical_cols:
        df[col] = df[col].str.strip().str.title()

    # ━━━ 8. Handle outliers (IQR capping on numeric columns) ━━━
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        if n_outliers > 0:
            df[col] = df[col].clip(lower=lower, upper=upper)
            print(f"Capped {n_outliers} outliers in '{col}'")

    # ━━━ 9. Validate ━━━
    assert df.isnull().sum().sum() == 0, "Missing values remain after cleaning!"
    print(f"\n✅ Clean: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"   Missing values: {df.isnull().sum().sum()}")

    return df
```

**Usage:**

```python
df = clean_dataset("raw_customer_data.csv")
```

> **Important:** This pipeline uses global statistics (median, mode) for imputation. For ML workflows, remember to split into train/test *first*, then compute fill values from training data only. The pipeline above is for exploratory analysis — a production ML pipeline would use scikit-learn's `Pipeline` and `ColumnTransformer` (covered in Module 8).

---

# 3.12 Practice

---

**Level 1 — Missing Values (10 problems)**

1. Load a dataset and report the percentage of missing values per column.
2. Drop all columns with more than 40% missing values.
3. Drop rows where a specific critical column is missing.
4. Fill missing numeric values with the column median.
5. Fill missing categorical values with the column mode.
6. Use `groupby` + `transform` to fill missing salary with the department median.
7. Forward-fill missing values in a time series column.
8. Create a "was_missing" indicator column before filling (useful as a feature).
9. Compare the mean of a column before and after imputation — did it change significantly?
10. Demonstrate data leakage: compute fill value on full data vs train-only, show the difference.

**Level 2 — Duplicates & Outliers (10 problems)**

11. Count and display duplicate rows in a dataset.
12. Remove duplicates based on a subset of columns.
13. Identify near-duplicates (same name, different spelling) using string cleaning before deduplication.
14. Detect outliers in a numeric column using the IQR method.
15. Detect outliers using the Z-score method.
16. Compare the number of outliers detected by IQR vs Z-score on the same column.
17. Cap outliers using `clip()`.
18. Apply a log transform to a right-skewed column and show how it reduces outlier impact.
19. Visualize outliers using a box plot (if comfortable with matplotlib).
20. Write a function that takes a DataFrame and column name and returns the count of outliers by both methods.

**Level 3 — Encoding & Scaling (10 problems)**

21. Apply label encoding to an ordinal column (e.g., education level).
22. Apply one-hot encoding to a nominal column, with and without `drop_first`.
23. Demonstrate the dummy variable trap: show perfect multicollinearity without `drop_first`.
24. Apply ordinal encoding with a custom category order.
25. Normalize a numeric column to [0, 1] using MinMaxScaler.
26. Standardize a numeric column to mean=0, std=1 using StandardScaler.
27. Show the effect of an outlier on normalization vs standardization.
28. Scale features correctly: fit on train, transform on both train and test.
29. Demonstrate data leakage: fit scaler on full data vs train-only, compare test set results.
30. Create a side-by-side comparison of original, normalized, and standardized values.

**Level 4 — String, Date & Pipeline (10 problems)**

31. Clean a column with inconsistent casing and whitespace.
32. Extract email domains from an email column.
33. Parse a date column with mixed formats.
34. Extract year, month, day of week from a datetime column.
35. Create an "is_weekend" feature from a date column.
36. Validate that all ages are between 0 and 120.
37. Validate that an ID column has no duplicates.
38. Write a complete cleaning function for a specific dataset.
39. Apply the cleaning pipeline to two different datasets — what needs to be customized?
40. Time your cleaning pipeline on datasets of increasing size (1K, 10K, 100K rows).

---

# Common Mistakes

| Mistake | Why It Hurts | The Fix |
|---------|-------------|---------|
| Computing imputation stats on the full dataset | Data leakage — test info bleeds into training | Split first, fit on train only, transform both |
| One-hot encoding before train/test split | Categories in test may differ from train | Fit encoder on training data; handle unknown categories with `handle_unknown="ignore"` |
| Using label encoding for nominal data | Model assumes false ordering (Mumbai > Delhi > Bangalore) | Use one-hot encoding for nominal categories |
| Removing outliers without investigation | May delete genuine important data points | Investigate first — is it an error or a real extreme? |
| Cleaning strings after checking for duplicates | " Mumbai" and "Mumbai" are duplicates you'll miss | Clean strings *before* deduplication |
| Using `fillna(0)` for missing numeric data | Zero is a real value — imputing it shifts the distribution | Use median, mean, or a domain-appropriate fill value |
| Not checking the result after cleaning | Silent errors pass through | Always validate with assertions and inspection |
| Applying the same cleaning pipeline blindly | Every dataset has unique issues | Adapt the pipeline — use a template, not a rigid script |

---

# Interview Insights

## Beginner

**Q: How do you handle missing values?**
> First, assess with `df.isnull().sum()`. Drop columns that are >50% missing. For the rest: fill numeric columns with median (robust to skew), categorical with mode. Always compute fill values from the *training set only* to prevent data leakage. Consider group-specific imputation (department median instead of global median) for more accuracy.

**Q: What's the difference between normalization and standardization?**
> Normalization (min-max) scales to [0, 1] — use for neural networks and bounded activations. Standardization (z-score) centers to mean=0, std=1 — use for linear models, SVM, PCA. Normalization is more sensitive to outliers because min/max are easily distorted.

## Intermediate

**Q: When would you use one-hot encoding vs label encoding?**
> One-hot for nominal data (no natural order — cities, colors). Label/ordinal for ordinal data (natural order — education levels, sizes). One-hot creates k−1 binary columns (with `drop_first`). Label encoding is compact (one column) but implies false ordering for nominal data.

**Q: How do you detect and handle outliers?**
> IQR method: values outside Q1 − 1.5×IQR to Q3 + 1.5×IQR. Z-score: |z| > 3. Then decide: remove if clearly erroneous, cap if you want to limit influence, keep if it's genuine. For ML: tree-based models are robust to outliers, but linear models and distance-based algorithms are sensitive.

## Senior

**Q: How would you design a data cleaning pipeline for a production ML system?**
> Use scikit-learn's `Pipeline` and `ColumnTransformer` to chain imputation, encoding, and scaling. Fit the pipeline on training data and serialize it (with `joblib`). In production, deserialize and call `transform()` on new data — guaranteeing identical preprocessing. Add data validation (Great Expectations or custom assertions) as a gate before the model sees the data. Log cleaning statistics (rows dropped, outliers capped) for monitoring. Version the pipeline alongside the model.

**Q: What are the risks of aggressive data cleaning?**
> (1) Survivorship bias — if you drop too many rows, the remaining data may not represent the real population. (2) Information loss — outliers and missing patterns can themselves be predictive features (a "was_missing" flag often helps). (3) Distribution shift — imputation changes the distribution; check that mean/std haven't shifted significantly. (4) Leakage — any cleaning that uses test data contaminates the model.

---

# Key Takeaways

1. **60–80% of real data science** is cleaning. It's not overhead — it's the core skill.
2. **Missing values** come in three types: MCAR, MAR, MNAR. The *reason* data is missing determines the right fix.
3. **Decision framework:** >50% missing → drop column. <5% missing → drop rows. 5–50% → impute (median for numeric, mode for categorical).
4. **Data leakage:** Always split before imputing. Fit fill values on training data only.
5. **Not all duplicates are errors.** Investigate before removing.
6. **Not all outliers are errors.** IQR for skewed data, Z-score for normal data. Investigate before removing.
7. **Encoding:** One-hot for nominal data, ordinal for ordered data. Use `drop_first=True` to avoid the dummy variable trap.
8. **Scaling:** Normalization [0, 1] for neural nets. Standardization (mean=0, std=1) for linear models, SVM, PCA.
9. **Clean strings before deduplicating.** " Mumbai" and "Mumbai" are the same city.
10. **Validate after cleaning.** Assertions catch problems your eyes miss.

---

## What's Coming Next

**Module 4: SQL for Data Science** — You've learned to manipulate data in Python with NumPy, Pandas, and a systematic cleaning workflow. SQL does many of the same operations — filtering, grouping, joining — but *directly on databases*, where the data actually lives in most companies. The two tools are complementary: SQL to query and extract, Pandas to analyze and transform.

---

### Carry forward to next module

New terms defined in this chapter: Data cleaning (the process of detecting and fixing errors, inconsistencies, and gaps in raw data — typically 60–80% of a data scientist's time), Missing value / NaN / NaT (placeholder for absent data — NaN for numeric, NaT for datetime; contagious in operations), MCAR / Missing Completely At Random (missingness has no pattern — safe to drop), MAR / Missing At Random (missingness depends on other observed columns — impute using related data), MNAR / Missing Not At Random (missingness depends on the missing value itself — hardest case, needs domain knowledge), Imputation (filling missing values with estimated replacements — median, mean, mode, or group-specific values), Data leakage (information from the test set influencing training — caused by fitting imputers/scalers/encoders on the full dataset instead of training set only), Duplicate (identical or near-identical rows — may be errors or genuine repeated data), Outlier (data point far outside the normal range — may be an error or a genuine extreme), IQR method (outlier detection using Q1 − 1.5×IQR to Q3 + 1.5×IQR as fences), Z-score method (outlier detection using |z| > 3 — values more than 3 standard deviations from the mean), Winsorization / capping (replacing outlier values with the boundary values instead of removing the row), Label encoding (categories → unique integers — implies ordering), One-hot encoding (categories → binary columns — no implied ordering; use drop_first to avoid dummy variable trap), Dummy variable trap (perfect multicollinearity from keeping all one-hot columns — one column is redundant), Ordinal encoding (categories → integers with explicitly specified order), Normalization / min-max scaling (scales values to [0, 1] using (x − min)/(max − min) — sensitive to outliers), Standardization / z-score scaling (centers values to mean=0, std=1 using (x − mean)/std — less sensitive to outliers), MinMaxScaler (scikit-learn class for normalization), StandardScaler (scikit-learn class for standardization), fit / transform / fit_transform (fit computes parameters from data, transform applies them — fit on train only, transform on both), Data validation (assertions and checks verifying data quality after cleaning — ranges, types, uniqueness, expected categories), errors="coerce" (pd.to_datetime parameter that converts unparseable dates to NaT instead of raising an error).
Notation established: `MCAR/MAR/MNAR` for types of missingness, `IQR = Q3 − Q1` for interquartile range, `Q1 − 1.5×IQR` / `Q3 + 1.5×IQR` for outlier fences, `|z| > 3` for z-score outlier threshold, `scaler.fit(X_train)` then `scaler.transform(X_test)` for leak-free scaling, `drop_first=True` for one-hot encoding.
