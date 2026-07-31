---
title: "Feature Engineering — Encoding & Scaling"
phase: "Phase 1: Data Science Foundations — Module 7a of 10 (Feature Engineering: Encoding & Scaling)"
prerequisites: "Data Literacy (Module 1), Mathematics & Statistics (Module 2), Python/NumPy/Pandas/Data Cleaning (Module 3), SQL (Module 4), Data Visualization (Module 5), Exploratory Data Analysis (Module 6)"
estimated_read_time: "1–2 weeks"
learning_objectives:
  - "Choose the right encoding strategy for a categorical feature based on its cardinality, ordinality, and the model you're training — not by habit"
  - "Explain when and why target encoding outperforms one-hot encoding, and what makes it dangerous without proper regularization"
  - "Select between normalization and standardization based on the model, the feature distributions, and the presence of outliers — and justify the choice"
  - "Apply encoding and scaling decisions consistently within a train/test split to prevent data leakage"
  - "Answer interview questions like 'when would you use target encoding over one-hot?' with specific, model-aware reasoning"
---

# Module 7a — Feature Engineering: Encoding & Scaling

---

# Table of Contents

- [7a.1 Why This Module Exists](#7a1-why-this-module-exists)
  - [7a.1.1 The Gap Between Mechanics and Judgment](#7a11-the-gap-between-mechanics-and-judgment)
  - [7a.1.2 What This Module Covers (and Doesn't)](#7a12-what-this-module-covers-and-doesnt)
- [7a.2 The Encoding Decision — Which One and Why](#7a2-the-encoding-decision--which-one-and-why)
  - [7a.2.1 The Three Questions That Decide Everything](#7a21-the-three-questions-that-decide-everything)
  - [7a.2.2 The Encoding Decision Flowchart](#7a22-the-encoding-decision-flowchart)
- [7a.3 One-Hot Encoding — When and Why](#7a3-one-hot-encoding--when-and-why)
  - [7a.3.1 What One-Hot Does Well](#7a31-what-one-hot-does-well)
  - [7a.3.2 When One-Hot Breaks Down](#7a32-when-one-hot-breaks-down)
  - [7a.3.3 The drop_first Decision](#7a33-the-drop_first-decision)
- [7a.4 Ordinal Encoding — When and Why](#7a4-ordinal-encoding--when-and-why)
  - [7a.4.1 What Ordinal Encoding Assumes](#7a41-what-ordinal-encoding-assumes)
  - [7a.4.2 The Tree Model Shortcut](#7a42-the-tree-model-shortcut)
  - [7a.4.3 When Ordinal Encoding Is Dangerous](#7a43-when-ordinal-encoding-is-dangerous)
- [7a.5 Target Encoding — The Power Tool](#7a5-target-encoding--the-power-tool)
  - [7a.5.1 The Idea](#7a51-the-idea)
  - [7a.5.2 Why It Works](#7a52-why-it-works)
  - [7a.5.3 Why It's Dangerous — Overfitting and Leakage](#7a53-why-its-dangerous--overfitting-and-leakage)
  - [7a.5.4 Regularized Target Encoding](#7a54-regularized-target-encoding)
  - [7a.5.5 When to Use Target Encoding](#7a55-when-to-use-target-encoding)
- [7a.6 Encoding × Model — The Compatibility Matrix](#7a6-encoding--model--the-compatibility-matrix)
  - [7a.6.1 Why Models Care About Encoding](#7a61-why-models-care-about-encoding)
  - [7a.6.2 The Full Compatibility Table](#7a62-the-full-compatibility-table)
  - [7a.6.3 The Practical Defaults](#7a63-the-practical-defaults)
- [7a.7 The Scaling Decision — Normalization vs Standardization](#7a7-the-scaling-decision--normalization-vs-standardization)
  - [7a.7.1 Recap: What Each Does (One Paragraph, Not a Tutorial)](#7a71-recap-what-each-does-one-paragraph-not-a-tutorial)
  - [7a.7.2 The Decision Framework](#7a72-the-decision-framework)
  - [7a.7.3 Which Models Need Scaling](#7a73-which-models-need-scaling)
  - [7a.7.4 Outliers Change the Decision](#7a74-outliers-change-the-decision)
- [7a.8 The Leakage Trap — Encoding and Scaling Edition](#7a8-the-leakage-trap--encoding-and-scaling-edition)
  - [7a.8.1 Why Encoding and Scaling Leak](#7a81-why-encoding-and-scaling-leak)
  - [7a.8.2 The Correct Pipeline Order](#7a82-the-correct-pipeline-order)
  - [7a.8.3 Handling Unknown Categories at Inference](#7a83-handling-unknown-categories-at-inference)
- [7a.9 Full Worked Example — Encoding and Scaling the Titanic](#7a9-full-worked-example--encoding-and-scaling-the-titanic)
  - [7a.9.1 Step 1 — Audit Features from EDA](#7a91-step-1--audit-features-from-eda)
  - [7a.9.2 Step 2 — Encoding Decisions](#7a92-step-2--encoding-decisions)
  - [7a.9.3 Step 3 — Scaling Decisions](#7a93-step-3--scaling-decisions)
  - [7a.9.4 Step 4 — Implementing It All](#7a94-step-4--implementing-it-all)
- [7a.10 Common Mistakes](#7a10-common-mistakes)
- [7a.11 Practice & Projects](#7a11-practice--projects)
- [7a.12 Interview Questions](#7a12-interview-questions)
- [Key Takeaways](#key-takeaways)
- [Concept Map — How It All Connects](#concept-map--how-it-all-connects)
- [What's Coming Next](#whats-coming-next)
- [Carry Forward to Next Module](#carry-forward-to-next-module)

---

You already know _how_ to one-hot encode a column. You learned that in Module 3c. You can call `pd.get_dummies()` or `OneHotEncoder` in your sleep.

But here's the question that separates a beginner from someone who actually gets hired:

_Should you?_

A column called `city` with 8 unique values? Sure, one-hot encode it. A column called `zip_code` with 42,000 unique values? One-hot encoding creates 42,000 new columns — your model drowns in sparse data and your laptop catches fire. A column called `education_level` with values Low/Medium/High? One-hot encoding _destroys_ the ordering that the model could actually learn from.

The _mechanics_ of encoding are simple. The _judgment_ — which encoding for which feature for which model — is what this chapter builds. Same for scaling: you know the formulas for standardization and normalization. This chapter teaches you when each one is the right call, and why the wrong choice can quietly break your model without any error message.

This is one of the most common interview topics in data science. Not "how do you one-hot encode?" — anyone can Google that. But "you have a categorical feature with 500 unique values and you're training a logistic regression — what do you do?" _That_ question tests judgment, and this chapter is where you build it.

---

# 7a.1 Why This Module Exists

---

## 7a.1.1 The Gap Between Mechanics and Judgment

> **Callback to Data Cleaning (Module 3c):** You learned three encoding methods — label encoding, one-hot encoding, and ordinal encoding — and two scaling methods — normalization (min-max) and standardization (z-score). You learned the mechanics: _how_ each one transforms data, what code to write, and the data leakage trap of fitting on the full dataset. That module explicitly said: "Module 7 will cover _which_ encoding to use with _which_ model."

This is that module.

The gap you're closing here isn't technical — it's _decision-making_. Consider this scenario:

You're building a model to predict customer churn. Your dataset has a `plan_type` column with values: "Basic", "Standard", "Premium", "Enterprise". You need to convert it to numbers.

- **Label encoding** assigns Basic=0, Enterprise=1, Premium=2, Standard=3 (alphabetical). The model now thinks Standard > Premium > Enterprise > Basic. That's wrong.
- **Ordinal encoding** with a custom order (Basic=0, Standard=1, Premium=2, Enterprise=3) preserves the real hierarchy. But this only works if the relationship between plan tier and churn is roughly linear — if "Enterprise" churns _more_ than "Premium" (because Enterprise clients have complex needs and high expectations), the ordinal assumption breaks.
- **One-hot encoding** makes no assumptions about ordering. Safe. But if you have 20 plan types across 3 regions, you've just added 60 columns. If your model is logistic regression with 500 training rows, those 60 extra features may cause overfitting.
- **Target encoding** replaces each plan type with the average churn rate for that plan. Compact, informative — and _dangerous_ if you don't regularize it, because it leaks target information.

None of these is universally "right." The right answer depends on the feature, the model, and the data size. This module builds the framework to make that call.

---

## 7a.1.2 What This Module Covers (and Doesn't)

**Covers:**
- **Encoding decisions:** One-hot, ordinal, and target encoding — when to use each, for which model, and why
- **Scaling decisions:** Normalization vs standardization — which models need which, and how outliers change the answer
- **Encoding × model compatibility:** A concrete table of which encodings work (and fail) with which model families
- **Leakage prevention:** The specific leakage traps that encoding and scaling introduce, beyond the general fit-on-train rule

**Doesn't cover:**
- **Feature _creation_** (polynomial features, interaction features, domain-specific features) — that's Module 7b
- **Feature _selection_ and dimensionality reduction** — also Module 7b
- **Scikit-learn `Pipeline` and `ColumnTransformer`** — that's Module 8, which automates the process you're learning to reason about here
- **Re-teaching the mechanics** — if you need to refresh _how_ `pd.get_dummies()` or `StandardScaler` work, revisit Module 3c

---

# 7a.2 The Encoding Decision — Which One and Why

---

## 7a.2.1 The Three Questions That Decide Everything

Before encoding any categorical feature, answer three questions:

**Question 1: Does this feature have a natural order?**

| If yes → | Examples | Consider |
|---|---|---|
| Ordinal encoding | Education (High School < Bachelor's < Master's < PhD), Size (S < M < L < XL), Risk (Low < Medium < High) | Ordinal encoding, _possibly_ one-hot if the spacing between levels isn't uniform |

| If no → | Examples | Consider |
|---|---|---|
| Nominal encoding | City (Mumbai, Delhi, Bangalore), Color (Red, Blue, Green), Department (Sales, Engineering, HR) | One-hot encoding or target encoding, depending on cardinality |

**Question 2: How many unique values does this feature have?**

> **Callback to EDA (Module 6):** You checked cardinality in step 3 of the EDA workflow (section 6.5.3). That cardinality number directly drives this decision.

| Cardinality | Category | Encoding strategy |
|---|---|---|
| 2 | Binary | Single binary column (0/1) — no encoding needed beyond mapping |
| 3–15 | Low | One-hot encoding works well |
| 15–50 | Medium | One-hot is feasible but starts adding noise; consider target encoding or grouping rare categories |
| 50+ | High | One-hot is almost always a bad idea; use target encoding, frequency encoding, or hash encoding |

**Question 3: What model are you feeding this into?**

This is the question most beginners forget to ask. The same feature might need different encodings for different models:

- **Linear models** (linear regression, logistic regression) interpret the numeric values literally. Ordinal encoding of nominal data (Mumbai=0, Delhi=1, Bangalore=2) tells the model "Bangalore is twice as far from Mumbai as Delhi is." That's nonsensical. Use one-hot.
- **Tree-based models** (decision trees, random forest, XGBoost) split on thresholds. They don't interpret the _magnitude_ of the numbers, only the _ordering_. If ordinal encoding assigns Mumbai=0, Delhi=1, Bangalore=2, a tree can split at "< 1.5" to separate Bangalore from the others. The exact numbers don't matter — only the split points. So ordinal/label encoding works fine, even for nominal data.
- **Distance-based models** (KNN, SVM, K-Means) compute distances between points. One-hot encoding creates binary dimensions where distance is meaningful. Ordinal encoding of nominal data creates misleading distances.

---

## 7a.2.2 The Encoding Decision Flowchart

```mermaid
flowchart TD
    START["Categorical Feature"] --> Q1{"Does it have\na natural order?"}
    
    Q1 -- "Yes (ordinal)" --> ORD_MODEL{"What model?"}
    ORD_MODEL -- "Tree-based" --> ORD["Ordinal Encoding\n(specify the correct order)"]
    ORD_MODEL -- "Linear / Distance-based" --> ORD_CARD{"Are the levels\nevenly spaced?"}
    ORD_CARD -- "Yes (or close enough)" --> ORD2["Ordinal Encoding"]
    ORD_CARD -- "No / Unclear" --> OHE_ORD["One-Hot Encoding\n(treats each level independently)"]
    
    Q1 -- "No (nominal)" --> CARD{"How many\nunique values?"}
    
    CARD -- "2 (binary)" --> BIN["Binary column (0/1)"]
    CARD -- "3–15 (low)" --> OHE["One-Hot Encoding\n(with drop_first for linear models)"]
    CARD -- "15–50 (medium)" --> MED_MODEL{"What model?"}
    MED_MODEL -- "Tree-based" --> ORD_TREE["Ordinal/Label Encoding\n(trees don't care about order)"]
    MED_MODEL -- "Linear / Distance-based" --> TARGET_MED["Target Encoding\n(or group rare categories + one-hot)"]
    
    CARD -- "50+ (high)" --> TARGET["Target Encoding\n(with regularization)"]

    style BIN fill:#2E7D32,color:#fff
    style OHE fill:#1565C0,color:#fff
    style ORD fill:#E65100,color:#fff
    style ORD2 fill:#E65100,color:#fff
    style OHE_ORD fill:#1565C0,color:#fff
    style ORD_TREE fill:#E65100,color:#fff
    style TARGET fill:#AD1457,color:#fff
    style TARGET_MED fill:#AD1457,color:#fff
```

This flowchart is your starting point, not a rigid rule. The next four sections explain the _reasoning_ behind each branch.

---

# 7a.3 One-Hot Encoding — When and Why

---

## 7a.3.1 What One-Hot Does Well

> **Callback to Data Cleaning (Module 3c), section 3.6.2:** You learned the mechanics — each category becomes a binary column, a row gets 1 in its category's column and 0 in all others. You also learned about `drop_first=True` and the dummy variable trap.

One-hot encoding's strength is its _honesty_: it makes no assumptions about the relationships between categories.

When you one-hot encode `city` = {Mumbai, Delhi, Bangalore}:
- Mumbai gets its own dimension: (1, 0, 0)
- Delhi gets its own dimension: (0, 1, 0)
- Bangalore gets its own dimension: (0, 0, 1)

Every city is _equidistant_ from every other city in the resulting feature space. The model gets to learn the relationship between each city and the target independently, without being told that any city is "more" or "less" than another.

This is exactly what you want for **nominal data + linear or distance-based models**:

```python
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

# Low-cardinality nominal feature — perfect one-hot candidate
df = pd.DataFrame({'city': ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Mumbai']})

# Pandas approach (quick exploration)
pd.get_dummies(df, columns=['city'], drop_first=True)

# Scikit-learn approach (for pipelines — fit on train, transform on both)
ohe = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
ohe.fit(X_train[['city']])
X_train_encoded = ohe.transform(X_train[['city']])
X_test_encoded = ohe.transform(X_test[['city']])
```

**Use one-hot when all three conditions hold:**
1. The feature is nominal (no natural order) — or ordinal but with non-uniform spacing
2. Cardinality is low to moderate (roughly < 15–20 unique values)
3. You have enough training data that the extra columns won't cause overfitting

---

## 7a.3.2 When One-Hot Breaks Down

One-hot encoding has two failure modes, and both are cardinality-driven:

**Failure 1: The Curse of Dimensionality**

A column with 500 unique product categories creates 499 new binary columns (with `drop_first`). Most of these columns are nearly all zeros — highly _sparse_. The problems:

- **Linear models** struggle because each one-hot column has very few 1s to learn from. If "Product_Category_372" has 1 only 8 times in the training set, the coefficient for that column is estimated from 8 data points — unreliable, prone to overfitting.
- **Distance-based models** (KNN, K-Means) treat each dimension equally. With 499 binary columns from one feature and 10 numeric columns from other features, the categorical feature dominates the distance calculation — not because it's more informative, but because it has more dimensions.
- **Memory and speed** — 500 sparse columns × 100,000 rows = 50 million values, most of them zero.

**Failure 2: Rare Categories**

If a category appears only 3 times in the training set, the one-hot column for that category is nearly constant (3 ones and 99,997 zeros). The model either ignores it entirely or overfits to those 3 rows.

**The practical rule:** If `nunique() > ~15` for a nominal feature, one-hot encoding should trigger a pause. Ask: can I group rare categories into "Other"? Should I use target encoding instead? For tree-based models, can I just use label encoding?

```python
# Grouping rare categories before one-hot encoding
# Keep the top-N categories, collapse the rest into "Other"
top_n = 10
top_categories = df['product_type'].value_counts().nlargest(top_n).index
df['product_type_grouped'] = df['product_type'].where(
    df['product_type'].isin(top_categories), 'Other'
)

# Now one-hot encode the grouped column (11 columns instead of 500)
pd.get_dummies(df, columns=['product_type_grouped'], drop_first=True)
```

> **Think About It:** You're building a logistic regression model. Your dataset has a `country` feature with 195 unique values. One-hot encoding would add 194 columns. Target encoding would add 1 column. The training set has 5,000 rows. Which approach is more likely to overfit, and why? One-hot — 194 columns learned from 5,000 rows means roughly 25 rows per country on average. Many countries will have fewer than 10 rows, leading to unreliable coefficient estimates. Target encoding compresses the information into one column with much better signal-to-noise ratio.

---

## 7a.3.3 The drop_first Decision

> **Callback to Data Cleaning (Module 3c), section 3.6.2:** You learned that `drop_first=True` avoids the dummy variable trap — one column is redundant because it's fully determined by the others.

But here's the nuance: **not all models need `drop_first`.**

| Model | Need `drop_first`? | Why |
|---|---|---|
| **Linear regression** | Yes | Without it, the design matrix is rank-deficient (perfect multicollinearity). The model literally can't find unique coefficients. |
| **Logistic regression** | Yes (usually) | Same linear algebra issue. Regularized logistic regression (L1/L2) can handle it, but `drop_first` is still cleaner. |
| **Tree-based models** | No | Trees don't use linear algebra. They split on individual columns. Keeping all columns gives the tree an extra explicit category to split on. |
| **KNN / K-Means** | Either | No multicollinearity issue, but the extra column adds a redundant dimension to the distance calculation. Minor impact. |
| **Neural networks** | No (usually) | The redundancy is absorbed by the network's capacity. Keeping all columns is fine and sometimes marginally better. |

**Practical default:** Use `drop_first=True` for linear models. Leave all columns for tree-based models and neural networks.

---

# 7a.4 Ordinal Encoding — When and Why

---

## 7a.4.1 What Ordinal Encoding Assumes

> **Callback to Data Cleaning (Module 3c), section 3.6.3:** You learned the mechanics — `OrdinalEncoder` assigns integers with a specified order: Low=0, Medium=1, High=2. The key difference from label encoding is that _you_ control the order instead of letting alphabetical sorting decide.

Ordinal encoding works when you can truthfully say: **"This category is 'more' or 'less' than that category, and a linear or distance-based model can learn from that ordering."**

The critical assumption is not just that an order _exists_ — it's that the order is _meaningful to the model_.

Consider education levels: High School=0, Bachelor's=1, Master's=2, PhD=3.

- For **tree-based models**, this works perfectly. A tree can split at "education ≥ 2" to separate Master's/PhD from the rest. It doesn't care whether the gap between High School and Bachelor's is the same as between Master's and PhD — it only uses the ordering to define split points.

- For **linear regression**, the model treats the values as literal numbers. A coefficient of β=5000 on education means: each step up in education adds ₹5,000 to the predicted salary. That implies the salary jump from High School→Bachelor's is the same as Bachelor's→Master's is the same as Master's→PhD. Is that true? Probably not — the PhD premium in most fields is much larger than the Bachelor's premium. But it might be close enough to be useful.

- For **distance-based models** (KNN), ordinal encoding means the distance between High School (0) and PhD (3) is 3 units, while the distance between Master's (2) and PhD (3) is 1 unit. If those distances don't reflect real-world similarity, the encoding misleads the model.

---

## 7a.4.2 The Tree Model Shortcut

Here's a fact that surprises many beginners: **for tree-based models, you can ordinal/label encode _even nominal_ data — and it works fine.**

Why? Because tree-based models (Decision Trees, Random Forest, Gradient Boosting, XGBoost, LightGBM) only need to _split_ on a threshold. They don't interpret magnitude or distance.

If you encode `city` as Mumbai=0, Delhi=1, Bangalore=2:
- A tree can split at "< 0.5" → Mumbai vs {Delhi, Bangalore}
- A tree can split at "< 1.5" → {Mumbai, Delhi} vs Bangalore
- A tree can even learn non-contiguous groups by nesting splits

The tree doesn't think "Bangalore is 2× Mumbai." It just uses the numbers as split boundaries. This works with any arbitrary ordering.

```python
from sklearn.preprocessing import OrdinalEncoder

# For tree-based models, even nominal features can be ordinal-encoded
oe = OrdinalEncoder()
X_train[['city']] = oe.fit_transform(X_train[['city']])
X_test[['city']] = oe.transform(X_test[['city']])

# Train a tree model — it handles the arbitrary ordering fine
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
```

**Why do this instead of one-hot?** Because it keeps the feature in one column. For a feature with 200 categories, that's 1 column vs 199 columns. Tree models often perform _better_ with the compact representation because:
1. The tree can discover any grouping it needs through successive splits
2. Fewer columns means fewer opportunities for the tree to overfit on rare one-hot indicators
3. Training is faster with fewer dimensions

> **Important caveat:** This shortcut is _only_ for tree-based models. If you ordinal-encode a nominal feature and feed it into linear regression or KNN, the model interprets the arbitrary numbers literally, and you get garbage.

---

## 7a.4.3 When Ordinal Encoding Is Dangerous

Ordinal encoding is dangerous when:

1. **The feature is nominal but the model is linear or distance-based.** The model treats Mumbai=0, Delhi=1, Bangalore=2 as if Bangalore is "twice" Mumbai. This introduces a fake linear relationship.

2. **The spacing between ordinal levels is wildly non-uniform.** If Satisfaction levels are Terrible=0, Bad=1, Neutral=2, Good=3, Excellent=4, a linear model assumes each step is equally sized. But in practice, the jump from "Terrible" to "Bad" might be trivial while the jump from "Good" to "Excellent" could represent a massive behavioral difference (e.g., only "Excellent" customers refer friends). If the model treats these jumps as equal, it misses the non-linearity.

   **Fix:** For linear models with non-uniformly spaced ordinals, consider one-hot encoding (treats each level independently) or manual numeric mapping based on domain knowledge (e.g., Terrible=1, Bad=2, Neutral=3, Good=5, Excellent=10).

---

# 7a.5 Target Encoding — The Power Tool

---

## 7a.5.1 The Idea

Target encoding replaces each category with a number derived from the _target variable_ — typically the mean of the target for rows in that category.

```
Original:
  city       | target (churn)
  Mumbai     | 1
  Mumbai     | 0
  Mumbai     | 1
  Delhi      | 0
  Delhi      | 0
  Bangalore  | 1
  Bangalore  | 1
  Bangalore  | 1

Target encoded:
  city_encoded | target (churn)
  0.667        | 1          ← Mumbai's mean churn = 2/3
  0.667        | 0
  0.667        | 1
  0.000        | 0          ← Delhi's mean churn = 0/2
  0.000        | 0
  1.000        | 1          ← Bangalore's mean churn = 3/3
  1.000        | 1
  1.000        | 1
```

Each city is replaced by its average churn rate. Mumbai → 0.667, Delhi → 0.000, Bangalore → 1.000.

For regression targets, the same idea applies: replace each category with the mean of the target for that category (e.g., mean house price per neighborhood).

---

## 7a.5.2 Why It Works

Target encoding solves two problems that one-hot encoding can't:

**1. High cardinality.** A feature with 10,000 categories stays as 1 column — not 10,000 columns. This makes it compatible with any model, any dataset size.

**2. Information density.** The encoded value directly captures the relationship between the category and the target. A neighborhood with mean house price ₹2.5 crore gets a higher encoded value than one with ₹45 lakh. The model gets a _direct signal_ about predictive power, not 10,000 binary indicators it has to figure out on its own.

This is why target encoding often _outperforms_ one-hot encoding for high-cardinality features — it compresses the categorical information into a single, highly informative numeric value.

---

## 7a.5.3 Why It's Dangerous — Overfitting and Leakage

Target encoding has a trap that makes it one of the most misused techniques in data science.

**The problem:** You're using the target variable to create a feature. This creates a _circular dependency_ — the feature was derived from the very thing you're trying to predict. If done naively, this leads to:

**Overfitting on rare categories.** If a category appears only twice in the training set, and both rows happen to have `target=1`, the encoded value is 1.0. The model sees this as a perfect predictor — but it's based on 2 data points. It's noise, not signal.

```
# Danger: a category with 2 rows
city = "Jamnagar"  → appears 2 times, both churned → encoded as 1.0
# Model thinks: "Jamnagar customers ALWAYS churn" — based on n=2
# In reality: Jamnagar has a 40% churn rate
```

**Target leakage.** If you compute the target mean for a row's category _using that row's own target_, you're leaking the answer into the feature. The model gets to partially peek at the label during training.

---

## 7a.5.4 Regularized Target Encoding

The fix is **regularization** — blending the category-specific mean with the global mean, weighted by how many samples the category has:

```
encoded_value = (n × category_mean + m × global_mean) / (n + m)
```

Where:
- `n` = number of rows in this category
- `category_mean` = mean target for this category
- `global_mean` = mean target across _all_ training data
- `m` = smoothing parameter (typically 10–100, tuned by cross-validation)

**How it works:**

- If a category has many rows (n >> m), the encoded value is dominated by `category_mean` — the data speaks for itself.
- If a category has few rows (n << m), the encoded value is pulled toward `global_mean` — we don't trust a small sample.

```python
# Regularized target encoding — manual implementation
def target_encode(train, test, col, target, m=20):
    """
    Target encode a column with smoothing.
    Fit on train, transform both train and test.
    """
    global_mean = train[target].mean()
    
    # Category-level stats from training data only
    stats = train.groupby(col)[target].agg(['mean', 'count'])
    
    # Smoothed encoding
    stats['encoded'] = (
        (stats['count'] * stats['mean'] + m * global_mean)
        / (stats['count'] + m)
    )
    
    # Map to train and test
    train_encoded = train[col].map(stats['encoded'])
    test_encoded = test[col].map(stats['encoded'])
    
    # Unknown categories in test → use global mean
    test_encoded = test_encoded.fillna(global_mean)
    
    return train_encoded, test_encoded
```

**Using scikit-learn (0.24+):**

```python
from sklearn.preprocessing import TargetEncoder

te = TargetEncoder(smooth='auto')  # automatic smoothing
te.fit(X_train[['city']], y_train)
X_train['city_encoded'] = te.transform(X_train[['city']])
X_test['city_encoded'] = te.transform(X_test[['city']])
```

Scikit-learn's `TargetEncoder` handles smoothing, cross-fitting (to reduce leakage within the training set), and unknown categories automatically.

**The cross-fitting trick:** To further reduce leakage, compute the encoding for each training fold using only the _other_ folds — never using a row's own target to compute its encoding. This is what scikit-learn's `TargetEncoder` does internally with its `cv` parameter.

---

## 7a.5.5 When to Use Target Encoding

| Situation | Use target encoding? |
|---|---|
| High-cardinality nominal feature (50+ categories) | **Yes** — this is its primary use case |
| Medium-cardinality (15–50) with a linear model | **Consider it** — often beats one-hot because it's more compact |
| Low-cardinality (< 15) | **Usually no** — one-hot works fine and doesn't risk leakage |
| Tree-based model with high cardinality | **Yes** — though ordinal encoding is also fine for trees |
| Very small dataset (< 1,000 rows) | **Careful** — smoothing parameter needs to be large; categories may have too few samples for reliable means |
| Feature is ordinal | **Usually no** — ordinal encoding is simpler and doesn't risk leakage |

> **Interview Insight:** "When would you use target encoding over one-hot?" → "When the categorical feature has high cardinality — say, 100+ unique values. One-hot would create 100 sparse columns, most nearly empty, leading to overfitting in linear models and slow training everywhere. Target encoding compresses it to one informative column. But I'd always regularize it with smoothing and cross-fitting to prevent target leakage, and I'd never use it on a test set without fitting it exclusively on training data."

---

# 7a.6 Encoding × Model — The Compatibility Matrix

---

## 7a.6.1 Why Models Care About Encoding

Different model families interpret numeric inputs differently, and that interpretation determines which encodings work:

**Linear models** (Linear Regression, Logistic Regression, SVM with linear kernel): These models learn a _weight_ for each input feature and compute a weighted sum. If you ordinal-encode a nominal feature (Red=0, Green=1, Blue=2), the model learns one weight for this column and multiplies it by the category's number. The result: the model is forced to assume a linear relationship between the category numbers and the target. For nominal data, this linear assumption is nonsensical.

**Tree-based models** (Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost): These models split data into groups using threshold comparisons. They ask questions like "Is feature_X < 1.5?" and route data left or right. They don't interpret magnitude — only ordering. So any numeric encoding that preserves the ability to separate categories via splits will work, even if the numbers are arbitrary.

**Distance-based models** (KNN, K-Means, SVM with RBF kernel): These models compute distances between data points. The encoding directly affects which points are "close" and which are "far." One-hot encoding gives equal distance between all categories (which is fair for nominal data). Ordinal encoding creates unequal distances that may not reflect real similarity.

**Neural networks**: With enough capacity and data, neural networks can learn to disentangle almost any encoding. In practice, they work well with one-hot for low cardinality, and _embeddings_ (learned dense representations) for high cardinality. Embeddings are beyond this module's scope but worth knowing about.

---

## 7a.6.2 The Full Compatibility Table

| Encoding | Linear Models | Tree-Based Models | Distance-Based Models (KNN, K-Means) | Neural Networks |
|---|---|---|---|---|
| **One-Hot** | ✅ Ideal for nominal, low-cardinality | ✅ Works, but less efficient than ordinal | ✅ Fair distances between categories | ✅ Works; embeddings often better for high-card |
| **Ordinal (true ordinal data)** | ✅ Good if spacing is roughly uniform | ✅ Excellent | ⚠️ Assumes distance between levels is meaningful | ✅ Works |
| **Ordinal (nominal data)** | ❌ Implies false linear relationship | ✅ Trees ignore the ordering | ❌ Creates misleading distances | ⚠️ Can work with enough data, but not ideal |
| **Target Encoding** | ✅ Excellent for high-cardinality | ✅ Excellent | ✅ Meaningful distances (based on target) | ✅ Works |
| **Label Encoding** | ❌ Same as ordinal-for-nominal — false ordering | ✅ Same as ordinal for trees | ❌ Same problem as ordinal-for-nominal | ⚠️ Same as ordinal |

The ✅/❌/⚠️ are not absolute rules — they're "this usually works well / badly / with caveats." There are edge cases where a "wrong" encoding works anyway (a linear model on ordinal-encoded nominal data might still get decent accuracy if the arbitrary ordering happens to correlate with the target). But the table gives you sound defaults.

---

## 7a.6.3 The Practical Defaults

When in doubt, use these defaults:

**For linear models (logistic regression, linear regression, SVM):**
- Low-cardinality nominal → **One-hot** with `drop_first=True`
- Ordinal → **Ordinal encoding** with correct order
- High-cardinality nominal → **Target encoding** with regularization

**For tree-based models (Random Forest, XGBoost, LightGBM):**
- Any categorical → **Ordinal/label encoding** is usually sufficient
- High-cardinality → **Target encoding** can give a small performance boost, but ordinal is fine
- CatBoost handles categoricals natively — you can pass them as-is

**For distance-based models (KNN, K-Means):**
- Nominal → **One-hot** (keeps all categories equidistant)
- Ordinal → **Ordinal encoding** if spacing is reasonable
- High-cardinality → **Target encoding** (compresses dimensions while maintaining meaningful distances)

> **Think About It:** You're building an XGBoost model to predict loan default. You have a `employer_name` column with 2,000 unique employers. What encoding do you use? Target encoding (mean default rate per employer, with smoothing) or ordinal encoding would both work. One-hot encoding would create 2,000 columns — wasteful for a tree model that would need hundreds of splits to use them all. Target encoding is likely the best choice because it captures the predictive relationship between employer and default rate in one column.

---

# 7a.7 The Scaling Decision — Normalization vs Standardization

---

## 7a.7.1 Recap: What Each Does (One Paragraph, Not a Tutorial)

> **Callback to Data Cleaning (Module 3c), sections 3.7.2–3.7.4:** You learned the formulas, the code, and the basic "when to use" guidance. This section upgrades that guidance from "normalization for neural nets, standardization for linear models" to a more nuanced decision framework.

**Normalization (Min-Max)** squeezes values into [0, 1] using `(x − min) / (max − min)`. The smallest value becomes 0, the largest becomes 1. **Standardization (Z-score)** centers values to mean=0, std=1 using `(x − mean) / std`. There's no bounded range — values can be any real number. Both ensure features are on comparable scales so no single feature dominates distance or gradient calculations.

---

## 7a.7.2 The Decision Framework

The choice between normalization and standardization depends on three factors:

**Factor 1: The model**

| Model | Preferred scaling | Why |
|---|---|---|
| **Neural networks** | Normalization [0, 1] or [−1, 1] | Activation functions (sigmoid, tanh) have their sensitive region near 0. Inputs in [0, 1] or [−1, 1] stay in this region, enabling stable gradients. Large inputs push activations into the flat tails where gradients vanish. |
| **Linear regression / Logistic regression** | Standardization | Gradient descent converges faster when features are centered at 0 with unit variance. The loss surface becomes more spherical (less elongated), so the optimizer takes more direct paths to the minimum. |
| **SVM** | Standardization | SVMs maximize margin in feature space. If features have different scales, the margin is dominated by the large-scale feature. Standardization equalizes contributions. |
| **KNN / K-Means** | Either works | Both put features on comparable scales. Standardization is slightly more robust to outliers. |
| **PCA** | Standardization | PCA finds directions of maximum variance. Without standardization, the feature with the largest raw variance dominates the first principal component — even if it's only large because of units (meters vs millimeters). |
| **Tree-based models** | Neither | Trees split on thresholds. Scaling doesn't change the thresholds, so it doesn't affect the model. Don't waste time scaling for trees. |

**Factor 2: The distribution shape**

| Distribution | Preferred scaling | Why |
|---|---|---|
| Roughly normal (bell-shaped) | Standardization | The feature is already well-described by mean and std. Centering at 0 with unit variance is natural. |
| Uniform or unknown | Either works | Standardization is a safer default. |
| Heavily skewed (long tail) | Consider log transform _first_, then standardize | Neither scaler "fixes" skewness. Normalization compresses most values near 0 (dominated by the tail). Standardization is less affected but still imperfect. A log transform first, then standardization, often works best. |
| Bounded (e.g., percentages 0–100, pixel values 0–255) | Normalization | The data has natural bounds — mapping to [0, 1] preserves this structure. |

**Factor 3: The presence of outliers**

This factor is important enough to get its own section.

---

## 7a.7.3 Which Models Need Scaling

This is worth stating as a clean yes/no list, because it's a common interview question:

**Needs scaling:**
- Linear Regression ✅
- Logistic Regression ✅
- SVM ✅ (especially with RBF kernel)
- KNN ✅
- K-Means ✅
- PCA ✅
- Neural Networks ✅
- Gradient Descent–based anything ✅

**Does NOT need scaling:**
- Decision Trees ❌
- Random Forest ❌
- XGBoost / LightGBM / CatBoost ❌
- Naive Bayes ❌

The rule of thumb: **if the model uses distances, dot products, or gradients, scale.** If it uses threshold comparisons (splits), don't bother.

> **Common mistake:** Scaling features before feeding them into a Random Forest. It won't hurt (the model ignores the scaling), but it wastes time and adds unnecessary complexity to your pipeline. Don't scale for trees.

---

## 7a.7.4 Outliers Change the Decision

> **Callback to EDA (Module 6), section 6.7:** You detected outliers during EDA using IQR and Z-score methods. Those outlier findings now directly influence your scaling choice.

Outliers affect the two scalers differently:

**Normalization is fragile.** Min-max scaling is defined by the extreme values. One salary of ₹5 crore in a dataset where everyone else earns ₹3–10 lakh? The ₹5 crore becomes 1.0, and every other salary gets squished into the range 0.0–0.02. The scaler worked perfectly according to its formula — and produced completely useless scaled values.

```
Salaries: [3L, 4L, 5L, 6L, 8L, 10L, 50000L]

Min-Max:  [0.000, 0.002, 0.004, 0.006, 0.010, 0.014, 1.000]
              ↑ everything is squished near 0           ↑ outlier

Standard: [-0.58, -0.55, -0.52, -0.49, -0.44, -0.38,  2.96]
              ↑ reasonable spread                       ↑ outlier is flagged as extreme
```

**Standardization is more robust (but not immune).** The mean and std are less sensitive to a single extreme value than the min and max. The outlier gets a large Z-score (2.96 in the example above), but it doesn't compress all other values into a narrow band.

**The decision:**

| Outlier situation | Scaling choice |
|---|---|
| No significant outliers | Either works. Default to standardization for most ML models. |
| Moderate outliers (a few extreme values) | Standardization. The mean/std absorb the impact better than min/max. |
| Extreme outliers that distort the distribution | Handle outliers _first_ (cap, remove, or log transform), _then_ scale. Neither scaler works well on extremely outlier-contaminated data. |
| Data has natural bounds (0–100%, 0–255 pixels) and no outliers | Normalization. The bounds are meaningful. |

> **Think About It:** You're training a KNN model to predict house prices. The `lot_area` feature has values ranging from 1,300 to 215,000 sq ft, with 5 properties above 100,000 (likely farmland misclassified as residential). If you normalize, those 5 outliers compress 99% of properties into the 0.0–0.5 range. If you standardize, the 5 outliers get high Z-scores but the rest of the data stays usable. But the _best_ approach is to investigate the 5 outliers during EDA (Module 6), decide whether to cap or remove them, and _then_ standardize.

---

# 7a.8 The Leakage Trap — Encoding and Scaling Edition

---

## 7a.8.1 Why Encoding and Scaling Leak

> **Callback to Data Cleaning (Module 3c), sections 3.3.3 and 3.7.4:** You learned the general rule — fit on training data, transform both train and test. Never fit on the full dataset.

That rule still holds, but encoding and scaling introduce _specific_ leakage risks that go beyond the general principle:

**Encoding leakage — target encoding:** If you compute the target mean per category using the full dataset (including test data), the encoded values in your training set contain information from the test set. Even worse, if you compute the target mean for a training row's category using _that same row_, the feature contains a circular reference to the label.

**Encoding leakage — one-hot encoding:** If a category exists only in the test set (never seen during training), the model has no coefficient/split for that category. Fitting the encoder on the full dataset hides this problem during development but it surfaces in production when genuinely new categories appear.

**Scaling leakage:** If you compute the mean and std (for standardization) or the min and max (for normalization) using the full dataset, the scaler "knows" about the test set's distribution. The impact is typically smaller than encoding leakage, but it's still real — and in small datasets or high-stakes applications, it matters.

---

## 7a.8.2 The Correct Pipeline Order

```
1. Split data into train / test (or train / validation / test)
2. Fit encoders on X_train (and y_train for target encoding) only
3. Transform X_train and X_test with the fitted encoders
4. Fit scalers on X_train only
5. Transform X_train and X_test with the fitted scalers
6. Train model on X_train
7. Evaluate on X_test
```

In code:

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

# 1. Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2–3. Encode (fit on train, transform both)
ohe = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
X_train_cat = ohe.fit_transform(X_train[['embarked', 'sex']])
X_test_cat = ohe.transform(X_test[['embarked', 'sex']])

te = TargetEncoder(smooth='auto')
X_train_te = te.fit_transform(X_train[['city']], y_train)
X_test_te = te.transform(X_test[['city']])

# 4–5. Scale (fit on train, transform both)
scaler = StandardScaler()
X_train_num = scaler.fit_transform(X_train[['age', 'fare']])
X_test_num = scaler.transform(X_test[['age', 'fare']])

# 6. Concatenate and train
import numpy as np
X_train_final = np.hstack([X_train_cat, X_train_te, X_train_num])
X_test_final = np.hstack([X_test_cat, X_test_te, X_test_num])
```

> **Forward reference:** Module 8 (Preprocessing Pipeline) will show you how to automate all of this using scikit-learn's `Pipeline` and `ColumnTransformer`, so you _can't_ accidentally leak. For now, the manual process helps you understand what the pipeline does under the hood.

---

## 7a.8.3 Handling Unknown Categories at Inference

In production, your model will encounter categories it never saw during training. A new city, a new product type, a new employer. How you handle this depends on the encoding:

**One-hot encoding:** Use `handle_unknown='ignore'` in scikit-learn's `OneHotEncoder`. Unknown categories get all zeros (treated as "none of the known categories"). This is reasonable — the model makes a prediction based on the other features, without any signal from the unknown category.

```python
ohe = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
# A new city in test data → all one-hot columns are 0
```

**Ordinal encoding:** Use `handle_unknown='use_encoded_value'` with an `unknown_value` parameter (e.g., -1). The model sees −1 and handles it based on its training — for tree models, it routes the unknown to whichever side of the split is closest.

```python
oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
```

**Target encoding:** Unknown categories map to the global mean of the target variable. This is a safe default — you're saying "I don't know anything about this category, so I'll assume it's average."

```python
te = TargetEncoder(smooth='auto')
# Unknown categories → encoded as global target mean
```

---

# 7a.9 Full Worked Example — Encoding and Scaling the Titanic

---

> **Callback to EDA (Module 6), section 6.13:** You ran a full EDA on the Titanic dataset. The findings from that EDA now drive every encoding and scaling decision here.

## 7a.9.1 Step 1 — Audit Features from EDA

From the EDA report (section 6.13.10), here's what we know about each feature:

| Feature | Type | Cardinality | EDA Finding | Decision needed |
|---|---|---|---|---|
| `sex` | Nominal (binary) | 2 | Strongest predictor (74% female survival vs 19% male) | Encoding |
| `pclass` | Ordinal | 3 | Strong predictor. Correlated with fare (r = −0.55) | Encoding |
| `embarked` | Nominal | 3 | Weak predictor. 2 missing values (fill with mode) | Encoding |
| `age` | Continuous | — | Right-skewed. 20% missing (imputed with median by class/sex) | Scaling |
| `fare` | Continuous | — | Heavily right-skewed (max £512, median £14). Outliers at top end | Scaling |
| `sibsp` | Discrete | 7 | Already numeric | Scaling (maybe) |
| `parch` | Discrete | 7 | Already numeric | Scaling (maybe) |
| `deck` | Nominal | 7 (+ 77% missing) | Too sparse — drop | Drop |
| `class`, `who`, `adult_male`, `alive`, `alone`, `embark_town` | Various | — | Redundant with other features | Drop |

---

## 7a.9.2 Step 2 — Encoding Decisions

**`sex` (binary, nominal):** Map to 0/1. No fancy encoding needed.
```python
df['sex_binary'] = (df['sex'] == 'female').astype(int)  # female=1, male=0
```

**`pclass` (ordinal, 3 levels):** This is ordinal — 1st > 2nd > 3rd (in terms of privilege, fare, survival rate). The levels are reasonably evenly spaced in terms of the survival pattern.

- *For a tree model:* Keep as-is (already numeric 1/2/3). Trees handle it natively.
- *For a linear model:* Use as-is (ordinal with roughly uniform spacing) _or_ one-hot encode if you want each class to have an independent effect.

```python
# Option A: Keep as ordinal (simple, works for most models)
# pclass is already 1, 2, 3 — ordinal encoding is built in

# Option B: One-hot encode (lets each class have an independent coefficient)
pclass_encoded = pd.get_dummies(df['pclass'], prefix='pclass', drop_first=True)
```

**`embarked` (nominal, 3 levels):** Three ports — S, C, Q. No ordering. Low cardinality. → **One-hot encode.**

```python
embarked_encoded = pd.get_dummies(df['embarked'], prefix='embarked', drop_first=True)
```

---

## 7a.9.3 Step 3 — Scaling Decisions

**`fare` (heavily right-skewed, outliers):**

From EDA: max is £512, median is £14, mean is £32. Severe right skew.

Decision: **Log-transform first** to reduce skew, **then standardize**.

```python
import numpy as np

# Log transform (use log1p to handle fare=0)
df['fare_log'] = np.log1p(df['fare'])

# Then standardize (after train/test split — fit on train only)
```

> **Callback to EDA (Module 6):** The EDA distribution analysis (section 6.13.4) showed fare's skewness and suggested log transform. That EDA finding is now an actionable preprocessing step.

**`age` (mildly right-skewed, no extreme outliers after imputation):**

Decision: **Standardize.** The distribution is reasonably well-behaved after imputation. No log transform needed.

**`sibsp` and `parch` (discrete, small range 0–8):**

Decision: **Standardize if using a linear/distance-based model.** Leave raw if using trees. These are already numeric with small ranges, so scaling has a minor effect — but it's good practice for models that need it.

---

## 7a.9.4 Step 4 — Implementing It All

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import seaborn as sns

# ━━━ Load and prepare ━━━
df = sns.load_dataset('titanic')

# Drop redundant and too-sparse columns
df = df.drop(columns=['class', 'who', 'adult_male', 'alive', 'alone',
                       'embark_town', 'deck'])

# Impute missing values
# Age: median by pclass and sex (informed by EDA)
df['age'] = df.groupby(['pclass', 'sex'])['age'].transform(
    lambda x: x.fillna(x.median())
)

# Embarked: fill 2 missing with mode
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

# ━━━ Encode ━━━
# sex → binary
df['sex_binary'] = (df['sex'] == 'female').astype(int)

# Log-transform fare before scaling
df['fare_log'] = np.log1p(df['fare'])

# Define features
target = 'survived'
features_numeric = ['age', 'fare_log', 'sibsp', 'parch']
features_to_encode = ['embarked']
features_passthrough = ['pclass', 'sex_binary']

# ━━━ Split FIRST ━━━
X = df[features_numeric + features_to_encode + features_passthrough]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ━━━ One-hot encode embarked (fit on train, transform both) ━━━
ohe = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
train_embarked = ohe.fit_transform(X_train[['embarked']])
test_embarked = ohe.transform(X_test[['embarked']])

embarked_cols = ohe.get_feature_names_out(['embarked'])

# ━━━ Scale numeric features (fit on train, transform both) ━━━
scaler = StandardScaler()
train_numeric = scaler.fit_transform(X_train[features_numeric])
test_numeric = scaler.transform(X_test[features_numeric])

# ━━━ Combine everything ━━━
X_train_final = np.hstack([
    train_numeric,
    train_embarked,
    X_train[features_passthrough].values
])

X_test_final = np.hstack([
    test_numeric,
    test_embarked,
    X_test[features_passthrough].values
])

# ━━━ Train and evaluate ━━━
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_final, y_train)

train_acc = accuracy_score(y_train, model.predict(X_train_final))
test_acc = accuracy_score(y_test, model.predict(X_test_final))
print(f"Train accuracy: {train_acc:.3f}")
print(f"Test accuracy:  {test_acc:.3f}")
```

```
Train accuracy: 0.803
Test accuracy:  0.793
```

**Why this pipeline is correct:**
1. ✅ Split before any encoding or scaling
2. ✅ Imputation statistics (median) computed per group from the full dataset (acceptable for EDA-stage; for production, compute from training data only)
3. ✅ One-hot encoder fit on training data only, with `handle_unknown='ignore'`
4. ✅ Scaler fit on training data only
5. ✅ Log transform applied _before_ scaling (transform the distribution, then standardize)
6. ✅ Ordinal features (`pclass`) passed through as-is — they're already numeric with meaningful ordering
7. ✅ Binary feature (`sex_binary`) passed through — no scaling needed for binary 0/1

> **Note:** This pipeline is intentionally manual so you can see each step. Module 8 will show how to wrap all of this into a scikit-learn `Pipeline` + `ColumnTransformer` that's reproducible, serializable, and impossible to accidentally leak.

---

# 7a.10 Common Mistakes

---

| Mistake | Why It Hurts | The Fix |
|---|---|---|
| One-hot encoding a high-cardinality feature (500+ categories) | Creates hundreds of sparse columns. Linear models overfit. Distance models are overwhelmed. Memory explodes. | Use target encoding (with regularization) or group rare categories into "Other" before one-hot encoding. |
| Ordinal encoding nominal data for a linear model | The model treats arbitrary numbers as meaningful magnitudes (Delhi = 2 × Mumbai). Introduces fake linear relationships. | Use one-hot encoding for nominal data with linear/distance-based models. Ordinal encoding of nominal data is fine _only_ for tree-based models. |
| Using target encoding without regularization | Rare categories get extreme encoded values based on tiny samples. The model memorizes noise. | Always smooth/regularize (blend category mean with global mean, weighted by sample size). Use scikit-learn's `TargetEncoder` with `smooth='auto'`. |
| Scaling features for a tree-based model | Wastes time and adds pipeline complexity with zero benefit. Trees split on thresholds — scaling doesn't change thresholds. | Don't scale for trees. Only scale for linear models, SVMs, KNN, neural networks, and PCA. |
| Using normalization when data has extreme outliers | One outlier compresses all other values into a tiny range. A salary of ₹5 crore makes every other salary appear ≈ 0.0. | Use standardization (more robust to outliers) or handle outliers first (cap, log-transform) and then normalize. |
| Fitting encoder/scaler on the full dataset before splitting | Data leakage — test set statistics bleed into training. Model evaluation is falsely optimistic. | Always: split → fit on train → transform both. This is the cardinal rule and it applies to encoders, scalers, and imputers equally. |
| Forgetting `drop_first=True` in one-hot encoding for linear models | Perfect multicollinearity — the design matrix becomes rank-deficient. Linear regression can't find unique coefficients. Regularized models handle it but waste capacity. | Use `drop_first=True` (or `drop='first'` in scikit-learn) for linear models. Not needed for tree models. |
| Applying the same encoding strategy to every feature | A nominal column with 5 categories and an ordinal column with 3 levels need different encodings. A high-cardinality column and a low-cardinality column need different strategies. | Analyze each feature individually. The three questions (ordered? cardinality? model?) determine the encoding for _each_ feature. |

---

# 7a.11 Practice & Projects

---

## Tiny Practice — Encoding & Scaling Instincts

For each scenario, name the encoding or scaling you'd use and why:

1. Feature: `color` (Red, Blue, Green, Yellow). Model: logistic regression.
2. Feature: `product_id` (12,000 unique values). Model: XGBoost.
3. Feature: `satisfaction` (Very Unsatisfied, Unsatisfied, Neutral, Satisfied, Very Satisfied). Model: linear regression.
4. Feature: `income` (heavily right-skewed, range ₹1L–₹2Cr). Model: KNN.
5. Feature: `temperature` (normally distributed, range 10°C–45°C). Model: SVM.
6. Feature: `country` (190 unique values). Model: logistic regression.

> **Answers:** 1. One-hot encoding — nominal, low cardinality, linear model. 2. Ordinal/label encoding (trees don't care about arbitrary ordering) or target encoding for a small performance boost. One-hot would create 12,000 columns — terrible. 3. Ordinal encoding — it's genuinely ordinal with 5 roughly evenly spaced levels. 4. Log-transform first to reduce skew, then standardize — KNN is distance-based, so scaling is critical, and outliers would crush normalization. 5. Standardize — SVM needs scaling, and the distribution is well-suited to standardization (symmetric, no extreme outliers). 6. Target encoding with regularization — 190 categories is too many for one-hot with a linear model (would add 189 sparse columns), but target encoding compresses it to one informative column.

---

## Level 1 — Encoding Decisions (10 problems)

1. One-hot encode a `department` column (5 unique values) with `drop_first=True`. Show the resulting columns.
2. One-hot encode the same column without `drop_first`. Show why the columns sum to 1 in every row (the dummy variable trap).
3. Ordinal encode an `education` column with levels: High School, Associate, Bachelor's, Master's, PhD. Verify the mapping.
4. Label encode a `city` column. Explain why the resulting numbers are misleading for a linear model.
5. For the same `city` column: ordinal encode for a Random Forest model and show that it still works (test accuracy doesn't degrade vs one-hot).
6. Create a feature with 100 unique categories. One-hot encode it and report the number of resulting columns. Then ordinal encode and compare column count.
7. Group a high-cardinality feature into "top 10 + Other" and one-hot encode the grouped version.
8. Encode a binary feature (yes/no) as 0/1 without using any encoder (just a simple map).
9. Demonstrate that encoding order matters: encode _before_ train/test split vs _after_ split. Compare test metrics.
10. Apply different encodings to different columns of the same DataFrame (one-hot for `color`, ordinal for `size`).

## Level 2 — Target Encoding (5 problems)

11. Implement target encoding _without_ regularization on a high-cardinality feature. Show the encoded values for rare categories (< 5 samples). Note the extreme values.
12. Implement regularized target encoding with smoothing parameter m=20. Compare the encoded values for rare categories to problem 11.
13. Use scikit-learn's `TargetEncoder` and compare its output to your manual implementation.
14. Demonstrate target encoding leakage: compute target-encoded values using the full dataset, then compute them using only the training set. Compare model accuracy on the test set.
15. Target encode a feature for a regression target (e.g., mean house price per neighborhood). Verify the encoding makes intuitive sense.

## Level 3 — Scaling Decisions (5 problems)

16. Standardize a feature and verify that the result has mean ≈ 0 and std ≈ 1.
17. Normalize a feature and verify the result is in [0, 1].
18. Add an extreme outlier to a feature. Compare the effect on normalization vs standardization (plot the distributions side by side).
19. Log-transform a right-skewed feature, then standardize. Compare the distribution before and after.
20. Train a KNN model twice: once with raw (unscaled) features and once with standardized features. Compare accuracy and explain the difference.

## Level 4 — Integration (5 problems)

21. Build a complete encoding + scaling pipeline for a dataset with mixed types: 2 nominal columns, 1 ordinal column, and 3 numeric columns. Use appropriate encoding for each.
22. Train a logistic regression model using the pipeline from problem 21. Report accuracy.
23. Train the same model with "wrong" encoding choices (one-hot for 500-category column, ordinal for nominal data with linear model). Compare accuracy to the correct version.
24. Handle unknown categories: train an encoder on a dataset, then transform a test set that contains a new category never seen in training. Verify it doesn't crash.
25. Create a comparison table: for the same dataset, show accuracy of Logistic Regression, Random Forest, and KNN with different encoding strategies (one-hot, ordinal, target). Identify which encoding works best for which model.

---

## Portfolio Project — Encoding & Scaling Audit

Take your EDA notebook from Module 6 (or use the House Prices Kaggle dataset) and add a feature engineering layer:

1. For every categorical feature: state the encoding choice and justify it based on cardinality, ordinality, and the model you'll train.
2. For every numeric feature: state the scaling choice and justify it based on distribution shape, outliers, and the model.
3. Implement the encoding and scaling correctly (split first, fit on train, transform both).
4. Train a model and report accuracy. Then deliberately use "wrong" choices (one-hot a high-cardinality feature, ordinal-encode a nominal for linear regression) and show how accuracy degrades.

Deliverable: A notebook with a markdown table of encoding/scaling decisions, the code, and a comparison of correct vs incorrect preprocessing.

---

# 7a.12 Interview Questions

---

## Beginner

**Q: When would you use one-hot encoding vs ordinal encoding?**
> One-hot for nominal data (categories with no natural order — cities, colors, product types) when cardinality is low. Ordinal for data with a natural order (education level, size, risk rating) where the model can benefit from knowing that Master's > Bachelor's. The key question is: "Does the order between categories carry real information?" If yes, ordinal. If no, one-hot. One exception: tree-based models can use ordinal encoding even for nominal data because they only split on thresholds, not interpret magnitudes.

**Q: Why do we need to scale features?**
> Models that use distances (KNN, K-Means), dot products (SVM), or gradient descent (linear models, neural networks) are sensitive to feature scale. If income ranges from ₹20K–₹50L and age ranges from 18–65, income dominates every distance calculation purely because its numbers are bigger — even though age might be more predictive. Scaling puts all features on comparable ranges so no single feature dominates. Tree-based models don't need scaling because they split on thresholds within individual features — scale doesn't affect the split point.

## Intermediate

**Q: When would you use target encoding over one-hot encoding?**
> When the categorical feature has high cardinality — say, 100+ unique values. One-hot would create 100+ sparse columns, causing overfitting in linear models (too many parameters relative to data), slow training, and inflated memory usage. Target encoding compresses it to one column that directly captures the relationship between the category and the target. But I'd always regularize it with smoothing and use cross-fitting to prevent target leakage. For low-cardinality features (< 15 categories), I'd stick with one-hot — it's simpler, doesn't risk leakage, and works well.

**Q: What's the difference between normalization and standardization, and when would you use each?**
> Normalization (min-max) maps to [0, 1]. Standardization (z-score) centers to mean=0, std=1. I'd use normalization when the model expects bounded inputs — neural networks with sigmoid/tanh activations, or when the data has natural bounds (pixel values 0–255). I'd use standardization for linear models, SVMs, and PCA, because it makes gradient descent converge faster and ensures each feature contributes equally to variance-based methods. The critical difference in practice: normalization is _very_ sensitive to outliers — one extreme value compresses everything else near zero. Standardization is more robust, which is why I default to it unless I have a specific reason to normalize.

**Q: You're building a model with a `zip_code` feature (42,000 unique values). Walk me through your encoding decision.**
> First, I'd never one-hot encode it — 42,000 columns is impossible. For a tree-based model (XGBoost, LightGBM), I'd use ordinal/label encoding — trees handle arbitrary numbering fine. For a linear model, I'd use target encoding with heavy regularization (high smoothing parameter), because many zip codes will have very few training samples. I'd also consider creating derived features from zip code instead of encoding it directly — for example, mapping zip codes to region, median income, or population density, which capture the _signal_ in the zip code with much lower cardinality. That's feature engineering beyond encoding, which Module 7b covers.

## Senior

**Q: What are the risks of target encoding, and how do you mitigate them?**
> Three risks. (1) **Target leakage within the training set**: if you compute the target mean for a category using all training rows including the current row, the feature partially contains the answer. Mitigation: cross-fitting — compute the encoding for each fold using only the other folds, like leave-one-out or k-fold internal cross-validation. Scikit-learn's `TargetEncoder` does this automatically. (2) **Overfitting on rare categories**: a category with 3 rows and 3/3 positive target gets encoded as 1.0 — pure noise. Mitigation: regularization (smoothing) — blend the category mean with the global mean, weighted by sample size. Categories with few rows get pulled toward the global mean. (3) **Distribution shift**: if the target distribution changes between training and deployment, the encoded values become stale. Mitigation: retrain the encoder regularly and monitor category-level performance.

**Q: A colleague argues that scaling doesn't matter because "the model will learn the right weights anyway." When are they right and when are they wrong?**
> They're right for tree-based models — scaling genuinely doesn't affect Decision Trees, Random Forest, or gradient boosting. Splits are invariant to monotonic transformations. They're _partially_ right for regularized linear models and neural networks — given enough training time, these models can compensate for unscaled features by adjusting weights. But they're practically wrong because: (1) gradient descent converges _much_ slower with unscaled features — the loss surface is elongated, causing the optimizer to zigzag instead of descending directly. A model that converges in 100 iterations with scaling might take 10,000 without. (2) Regularization (L1/L2) penalizes large weights equally. Without scaling, the model needs a large weight for a feature with small values (like age 0–1) and a small weight for a feature with large values (like income in millions). The regularizer treats these differently, unfairly penalizing the small-scale feature. (3) For KNN and K-Means, scaling isn't about "learning weights" — it directly determines which points are neighbors. An unscaled KNN is provably worse unless all features happen to be on the same scale already.

---

# Key Takeaways

1. **Encoding is a model-dependent decision.** The same feature might need one-hot encoding for logistic regression and ordinal encoding for XGBoost. Always ask: "What model am I feeding this into?"

2. **Three questions determine the encoding:** Is the feature ordinal? What's the cardinality? What model are you using? Answer all three before choosing.

3. **One-hot encoding breaks at high cardinality.** More than ~15–20 categories? Consider target encoding, grouping rare categories, or using ordinal encoding for tree models.

4. **Target encoding is powerful but dangerous.** Always regularize (smoothing), always cross-fit (to reduce within-train leakage), and always fit on training data only.

5. **Tree-based models don't care about encoding sophistication (much).** Ordinal/label encoding works for any categorical feature with trees, because trees only need split points, not meaningful magnitudes.

6. **Standardization is the safer scaling default.** More robust to outliers than normalization. Use normalization only when you need bounded outputs (neural networks, pixel values).

7. **Neither scaler fixes skewness.** For heavily skewed features, apply a log transform _before_ scaling.

8. **Trees don't need scaling. Ever.** Don't waste pipeline complexity on it.

9. **The cardinal rule hasn't changed: split first, fit on train, transform both.** This applies to encoders, scalers, and imputers. The mechanics are the same as Module 3c — the _specific_ leakage risks (target encoding leakage, unknown categories) are new here.

10. **Encoding and scaling decisions flow directly from EDA.** The cardinality checks (Module 6, step 3), distribution analysis (step 4), and outlier detection (step 5) from your EDA directly determine what encoding and scaling you need. This is why you can't skip EDA.

---

## Concept Map — How It All Connects

```
  Module 3c (Data Cleaning)                Module 6 (EDA)
  ─────────────────────────                ──────────────
  Encoding mechanics:                      Feature classification,
  one-hot, ordinal, label                  cardinality checks,
  Scaling mechanics:                       distribution analysis,
  normalization, standardization           outlier detection
          │                                        │
          └────────────────┬───────────────────────┘
                           │
                    Module 7a (This Module)
                    ────────────────────────
                    DECISION LAYER:
                    Which encoding for which feature
                    for which model — and why
                           │
              ┌────────────┼────────────┐
              │            │            │
         Encoding     Scaling      Leakage
         decisions    decisions    prevention
         (one-hot,    (normalize   (fit on train,
         ordinal,     vs standard- handle unknowns)
         target)      ize)
              │            │            │
              └────────────┼────────────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        Module 7b:   Module 8:    Module 9:
        Feature      Preprocessing Statistics
        Creation &   Pipeline     for ML
        Selection    (automates   (hypothesis
                     all of this) testing)
```

---

## What's Coming Next

**Module 7b: Feature Creation & Selection** — You now know how to encode categoricals and scale numerics. Module 7b covers the other half of feature engineering: _creating_ new features that don't exist in the raw data. You'll build polynomial features, interaction features (the `class × sex` interaction from EDA that was more predictive than either feature alone), and domain-specific features from dates, text, and high-cardinality columns. You'll also learn _feature selection_ — how to identify which features actually help the model and drop the rest — including filter methods (correlation, mutual information), wrapper methods (forward/backward selection), and the basics of dimensionality reduction. The creativity of feature creation combined with the discipline of feature selection is often the single biggest lever for model performance.

---

### Carry forward to next module

New terms defined in this chapter: Target encoding (replacing each category with the mean of the target variable for that category — compresses high-cardinality features to one column; requires regularization to prevent overfitting on rare categories), Regularized target encoding / smoothing (blending the category-specific target mean with the global target mean, weighted by sample size — categories with few rows are pulled toward the global mean to prevent overfitting), Cross-fitting (computing target-encoded values for each training fold using only the other folds — prevents within-train target leakage), Encoding × model compatibility (the principle that the correct encoding depends on the model family — linear models need one-hot for nominal data, tree-based models can use ordinal/label encoding for any categorical, distance-based models need encodings that produce meaningful distances), High-cardinality feature (a categorical feature with many unique values — typically 50+ — where one-hot encoding creates too many sparse columns; target encoding or grouping is preferred), Dummy variable trap (perfect multicollinearity caused by keeping all one-hot columns — addressed by drop_first=True for linear models), Feature scaling invariance of tree models (tree-based models split on thresholds within individual features and are unaffected by monotonic transformations like scaling — scaling is unnecessary and should be skipped), Encoding leakage (data leakage specific to encoding — fitting an encoder on the full dataset or computing target encoding using test data), Unknown category handling (the problem of encountering categories at inference time that weren't present during training — handled via handle_unknown='ignore' for one-hot, global target mean for target encoding).
Notation established: `handle_unknown='ignore'` for OneHotEncoder to handle unseen categories at inference, `TargetEncoder(smooth='auto')` for regularized target encoding in scikit-learn, `np.log1p(x)` for log(x+1) transform before scaling (avoids log(0)), `drop='first'` in scikit-learn OneHotEncoder (equivalent to `drop_first=True` in pd.get_dummies), `OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)` for tree-model-compatible ordinal encoding with unknown handling.
