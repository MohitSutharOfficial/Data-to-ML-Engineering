---
title: "Exploratory Data Analysis (EDA)"
phase: "Phase 1: Data Science Foundations — Module 6 of 10"
prerequisites: "Data Literacy (Module 1), Mathematics & Statistics (Module 2), Python/NumPy/Pandas/Data Cleaning (Module 3), SQL (Module 4), Data Visualization (Module 5)"
estimated_read_time: "1–2 weeks"
learning_objectives:
  - "Execute a complete, repeatable EDA workflow on any unfamiliar dataset — from first load to final report — without guidance"
  - "Distinguish between EDA questions that reveal structure, EDA questions that reveal problems, and EDA questions that generate hypotheses — and know when to ask each"
  - "Combine cleaning, statistical analysis, and visualization into a coherent investigative process, not a disconnected checklist"
  - "Extract genuine business insights from data patterns — not just describe the data, but interpret what it means"
  - "Write an EDA summary report that a non-technical stakeholder can understand and act on"
---

# Module 6 — Exploratory Data Analysis (EDA)

---

# Table of Contents

- [6.1 What EDA Actually Is](#61-what-eda-actually-is)
  - [6.1.1 The Problem EDA Solves](#611-the-problem-eda-solves)
  - [6.1.2 EDA Is Not a Checklist](#612-eda-is-not-a-checklist)
  - [6.1.3 The EDA Mindset](#613-the-eda-mindset)
- [6.2 The EDA Workflow](#62-the-eda-workflow)
  - [6.2.1 Overview — The Investigation Arc](#621-overview--the-investigation-arc)
- [6.3 Step 1 — Understand the Dataset](#63-step-1--understand-the-dataset)
  - [6.3.1 First Contact: Shape, Types, and Head](#631-first-contact-shape-types-and-head)
  - [6.3.2 The Five Questions You Ask Every Dataset](#632-the-five-questions-you-ask-every-dataset)
- [6.4 Step 2 — Data Quality Assessment](#64-step-2--data-quality-assessment)
  - [6.4.1 Missing Values — How Much and Why](#641-missing-values--how-much-and-why)
  - [6.4.2 Duplicates — Real or Artifact?](#642-duplicates--real-or-artifact)
  - [6.4.3 Data Type Mismatches](#643-data-type-mismatches)
- [6.5 Step 3 — Understand Features](#65-step-3--understand-features)
  - [6.5.1 Classifying Your Features](#651-classifying-your-features)
  - [6.5.2 Univariate Summary Statistics](#652-univariate-summary-statistics)
  - [6.5.3 Cardinality Check for Categoricals](#653-cardinality-check-for-categoricals)
- [6.6 Step 4 — Distribution Analysis](#66-step-4--distribution-analysis)
  - [6.6.1 Numeric Distributions](#661-numeric-distributions)
  - [6.6.2 Categorical Distributions](#662-categorical-distributions)
  - [6.6.3 What Distributions Tell You](#663-what-distributions-tell-you)
- [6.7 Step 5 — Outlier Detection](#67-step-5--outlier-detection)
  - [6.7.1 Applying the Tools You Already Have](#671-applying-the-tools-you-already-have)
  - [6.7.2 The Investigate-Then-Decide Rule](#672-the-investigate-then-decide-rule)
- [6.8 Step 6 — Correlation Analysis](#68-step-6--correlation-analysis)
  - [6.8.1 The Correlation Matrix](#681-the-correlation-matrix)
  - [6.8.2 Reading the Matrix — What Matters](#682-reading-the-matrix--what-matters)
  - [6.8.3 Limitations of Pearson Correlation](#683-limitations-of-pearson-correlation)
- [6.9 Step 7 — Feature Relationships](#69-step-7--feature-relationships)
  - [6.9.1 Numeric vs Numeric](#691-numeric-vs-numeric)
  - [6.9.2 Categorical vs Numeric (The Money Relationships)](#692-categorical-vs-numeric-the-money-relationships)
  - [6.9.3 Categorical vs Categorical](#693-categorical-vs-categorical)
- [6.10 Step 8 — Business Insights](#610-step-8--business-insights)
  - [6.10.1 Moving From Patterns to Meaning](#6101-moving-from-patterns-to-meaning)
  - [6.10.2 The Three Types of EDA Findings](#6102-the-three-types-of-eda-findings)
- [6.11 Step 9 — Visualization for Communication](#611-step-9--visualization-for-communication)
  - [6.11.1 Exploration Charts vs Communication Charts](#6111-exploration-charts-vs-communication-charts)
  - [6.11.2 The EDA Dashboard](#6112-the-eda-dashboard)
- [6.12 Step 10 — The EDA Report](#612-step-10--the-eda-report)
  - [6.12.1 What Goes in an EDA Report](#6121-what-goes-in-an-eda-report)
  - [6.12.2 Report Template](#6122-report-template)
- [6.13 Full Worked Example — The Titanic Dataset](#613-full-worked-example--the-titanic-dataset)
  - [6.13.1 Step 1 — First Contact](#6131-step-1--first-contact)
  - [6.13.2 Step 2 — Data Quality](#6132-step-2--data-quality)
  - [6.13.3 Step 3 — Feature Understanding](#6133-step-3--feature-understanding)
  - [6.13.4 Step 4 — Distributions](#6134-step-4--distributions)
  - [6.13.5 Step 5 — Outliers](#6135-step-5--outliers)
  - [6.13.6 Step 6 — Correlation Analysis](#6136-step-6--correlation-analysis)
  - [6.13.7 Step 7 — Feature Relationships](#6137-step-7--feature-relationships)
  - [6.13.8 Step 8 — Business Insights](#6138-step-8--business-insights)
  - [6.13.9 Step 9 — Communication Dashboard](#6139-step-9--communication-dashboard)
  - [6.13.10 Step 10 — Final Report](#61310-step-10--final-report)
- [6.14 EDA for Different Dataset Types](#614-eda-for-different-dataset-types)
- [6.15 Common EDA Mistakes](#615-common-eda-mistakes)
- [6.16 Practice & Projects](#616-practice--projects)
- [6.17 Interview Questions](#617-interview-questions)
- [Key Takeaways](#key-takeaways)
- [Concept Map — How It All Connects](#concept-map--how-it-all-connects)
- [What's Coming Next](#whats-coming-next)
- [Carry Forward to Next Module](#carry-forward-to-next-module)

---

A client just handed you a CSV. 2.3 million rows, 47 columns, no documentation. The column names are abbreviations someone made up three years ago. There are numbers that might be prices or might be quantities. There are strings that could be categories or could be free-text junk.

Before you train anything on this data — _do you trust it?_

Are there duplicate rows quietly inflating your averages? Is "age" secretly stored as text for 40 rows? Does "city" have 12 different spellings of Mumbai? Is the "revenue" column full of zeros that mean "missing" instead of "zero revenue"? Is there a column that perfectly predicts your target — not because of a real pattern but because it was accidentally derived _from_ the target?

That instinct to check before you build — that's EDA.

Skipping it is how people ship models trained on garbage and don't find out until production. The model doesn't complain when the data is wrong. It happily learns from the noise, and you happily watch the training loss go down, and then the model falls apart the moment real data hits it. The fix isn't better algorithms. The fix is knowing your data before you model it.

You already have every individual tool: Pandas to manipulate the data, statistics to measure it, SQL to query it, cleaning techniques to fix it, and visualization to see it. EDA is where you combine all of them into one repeatable process — an _investigation_ — that takes you from "I just got this CSV" to "I understand every feature, I know what's broken, I see the patterns, and I know what to investigate next."

This is the capstone skill of Phase 1. When you're done with this chapter, you should be able to sit down with any unfamiliar dataset and run a full EDA pass unassisted.

---

# 6.1 What EDA Actually Is

---

## 6.1.1 The Problem EDA Solves

Imagine a detective arrives at a crime scene. They don't immediately arrest someone. They don't start with a theory and look for evidence to confirm it. They _observe_ — what's present, what's missing, what's out of place, what connects to what. They build understanding before they build a case.

EDA is the detective work of data science.

You're not building a model yet. You're not testing hypotheses yet. You're _understanding_ the data — its structure, its quality, its patterns, its surprises. The output of EDA isn't a prediction. It's _knowledge_: what's in the data, what's wrong with it, what it can and can't tell you, and what questions are worth pursuing.

Every real data science project starts here. Not at model selection. Not at hyperparameter tuning. Here. If you skip it, everything downstream is built on assumptions you haven't verified.

---

## 6.1.2 EDA Is Not a Checklist

This is the most important distinction in the entire chapter.

A checklist says: "Step 1: Run `df.describe()`. Step 2: Make a histogram. Step 3: Make a correlation heatmap." You can follow a checklist mechanically, generating 30 charts and 50 statistics, and still learn _nothing_ about your data.

EDA is a _conversation_ with the data. Each step you take should be driven by what the _previous_ step revealed:

- You check `.info()` and notice the "Age" column has 177 missing values → that leads you to investigate _who_ has missing ages (random? Or a pattern — maybe crew members weren't recorded?)
- You plot the age distribution and see it's right-skewed → that tells you the median is a better imputation strategy than the mean
- You group survival rate by age and see a spike for children → that generates the hypothesis "women and children first" → which you can now test by looking at survival by sex and age together

Each observation generates the next question. That's the process. The sections below give you a _default workflow_ — a starting template — but you should always be willing to deviate when the data tells you something unexpected.

---

## 6.1.3 The EDA Mindset

Three principles that separate good EDA from rote chart-making:

**1. Be suspicious, not confirmatory.** Don't look for evidence that the data is clean. Look for evidence that it's _not_. Assume there are problems until you've proven otherwise. A column of prices that's all positive? Check for zeros that might mean "missing." A unique ID column? Check if it's actually unique. A date range that matches what you expected? Check if there are dates in 1970 (a common default for failed date parsing).

**2. Ask "why" more than "what."** "The age distribution is right-skewed" is a _what_. "Ages are right-skewed because the dataset is from a retirement community, where most residents are 65–85" is a _why_. The _why_ determines whether the skewness is expected (leave it) or a data problem (investigate).

**3. Every chart should answer a question.** Don't make a histogram because it's step 4 on your list. Make a histogram because you want to know: "Is this variable normally distributed, or will the mean be misleading?" If you can't state the question the chart answers, don't make it.

---

# 6.2 The EDA Workflow

---

## 6.2.1 Overview — The Investigation Arc

Here's the default workflow. Think of it as a starting template, not a rigid recipe. The order is intentional — each step builds on the previous one.

```mermaid
flowchart TD
    A["1. Understand the Dataset\nShape, types, head, context"] --> B["2. Data Quality Assessment\nMissing values, duplicates, type mismatches"]
    B --> C["3. Understand Features\nClassify features, summary stats, cardinality"]
    C --> D["4. Distribution Analysis\nHistograms, value counts, shape"]
    D --> E["5. Outlier Detection\nIQR, Z-score, visual inspection"]
    E --> F["6. Correlation Analysis\nCorrelation matrix, heatmap"]
    F --> G["7. Feature Relationships\nScatter plots, grouped comparisons, cross-tabs"]
    G --> H["8. Business Insights\nPatterns → meaning → hypotheses"]
    H --> I["9. Visualization\nCommunication-ready charts"]
    I --> J["10. EDA Report\nFindings, decisions, recommendations"]

    style A fill:#1565C0,color:#fff
    style B fill:#C62828,color:#fff
    style C fill:#2E7D32,color:#fff
    style D fill:#E65100,color:#fff
    style E fill:#AD1457,color:#fff
    style F fill:#6A1B9A,color:#fff
    style G fill:#00838F,color:#fff
    style H fill:#F57F17,color:#000
    style I fill:#4527A0,color:#fff
    style J fill:#37474F,color:#fff
```

**Steps 1–2** are about data quality: "Can I trust this data?"
**Steps 3–5** are about individual features: "What does each variable look like?"
**Steps 6–7** are about relationships: "How do variables interact?"
**Steps 8–10** are about synthesis: "What does it all mean?"

Now let's walk through each step in detail.

---

# 6.3 Step 1 — Understand the Dataset

---

## 6.3.1 First Contact: Shape, Types, and Head

The first thing you do with any new dataset — before any analysis, before any chart — is get oriented. How big is it? What columns exist? What do the first few rows look like?

```python
import pandas as pd
import numpy as np

df = pd.read_csv("dataset.csv")

# --- Shape ---
print(f"Rows: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]}")

# --- First look ---
df.head(10)           # first 10 rows — see what the data actually looks like
df.tail(5)            # last 5 rows — sometimes the end has garbage (trailing commas, summaries)
df.sample(5)          # 5 random rows — more representative than head

# --- Column info ---
df.info()             # column names, non-null counts, data types, memory usage

# --- Quick statistics ---
df.describe()         # count, mean, std, min, 25%, 50%, 75%, max for numerics
df.describe(include="object")  # top, freq, unique for categoricals
```

> **Callback to Pandas (Module 3b):** You learned all of these methods individually. In EDA, you use them together, in this order, every time. They answer different questions: `.shape` tells you scale, `.head()` tells you what a row looks like, `.info()` tells you types and missingness, `.describe()` tells you ranges and distributions.

**What to look for in the output:**

| Check | What you learn | Red flags |
|---|---|---|
| `.shape` | Scale of the dataset | Too few rows for the problem; suspiciously round numbers (exactly 10,000) |
| `.head()` | What a row represents | Columns that are clearly IDs, columns with free text, columns that look encoded |
| `.info()` — dtypes | Whether types match expectations | A numeric column stored as `object` (strings hiding in a number column) |
| `.info()` — non-null | Missingness at a glance | Columns with much fewer non-null counts than total rows |
| `.describe()` — min/max | Range of values | min=0 where 0 doesn't make sense (possible "missing" encoding), negative values where only positives are valid, max values that are absurdly large |
| `.describe()` — mean vs 50% | Skewness | If mean >> median, the distribution is right-skewed (pulled by high values) |

---

## 6.3.2 The Five Questions You Ask Every Dataset

Before diving into statistics, answer these higher-level questions:

1. **What does one row represent?** A customer? A transaction? A time-stamped event? A survey response? This determines how to interpret everything else.

2. **What is the target variable (if any)?** If this is for a prediction task: which column are you trying to predict? Is it numeric (regression) or categorical (classification)?

3. **What's the time span?** If there are dates, what period does the data cover? Is it one month or five years? Are there gaps?

4. **Where did the data come from?** A database dump? A web scrape? A survey? A sensor? The source hints at the kinds of problems to expect (surveys have self-report bias; scrapes have formatting issues; sensors have missing readings).

5. **What's the domain context?** A column called "LTV" means nothing without knowing it stands for "Lifetime Value." A column of integers between 1 and 5 might be a rating scale. Domain knowledge turns column names into meaning.

> **Think About It:** You receive a dataset with columns `id`, `v1` through `v28`, `amount`, `class`. No documentation. `.describe()` shows `class` has values 0 and 1, with 0 appearing 99.83% of the time. What domain is this likely from? The extreme class imbalance and anonymized features strongly suggest fraud detection — `class=1` is likely a fraudulent transaction, and the features are PCA-transformed for privacy.

---

# 6.4 Step 2 — Data Quality Assessment

---

You've seen the data. Now ask: **is it clean enough to analyze, or will the problems distort your findings?**

## 6.4.1 Missing Values — How Much and Why

> **Callback to Data Cleaning (Module 3c):** You already know the mechanics — `isnull().sum()`, `dropna()`, `fillna()`. Here, you're not cleaning yet. You're _investigating_ the missingness to understand its pattern and impact.

```python
# --- Missing value summary ---
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(1)
missing_summary = pd.DataFrame({
    'Missing Count': missing,
    'Missing %': missing_pct
}).sort_values('Missing %', ascending=False)

print(missing_summary[missing_summary['Missing Count'] > 0])
```

**The critical question isn't "how much" — it's "why."** Is the missingness random (MCAR), related to other columns (MAR), or related to the missing value itself (MNAR)?

```python
# --- Investigate patterns ---
# Does missingness in column A correlate with values in column B?
# Example: Are missing ages concentrated in a particular passenger class?
print(df.groupby('Pclass')['Age'].apply(lambda x: x.isnull().mean() * 100).round(1))
```

If 3rd-class passengers have 25% missing ages while 1st-class has 5%, the missingness is MAR — related to class. Dropping those rows would under-represent 3rd-class passengers in your analysis.

### Visualizing Missingness

A simple heatmap of missing values reveals patterns that numbers can't:

```python
import matplotlib.pyplot as plt
import seaborn as sns

fig, ax = plt.subplots(figsize=(12, 6))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='YlOrRd', ax=ax)
ax.set_title('Missing Value Pattern', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

Yellow/red stripes across specific columns mean those columns have systematic missingness. Rows that are yellow across _many_ columns might be garbled records worth dropping entirely.

---

## 6.4.2 Duplicates — Real or Artifact?

```python
# Check for exact duplicates
n_dupes = df.duplicated().sum()
print(f"Exact duplicates: {n_dupes} ({n_dupes/len(df)*100:.2f}%)")

# If duplicates exist — inspect them
if n_dupes > 0:
    print(df[df.duplicated(keep=False)].sort_values(df.columns.tolist()).head(10))
```

Before removing, ask: **is this a data loading error, or does the data genuinely have identical records?** Two identical transactions on the same day could be a real double-purchase or a logging bug. Context determines the answer.

> **Callback to Data Cleaning (Module 3c):** You learned the three-part framework: check → investigate → decide. Here in EDA, you're in the "investigate" phase. The "decide" comes after you understand the full picture.

---

## 6.4.3 Data Type Mismatches

```python
# Columns that look numeric but are stored as object (string)
for col in df.select_dtypes(include='object').columns:
    # Try converting to numeric — see what succeeds
    converted = pd.to_numeric(df[col], errors='coerce')
    n_converted = converted.notna().sum()
    n_original = df[col].notna().sum()
    if n_converted > 0.5 * n_original:  # more than half are actually numbers
        pct = n_converted / n_original * 100
        print(f"⚠️  '{col}': {pct:.0f}% of values are numeric but stored as string")
```

Common culprits:
- A "price" column with values like "₹1,200" or "$50" — the currency symbol blocks numeric parsing
- An "age" column where someone typed "twenty-five" instead of 25
- A "zip code" column stored as integers — 01234 becomes 1234, losing the leading zero

These aren't just aesthetic problems. A "price" stored as a string can't be summed, averaged, or plotted. Catching type mismatches early saves hours of debugging later.

---

# 6.5 Step 3 — Understand Features

---

## 6.5.1 Classifying Your Features

Before analyzing features, classify them. The classification determines which tools you use.

```mermaid
flowchart TD
    F["Feature"] --> N{"Data type?"}
    N -- "Numbers" --> NC{"What kind of number?"}
    NC -- "Counts, measurements,\nprices, temperatures" --> CONT["Continuous\n(infinite possible values)"]
    NC -- "Rankings, ratings,\ncoded categories" --> DISC["Discrete\n(finite set of values)"]
    N -- "Text / Labels" --> CC{"How many unique values?"}
    CC -- "2" --> BIN["Binary\n(yes/no, 0/1, M/F)"]
    CC -- "3–20" --> NOM["Nominal / Ordinal\n(categories)"]
    CC -- "20+" --> HIGH["High-Cardinality\n(names, IDs, cities)"]

    style CONT fill:#1565C0,color:#fff
    style DISC fill:#2E7D32,color:#fff
    style BIN fill:#E65100,color:#fff
    style NOM fill:#6A1B9A,color:#fff
    style HIGH fill:#C62828,color:#fff
```

| Type | Examples | Analysis tools |
|---|---|---|
| **Continuous numeric** | Age, salary, temperature, price | Histogram, box plot, mean/median/std, correlation |
| **Discrete numeric** | Number of children, rating (1–5), count of purchases | Bar chart (if few values) or histogram (if many), mode |
| **Binary categorical** | Survived (0/1), Gender (M/F), Churned (yes/no) | Value counts, proportion, cross-tabs with target |
| **Nominal categorical** | City, product type, department | Value counts, bar chart, cross-tabs |
| **Ordinal categorical** | Education level, size (S/M/L/XL), risk (Low/Med/High) | Value counts, bar chart (in order), treat as numeric cautiously |
| **High-cardinality** | Customer name, email, product ID | Unique count, top-N frequency, likely needs encoding or dropping |

```python
# Quick classification helper
print("=== Numeric features ===")
print(df.select_dtypes(include=[np.number]).columns.tolist())

print("\n=== Categorical features ===")
print(df.select_dtypes(include=['object', 'category']).columns.tolist())

print("\n=== Boolean features ===")
print(df.select_dtypes(include=['bool']).columns.tolist())

# For each categorical, how many unique values?
for col in df.select_dtypes(include='object').columns:
    n_unique = df[col].nunique()
    label = "Binary" if n_unique == 2 else ("Low-card" if n_unique <= 10 else "High-card")
    print(f"  {col}: {n_unique} unique → {label}")
```

---

## 6.5.2 Univariate Summary Statistics

"Univariate" means one variable at a time. Before looking at relationships, understand each feature in isolation.

```python
# Numeric features — detailed stats
numeric_summary = df.describe().T  # transpose for readability
numeric_summary['range'] = numeric_summary['max'] - numeric_summary['min']
numeric_summary['iqr'] = numeric_summary['75%'] - numeric_summary['25%']
numeric_summary['skew'] = df.select_dtypes(include=np.number).skew()
print(numeric_summary[['mean', '50%', 'std', 'min', 'max', 'range', 'skew']])
```

**What to look for:**

- **Mean vs Median (50%):** If they're far apart, the distribution is skewed. `mean >> median` → right-skewed (pulled by high values). `mean << median` → left-skewed.
- **Std relative to mean:** A standard deviation that's larger than the mean often signals high variability or the presence of outliers.
- **Min and Max:** Do they make sense? An age of −1 or 999 is an error. A price of 0 might mean "free" or "missing" — domain context decides.
- **Skewness:** Values near 0 are roughly symmetric. |skew| > 1 is notably skewed. |skew| > 2 is heavily skewed.

> **Callback to Statistics (Module 2b):** Skewness and the mean-vs-median comparison are the same concepts you learned in descriptive statistics. Here you're _applying_ them to make decisions: "This feature is heavily right-skewed, so I'll use the median for imputation and probably consider a log transform."

---

## 6.5.3 Cardinality Check for Categoricals

**Cardinality** is the number of unique values a categorical feature has. It determines how you handle the feature downstream.

```python
for col in df.select_dtypes(include='object').columns:
    n_unique = df[col].nunique()
    top_3 = df[col].value_counts().head(3)
    print(f"\n--- {col} ({n_unique} unique) ---")
    print(top_3)
    if n_unique > 50:
        print(f"  ⚠️ High cardinality — may need grouping, encoding, or dropping")
```

High-cardinality features (hundreds or thousands of unique values) are usually one of:
- **IDs** (customer_id, order_id) — drop them, they're not features
- **Names** (product name, city) — may need grouping ("top 10 + Other") or target encoding
- **Free text** — needs NLP, not tabular EDA

---

# 6.6 Step 4 — Distribution Analysis

---

This is where visualization enters the EDA workflow. You're not making charts for a presentation — you're making charts to _see_ what summary statistics can't show.

## 6.6.1 Numeric Distributions

```python
import matplotlib.pyplot as plt
import seaborn as sns

numeric_cols = df.select_dtypes(include=np.number).columns
n_cols = len(numeric_cols)
n_rows = (n_cols + 2) // 3  # 3 charts per row, rounded up

fig, axes = plt.subplots(n_rows, 3, figsize=(18, 4 * n_rows))
axes = axes.flatten()  # so we can index linearly

for i, col in enumerate(numeric_cols):
    axes[i].hist(df[col].dropna(), bins=30, color='#1976D2',
                 edgecolor='white', alpha=0.8)
    axes[i].set_title(col, fontweight='bold')
    axes[i].axvline(df[col].mean(), color='#E53935', linestyle='--',
                    label=f'Mean: {df[col].mean():.1f}')
    axes[i].axvline(df[col].median(), color='#43A047', linestyle='-',
                    label=f'Median: {df[col].median():.1f}')
    axes[i].legend(fontsize=8)
    axes[i].spines['top'].set_visible(False)
    axes[i].spines['right'].set_visible(False)

# Hide unused subplots
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

fig.suptitle('Numeric Feature Distributions', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

The red dashed line (mean) and green solid line (median) make skewness visible. When they're close together, the distribution is roughly symmetric. When the mean is pulled far from the median, you see exactly _how_ skewed the data is.

> **Callback to Visualization (Module 5):** You learned that histograms show distribution shape, and that bin count matters — too few hides structure, too many shows noise. Here you're using that skill systematically across _every_ numeric feature, not just one.

---

## 6.6.2 Categorical Distributions

```python
cat_cols = df.select_dtypes(include='object').columns
n_cols_cat = len(cat_cols)
n_rows_cat = (n_cols_cat + 2) // 3

fig, axes = plt.subplots(n_rows_cat, 3, figsize=(18, 4 * n_rows_cat))
axes = axes.flatten()

for i, col in enumerate(cat_cols):
    value_counts = df[col].value_counts()
    if len(value_counts) > 15:
        value_counts = value_counts.head(15)  # show only top 15 for readability
    value_counts.plot(kind='barh', ax=axes[i], color='#1976D2', edgecolor='white')
    axes[i].set_title(f'{col} ({df[col].nunique()} unique)', fontweight='bold')
    axes[i].spines['top'].set_visible(False)
    axes[i].spines['right'].set_visible(False)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

fig.suptitle('Categorical Feature Distributions', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

---

## 6.6.3 What Distributions Tell You

The point of distribution analysis isn't just "make a chart." Each shape tells you something actionable:

| Shape | What it means | Action |
|---|---|---|
| **Normal (bell curve)** | Data is centered, symmetric, well-behaved | Mean and std are good summaries. Standardization is appropriate. |
| **Right-skewed** (long right tail) | Most values are low, a few are very high | Use median, not mean. Consider log transform. Watch for outliers. |
| **Left-skewed** (long left tail) | Most values are high, a few are very low | Less common. Check for floor effects (e.g., scores capped at 0). |
| **Bimodal** (two peaks) | Two distinct sub-populations | Investigate what separates them. Maybe the data should be split. |
| **Uniform** (flat) | All values equally likely | Feature may not be informative. Or it's a randomly generated ID. |
| **Heavily imbalanced** (one bar dominates) | One category is 90%+ of the data | For a target variable: class imbalance problem. For a feature: low information content. |

> **Think About It:** You plot the distribution of "purchase amount" and see a massive spike at exactly ₹0 and then a right-skewed distribution for positive values. What's happening? Likely: the ₹0 values represent customers who browsed but didn't buy, mixed in with actual purchasers. You may want to separate the analysis: one for "did they buy?" (binary) and one for "if they bought, how much?" (continuous). This is a common pattern in e-commerce and subscription data.

---

# 6.7 Step 5 — Outlier Detection

---

## 6.7.1 Applying the Tools You Already Have

> **Callback to Data Cleaning (Module 3c):** You learned the IQR method and the Z-score method for detecting outliers. Here, you're applying them not as a cleaning step but as an _investigation_ step — understanding which features have outliers, how extreme they are, and whether they're errors or genuine values.

```python
# --- Visual outlier detection: box plots for all numeric features ---
fig, axes = plt.subplots(1, len(numeric_cols), figsize=(4 * len(numeric_cols), 6))
if len(numeric_cols) == 1:
    axes = [axes]  # handle single-column case

for i, col in enumerate(numeric_cols):
    axes[i].boxplot(df[col].dropna(), vert=True, patch_artist=True,
                    boxprops=dict(facecolor='#BBDEFB'),
                    medianprops=dict(color='#E53935', linewidth=2),
                    flierprops=dict(marker='o', markerfacecolor='#E53935', markersize=4))
    axes[i].set_title(col, fontweight='bold')
    axes[i].spines['top'].set_visible(False)
    axes[i].spines['right'].set_visible(False)

plt.suptitle('Outlier Detection — Box Plots', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

```python
# --- Quantitative outlier summary (IQR method) ---
outlier_report = []
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_report.append({
        'Feature': col,
        'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
        'Lower Bound': lower, 'Upper Bound': upper,
        'Outliers': n_outliers,
        'Outlier %': round(n_outliers / len(df) * 100, 1)
    })

outlier_df = pd.DataFrame(outlier_report).sort_values('Outlier %', ascending=False)
print(outlier_df[['Feature', 'Outliers', 'Outlier %', 'Lower Bound', 'Upper Bound']])
```

---

## 6.7.2 The Investigate-Then-Decide Rule

**Never remove outliers on autopilot.** For each feature with outliers, ask:

1. **Is it an error?** Age = 999 → clearly wrong. Remove or replace.
2. **Is it a different population?** A salary of ₹50L in a dataset of junior employees → it's the CEO. Keep it, or analyze separately.
3. **Is it the signal you're looking for?** In fraud detection, the outlier _is_ the fraud. Removing it defeats the purpose.
4. **Does it materially affect the analysis?** If 3 outliers out of 100,000 rows don't change the mean or the model, don't waste time on them.

```python
# Investigate specific outliers — WHO are these extreme data points?
# Example: inspect passengers with extremely high fares
extreme_fare = df[df['Fare'] > df['Fare'].quantile(0.99)]
print(extreme_fare[['Name', 'Pclass', 'Fare', 'Embarked']])
# If they're all 1st-class passengers who boarded at Cherbourg, the high fares are genuine
```

> **Common Mistake:** Running an IQR-based outlier removal on every numeric column and deleting 15% of the dataset without looking at who those rows are. You might be deleting your most interesting customers, your highest-value transactions, or your rarest disease cases.

---

# 6.8 Step 6 — Correlation Analysis

---

## 6.8.1 The Correlation Matrix

Now you move from individual features to _relationships_ between features. The correlation matrix is the fastest way to scan for patterns across all numeric pairs.

> **Callback to Visualization (Module 5):** You learned how to build and read a correlation matrix heatmap. Here you're using it as part of a workflow — not as an isolated exercise.

```python
# Compute and visualize
corr = df.select_dtypes(include=np.number).corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))  # hide upper triangle (it's a mirror)

sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, vmin=-1, vmax=1,
            mask=mask, square=True,
            linewidths=0.5, linecolor='white',
            cbar_kws={'label': 'Pearson r'},
            ax=ax)

ax.set_title('Feature Correlation Matrix', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()
```

---

## 6.8.2 Reading the Matrix — What Matters

You're looking for three things:

**1. Features that correlate with the target.** If you're predicting `Survived`, which features have the highest absolute correlation with it? These are your most promising predictors.

```python
# Top correlations with target (if one exists)
target = 'Survived'
target_corr = corr[target].drop(target).abs().sort_values(ascending=False)
print("=== Correlation with target ===")
print(target_corr)
```

**2. Features that correlate with each other (multicollinearity).** If `feature_A` and `feature_B` have |r| > 0.8, they carry nearly the same information. In linear models, this causes instability. In any model, one of them is probably redundant.

```python
# Find highly correlated feature pairs
high_corr_pairs = []
for i in range(len(corr.columns)):
    for j in range(i + 1, len(corr.columns)):
        if abs(corr.iloc[i, j]) > 0.7:
            high_corr_pairs.append({
                'Feature 1': corr.columns[i],
                'Feature 2': corr.columns[j],
                'Correlation': round(corr.iloc[i, j], 3)
            })
if high_corr_pairs:
    print(pd.DataFrame(high_corr_pairs))
else:
    print("No highly correlated pairs (|r| > 0.7) found.")
```

**3. Surprises.** A correlation you didn't expect — or a _lack_ of correlation where you expected one. These are the insights EDA is designed to surface. "Interesting — I assumed income would predict churn, but the correlation is 0.03. Maybe churn is driven by product usage, not ability to pay."

---

## 6.8.3 Limitations of Pearson Correlation

### Pass 1: Plain Language

Pearson correlation catches one pattern and one pattern only: _straight-line_ relationships. If X goes up and Y goes up at a constant rate, Pearson sees it. If X goes up and Y goes up _then back down_ (a curve), Pearson might say "no relationship" even though there clearly is one.

### Pass 2: Technical

Pearson's r measures the strength and direction of the _linear_ association between two variables. It ranges from −1 to +1. A parabolic relationship (y = x²), a circular pattern, or a step function can all yield r ≈ 0 despite having a strong, obvious pattern. Pearson also assumes:
- Both variables are continuous
- The relationship is linear
- There are no extreme outliers (which can inflate or deflate r)

For non-linear relationships, consider Spearman's rank correlation (`df.corr(method='spearman')`), which measures _monotonic_ relationships — "as X increases, Y tends to increase (or decrease)" — without requiring linearity.

### Pass 3: Production Reality

In real datasets, the interesting relationships are often non-linear. A customer's probability of churning might be flat from 0–3 months, then spike between 3–6 months, then flatten again. Pearson sees this as moderate at best. Scatter plots catch it instantly. That's why the correlation matrix is a _screening_ tool, not the final answer. Always follow up interesting (and surprisingly uninteresting) correlations with scatter plots.

> **Quick Check:** Two features have Pearson r = 0.05. Can you conclude they're unrelated? No — they might have a strong non-linear relationship that Pearson can't detect. Plot them before concluding anything.

---

# 6.9 Step 7 — Feature Relationships

---

The correlation matrix gave you a 30,000-foot view. Now you zoom in on the interesting pairs — and on the relationships that correlation can't capture (categorical vs numeric, categorical vs categorical).

## 6.9.1 Numeric vs Numeric

For pairs that looked interesting in the correlation matrix:

```python
# Scatter plot with trend line for specific pairs
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Example: three pairs worth investigating
pairs = [('Age', 'Fare'), ('SibSp', 'Parch'), ('Age', 'Survived')]

for ax, (x, y) in zip(axes, pairs):
    ax.scatter(df[x], df[y], alpha=0.4, s=20, color='#1976D2', edgecolors='white')
    ax.set_xlabel(x, fontsize=11)
    ax.set_ylabel(y, fontsize=11)
    ax.set_title(f'{x} vs {y}', fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
```

Look for: linear trends, clusters, curves, outliers that break the pattern, and _nothing_ (a random cloud means no relationship).

---

## 6.9.2 Categorical vs Numeric (The Money Relationships)

These are often the most revealing relationships in EDA, and they're the ones Pearson correlation completely misses — because one variable isn't numeric.

"Does survival rate differ by passenger class?" "Does salary differ by department?" "Does conversion rate differ by traffic source?" These are all categorical-vs-numeric questions.

```python
# Group by category, show distribution of numeric feature
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# --- Box plot: Fare by Pclass ---
df.boxplot(column='Fare', by='Pclass', ax=axes[0])
axes[0].set_title('Fare by Passenger Class', fontweight='bold')
axes[0].set_xlabel('Class')
axes[0].set_ylabel('Fare (£)')

# --- Bar plot: Survival rate by Sex ---
survival_by_sex = df.groupby('Sex')['Survived'].mean()
survival_by_sex.plot(kind='bar', ax=axes[1], color=['#1976D2', '#E91E63'],
                     edgecolor='white')
axes[1].set_title('Survival Rate by Sex', fontweight='bold')
axes[1].set_ylabel('Survival Rate')
axes[1].set_ylim(0, 1)
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)

# --- Violin plot: Age by Survived ---
survived_ages = df[df['Survived'] == 1]['Age'].dropna()
died_ages = df[df['Survived'] == 0]['Age'].dropna()
parts = axes[2].violinplot([died_ages, survived_ages], positions=[0, 1],
                           showmedians=True)
axes[2].set_xticks([0, 1])
axes[2].set_xticklabels(['Died', 'Survived'])
axes[2].set_title('Age Distribution by Survival', fontweight='bold')
axes[2].set_ylabel('Age')

for ax in axes:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.suptitle('Feature Relationships — Categorical vs Numeric',
             fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()
```

The grouped bar chart for survival by sex is often more insightful than any correlation coefficient. It might show that female survival rate is 74% while male is 19% — the single strongest predictor in the dataset. No amount of Pearson r would tell you this, because "Sex" is categorical.

---

## 6.9.3 Categorical vs Categorical

For two categorical features, a **cross-tabulation** (contingency table) shows how categories co-occur:

```python
# Cross-tab: Survival by Class and Sex
ct = pd.crosstab(df['Pclass'], df['Sex'], values=df['Survived'],
                 aggfunc='mean').round(2)
print(ct)

# Visualize as a heatmap
fig, ax = plt.subplots(figsize=(6, 4))
sns.heatmap(ct, annot=True, fmt='.0%', cmap='RdYlGn', center=0.5,
            linewidths=1, linecolor='white', ax=ax)
ax.set_title('Survival Rate by Class × Sex', fontweight='bold')
plt.tight_layout()
plt.show()
```

This cross-tab might reveal: 1st-class females survived at 97%, while 3rd-class males survived at 14%. The interaction of two features (class × sex) is far more revealing than either feature alone. This kind of finding is what EDA is for — it generates hypotheses that drive your modeling strategy.

---

# 6.10 Step 8 — Business Insights

---

## 6.10.1 Moving From Patterns to Meaning

This is where many beginners stop. They've made the charts, they've run the statistics, they've identified correlations. And then they write: "The data has 891 rows and 12 columns. The age distribution is right-skewed. There is a negative correlation between Pclass and Fare."

That's a description, not an insight.

An **insight** connects a pattern to _meaning_ — what it implies about the real world:

| Description (weak) | Insight (strong) |
|---|---|
| "74% of females survived" | "The 'women and children first' protocol was enforced — sex is the strongest predictor of survival, more than wealth or age" |
| "Fare and Pclass are negatively correlated" | "Fare is essentially a proxy for class — including both in a model would be redundant" |
| "3rd-class passengers have 25% missing ages" | "The missing ages are not random — 3rd-class passengers likely had less documentation, so using a global median to fill ages would overestimate 3rd-class ages" |

The leap from pattern to insight requires domain knowledge, curiosity, and the willingness to ask "so what?"

---

## 6.10.2 The Three Types of EDA Findings

Every EDA finding falls into one of three categories:

**1. Data quality issues** — problems to fix before modeling.
- Missing values that follow a pattern
- Duplicate rows from a data loading error
- A column stored as the wrong type
- Impossible values (negative ages, dates in the future)

**2. Feature insights** — knowledge that shapes your modeling strategy.
- Feature X is highly correlated with the target → likely useful
- Features X and Y are highly correlated with each other → multicollinearity; consider dropping one
- Feature Z has 90% zeros → may need special handling or transformation
- The target is highly imbalanced → need stratified sampling, class weights, or resampling

**3. Business hypotheses** — questions the data raises but doesn't definitively answer.
- "3rd-class passengers had much lower survival rates — was this due to cabin location, or were they prevented from reaching lifeboats?"
- "Customers who contact support more often have higher churn — does support _cause_ churn, or do unhappy customers both contact support and churn?"

Type 1 drives your cleaning decisions. Type 2 drives your feature engineering. Type 3 drives further investigation or stakeholder conversations. All three are valuable outputs of EDA.

---

# 6.11 Step 9 — Visualization for Communication

---

## 6.11.1 Exploration Charts vs Communication Charts

During EDA, you make _many_ charts — quick, rough, for your own understanding. Most of them get thrown away. They served their purpose: you saw the pattern, formed the hypothesis, moved on.

But when it's time to share your findings, you need _communication charts_ — polished, clear, with titles that state the finding (not just the variable name), annotations that guide the viewer's eye, and only the data that supports the story.

| Exploration chart | Communication chart |
|---|---|
| Title: "Age" | Title: "Children under 10 had 60% survival rate — twice the adult average" |
| Raw scatter plot, 891 points, no annotations | Scatter plot with key clusters circled and labeled |
| 12 subplots crammed into one figure | 3 carefully chosen charts that tell the story |
| Axis labels: column names | Axis labels: human-readable with units |

> **Callback to Visualization (Module 5):** You learned about the data-ink ratio, direct labeling, and the three-act story structure (context → evidence → insight). This is where you apply those principles to your EDA findings.

---

## 6.11.2 The EDA Dashboard

After completing your exploration, consider creating a single dashboard that summarizes the key findings. This is not a dump of every chart you made — it's a curated selection of 4–6 charts that together tell the story of the dataset.

```python
# Template: 2×3 dashboard layout for EDA summary
fig = plt.figure(figsize=(20, 12))

# 1. Target distribution
ax1 = fig.add_subplot(2, 3, 1)
# ... target variable bar chart or histogram

# 2. Most important relationship
ax2 = fig.add_subplot(2, 3, 2)
# ... the strongest predictor vs target

# 3. Second most important relationship
ax3 = fig.add_subplot(2, 3, 3)
# ... another key relationship

# 4. Distribution of a key feature
ax4 = fig.add_subplot(2, 3, 4)
# ... histogram or violin of an informative feature

# 5. Correlation heatmap (subset of top features)
ax5 = fig.add_subplot(2, 3, 5)
# ... focused heatmap, not the full matrix

# 6. Missing value summary or key cross-tab
ax6 = fig.add_subplot(2, 3, 6)
# ... missing value bar chart or survival by class × sex heatmap

fig.suptitle('EDA Summary — [Dataset Name]', fontsize=18, fontweight='bold')
plt.tight_layout()
plt.show()
```

---

# 6.12 Step 10 — The EDA Report

---

## 6.12.1 What Goes in an EDA Report

The EDA report is the _deliverable_. It's what you hand to your team, your manager, or your future self before moving to modeling. A good EDA report answers:

1. **What is the data?** Size, source, time period, what each row represents.
2. **What problems did you find?** Missing values, duplicates, type issues, outliers.
3. **What did you learn about the features?** Distributions, key patterns, cardinality.
4. **What relationships did you discover?** Correlations, group differences, interactions.
5. **What do you recommend?** Which features to keep, which to transform, which to drop. What cleaning decisions to make. What modeling approach the data supports.

---

## 6.12.2 Report Template

```markdown
# EDA Report — [Dataset Name]

## 1. Dataset Overview
- Source: [where the data came from]
- Size: [rows × columns]
- Time period: [date range, if applicable]
- Each row represents: [what one observation is]
- Target variable: [name and type (binary/continuous/multi-class)]

## 2. Data Quality
- Missing values: [summary — which columns, how much, pattern]
- Duplicates: [count, action taken]
- Type issues: [any columns stored as wrong types]
- Decisions made: [what was dropped, imputed, or flagged]

## 3. Feature Summary
- [Table: feature name, type, unique values, missing %, notes]

## 4. Key Findings
### Finding 1: [Title that states the insight]
[Chart + 2-3 sentence explanation]

### Finding 2: [Title]
[Chart + explanation]

### Finding 3: [Title]
[Chart + explanation]

## 5. Feature Relationships
- Strongest predictors of target: [list with correlation values]
- Correlated feature pairs (multicollinearity): [list]
- Surprising non-relationships: [any expected correlations that didn't exist]

## 6. Recommendations
- Features to use in modeling: [list]
- Features to drop or transform: [list with reasons]
- Suggested imputation strategy: [brief]
- Class imbalance handling: [if applicable]
- Suggested next steps: [further analysis, modeling approach]
```

This template is a starting point. Adapt it to your audience: a technical team needs the details; a business stakeholder needs the key findings and recommendations, not the code.

---

# 6.13 Full Worked Example — The Titanic Dataset

---

Now we put it all together. We'll run the complete EDA workflow on the Titanic dataset — the most-used introductory dataset in data science. It's small enough to walk through step by step but rich enough to demonstrate every EDA technique.

**Why Titanic?** It's a real dataset with real messiness: missing values, mixed data types, feature interactions, class imbalance, and genuine human stories behind the numbers. The question is binary classification: who survived the sinking?

---

## 6.13.1 Step 1 — First Contact

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
# Available via seaborn's built-in datasets, or from Kaggle
df = sns.load_dataset('titanic')

# --- Shape ---
print(f"Rows: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]}")
```

```
Rows: 891
Columns: 15
```

```python
# --- What does a row look like? ---
df.head()
```

| survived | pclass | sex | age | sibsp | parch | fare | embarked | class | who | adult_male | deck | embark_town | alive | alone |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 3 | male | 22.0 | 1 | 0 | 7.25 | S | Third | man | True | NaN | Southampton | no | False |
| 1 | 1 | female | 38.0 | 1 | 0 | 71.28 | C | First | woman | False | C | Cherbourg | yes | False |
| 0 | 3 | male | 26.0 | 0 | 0 | 7.93 | S | Third | man | True | NaN | Southampton | no | True |
| 1 | 1 | female | 35.0 | 1 | 0 | 53.10 | S | First | woman | False | C | Southampton | yes | False |
| 0 | 3 | male | 35.0 | 0 | 0 | 8.05 | S | Third | man | True | NaN | Southampton | no | True |

```python
# --- Column info ---
df.info()
```

```
 #   Column       Non-Null Count  Dtype   
---  ------       --------------  -----   
 0   survived     891 non-null    int64   
 1   pclass       891 non-null    int64   
 2   sex          891 non-null    object  
 3   age          714 non-null    float64  ← 177 missing
 4   sibsp        891 non-null    int64   
 5   parch        891 non-null    int64   
 6   fare         891 non-null    float64 
 7   embarked     889 non-null    object   ← 2 missing
 8   class        891 non-null    category
 9   who          891 non-null    object  
 10  adult_male   891 non-null    bool    
 11  deck         203 non-null    object   ← 688 missing! (77%)
 12  embark_town  889 non-null    object   ← 2 missing
 13  alive        891 non-null    object  
 14  alone        891 non-null    bool    
```

**Immediate observations:**
- 891 passengers, 15 columns
- `age` is missing for 177 passengers (19.9%) — significant
- `deck` is missing for 688 passengers (77.2%) — probably too sparse to use directly
- `embarked` / `embark_town` are missing only 2 values — trivial
- Some columns look redundant: `class` mirrors `pclass`, `alive` mirrors `survived`, `embark_town` mirrors `embarked`

```python
# --- The five questions ---
# 1. What does one row represent? → One passenger on the Titanic
# 2. Target variable? → survived (0/1 binary)
# 3. Time span? → One event (April 15, 1912)
# 4. Source? → Titanic passenger manifest, cleaned by data science community
# 5. Domain context? → Maritime disaster, "women and children first" protocol
```

---

## 6.13.2 Step 2 — Data Quality

```python
# --- Missing values ---
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(1)
missing_report = pd.DataFrame({'Count': missing, '%': missing_pct})
print(missing_report[missing_report['Count'] > 0].sort_values('%', ascending=False))
```

```
             Count     %
deck           688  77.2
age            177  19.9
embarked         2   0.2
embark_town      2   0.2
```

**Decisions:**
- **`deck`** — 77% missing. Too much to impute reliably. We'll note it but likely drop it for modeling. (Though the _fact_ that deck is missing might itself be informative — 3rd-class passengers probably didn't have recorded cabins.)
- **`age`** — 20% missing. Worth investigating _who_ has missing ages.
- **`embarked`** / **`embark_town`** — only 2 missing. Fill with the mode (most common port).

```python
# --- Who has missing ages? ---
print("Missing ages by class:")
print(df.groupby('pclass')['age'].apply(lambda x: x.isnull().mean() * 100).round(1))

print("\nMissing ages by sex:")
print(df.groupby('sex')['age'].apply(lambda x: x.isnull().mean() * 100).round(1))
```

```
Missing ages by class:
pclass
1     7.7
2    11.5
3    29.3

Missing ages by sex:
sex
female    14.5
male      22.8
```

**Finding:** Missing ages are concentrated in 3rd class (29.3%) and among males. This is MAR (Missing At Random — the missingness depends on other observed variables). Imputing with a global median would overestimate 3rd-class ages. Group-specific imputation (median age per class and sex) is more appropriate.

```python
# --- Duplicates ---
print(f"Exact duplicates: {df.duplicated().sum()}")  # 0 — good
```

```python
# --- Redundant columns ---
# class == pclass (just formatted differently)
# alive == survived (just "yes"/"no" instead of 1/0)
# embark_town == embarked (full name vs abbreviation)
# who is derived from sex and age

# Keep: survived, pclass, sex, age, sibsp, parch, fare, embarked, alone
# Drop: class, who, adult_male, deck, embark_town, alive
df_clean = df.drop(columns=['class', 'who', 'adult_male', 'deck',
                             'embark_town', 'alive'])
print(f"Reduced to {df_clean.shape[1]} columns")
```

---

## 6.13.3 Step 3 — Feature Understanding

```python
# Feature classification
features = {
    'survived': 'Binary target (0/1)',
    'pclass': 'Ordinal (1=1st, 2=2nd, 3=3rd)',
    'sex': 'Binary categorical (male/female)',
    'age': 'Continuous numeric',
    'sibsp': 'Discrete numeric (# siblings/spouses aboard)',
    'parch': 'Discrete numeric (# parents/children aboard)',
    'fare': 'Continuous numeric (ticket price in £)',
    'embarked': 'Nominal categorical (C/Q/S)',
    'alone': 'Binary (True/False)'
}

for feat, desc in features.items():
    print(f"  {feat:12s} → {desc}")
```

```python
# --- Summary statistics ---
print(df_clean.describe().T[['mean', '50%', 'std', 'min', 'max']])
```

```
          mean     50%      std   min      max
survived  0.38    0.00     0.49   0.0     1.0
pclass    2.31    3.00     0.84   1.0     3.0
age      29.70   28.00    14.53   0.42   80.0
sibsp     0.52    0.00     1.10   0.0     8.0
parch     0.38    0.00     0.81   0.0     6.0
fare     32.20   14.45    49.69   0.0   512.3
```

**Key observations:**
- **`survived`**: mean = 0.38, meaning 38% survived. The target is moderately imbalanced (but not extreme).
- **`pclass`**: mean = 2.31, median = 3 → more 3rd-class passengers than 1st or 2nd.
- **`age`**: mean (29.7) ≈ median (28.0) → roughly symmetric. Range 0.42 to 80 — includes infants.
- **`fare`**: mean (32.2) >> median (14.45) → heavily right-skewed. Some passengers paid far more than the typical fare.
- **`sibsp`** and **`parch`**: most values are 0 (median = 0), max = 8 and 6 respectively.

---

## 6.13.4 Step 4 — Distributions

```python
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Age distribution
axes[0, 0].hist(df_clean['age'].dropna(), bins=30, color='#1976D2', edgecolor='white')
axes[0, 0].axvline(df_clean['age'].mean(), color='#E53935', linestyle='--', label='Mean')
axes[0, 0].axvline(df_clean['age'].median(), color='#43A047', linestyle='-', label='Median')
axes[0, 0].set_title('Age Distribution', fontweight='bold')
axes[0, 0].legend()

# Fare distribution
axes[0, 1].hist(df_clean['fare'], bins=50, color='#E65100', edgecolor='white')
axes[0, 1].set_title('Fare Distribution (right-skewed)', fontweight='bold')

# Fare after log transform
axes[0, 2].hist(np.log1p(df_clean['fare']), bins=30, color='#2E7D32', edgecolor='white')
axes[0, 2].set_title('log(Fare + 1) — More Normal', fontweight='bold')

# Survived (target)
df_clean['survived'].value_counts().plot(kind='bar', ax=axes[1, 0],
    color=['#E53935', '#43A047'], edgecolor='white')
axes[1, 0].set_title(f"Survived (38% yes, 62% no)", fontweight='bold')
axes[1, 0].set_xticklabels(['Died (0)', 'Survived (1)'], rotation=0)

# Pclass distribution
df_clean['pclass'].value_counts().sort_index().plot(kind='bar', ax=axes[1, 1],
    color='#1976D2', edgecolor='white')
axes[1, 1].set_title('Passenger Class Distribution', fontweight='bold')
axes[1, 1].set_xticklabels(['1st', '2nd', '3rd'], rotation=0)

# Embarked distribution
df_clean['embarked'].value_counts().plot(kind='bar', ax=axes[1, 2],
    color='#AB47BC', edgecolor='white')
axes[1, 2].set_title('Port of Embarkation', fontweight='bold')
axes[1, 2].set_xticklabels(['Southampton', 'Cherbourg', 'Queenstown'], rotation=0)

for row in axes:
    for ax in row:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

plt.suptitle('Titanic — Feature Distributions', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Findings:**
- **Age** is roughly symmetric around 28–30, with a small bump at ages 0–5 (children). Mean ≈ median confirms this.
- **Fare** is _extremely_ right-skewed — most fares are under £20, but a few reach £500+. A log transform makes it much more normal, which will benefit linear models.
- **Target imbalance** — 38%/62% is moderate. Not severe enough to require heavy resampling, but worth considering stratified cross-validation.
- **Most passengers** boarded at Southampton (S), with a smaller contingent from Cherbourg (C) and a handful from Queenstown (Q).
- **3rd class dominates** — over half the passengers. The class distribution isn't balanced, which matters for group-level analyses.

---

## 6.13.5 Step 5 — Outliers

```python
# Box plots for numeric features
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
numeric_features = ['age', 'fare', 'sibsp', 'parch']

for i, col in enumerate(numeric_features):
    axes[i].boxplot(df_clean[col].dropna(), vert=True, patch_artist=True,
                    boxprops=dict(facecolor='#BBDEFB'),
                    medianprops=dict(color='#E53935', linewidth=2),
                    flierprops=dict(marker='o', markerfacecolor='#E53935',
                                    markersize=4, alpha=0.5))
    axes[i].set_title(col, fontweight='bold')
    axes[i].spines['top'].set_visible(False)
    axes[i].spines['right'].set_visible(False)

plt.suptitle('Outlier Detection — Box Plots', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Findings:**
- **Fare** has extreme outliers (£500+ when the median is £14). Let's investigate:

```python
# Who paid > £300?
print(df_clean[df_clean['fare'] > 300][['pclass', 'sex', 'age', 'fare', 'embarked']])
```

They're all 1st-class passengers. These are genuine — wealthy passengers paid premium fares. Not errors; legitimate data. We wouldn't remove them, but we'd note that fare is heavily skewed and a log transform would help.

- **SibSp** — one passenger has 8 siblings/spouses. Real (large families existed), but unusual. Keep it.
- **Age** — the youngest is 0.42 (5 months old). The oldest is 80. Both are genuine.

---

## 6.13.6 Step 6 — Correlation Analysis

```python
corr = df_clean.select_dtypes(include=np.number).corr()

fig, ax = plt.subplots(figsize=(8, 6))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, mask=mask, square=True,
            linewidths=0.5, linecolor='white', ax=ax)
ax.set_title('Correlation Matrix — Titanic', fontweight='bold')
plt.tight_layout()
plt.show()
```

**Key correlations:**
- **`survived` ↔ `fare`: +0.26** — positive (higher fare → more likely to survive). Moderate.
- **`survived` ↔ `pclass`: −0.34** — negative (higher class _number_ = lower class → less survival). This is the strongest numeric correlation with the target.
- **`pclass` ↔ `fare`: −0.55** — expected: 1st-class tickets cost more.
- **`sibsp` ↔ `parch`: +0.41** — expected: larger families have both siblings and parents aboard.

**What's missing from the matrix?** Sex! Because `sex` is categorical, Pearson correlation can't measure it. But we already suspect it's the _strongest_ predictor. The correlation matrix is a _partial_ view — categorical features need their own analysis.

---

## 6.13.7 Step 7 — Feature Relationships

This is the heart of the Titanic EDA. Let's investigate the key relationships:

### Survival by Sex

```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# --- Sex ---
survival_by_sex = df_clean.groupby('sex')['survived'].mean()
bars = axes[0].bar(survival_by_sex.index, survival_by_sex.values,
                   color=['#1976D2', '#E91E63'], edgecolor='white')
axes[0].set_title('Survival Rate by Sex', fontweight='bold')
axes[0].set_ylabel('Survival Rate')
axes[0].set_ylim(0, 1)
for bar, val in zip(bars, survival_by_sex.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{val:.0%}', ha='center', fontweight='bold')

# --- Class ---
survival_by_class = df_clean.groupby('pclass')['survived'].mean()
bars = axes[1].bar(['1st', '2nd', '3rd'], survival_by_class.values,
                   color=['#FFD700', '#C0C0C0', '#CD7F32'], edgecolor='white')
axes[1].set_title('Survival Rate by Class', fontweight='bold')
axes[1].set_ylabel('Survival Rate')
axes[1].set_ylim(0, 1)
for bar, val in zip(bars, survival_by_class.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{val:.0%}', ha='center', fontweight='bold')

# --- Embarked ---
survival_by_port = df_clean.groupby('embarked')['survived'].mean()
bars = axes[2].bar(survival_by_port.index, survival_by_port.values,
                   color=['#AB47BC', '#26A69A', '#FF7043'], edgecolor='white')
axes[2].set_title('Survival Rate by Port', fontweight='bold')
axes[2].set_ylabel('Survival Rate')
axes[2].set_ylim(0, 1)
for bar, val in zip(bars, survival_by_port.values):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{val:.0%}', ha='center', fontweight='bold')

for ax in axes:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.suptitle('Titanic — Who Survived?', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Findings:**
- **Sex** is the dominant factor: ~74% of women survived vs ~19% of men. The "women and children first" protocol was real and strongly enforced.
- **Class** matters: 1st class ~63%, 2nd ~47%, 3rd ~24%. Wealth and location on the ship dramatically affected survival odds.
- **Port** shows differences (Cherbourg ~55%, Southampton ~34%, Queenstown ~39%), but this likely reflects _who_ boarded where — Cherbourg had more 1st-class passengers.

### The Interaction: Class × Sex

```python
# The most revealing cross-tab
ct = pd.crosstab(df_clean['pclass'], df_clean['sex'],
                 values=df_clean['survived'], aggfunc='mean').round(3)
print(ct)
```

```
sex     female   male
pclass               
1        0.968  0.369
2        0.921  0.157
3        0.500  0.135
```

This is the single most important finding in the dataset:
- **1st-class women:** 97% survival. Nearly every one survived.
- **3rd-class men:** 14% survival. Most died.
- **The gap:** From 97% to 14%, depending on just two features. Sex and class together explain most of the survival pattern.
- **3rd-class women** had only 50% survival — much lower than 1st-class women's 97%. So the "women first" protocol wasn't applied equally across classes.

### Age and Survival

```python
fig, ax = plt.subplots(figsize=(12, 6))

# Histogram of age, split by survival
ax.hist(df_clean[df_clean['survived'] == 0]['age'].dropna(), bins=30,
        alpha=0.6, color='#E53935', edgecolor='white', label='Died')
ax.hist(df_clean[df_clean['survived'] == 1]['age'].dropna(), bins=30,
        alpha=0.6, color='#43A047', edgecolor='white', label='Survived')
ax.axvline(x=10, color='gray', linestyle='--', alpha=0.7, label='Age 10 threshold')
ax.set_title('Age Distribution by Survival', fontsize=15, fontweight='bold')
ax.set_xlabel('Age')
ax.set_ylabel('Count')
ax.legend(fontsize=11, frameon=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.show()
```

```python
# Children vs adults survival
df_clean['is_child'] = df_clean['age'] < 10
print(df_clean.groupby('is_child')['survived'].mean())
```

```
is_child
False    0.362
True     0.612
```

**Finding:** Children under 10 had a 61% survival rate — nearly double the adult rate (36%). The "women and children first" protocol extended to actual children. However, this effect interacts with class: 3rd-class children had lower survival than 1st-class children.

### Family Size and Survival

```python
df_clean['family_size'] = df_clean['sibsp'] + df_clean['parch'] + 1  # +1 for the passenger

survival_by_family = df_clean.groupby('family_size')['survived'].mean()

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(survival_by_family.index, survival_by_family.values,
              color='#1976D2', edgecolor='white')
ax.set_title('Survival Rate by Family Size', fontweight='bold')
ax.set_xlabel('Family Size (including self)')
ax.set_ylabel('Survival Rate')
ax.set_ylim(0, 0.8)
ax.set_xticks(range(1, 12))

for bar, val in zip(bars, survival_by_family.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{val:.0%}', ha='center', fontsize=9, fontweight='bold')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.show()
```

**Finding:** Solo travelers (family_size = 1) had ~30% survival. Small families (2–4) had 50–72% survival — the highest rates. Large families (5+) had very low survival (under 20%). This makes intuitive sense: solo travelers had no one to help them, and very large families had difficulty staying together and reaching lifeboats.

This is a non-linear relationship — survival goes _up_ with family size, then back _down_. A linear model wouldn't capture this without feature engineering (e.g., creating "small family" as a binary feature).

---

## 6.13.8 Step 8 — Business Insights

Let's synthesize what we've learned into actionable findings:

**Data Quality Issues:**
1. `age` is missing for 20% of passengers, concentrated in 3rd class. Impute with group-specific medians (by class and sex), not a global median.
2. `deck` is 77% missing — too sparse to use directly. But the _absence_ of a deck record correlates with class (3rd-class passengers weren't recorded) and could be used as a binary feature (`has_deck_record`).
3. `embarked` has 2 missing values — fill with mode (Southampton).

**Feature Insights:**
1. **Sex** is the strongest predictor. Build models that can capture this effect (it's categorical, so it needs encoding).
2. **Pclass** is the second strongest. It's ordinal — can be used as-is or one-hot encoded.
3. **Fare** is highly right-skewed. Apply log transform for linear models.
4. **Family size** (sibsp + parch + 1) has a non-linear effect on survival. Consider creating bins or polynomial features.
5. `fare` and `pclass` are correlated (r = −0.55). Consider dropping one in linear models to reduce multicollinearity.
6. `class`, `alive`, `who`, `adult_male`, and `embark_town` are redundant with other columns. Drop them.

**Hypotheses Generated:**
1. The "women and children first" protocol was enforced, but _not equally_ across classes. 3rd-class women had only 50% survival vs 97% for 1st-class women.
2. Cherbourg passengers had higher survival partly because Cherbourg was a 1st-class boarding port — the port effect may be a proxy for class.
3. Solo travelers and very large families both had low survival — for different reasons (no support vs difficulty evacuating).

---

## 6.13.9 Step 9 — Communication Dashboard

```python
fig = plt.figure(figsize=(20, 14))

# Title
fig.suptitle('Titanic Survival Analysis — EDA Summary',
             fontsize=20, fontweight='bold', y=0.98)

# 1. Survival by Sex × Class (the headline finding)
ax1 = fig.add_subplot(2, 3, 1)
ct = pd.crosstab(df_clean['pclass'], df_clean['sex'],
                 values=df_clean['survived'], aggfunc='mean')
sns.heatmap(ct, annot=True, fmt='.0%', cmap='RdYlGn', center=0.5,
            linewidths=1, linecolor='white', ax=ax1,
            xticklabels=['Female', 'Male'],
            yticklabels=['1st', '2nd', '3rd'])
ax1.set_title('Survival Rate: Class × Sex', fontweight='bold')

# 2. Age distribution by survival
ax2 = fig.add_subplot(2, 3, 2)
ax2.hist(df_clean[df_clean['survived'] == 0]['age'].dropna(), bins=25,
         alpha=0.6, color='#E53935', edgecolor='white', label='Died')
ax2.hist(df_clean[df_clean['survived'] == 1]['age'].dropna(), bins=25,
         alpha=0.6, color='#43A047', edgecolor='white', label='Survived')
ax2.set_title('Children More Likely to Survive', fontweight='bold')
ax2.set_xlabel('Age')
ax2.legend(frameon=False)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# 3. Survival by family size
ax3 = fig.add_subplot(2, 3, 3)
survival_by_family = df_clean.groupby('family_size')['survived'].mean()
ax3.bar(survival_by_family.index, survival_by_family.values,
        color='#1976D2', edgecolor='white')
ax3.set_title('Small Families Survived Most', fontweight='bold')
ax3.set_xlabel('Family Size')
ax3.set_ylabel('Survival Rate')
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

# 4. Fare distribution (log)
ax4 = fig.add_subplot(2, 3, 4)
ax4.hist(np.log1p(df_clean['fare']), bins=30, color='#FF9800', edgecolor='white')
ax4.set_title('Fare (log scale) — Right-Skewed Raw', fontweight='bold')
ax4.set_xlabel('log(Fare + 1)')
ax4.spines['top'].set_visible(False)
ax4.spines['right'].set_visible(False)

# 5. Missing value summary
ax5 = fig.add_subplot(2, 3, 5)
missing_cols = ['deck', 'age', 'embarked']
missing_vals = [77.2, 19.9, 0.2]
colors = ['#E53935' if v > 30 else '#FF9800' if v > 5 else '#43A047' for v in missing_vals]
ax5.barh(missing_cols, missing_vals, color=colors, edgecolor='white')
ax5.set_title('Missing Values (%)', fontweight='bold')
ax5.set_xlabel('% Missing')
for i, val in enumerate(missing_vals):
    ax5.text(val + 1, i, f'{val}%', va='center', fontweight='bold')
ax5.spines['top'].set_visible(False)
ax5.spines['right'].set_visible(False)

# 6. Correlation with survival
ax6 = fig.add_subplot(2, 3, 6)
target_corr = corr['survived'].drop('survived').sort_values()
colors_corr = ['#E53935' if v < 0 else '#43A047' for v in target_corr.values]
ax6.barh(target_corr.index, target_corr.values, color=colors_corr, edgecolor='white')
ax6.set_title('Correlation with Survival', fontweight='bold')
ax6.axvline(x=0, color='gray', linewidth=0.8)
ax6.spines['top'].set_visible(False)
ax6.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
```

---

## 6.13.10 Step 10 — Final Report

Here's how the EDA report for the Titanic would read:

```markdown
# EDA Report — Titanic Passenger Survival

## 1. Dataset Overview
- Source: Titanic passenger manifest (widely used benchmark dataset)
- Size: 891 passengers × 15 columns (reduced to 9 after dropping redundant features)
- Each row: one passenger
- Target: survived (binary, 0 = died, 1 = survived)
- Class balance: 38% survived, 62% died (moderate imbalance)

## 2. Data Quality
- **age**: 20% missing, concentrated in 3rd class (29% missing) — MAR pattern.
  Recommendation: impute with median age per (pclass, sex) group.
- **deck**: 77% missing — too sparse. Drop or convert to binary has_deck_record.
- **embarked**: 2 missing — fill with mode (Southampton).
- **Redundant columns dropped**: class, alive, who, adult_male, embark_town.
- No duplicates found.

## 3. Key Findings
1. **Sex is the dominant predictor** — 74% of women survived vs 19% of men.
2. **Class amplifies sex** — 1st-class women: 97% survival. 3rd-class men: 14%.
3. **Children (under 10) had 61% survival** — nearly double the adult rate.
4. **Small families (2–4 people) survived most** — solo travelers and large families
   both had poor outcomes. This is a non-linear effect.
5. **Fare is right-skewed** (max £512, median £14). Log transform recommended for
   linear models.
6. **Fare and pclass are correlated** (r = -0.55) — potential multicollinearity.

## 4. Recommendations for Modeling
- Encode sex (binary), pclass (ordinal or one-hot), embarked (one-hot)
- Create engineered feature: family_size = sibsp + parch + 1
- Consider family_size bins: alone (1), small (2–4), large (5+)
- Apply log(fare + 1) for linear models
- Use stratified cross-validation (38/62 class split)
- Consider creating is_child (age < 10) as a binary feature
```

---

# 6.14 EDA for Different Dataset Types

---

The Titanic is a clean, small classification dataset. Real-world datasets come in many forms. Here's how the EDA workflow shifts for different data types:

| Dataset type | Key EDA differences |
|---|---|
| **Time series** (stock prices, sensor data, web traffic) | Check for trends, seasonality, stationarity. Plot time series first. Check for gaps in timestamps. Use lag plots and autocorrelation. |
| **Text data** (reviews, tweets, support tickets) | Word frequency analysis, word clouds, text length distribution. Check for language mix, encoding issues. Sentiment patterns. |
| **High-dimensional** (100+ features) | Correlation matrix becomes unwieldy — focus on target correlations. Use PCA or t-SNE for visualization. Check for feature groups. |
| **Imbalanced** (fraud, rare diseases) | Class distribution is the first thing to check. Standard accuracy is misleading. Use precision-recall curves, not ROC. |
| **Large-scale** (millions of rows) | Sample for exploration. `.describe()` and `.value_counts()` still work, but avoid plotting all points. Use aggregations. |
| **Multi-table** (relational database) | Map table relationships first. Check foreign key integrity. Watch for fan-out joins inflating counts. |

---

# 6.15 Common EDA Mistakes

---

**1. Treating EDA as a checklist.** Running `.describe()`, making a histogram, making a correlation heatmap, and calling it done. EDA is an _investigation_ — each step should generate the next question. If your EDA doesn't surprise you at least once, you're not looking hard enough.

**2. Skipping domain context.** The data says "feature_7 has a correlation of 0.3 with the target." Without domain context, you don't know if that's expected, surprising, or an artifact of how the data was collected.

**3. Not checking for data leakage.** A feature that perfectly predicts the target should make you _suspicious_, not happy. It might be derived from the target (e.g., "total_claims_paid" perfectly predicting "has_claimed" — because it was computed _after_ the claim). Leaky features produce models that look amazing in development and fail completely in production.

**4. Over-cleaning before exploring.** Some people clean the entire dataset before looking at it. But cleaning decisions should be _informed by EDA_. You need to see the missing value patterns before deciding how to impute. You need to see the distributions before deciding how to handle outliers. Explore first, clean after.

**5. Ignoring categorical features.** The correlation matrix only captures numeric-to-numeric relationships. In many datasets, the strongest predictors are categorical (sex, category, region). Use `groupby()` + aggregation and cross-tabs to explore categorical effects.

**6. Confusing correlation with causation.** "Countries with more ice cream consumption have more drowning deaths" doesn't mean ice cream causes drowning. Both are driven by a third variable (summer heat). EDA reveals _associations_, not _causes_. State your findings as associations: "X is associated with Y," not "X causes Y."

**7. Making too many charts.** If you have 50 features, you could make 50 histograms, 50 box plots, and 1,225 scatter plots. Don't. Use the correlation matrix and summary statistics to _identify_ interesting features, then deep-dive with charts on those. Quality over quantity.

---

# 6.16 Practice & Projects

---

## Tiny Practice — EDA Instincts

For each scenario, identify what your _first_ EDA step would be:

1. A dataset with 50 columns and no documentation.
2. A dataset where model accuracy is 99.9% on the test set.
3. A dataset with a "total_cost" column that has 5,000 zero values out of 50,000 rows.
4. A dataset with an "income" column that's stored as `object` type.
5. A dataset where the correlation matrix shows r = 0.95 between "feature_A" and "feature_B."

> **Answers:** 1. `df.head()`, `df.info()`, `df.describe()` — orient yourself. 2. Check for data leakage — that accuracy is suspiciously high, look for features derived from the target. 3. Investigate whether 0 means "free/no cost" or "missing" — check if zero-cost rows share other characteristics. 4. Inspect the values — likely has currency symbols ("₹1,200") or text entries preventing numeric parsing. 5. Investigate whether the features are genuinely different or just different representations of the same data (e.g., "price_usd" and "price_inr").

## Mini Project — EDA on the Titanic Dataset

Reproduce the entire walkthrough from section 6.13 yourself. Don't copy-paste — type the code, read the output, and write your own interpretation for each finding. Your goal: produce a 1-page EDA report (section 6.12.2 template) with your own words.

## Portfolio Project — Full EDA on a Kaggle Dataset

Choose one of these datasets and run a complete EDA:

1. **House Prices** (Kaggle) — 80 features, regression target. Focus on feature selection and multicollinearity.
2. **Netflix Movies & TV Shows** — Text-heavy, no target variable. Focus on content trends, genre analysis, and missing data.
3. **FIFA Players** — Many numeric features, interesting distributions (player ratings, wages). Focus on outliers and feature relationships.
4. **Sales Dataset** — Revenue, products, customers. Focus on business insights and segmentation.
5. **Healthcare Dataset** — Medical features, classification target. Focus on imbalanced classes and sensitive feature handling.

Deliverable: A Jupyter notebook with the full workflow (Steps 1–10) and a markdown EDA report. Include at least one _surprising_ finding — something you didn't expect.

## Industry-Style Project — EDA Pipeline

Build a reusable EDA function:

```python
def run_eda(df, target=None, output_dir='eda_output/'):
    """
    Automated EDA pipeline.
    - Generates summary statistics
    - Creates distribution charts for all features
    - Creates correlation heatmap
    - If target is specified: analyzes feature-target relationships
    - Saves all charts and a summary report to output_dir
    """
    pass  # your implementation
```

The function should handle any tabular dataset — not just Titanic. Test it on at least three different datasets and verify the output is useful each time.

---

# 6.17 Interview Questions

---

## Beginner

**Q: What is EDA and why is it important?**
> EDA is the process of systematically investigating a dataset before modeling to understand its structure, quality, and patterns. It's important because models don't tell you when the data is bad — they happily train on garbage. EDA catches missing values, outliers, data type issues, and leaky features _before_ they corrupt your model. It also reveals which features are likely predictive, which are redundant, and what transformations the data needs. Skipping EDA is the #1 reason data science projects fail in production.

**Q: What's the first thing you do when you get a new dataset?**
> I run `.shape`, `.head()`, `.info()`, and `.describe()` to orient myself — how many rows and columns, what the data looks like, what the data types are, how much is missing, and what the ranges are. Then I ask five contextual questions: what does one row represent, what's the target, what's the time span, where did the data come from, and what domain knowledge do I need. These take five minutes and prevent hours of confusion.

## Intermediate

**Q: How do you handle a feature that's 30% missing?**
> First, I investigate _why_ it's missing — is it MCAR, MAR, or MNAR? I check if the missingness correlates with other features. If it's MAR (e.g., missing ages concentrated in 3rd class), I impute with group-specific values (median age per class and sex, not a global median). If it's MNAR (the value itself determines missingness), I might create a binary flag "is_missing" as an additional feature, then impute the original column. I never drop 30% of the data without investigating first — that could introduce serious bias.

**Q: You see a feature with r = 0.01 correlation with the target. Do you drop it?**
> Not necessarily. Pearson r only captures linear relationships. The feature might have a strong non-linear or interaction effect. I'd plot it against the target (scatter plot or grouped bar chart) to check for non-linear patterns. I'd also check if it interacts with other features — a feature that's useless alone might become predictive when combined with another. If it's truly uninformative after these checks, then yes, I'd consider dropping it to reduce dimensionality.

## Senior

**Q: How would you structure an EDA process for a dataset with 500 features?**
> With 500 features, visual inspection of each one isn't feasible. I'd start with automated profiling: summary statistics, missing percentages, and cardinality for all features. Then I'd compute correlation with the target and sort features by absolute correlation — this immediately identifies the top 20–30 candidates. For the remaining features, I'd look for high inter-feature correlations (multicollinearity clusters) and consider PCA or mutual information for non-linear relationships. I'd also check for constant or near-constant features (zero variance), which add no information and can be dropped immediately. Only after this automated triage would I do detailed visual exploration of the most promising features. The key principle: use automation to narrow the field, then use judgment on the shortlist.

**Q: What's the difference between EDA for a batch prediction model vs a real-time serving model?**
> For batch models, EDA focuses on feature distributions, target distribution, and historical patterns — you have the full dataset at analysis time. For real-time serving, you add two critical concerns: (1) _data drift_ — do the features in production match the training distribution? You need to establish baseline distributions during EDA that you can monitor against later. (2) _feature availability_ — some features you see in historical data might not be available at prediction time (e.g., "total_purchases_this_month" isn't available on January 3rd). EDA for real-time models must audit each feature for temporal availability and ensure no future data leaks into the feature set.

---

# Key Takeaways

1. **EDA is an investigation, not a checklist.** Each observation should generate the next question. If nothing surprises you, you're not looking hard enough.

2. **Quality before quantity.** Check missing values, duplicates, type mismatches, and outliers _before_ analyzing patterns. Problems in the data corrupt every analysis built on top of them.

3. **The correlation matrix is a screening tool, not the answer.** It only captures linear numeric relationships. Follow up with scatter plots (for non-linearity) and grouped comparisons (for categorical effects). The strongest predictor might be categorical.

4. **Understand _why_ data is missing, not just _how much_.** MCAR, MAR, and MNAR lead to different imputation strategies. Investigate patterns before choosing.

5. **Never remove outliers on autopilot.** Investigate who they are. Errors should be removed. Genuine extremes should be understood and handled consciously.

6. **Insights beat descriptions.** "74% of women survived" is a description. "The 'women and children first' protocol was enforced but not equally across classes — 1st-class women had 97% survival while 3rd-class women had 50%" is an insight.

7. **Feature interactions often matter more than individual features.** Class and sex individually predict survival. Class × sex together reveal the real story.

8. **The EDA report is the deliverable.** It documents data quality issues, feature insights, and modeling recommendations. Write it for your future self or your team — not just your notebook.

9. **Domain context is not optional.** Without knowing what the data represents, you can't tell whether a pattern is expected, surprising, or an error.

10. **EDA informs everything downstream.** Feature engineering (Module 7), preprocessing pipelines (Module 8), and model selection all depend on what EDA reveals. Skip EDA and every subsequent decision is a guess.

---

## Concept Map — How It All Connects

```
  Module 2 (Statistics)     Module 3 (Pandas/Cleaning)    Module 5 (Visualization)
  ─────────────────────     ──────────────────────────     ────────────────────────
  Mean, median, std,        DataFrames, missing values,    Chart selection,
  correlation, skewness     duplicates, outlier detection  histograms, box plots,
  distributions             encoding, scaling              heatmaps, pair plots
          │                         │                              │
          └────────────────────────┼──────────────────────────────┘
                                   │
                             Module 6 (EDA)
                             ──────────────
                             Combines ALL tools into
                             one repeatable workflow:
                             investigate → understand → decide
                                   │
                         ┌─────────┼──────────┐
                         │         │          │
                     Quality    Features   Relationships
                     assessment  analysis   & interactions
                         │         │          │
                         └─────────┼──────────┘
                                   │
                             EDA Report
                             (findings + recommendations)
                                   │
                    ┌──────────────┼──────────────┐
                    ▼              ▼              ▼
              Module 7:      Module 8:      Module 9:
              Feature        Preprocessing  Statistics
              Engineering    Pipeline       for ML
```

---

## What's Coming Next

**Module 7: Feature Engineering** — EDA told you _what's in the data_. Feature engineering is where you transform that raw data into features a model can actually learn from. You'll create new features (polynomial, interaction), encode categoricals properly (one-hot, target encoding, frequency encoding), scale numerics, and extract information from dates, text, and high-cardinality columns. The decisions you made during EDA — "this feature is skewed, that pair is correlated, this categorical has 500 levels" — directly drive the engineering choices. Feature engineering is often the single biggest lever for improving model performance — more impactful than algorithm selection or hyperparameter tuning.

---

### Carry forward to next module

New terms defined in this chapter: Exploratory Data Analysis / EDA (a systematic investigation of a dataset before modeling — combining statistics, visualization, and domain knowledge to understand data structure, quality, patterns, and relationships), Univariate analysis (examining one variable at a time — its distribution, central tendency, spread, and outliers — before looking at relationships), Bivariate analysis (examining the relationship between two variables — scatter plots for numeric-numeric, grouped bar charts for categorical-numeric, cross-tabs for categorical-categorical), Multivariate analysis (examining interactions between three or more variables simultaneously — e.g., survival by class × sex), Feature classification (categorizing features as continuous numeric, discrete numeric, binary, nominal categorical, ordinal categorical, or high-cardinality — determines which analysis tools to use), Cardinality (the number of unique values in a categorical feature — low-cardinality features can be one-hot encoded, high-cardinality features need special handling), Cross-tabulation / contingency table (a table showing the frequency or proportion of combinations of two categorical variables — e.g., survival rate by class and sex), Data leakage in EDA (a feature that perfectly predicts the target because it was derived from the target or contains future information — produces artificially high accuracy that fails in production), Target imbalance / class imbalance (when one class of the target variable is much more frequent than another — e.g., 99% non-fraud, 1% fraud — standard accuracy is misleading), EDA report (a structured document summarizing dataset overview, data quality issues, key findings, feature insights, and modeling recommendations — the deliverable of the EDA process), Feature interaction (when the combined effect of two or more features is different from their individual effects — e.g., sex and class together predict survival better than either alone), MCAR / MAR / MNAR (three types of missingness: Missing Completely At Random (no pattern), Missing At Random (depends on observed columns), Missing Not At Random (depends on the missing value itself) — determines imputation strategy), Data drift (when the distribution of features in production diverges from the training distribution — detected by comparing current statistics to baselines established during EDA), Spearman rank correlation (a measure of monotonic relationship between two variables — ranges from −1 to +1 — captures non-linear but monotonic patterns that Pearson misses — computed with `df.corr(method='spearman')`), Multicollinearity (when two or more features are highly correlated with each other — causes instability in linear models and indicates redundancy — detected via correlation matrix |r| > 0.7–0.8), Log transform (applying log(x) or log(x+1) to a right-skewed feature to compress the range and make the distribution more symmetric — common preprocessing for prices, incomes, and counts).
Notation established: `df.select_dtypes(include=np.number)` to select numeric columns for batch operations, `df.select_dtypes(include='object')` for categorical columns, `pd.crosstab(row_var, col_var, values=target, aggfunc='mean')` for cross-tabulation with aggregation, `df.groupby('category')['target'].mean()` for grouped survival/conversion rates, `np.log1p(x)` as shorthand for `log(x+1)` (avoids log(0) errors), `df.corr(method='spearman')` for Spearman rank correlation, `np.triu(np.ones_like(corr, dtype=bool))` as a mask for the upper triangle of a correlation matrix.
