---
title: "Real Dataset Practice — Applying Everything"
phase: "Phase 1: Data Science Foundations — Module 10 of 10 (Capstone)"
prerequisites: "All of Phase 1: Data Literacy (1), Mathematics (2a–2c), Python/NumPy/Pandas/Cleaning (3), SQL (4), Visualization (5), EDA (6), Feature Engineering (7a–7b), Preprocessing Pipelines (8), Statistics for ML (9)"
estimated_read_time: "2–3 days (reading), 4–6 weeks (completing the practice)"
learning_objectives:
  - "10.1 — Know exactly where to find real datasets for practice and how to evaluate whether a dataset is worth your time"
  - "10.2 — Structure an EDA notebook that is portfolio-worthy, not just 'finished' — using a repeatable template and a self-grading rubric"
  - "10.3 — Complete a structured practice plan: 15–20 EDA notebooks, 10 SQL analysis projects, and 10 visualization projects — with each one deliberately targeting a different skill"
  - "10.4 — Evaluate your own work honestly using a rubric, so practice builds real skill instead of just producing notebooks"
---

# Module 10 — Real Dataset Practice

---

# Table of Contents

- [10.1 Why This Module Is Different](#101-why-this-module-is-different)
  - [10.1.1 The Practice Problem](#1011-the-practice-problem)
  - [10.1.2 What Good Practice Looks Like](#1012-what-good-practice-looks-like)
- [10.2 Where to Find Real Datasets](#102-where-to-find-real-datasets)
  - [10.2.1 Kaggle](#1021-kaggle)
  - [10.2.2 UCI Machine Learning Repository](#1022-uci-machine-learning-repository)
  - [10.2.3 Government Open Data](#1023-government-open-data)
  - [10.2.4 GitHub Datasets](#1024-github-datasets)
  - [10.2.5 Google Dataset Search](#1025-google-dataset-search)
  - [10.2.6 Other Sources Worth Knowing](#1026-other-sources-worth-knowing)
  - [10.2.7 How to Evaluate a Dataset Before Committing](#1027-how-to-evaluate-a-dataset-before-committing)
- [10.3 The EDA Notebook Template](#103-the-eda-notebook-template)
  - [10.3.1 What Separates a Good Notebook from a Bad One](#1031-what-separates-a-good-notebook-from-a-bad-one)
  - [10.3.2 The Template — Section by Section](#1032-the-template--section-by-section)
  - [10.3.3 Code Hygiene That Matters](#1033-code-hygiene-that-matters)
- [10.4 The Self-Grading Rubric](#104-the-self-grading-rubric)
  - [10.4.1 Why You Need a Rubric](#1041-why-you-need-a-rubric)
  - [10.4.2 The Rubric](#1042-the-rubric)
  - [10.4.3 How to Use It](#1043-how-to-use-it)
- [10.5 The 15–20 EDA Notebook Plan](#105-the-1520-eda-notebook-plan)
  - [10.5.1 The Progression — Not Random, Deliberate](#1051-the-progression--not-random-deliberate)
  - [10.5.2 Tier 1: Foundation (Notebooks 1–5)](#1052-tier-1-foundation-notebooks-15)
  - [10.5.3 Tier 2: Breadth (Notebooks 6–12)](#1053-tier-2-breadth-notebooks-612)
  - [10.5.4 Tier 3: Depth and Portfolio (Notebooks 13–20)](#1054-tier-3-depth-and-portfolio-notebooks-1320)
- [10.6 The 10 SQL Analysis Projects](#106-the-10-sql-analysis-projects)
  - [10.6.1 SQL Practice — What Actually Builds Skill](#1061-sql-practice--what-actually-builds-skill)
  - [10.6.2 The 10 Projects](#1062-the-10-projects)
- [10.7 The 10 Visualization Projects](#107-the-10-visualization-projects)
  - [10.7.1 Why Separate Visualization Projects?](#1071-why-separate-visualization-projects)
  - [10.7.2 The 10 Projects](#1072-the-10-projects)
- [10.8 Building a Portfolio That Actually Works](#108-building-a-portfolio-that-actually-works)
  - [10.8.1 What Hiring Managers Actually Look At](#1081-what-hiring-managers-actually-look-at)
  - [10.8.2 The Portfolio Structure](#1082-the-portfolio-structure)
- [10.9 Common Mistakes in Practice](#109-common-mistakes-in-practice)
- [10.10 The Phase 1 Finish Line](#1010-the-phase-1-finish-line)
  - [10.10.1 Self-Assessment Checklist](#10101-self-assessment-checklist)
  - [10.10.2 What's Coming in Phase 2](#10102-whats-coming-in-phase-2)
- [Key Takeaways](#key-takeaways)
- [Phase 1 Concept Map — Everything Connected](#phase-1-concept-map--everything-connected)
- [Carry Forward to Next Module](#carry-forward-to-next-module)

---

You know the tools. You've read nine modules covering data literacy, math, Python, SQL, visualization, EDA, feature engineering, preprocessing pipelines, and inferential statistics. You can define a p-value, build a scikit-learn pipeline, compute a correlation matrix, and explain the difference between standardization and normalization.

But knowing the recipe isn't the same as cooking.

You've seen this in every skill you've ever learned. Reading about swimming strokes doesn't make you a swimmer. Watching someone play guitar doesn't give you calluses. You need *hours* of deliberate practice — not passive repetition, but focused work where each session targets something specific, and you evaluate whether you actually got better.

This module is that bridge. No new concepts. No new tools. Instead: a concrete plan for applying everything from Phase 1 to real data, structured so that each project builds a specific skill, with a rubric so you can honestly evaluate your own work instead of just counting notebooks completed.

The goal is not "finish 20 notebooks." The goal is: *sit down with any unfamiliar dataset and produce a complete, insightful, well-structured analysis without guidance.* The notebooks are evidence that you can do this — not the goal itself.

---

# 10.1 Why This Module Is Different

---

## 10.1.1 The Practice Problem

Most people practice wrong. Here's how it usually goes:

1. Find a dataset on Kaggle.
2. Run `df.head()`, `df.describe()`, `df.info()`.
3. Make a correlation heatmap.
4. Make a few histograms.
5. Call it "EDA" and move on.

Twenty notebooks like this don't build skill. They build *the illusion of skill* — you've repeated the same five commands twenty times without ever pushing into the parts that are hard for you. It's like practicing guitar by playing the same easy song fifty times instead of working on the chord transitions that trip you up.

The opposite mistake is equally common: starting a massive, ambitious project ("I'll analyze the entire NYC taxi dataset and build a full dashboard"), getting stuck three hours in, and abandoning it. You learn nothing from an unfinished project except frustration.

---

## 10.1.2 What Good Practice Looks Like

Good practice has three properties:

**1. It's targeted.** Each session focuses on a specific skill you're developing. "Today I'm practicing handling messy categorical data with high cardinality" is better than "today I'll do another EDA notebook."

**2. It's uncomfortable.** If you never get stuck, you're not learning — you're performing. The point of practice is to find the edges of your ability and push past them. If you can finish a notebook without looking anything up, choose a harder dataset.

**3. It's evaluated.** After each notebook, you need an honest answer to: "Did I actually produce something good, or did I just finish?" A rubric gives you that answer.

```mermaid
flowchart LR
    A["Pick dataset\n(targeted at a\nspecific skill)"] --> B["Do the work\n(get stuck,\nlook things up)"]
    B --> C["Self-evaluate\n(rubric: what's\ngood, what's weak?)"]
    C --> D["Identify gaps\n(what tripped\nme up?)"]
    D --> A

    style A fill:#1565C0,color:#fff
    style B fill:#E65100,color:#fff
    style C fill:#2E7D32,color:#fff
    style D fill:#6A1B9A,color:#fff
```

This is a feedback loop. Each cycle makes you genuinely better at something — not just more familiar with `pandas`.

---

# 10.2 Where to Find Real Datasets

---

## 10.2.1 Kaggle

**What it is:** The largest data science community. Millions of datasets, competitions, and notebooks (called "kernels") shared by other practitioners.

**URL:** https://www.kaggle.com/datasets

**Strengths:**
- Enormous variety — every domain from healthcare to sports to finance
- Community notebooks let you see how other people approached the same data (look at these *after* your own analysis, not before)
- Competitions provide structured problems with leaderboards
- Datasets often come with context: descriptions, column explanations, and starter notebooks

**How to use it well:**
- Browse by "Usability" score (higher is better — means the dataset has good documentation)
- Start with datasets tagged "Beginner" or "Getting Started"
- Use the "Code" tab to see community approaches *after* you've completed your own analysis — comparing your approach to others is one of the best learning tools available

**Best datasets to start with:**

| Dataset | Why it's good for practice |
|---|---|
| Titanic | Small, clean enough, mixed types, clear target variable |
| House Prices | Numeric-heavy, requires feature engineering, good for pipeline practice |
| Netflix Movies and TV Shows | Text-heavy, date parsing, no prediction target — pure EDA |
| World Happiness Report | Multi-year, clean, good for time comparisons and correlation practice |
| Superstore Sales | Business-oriented, good for SQL-style groupby questions |

> **Common Mistake:** Spending three hours browsing Kaggle datasets, comparing options, reading descriptions — and never actually starting a notebook. Set a 15-minute timer. If a dataset has 1,000+ rows, mixed column types, and a description that makes sense, it's good enough. Start working.

---

## 10.2.2 UCI Machine Learning Repository

**What it is:** A collection of curated datasets specifically designed for machine learning research and education. Maintained by the University of California, Irvine since 1987.

**URL:** https://archive.ics.uci.edu/

**Strengths:**
- Datasets are well-documented with research context
- Clean enough to focus on analysis rather than data wrangling
- Many classic ML datasets live here: Iris, Wine, Adult (Census Income), Heart Disease

**How to use it well:**
- Great for practicing when you want to focus on *analysis* and *statistics* rather than data cleaning
- Each dataset page describes the features, data types, and intended task
- Good for practicing hypothesis testing — many datasets have clear group comparisons built in

---

## 10.2.3 Government Open Data

**What it is:** Many governments publish raw datasets on everything from public health to transportation to education. These datasets are large, messy, and real — exactly the kind of data you encounter in industry.

**Key portals:**

| Country/Org | URL | Best for |
|---|---|---|
| India | https://data.gov.in/ | Government statistics, demographics, economics |
| USA | https://data.gov/ | Healthcare, education, transportation, weather |
| UK | https://data.gov.uk/ | Transport, economy, environment |
| EU | https://data.europa.eu/ | Cross-country comparisons |
| World Bank | https://data.worldbank.org/ | International development, economics, health |
| WHO | https://www.who.int/data | Global health statistics |

**Strengths:**
- Real-world messiness: missing values, inconsistent formats, multiple files that need joining
- Domain context forces you to understand what the data *means*, not just how to manipulate it
- Impressive on a portfolio — analyzing real government data shows initiative and curiosity

**How to use it well:**
- Start with a question, not a dataset. "How has air quality changed in Delhi over the last 10 years?" is better than "let me explore this random government CSV."
- Expect to spend 30–40% of your time on data cleaning — that's not a bug, it's training

---

## 10.2.4 GitHub Datasets

**What it is:** Many data science practitioners and organizations publish curated datasets in GitHub repositories.

**Notable repositories:**

- **awesome-public-datasets** — A massive curated list of datasets across every domain. Search for it on GitHub.
- **FiveThirtyEight data** — The data behind FiveThirtyEight's data journalism articles. Clean, well-documented, and comes with the article that analyzed it (great for comparing your analysis to a professional's).
- **TidyTuesday** — A weekly data project that publishes a new dataset every Tuesday with prompts. Perfect for building a practice habit.

**Strengths:**
- Often comes with context (the article, the research paper, the project that used it)
- Community engagement — other people are analyzing the same data, so you can compare approaches

---

## 10.2.5 Google Dataset Search

**What it is:** A search engine specifically for datasets, crawling across thousands of repositories and data portals.

**URL:** https://datasetsearch.research.google.com/

**Strengths:**
- Searches across Kaggle, government portals, academic repositories, and more
- Useful when you have a specific domain in mind: "air quality India," "hospital readmissions," "e-commerce transactions"

**How to use it well:**
- Search by topic rather than browsing. "I want to practice time-series EDA" → search "daily temperature data" or "stock prices dataset"
- Check the license — some datasets restrict commercial use (fine for practice)

---

## 10.2.6 Other Sources Worth Knowing

| Source | What it's good for |
|---|---|
| **Seaborn built-in datasets** (`sns.load_dataset('tips')`) | Quick practice — no download needed, instant access from Python |
| **Scikit-learn built-in datasets** (`load_iris()`, `load_boston()`, `fetch_california_housing()`) | ML-ready datasets for pipeline practice |
| **Your own data** | Browser history, fitness tracker exports, bank statements — practicing on your own data is motivating and teaches data collection |

---

## 10.2.7 How to Evaluate a Dataset Before Committing

Not every dataset is worth your time. Before spending hours on one, do a 10-minute check:

```
 ✓  Has at least 500 rows (preferably 1,000+)
 ✓  Has at least 8 columns (enough complexity to be interesting)
 ✓  Has a mix of numeric and categorical features
 ✓  Has some documentation (column descriptions, or at least meaningful column names)
 ✓  Has realistic messiness — some missing values, some anomalies
 ✗  Is NOT a single perfect table with no cleaning needed (too easy)
 ✗  Is NOT 50 GB of raw log data (too much infrastructure overhead for practice)
 ✗  Is NOT so niche that you can't understand the domain (genomic sequences, unless you're a biologist)
```

The ideal practice dataset is *messy enough to challenge you, small enough to finish in one sitting, and interesting enough that you actually care about the answers.*

---

# 10.3 The EDA Notebook Template

---

## 10.3.1 What Separates a Good Notebook from a Bad One

Look at these two notebooks side by side:

**Bad notebook:**
```
Cell 1: df.head()
Cell 2: df.describe()
Cell 3: df.info()
Cell 4: sns.heatmap(df.corr())
Cell 5: [histogram] [histogram] [histogram]
Cell 6: "The data has 891 rows and 12 columns."
```

**Good notebook:**
```
## 1. Context and Questions
This dataset contains passenger records from the Titanic. Key question:
What factors most strongly predicted survival?

## 2. Data Quality
- Age is missing for 19.9% of passengers. Missingness correlates with
  Pclass — 3rd class has higher missing rates. This is MAR, not MCAR.
  Imputing with class-specific medians is more appropriate than the 
  overall median.
- 'Cabin' is 77% missing — too sparse to use directly. Will extract
  deck letter as a feature instead.

## 3. Key Finding
Survival rate by sex and class reveals a clear pattern: 1st-class females
survived at 96.8%, while 3rd-class males survived at 13.5%. The interaction
of sex × class is the strongest predictor — stronger than either variable
alone. This aligns with the historical "women and children first" policy,
applied more strictly in upper classes.

[chart showing survival rates by sex × class, with clear labels and title]
```

The difference isn't skill with `pandas`. It's **thinking**. The good notebook asks questions, investigates, and arrives at *insights* — not just descriptions.

> **Callback to Module 6 (EDA), section 6.1.2:** "EDA is a conversation with the data. Each step you take should be driven by what the previous step revealed." The notebook template below structures that conversation so nothing gets lost.

---

## 10.3.2 The Template — Section by Section

Use this template for every EDA notebook. Not every section will be equally long — for some datasets, data quality takes half the notebook; for others, the relationships section is where the insights live. Let the data determine the emphasis.

### Section 1: Context and Questions (Markdown only — no code yet)

Before touching the data, write:

- **What is this dataset?** One paragraph: source, what each row represents, time period, domain context.
- **What questions am I trying to answer?** 3–5 specific questions. Not "explore the data" — that's vague. "Does customer tenure predict churn probability?" is specific and testable.
- **What skills am I deliberately practicing?** This is for your own growth. "This dataset has dates and high-cardinality categoricals — I'm practicing datetime feature extraction and target encoding." This keeps the practice targeted.

### Section 2: Data Overview

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('dataset.csv')

print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"\nColumn types:\n{df.dtypes.value_counts()}")
df.info()
df.head()
df.describe()
```

After the code, write a **markdown summary** (3–5 sentences): what did you learn? Any surprises? Any columns that need attention?

### Section 3: Data Quality Assessment

- Missing values: how much, which columns, is the missingness random or patterned?
- Duplicates: exact and near-duplicates
- Type mismatches: numbers stored as strings, dates as objects
- Invalid values: negative ages, future dates, impossible combinations

End with a **decision log**: for each issue found, what will you do and why?

### Section 4: Univariate Analysis

For each important feature (not *every* feature — choose the 6–10 that matter):
- Distribution shape (histogram or bar chart)
- Summary statistics
- What the distribution tells you

### Section 5: Bivariate and Multivariate Analysis

This is where insights live. Focus on:
- Features vs target variable (if one exists)
- Strongly correlated feature pairs (from the correlation matrix)
- Interesting group comparisons (categorical × numeric)
- At least one interaction: "How does the relationship between A and B change when you condition on C?"

### Section 6: Statistical Tests (when appropriate)

Not every notebook needs this section — but for at least 5 of your notebooks, include:
- A formal hypothesis test relevant to one of your questions
- Clear statement of H₀ and H₁
- Test result with interpretation
- Effect size alongside p-value

> **Callback to Module 9 (Statistics for ML):** This is where you apply those skills in context. "I found that Region A has higher satisfaction scores than Region B. Is this statistically significant?" → t-test → p-value + confidence interval + Cohen's d.

### Section 7: Key Findings and Insights

This is the most important section and the one most people skip or phone in.

- **3–5 key findings**, each stated as a clear sentence with evidence
- **Actionable implications** — what would you *do* with this information?
- **Limitations** — what can't you conclude from this data?

### Section 8: Preprocessing Blueprint (for datasets that will be modeled)

Not every dataset leads to modeling — but when it does:
- What pipeline would you build?
- Which features would you include, encode, scale, or drop?
- What train/test strategy would you use?

> **Callback to Module 8 (Preprocessing Pipelines):** This section is where you sketch the `ColumnTransformer` + `Pipeline` structure. You don't need to train a model (that's Phase 2), but showing that you've thought about the preprocessing path demonstrates readiness.

---

## 10.3.3 Code Hygiene That Matters

These habits separate professional-looking notebooks from student work:

**1. Imports at the top.** All imports in Cell 1. Not scattered throughout.

**2. Constants and configuration together:**
```python
# ━━━ Configuration ━━━
DATA_PATH = 'data/superstore_sales.csv'
TARGET_COL = 'Profit'
RANDOM_STATE = 42
FIGSIZE_WIDE = (14, 6)
FIGSIZE_SQUARE = (8, 8)
```

**3. Markdown before every code cell.** Every code cell should have a markdown cell above it explaining *what you're investigating and why*. Not "run df.head()" — that's describing the code. "Let's check what each row represents and whether the column names are self-explanatory" — that's explaining the *purpose*.

**4. Clean chart defaults:**
```python
# Set once at the top — all charts inherit these
plt.rcParams.update({
    'figure.figsize': (12, 6),
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold'
})
sns.set_palette('deep')
```

**5. Suppress warnings in final versions** (not during development):
```python
import warnings
warnings.filterwarnings('ignore')
```

**6. Every chart has a title, axis labels, and a takeaway.** A chart without a title is like a paragraph without a topic sentence — the reader has to guess what they're looking at.

---

# 10.4 The Self-Grading Rubric

---

## 10.4.1 Why You Need a Rubric

Without a rubric, "done" means "I ran all the cells without errors." That's a low bar. You can run 20 cells of `df.describe()` and histograms on 15 datasets and learn almost nothing.

A rubric forces you to evaluate *quality*, not just *completion*. It tells you where you're strong and where you're faking it.

---

## 10.4.2 The Rubric

After completing each notebook, score yourself on each dimension. Be honest — the only person this rubric serves is you.

| Dimension | 1 — Weak | 2 — Adequate | 3 — Strong |
|---|---|---|---|
| **Questions** | No questions stated. Analysis has no direction. | Questions are stated but generic ("explore the data"). | 3+ specific, testable questions that drive the analysis. |
| **Data Quality** | Ran `df.info()` and moved on. | Checked missing values, duplicates, and types. Noted issues. | Investigated *patterns* of missingness. Made and documented cleaning decisions with justifications. |
| **Univariate** | Made histograms of every column with no commentary. | Summarized distributions of important features. Noted skewness. | Connected distribution shapes to downstream decisions (imputation strategy, transform choices, encoding implications). |
| **Relationships** | Made a correlation heatmap and stopped. | Explored feature vs target. Made grouped comparisons. | Found a non-obvious interaction or pattern. Explored *why*, not just *what*. |
| **Statistics** | No statistical tests. | One test with p-value reported. | Test with H₀/H₁ stated, p-value + CI + effect size, and plain-language interpretation. |
| **Insights** | "The data has 891 rows." (Describing, not analyzing.) | Findings are stated clearly. | Findings lead to *actions* or *recommendations*. Limitations are acknowledged. |
| **Code Quality** | Code works but is messy. No markdown explanation. | Code is organized with comments. | Markdown before every code block. Imports at top. Clean charts. Reusable helper functions where appropriate. |
| **Visual Quality** | Default matplotlib. No titles. | Charts have titles and labels. | Charts are clean, well-labeled, use color intentionally, and each one has a written takeaway. |

**Scoring:**
- **8–12:** You went through the motions. This notebook didn't teach you much. Identify which dimensions scored 1 and focus your next notebook on those.
- **13–18:** Solid work. You're building skill. Push for 3s on the dimensions that matter most for your goals.
- **19–24:** This is a portfolio-worthy notebook. It demonstrates genuine analytical thinking, not just tool usage.

---

## 10.4.3 How to Use It

1. Complete the notebook.
2. Wait at least a few hours (a day is better) — distance gives perspective.
3. Re-read your notebook as if you're a hiring manager seeing it for the first time.
4. Score each dimension.
5. Write one sentence: "The weakest part of this notebook is ___." Your next notebook should deliberately target that weakness.

---

# 10.5 The 15–20 EDA Notebook Plan

---

## 10.5.1 The Progression — Not Random, Deliberate

Don't pick 20 random Kaggle datasets and do the same analysis 20 times. Each notebook should target a *different* challenge. The plan below is organized in three tiers:

```
Tier 1 (Notebooks 1–5):   Foundation — practice the full workflow on clean, small datasets
Tier 2 (Notebooks 6–12):  Breadth — different domains, messier data, different challenges
Tier 3 (Notebooks 13–20): Depth — portfolio-quality, complex datasets, full pipeline thinking
```

Each tier is harder than the last. If you can finish Tier 3 notebooks comfortably, you're ready for Phase 2.

---

## 10.5.2 Tier 1: Foundation (Notebooks 1–5)

**Goal:** Get the full EDA workflow into muscle memory. These datasets are well-documented, moderately clean, and small enough to finish in 2–4 hours.

| # | Dataset | Source | Skill Focus | What Makes It Good Practice |
|---|---|---|---|---|
| 1 | **Titanic** | Kaggle | Full EDA workflow | Classic starter — mixed types, clear target, familiar enough to focus on process |
| 2 | **Tips** | `sns.load_dataset('tips')` | Univariate + bivariate | Small (244 rows) — forces you to go deep on each feature instead of skimming |
| 3 | **World Happiness Report** | Kaggle | Correlation analysis, ranking | Numeric-heavy, multi-year — practice comparing across years |
| 4 | **Iris** (extended to full EDA) | `sklearn.datasets` | Distribution analysis, group comparison | Go beyond the usual 3 lines — practice ANOVA across species, violin plots, pair plots |
| 5 | **Superstore Sales** | Kaggle | Business questions, groupby analysis | Good for practicing "what questions would a business stakeholder ask?" |

**After Tier 1:** You should be able to produce the full template (Section 10.3.2) without looking at it. The workflow should feel natural, not forced.

> **Think About It:** After completing each Tier 1 notebook, score it with the rubric. If you consistently score 1s on "Relationships" or "Insights," you know exactly what to focus on in Tier 2.

---

## 10.5.3 Tier 2: Breadth (Notebooks 6–12)

**Goal:** Encounter different data types, domains, and messiness levels. Each notebook targets a specific challenge you haven't seen enough of yet.

| # | Dataset | Source | Skill Focus | The New Challenge |
|---|---|---|---|---|
| 6 | **Heart Disease** | UCI / Kaggle | Statistical testing | Practice formal hypothesis tests: "Is resting blood pressure significantly different between patients with and without heart disease?" |
| 7 | **Netflix Movies/TV Shows** | Kaggle | Text and date parsing | No numeric target — pure EDA. Practice extracting features from text (director, genre) and dates (year, decade). |
| 8 | **FIFA Players** | Kaggle | High cardinality, outliers | 18,000+ rows, 80+ columns. Practice feature selection: which columns matter? Handle high-cardinality categoricals (nationality, club). |
| 9 | **India Air Quality** | data.gov.in / Kaggle | Time series EDA, missing data | Heavy missingness in sensor data. Practice temporal patterns: "Is pollution worse in winter?" |
| 10 | **E-commerce / Online Retail** | UCI | Transaction data, RFM analysis | Customer-level aggregation from transaction logs. Practice groupby chains and business metrics. |
| 11 | **Student Performance** | UCI | Ordinal features, survey data | Ordinal categoricals (education level, alcohol consumption). Practice appropriate encoding and correlation methods (Spearman, not Pearson). |
| 12 | **Adult Census Income** | UCI | Imbalanced target, bias | Practice identifying and discussing sampling bias. The target is income >50K — class imbalanced. Practice discussing ethical implications of bias in the data. |

**After Tier 2:** You should be comfortable with messy data, different data types, and different analysis approaches. The template should flex — not every notebook looks the same, because not every dataset needs the same treatment.

---

## 10.5.4 Tier 3: Depth and Portfolio (Notebooks 13–20)

**Goal:** Produce portfolio-quality work. These notebooks should be something you'd confidently show in an interview. Each one should have a clear narrative, professional visualizations, and genuine insights — not just technical correctness.

| # | Dataset | Source | Skill Focus | The Portfolio Angle |
|---|---|---|---|---|
| 13 | **House Prices** | Kaggle | Full preprocessing blueprint | Go beyond EDA: design the full pipeline (ColumnTransformer + Pipeline structure), justify every choice, build the preprocessing blueprint from Section 10.3.2 |
| 14 | **Customer Churn** (Telco) | Kaggle | Business-driven EDA | Frame every finding as a business recommendation. "Customers on month-to-month contracts churn at 3× the rate — the largest lever for retention is contract type, not price." |
| 15 | **COVID-19 Data** | JHU / Our World in Data | Multi-table joins, time series | Combine multiple datasets (cases, vaccinations, demographics). Practice joining tables and controlling for confounders. |
| 16 | **Zomato / Restaurant Reviews** | Kaggle | Text features, geographic data | Extract features from text reviews and geographic coordinates. Practice feature engineering from semi-structured data. |
| 17 | **Credit Card Fraud** | Kaggle | Extreme class imbalance, anomaly detection EDA | 99.8% non-fraud. Practice analyzing rare events: use log-scaled charts, stratified summaries, and discuss why accuracy is the wrong metric here. |
| 18 | **Employee Attrition** (IBM HR) | Kaggle | A/B test–style analysis | Frame as: "Is attrition significantly higher for employees who work overtime?" Run formal tests, compute effect sizes. |
| 19 | **Your choice: Government dataset** | data.gov.in / data.gov | Independent problem-finding | Pick a dataset with no Kaggle notebooks to reference. Formulate your own questions. This is the closest to real work. |
| 20 | **Your choice: Personal interest** | Any source | Full independent analysis | Pick something you're genuinely curious about — sports, music, climate, economics. Passion produces better analysis than obligation. |

**After Tier 3:** You should be able to pick up *any* unfamiliar dataset and produce a complete, insightful analysis within a few hours. That's the Phase 1 finish line.

---

# 10.6 The 10 SQL Analysis Projects

---

## 10.6.1 SQL Practice — What Actually Builds Skill

> **Callback to Module 4 (SQL):** You learned SELECT, WHERE, GROUP BY, JOINs, window functions, CTEs, and subqueries. The challenge now isn't syntax — it's *translating a business question into a query.*

The most valuable SQL skill isn't knowing the syntax. It's hearing "Which region had the highest month-over-month growth in Q3?" and immediately knowing you need a window function with LAG() and a CTE that filters to Q3.

**Where to practice SQL:**

| Platform | What it offers |
|---|---|
| **Mode Analytics (mode.com)** | Real databases (including their public datasets) with a browser SQL editor. Free tier available. |
| **SQLiteOnline (sqliteonline.com)** | Upload any CSV and query it instantly in the browser. Great for practicing on your own datasets. |
| **DBeaver / DB Browser for SQLite** | Desktop app — load CSV files into SQLite databases and query locally. |
| **HackerRank / LeetCode SQL** | Structured problems by difficulty. Good for syntax practice, less for analytical thinking. |
| **Kaggle SQL** | BigQuery integration. Some datasets are available as SQL tables. |

**The best approach:** Load your EDA datasets into SQLite and answer business questions in SQL instead of (or alongside) Pandas. This builds the translation skill — "how do I express this question as a query?"

---

## 10.6.2 The 10 Projects

Each project is framed as a set of business questions to answer in SQL. Target 5–10 queries per project.

| # | Dataset | Key Questions to Answer | SQL Skills Practiced |
|---|---|---|---|
| 1 | **Superstore Sales** | Top 10 products by revenue. Revenue by region and quarter. Profit margin by category. | SELECT, GROUP BY, ORDER BY, aggregate functions |
| 2 | **E-commerce Transactions** | Customers who bought in January but not February. Average order value by customer segment. | Subqueries, NOT IN, HAVING |
| 3 | **Employee Data** | Department-level salary summaries. Employees earning above their department average. | Subqueries, comparison to aggregates |
| 4 | **Movie Database** | Directors with the highest average rating (min 5 movies). Genre trends by decade. | JOINs, HAVING, date functions |
| 5 | **Hospital Records** | Readmission rates by department. Average stay by diagnosis. | GROUP BY, CASE WHEN, calculated fields |
| 6 | **Flight Data** | Most delayed routes. On-time performance by airline and month. | JOINs across tables, window functions for ranking |
| 7 | **Customer Churn** | Churn rate by contract type. Average tenure of churned vs retained customers. Revenue at risk. | CASE WHEN for derived columns, conditional aggregation |
| 8 | **Sales + Returns** | Return rate by product category. Net revenue after returns. Customers with highest return rates. | Multi-table JOINs, LEFT JOIN for returns that may not exist |
| 9 | **E-commerce (RFM)** | Recency, Frequency, Monetary analysis. Rank customers by RFM score. Segment into "Champions," "At Risk," etc. | Window functions (ROW_NUMBER, NTILE), CTEs |
| 10 | **Time Series Sales** | Month-over-month growth rate. Running 3-month average. Year-over-year comparison by product line. | Window functions (LAG, SUM OVER), CTEs, date arithmetic |

**Progression logic:** Projects 1–3 cover foundational SQL. Projects 4–6 add JOINs and more complex filtering. Projects 7–10 require window functions, CTEs, and analytical thinking — the skills that distinguish "can write SQL" from "can analyze data in SQL."

---

# 10.7 The 10 Visualization Projects

---

## 10.7.1 Why Separate Visualization Projects?

Your EDA notebooks already contain charts. But there's a difference between *exploratory* charts (quick, messy, for your own understanding) and *communication* charts (clean, labeled, designed to convey a message to someone else).

> **Callback to Module 5 (Data Visualization) and Module 6 (EDA), section 6.11.1:** Exploration charts are for you — they can be rough, fast, and unlabeled. Communication charts are for your audience — they need titles, clean labels, intentional color, and a clear message.

These projects focus on *communication*-quality visualizations. Each one should produce 3–5 charts that you'd be proud to put in a report, a dashboard, or a portfolio.

---

## 10.7.2 The 10 Projects

| # | Theme | Dataset Suggestion | Charts to Build | Skill Focus |
|---|---|---|---|---|
| 1 | **Distribution story** | World Happiness Report | Histogram + KDE, box plot comparison, ridge plot across years | Showing distributions clearly |
| 2 | **Comparison story** | Titanic or Adult Census | Grouped bar charts, stacked bars, back-to-back bars | Comparing categories |
| 3 | **Trend story** | COVID data / Stock prices | Multi-line chart with annotations, area chart, sparklines | Time-series visualization |
| 4 | **Correlation story** | Housing data | Scatter plot with regression line, bubble chart, pair plot | Showing relationships |
| 5 | **Part-of-whole story** | Budget data / Sales by category | Treemap, stacked area, 100% stacked bar (NOT pie charts) | Composition charts |
| 6 | **Geographic story** | Air quality / World data | Choropleth map (using Plotly or Folium), scatter on map | Spatial visualization |
| 7 | **Small multiples** | Any dataset with categories | Same chart repeated across groups (facet grid) | Seaborn FacetGrid or Matplotlib subplots |
| 8 | **Dashboard** | Superstore Sales | 4–6 charts on one figure, cohesive color scheme, title | Dashboard layout using `plt.subplot2grid` or Plotly |
| 9 | **Before/After or A/B** | A/B test data (simulate if needed) | Funnel chart, side-by-side distributions, CI plot | Statistical visualization |
| 10 | **Portfolio hero chart** | Your best dataset | One beautiful, publication-quality chart that tells a complete story | The chart you'd put on your portfolio landing page |

**What "done" means for visualization projects:**

Each chart should have:
- A title that states the *finding*, not the chart type ("1st-Class Women Survived at 97% — Passenger Class Was Life or Death" instead of "Bar Chart of Survival")
- Axis labels with units
- A color palette applied intentionally (not random defaults)
- A written caption (1–2 sentences) explaining the takeaway

---

# 10.8 Building a Portfolio That Actually Works

---

## 10.8.1 What Hiring Managers Actually Look At

A common misconception: "I need 30 projects in my portfolio." You don't. Three or four *excellent* projects beat twenty mediocre ones.

Here's what hiring managers and interviewers actually notice:

**Positive signals:**
- Clear problem statement and motivation (you didn't just "explore" — you investigated a specific question)
- Data quality work visible (you didn't skip the messy parts)
- Statistical rigor (you tested claims, not just described patterns)
- Genuine insights (you found something *non-obvious*)
- Clean, professional presentation (charts are readable, code is organized, markdown tells a story)
- Limitations acknowledged (you know what your analysis *can't* say — this signals maturity)

**Negative signals:**
- "I used Pandas and Matplotlib" as the project description (tools are not insights)
- Running `.describe()` and `.corr()` on 15 datasets and calling each one a "project"
- Charts with no titles, default colors, and no written interpretation
- No data quality discussion — as if every dataset arrived perfectly clean
- Copy-pasted code from tutorials with no evidence of understanding

---

## 10.8.2 The Portfolio Structure

From your 15–20 EDA notebooks, 10 SQL analyses, and 10 visualization projects, select your **best 3–5 pieces** for a portfolio. The rest are training — valuable for your learning, but not all of it needs to be showcased.

**Recommended portfolio composition:**

| Piece | What it demonstrates |
|---|---|
| 1 full EDA notebook (Tier 3) | End-to-end analytical thinking |
| 1 SQL analysis with writeup | Ability to translate business questions to queries |
| 1 statistical analysis | Hypothesis testing, A/B testing, or correlation analysis with rigorous interpretation |
| 1 visualization project | Communication-quality charts that tell a story |
| 1 "wild card" (government data, personal project, or domain-specific analysis) | Initiative, curiosity, and independent problem-finding |

**Where to host it:**

| Platform | Pros |
|---|---|
| **GitHub** | Standard for technical portfolios. Clean README with project descriptions. |
| **Kaggle Notebooks** | Built-in rendering, community engagement, visible effort (view counts, votes). |
| **Personal website** (GitHub Pages or similar) | Most professional. Curate your best work with context and screenshots. |

For each portfolio piece, write a README or introduction that covers:
1. **The question** — what you set out to investigate
2. **The data** — where it came from, how big it is, any preprocessing needed
3. **Key findings** — 3–5 bullet points (a reader should get value from the README alone, without opening the notebook)
4. **Tools used** — Python, Pandas, Matplotlib, scipy, SQL, etc.

---

# 10.9 Common Mistakes in Practice

---

| Mistake | Why It Hurts | The Fix |
|---|---|---|
| **Doing the same analysis 20 times** | Repetition without new challenges doesn't build skill | Follow the tiered plan — each notebook targets a different challenge |
| **Never finishing a notebook** | Incomplete work teaches frustration, not data science | Choose datasets small enough to finish in one sitting (2–4 hours). Ship imperfect work. |
| **Skipping the markdown / write-up** | Without interpretation, you're just running code, not analyzing data | Write markdown *first*, then the code to answer it. The story drives the code. |
| **Only working on clean datasets** | Real-world data is messy. If you only practice on clean data, your first real job will be a shock. | Deliberately include government data, sensor data, and multi-file datasets in your practice. |
| **Comparing yourself to Kaggle grandmasters** | Their notebooks have years of experience behind them. Comparing yourself to the best produces paralysis, not growth. | Compare your notebook #10 to your notebook #1. That's the progress that matters. |
| **Spending 3 hours on chart aesthetics** | Diminishing returns. A clear chart with basic formatting teaches more than a perfect chart that took all afternoon. | Set a time limit for visualization polish: 15 minutes per chart, maximum. |
| **Never using statistical tests** | EDA without statistics is "I noticed a pattern." EDA *with* statistics is "I tested the pattern and it's significant." The latter is far more convincing. | Include at least one formal test in every other notebook. |
| **Not reviewing your own work** | Without the rubric, every notebook feels "done" whether it's good or not | Use the rubric. Every. Time. |

---

# 10.10 The Phase 1 Finish Line

---

## 10.10.1 Self-Assessment Checklist

You're ready for Phase 2 (Machine Learning) when you can honestly check every box:

```
Data Fundamentals
 □  I can explain what each row and column represents in any dataset
 □  I can identify the target variable and feature types without help
 □  I know the difference between structured and unstructured data

Python & Tools
 □  I can write a full EDA notebook from scratch without looking at templates
 □  I can use Pandas groupby, merge, pivot, apply, and datetime operations fluently
 □  I can create professional-quality charts in Matplotlib/Seaborn with titles,
    labels, and written takeaways

SQL
 □  I can translate a business question into a SQL query involving JOINs,
    GROUP BY, subqueries, and window functions
 □  I can write CTEs and use LAG/LEAD for time-series analysis

Statistics
 □  I can correctly interpret a p-value (and explain what it does NOT mean)
 □  I can choose the right statistical test for a given comparison
 □  I can design an A/B test: choose a metric, compute sample size, run the
    test, and interpret results with effect size + CI + p-value
 □  I understand the difference between statistical and practical significance

Data Quality & Preprocessing
 □  I can investigate and handle missing values, duplicates, outliers, and
    type mismatches
 □  I can build a scikit-learn Pipeline with ColumnTransformer that handles
    imputation, encoding, and scaling without leakage
 □  I can explain why preprocessing must happen inside cross-validation folds

Feature Engineering
 □  I can choose the right encoding (one-hot, ordinal, target) for a given
    feature and model type
 □  I can create meaningful new features from existing columns (polynomial,
    interaction, datetime-derived, domain-specific)
 □  I can select features using variance, correlation, and importance-based
    methods

EDA & Communication
 □  I can take an unfamiliar dataset and produce a complete EDA with
    genuine insights — not just descriptions — within a few hours
 □  I can write a summary of my findings that a non-technical stakeholder
    would understand
 □  My best 3 notebooks are portfolio-quality: clear questions, rigorous
    analysis, professional presentation
```

If you have unchecked boxes, go back to the relevant module and practice that specific skill. This checklist is designed to be *honestly difficult* — checking every box means you're genuinely ready, not just optimistically ready.

---

## 10.10.2 What's Coming in Phase 2

Phase 2 is **Machine Learning Engineering** — where you stop preparing data and start building models.

Everything from Phase 1 becomes the foundation:

| Phase 1 Skill | Phase 2 Application |
|---|---|
| EDA | Understanding your data before choosing a model |
| Preprocessing pipelines | Feeding clean, model-ready features to algorithms |
| Statistics (hypothesis testing) | Evaluating whether Model A is significantly better than Model B |
| Statistics (A/B testing) | Testing models in production |
| Feature engineering | The #1 lever for model performance in most real-world problems |
| Visualization | Learning curves, confusion matrices, feature importance plots |
| SQL | Pulling training data, building feature stores, monitoring dashboards |

Phase 2 will cover supervised learning (regression, classification, tree-based models, ensemble methods), unsupervised learning (clustering, dimensionality reduction), model evaluation, and the engineering side — deploying models, monitoring performance, and building ML systems.

You'll notice that Phase 2 leans heavily on the pipeline-first thinking from Module 8: every model is trained inside a pipeline, every evaluation uses cross-validation, and every comparison uses the statistical tools from Module 9. The foundations aren't separate from ML — they're the substrate ML runs on.

---

# Key Takeaways

---

1. **Practice is not repetition — it's targeted, uncomfortable, and evaluated.** Each notebook should focus on a specific challenge and be scored against a rubric.

2. **Use the template.** Context → Data Quality → Univariate → Relationships → Statistics → Insights → Preprocessing Blueprint. Not every section is equally long — let the data determine the emphasis.

3. **Use the rubric.** Score yourself honestly after every notebook. The weakest dimension in your rubric is your most important growth area.

4. **Follow the tiered plan.** Tier 1 builds muscle memory. Tier 2 builds breadth. Tier 3 builds portfolio quality. Don't jump to Tier 3 before Tier 1 is solid.

5. **SQL practice = translating business questions to queries.** Syntax comes for free with repetition. The hard part is knowing which operations a question requires.

6. **Visualization projects are separate from EDA.** Exploratory charts are for you. Communication charts are for your audience. Both are valuable, but they're different skills.

7. **Your portfolio is 3–5 best pieces, not 20 mediocre notebooks.** Quality over quantity. Every portfolio piece should have a clear question, genuine insights, and professional presentation.

8. **You're ready for Phase 2 when the self-assessment checklist is honestly complete.** Not "I've seen these topics" — "I can do these things independently."

---

## Phase 1 Concept Map — Everything Connected

```
Phase 1: Data Science Foundations
═══════════════════════════════════════════════════════════════════

Module 1: Data Literacy                         THE LANGUAGE
  What data is, types, lifecycle, pipelines     ─────────────
          │
Module 2: Mathematics                           THE TOOLS
  Linear Algebra → Statistics → Probability     ─────────────
          │
Module 3: Python for Data Science               THE CODE
  NumPy → Pandas → Data Cleaning                ─────────────
          │
Module 4: SQL                                   THE QUERIES
  Fundamentals → Joins → Window Functions       ─────────────
          │
Module 5: Data Visualization                    THE SIGHT
  Matplotlib → Seaborn → Plotly → Storytelling  ─────────────
          │
          ├──────────────────────────────────────────┐
          │                                          │
Module 6: EDA                                   THE PROCESS
  All tools combined into one investigation     ─────────────
  workflow: understand → clean → analyze →
  visualize → report
          │
Module 7: Feature Engineering                   THE CRAFT
  Encoding → Scaling → Creation → Selection     ─────────────
          │
Module 8: Preprocessing Pipelines               THE SYSTEM
  Pipeline + ColumnTransformer + CV +           ─────────────
  Serialization = production-ready preprocessing
          │
Module 9: Statistics for ML                     THE RIGOR
  Hypothesis testing → p-values → A/B testing → ─────────────
  "Is my result real or noise?"
          │
Module 10: Real Dataset Practice                THE PROOF
  Apply everything to real data, build a        ─────────────
  portfolio that proves you can do this
          │
          ▼
Phase 2: Machine Learning Engineering
  Supervised → Unsupervised → Evaluation →
  Deployment → ML Systems
```

---

### Carry forward to next module

New terms defined in this chapter: Deliberate practice (targeted practice that focuses on specific weaknesses, operates at the edge of current ability, and uses feedback to improve — as opposed to repeating comfortable tasks), EDA notebook template (a structured format for EDA notebooks: Context/Questions → Data Quality → Univariate → Relationships → Statistics → Insights → Preprocessing Blueprint), Self-grading rubric (an 8-dimension scoring tool for evaluating notebook quality across questions, data quality, univariate analysis, relationships, statistics, insights, code quality, and visual quality), Tiered practice plan (a three-stage progression for EDA practice: Tier 1 builds muscle memory on clean datasets, Tier 2 builds breadth across domains and data types, Tier 3 builds portfolio-quality depth), Portfolio project (a polished analysis designed to demonstrate skill to hiring managers — characterized by clear questions, rigorous analysis, professional presentation, and genuine insights).
Notation established: None — this module introduces practice frameworks rather than mathematical notation.
