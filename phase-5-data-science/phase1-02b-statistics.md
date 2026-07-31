---
title: "Statistics for Data Science"
phase: "Phase 1: Data Science Foundations — Module 2b of 10 (Math: Statistics)"
prerequisites: "Data Literacy (Module 1), Linear Algebra (Module 2a)"
estimated_read_time: "55–70 min"
learning_objectives:
  - "Compute and interpret mean, median, and mode — and know when each one lies"
  - "Explain variance and standard deviation as measures of spread, not just formulas"
  - "Read a boxplot and identify quartiles, percentiles, IQR, and outliers on sight"
  - "Compute and interpret covariance and correlation — and explain why correlation ≠ causation"
  - "Describe the Normal distribution, compute z-scores, and explain confidence intervals"
---

# 2.2 Statistics

---

You have a dataset. Thousands of rows, dozens of columns. You already know (from Module 1) that each row is a sample and each column is a feature. You know (from Section 2.1) that the whole thing is a matrix, and that columns are vectors.

But knowing the *structure* doesn't tell you what's *inside*.

- Are the values clustered tightly around a center, or scattered everywhere?
- Is there a "typical" value, and if so, what is it?
- Are any values suspiciously extreme?
- Do two columns move together — when one goes up, does the other follow?
- If you only have 500 patients' data, can you say anything confident about *all* patients?

These are **statistics** questions. Statistics is the toolkit for *describing*, *summarizing*, and *making inferences from* data. Without it, a dataset is just a wall of numbers. With it, patterns emerge.

---

## 2.2.1 Descriptive Statistics

You have exam scores for 9 students:

**55, 60, 62, 65, 65, 68, 70, 72, 95**

The first question anyone asks about a set of numbers: *what's "typical"?* There are three ways to answer, and they can disagree.

### Mean

Add them all up. Divide by how many there are.

**Intuition:** If you poured all the exam scores into a bucket and redistributed them equally, each student would get the mean.

**Worked example:**

```
Sum  = 55 + 60 + 62 + 65 + 65 + 68 + 70 + 72 + 95 = 612
Count = 9

Mean = 612 / 9 = 68
```

**Formula:** x̄ = (1/n) × Σxᵢ

The mean of this class is 68. Sounds reasonable — but is it the full story?

### Median

Sort the data. Pick the one in the middle.

**Intuition:** Line everyone up from shortest to tallest. The person standing in the exact center of the line is the median.

**Worked example:**

Already sorted: 55, 60, 62, 65, **65**, 68, 70, 72, 95

9 values → the middle is position 5 → **Median = 65**

If there's an even number of values, the median is the average of the two middle ones.

### Mode

The value that appears most often.

**Worked example:** 65 appears twice; everything else appears once → **Mode = 65**

A dataset can have no mode (all values unique), one mode (unimodal), or multiple modes (bimodal, multimodal).

### When They Disagree — And Why That Matters

Look at our scores again. Mean = 68, Median = 65, Mode = 65.

The mean is *higher* than the median. Why? That one student who scored 95 is pulling the mean upward. The mean is sensitive to extreme values; the median is not.

```
  55  60  62  65  65  68  70  72 ............. 95
                    ↑                           ↑
                 median                    this pulls
                  (65)                    the mean up
                                          to 68
```

> **Common Mistake:** Defaulting to the mean for everything. If a CEO earns ₹10 crore and nine employees earn ₹5 lakh each, the *mean* salary is ₹1.04 crore — which describes nobody. The *median* of ₹5 lakh actually represents the typical employee. **Income, house prices, and any data with extreme outliers should use the median, not the mean.**

| Measure | Strengths | Weaknesses | Use When |
|---------|-----------|------------|----------|
| **Mean** | Uses all data, mathematically convenient | Pulled by outliers | Data is roughly symmetric, no extreme values |
| **Median** | Resistant to outliers | Ignores exact values of extremes | Skewed data, income, house prices |
| **Mode** | Works for categorical data | May not exist; not unique | Categorical data (most popular product, etc.) |

> **Where this shows up in ML:** When you need to fill in missing values (imputation), a common strategy is replacing with the mean (for symmetric data) or the median (for skewed data). Choosing wrong introduces bias.

---

## 2.2.2 Measures of Dispersion

Knowing the center isn't enough. Two datasets can have the same mean and look completely different.

```
  Dataset A:  68, 69, 70, 71, 72        Mean = 70
  Dataset B:  30, 50, 70, 90, 110       Mean = 70

  A: tightly clustered       B: all over the place
  ──────|─────                ─────────|─────────
       70                             70
```

Same center, completely different *spread*. We need a number for that.

### Variance

**Intuition:** How far, on average, does each value sit from the mean? If everyone's close to the mean, variance is small. If values are scattered far away, variance is large.

**Why squared?** If you just averaged the raw differences (value − mean), the positives and negatives would cancel out and you'd always get zero. Squaring makes everything positive.

**Worked example (Dataset B):**

```
Values:  30,  50,  70,  90, 110
Mean  = 70

Squared differences:
  (-40)² = 1600,  (-20)² = 400,  (0)² = 0,  (+20)² = 400,  (+40)² = 1600

Variance = (1600 + 400 + 0 + 400 + 1600) / 5 = 4000 / 5 = 800
```

**Formula:**

```
Population variance:  σ² = Σ(xᵢ − x̄)² / n
Sample variance:      s² = Σ(xᵢ − x̄)² / (n - 1)
```

When computing from a *sample* (which you almost always are), divide by *n − 1* instead of *n*. This is called **Bessel's correction**.

### Standard Deviation

**Standard deviation is just the square root of variance.** It brings the units back to the original scale.

```
Variance = 800
Standard Deviation = √800 ≈ 28.28
```

Now you can say: "The values are, on average, about 28 units away from the mean of 70."

**Formula:** σ = √(σ²)

```python
import numpy as np

data = np.array([30, 50, 70, 90, 110])

print(np.mean(data))         # 70.0
print(np.var(data, ddof=1))  # 1000.0 (sample variance, divides by n-1)
print(np.std(data, ddof=1))  # 31.62... (sample std)
```

`ddof=1` stands for "delta degrees of freedom" — it switches from dividing by *n* to dividing by *n − 1*. In practice, **use `ddof=1`**.

> **Where this shows up in ML:** Feature scaling (standardization) divides each feature by its standard deviation. If one feature ranges 0–1 and another ranges 0–1,000,000, the large one dominates the model. Standard deviation is the measuring stick you use to put them on equal footing.

### Quartiles

Quartiles split the data into four equal parts:

| Quartile | Percentile | Meaning |
|----------|-----------|---------|
| **Q1** (First Quartile) | 25th | Bottom 25% of data is below this |
| **Q2** (Second Quartile) | 50th | This IS the median |
| **Q3** (Third Quartile) | 75th | Top 25% of data is above this |

**IQR (Interquartile Range) = Q3 − Q1** — the range of the middle 50%, a **robust** measure of spread.

### Percentiles

The **pth percentile** is the value below which *p%* of the data falls.

- 50th percentile = median
- 90th percentile = only the top 10% are above

**Real-world example:** If your child's height is at the 75th percentile, they're taller than 75% of children their age.

#### The Boxplot — Seeing All of This at Once

```
           Outlier
             ●

  ─────────┬─────  ← Q3 + 1.5 × IQR (upper whisker)
           │
  ┌────────┤
  │   ─────┤  ← Q3  (75th percentile)
  │   ─────┤  ← Median (Q2)
  │   ─────┤  ← Q1  (25th percentile)
  └────────┤
           │
  ─────────┴─────  ← Q1 - 1.5 × IQR (lower whisker)
             ●
           Outlier
```

**Reading a boxplot:**
- The **box** spans Q1 to Q3 → the middle 50%.
- The **line inside** is the median.
- **Whiskers** extend to the most extreme data within 1.5 × IQR.
- Points beyond whiskers are **outliers**.

```python
import numpy as np
data = np.array([2, 5, 7, 10, 12, 15, 18, 20, 22, 25, 30, 50])
Q1 = np.percentile(data, 25)
Q3 = np.percentile(data, 75)
IQR = Q3 - Q1
print(f"Q1: {Q1}, Median: {np.median(data)}, Q3: {Q3}, IQR: {IQR}")
```

---

## 2.2.3 Relationships

### Covariance

**The Question:** You have two features — **hours studied** and **exam score**. Can you put a *number* on their relationship?

**Intuition:** For each student, check: is their study time above or below the mean? Is their score above or below the mean? If most students are above-average in *both* (or below-average in *both*), the variables move together → **positive covariance**.

**Worked Example:**

```
Student    Hours(x)    Score(y)
A          2           50
B          4           60
C          6           65
D          8           80
E          10          90

Mean hours: 6,  Mean score: 69

Products of deviations:
A: (-4)×(-19) = +76
B: (-2)×(-9)  = +18
C: (0)×(-4)   = 0
D: (+2)×(+11) = +22
E: (+4)×(+21) = +84
                Sum = 200

Covariance = 200 / (5-1) = 50
```

**Formula:** Cov(X, Y) = (1 / (n−1)) × Σ(xᵢ − x̄)(yᵢ − ȳ)

**The Problem:** Covariance of 50 — is that a lot? You can't tell. It depends on the *scale* of the variables. Which leads us to…

### Correlation

**Correlation** divides the covariance by the product of the two standard deviations, forcing the result into **[−1, +1]** — a scale-free measure.

**Formula (Pearson r):** r = Cov(X, Y) / (σₓ × σᵧ)

```
  r = +1.0     Perfect positive linear relationship
  r = +0.7     Strong positive
  r =  0.0     No linear relationship
  r = -0.7     Strong negative
  r = -1.0     Perfect negative linear relationship
```

```
   r ≈ +0.9          r ≈ 0           r ≈ -0.8

    •  •              •    •            •
   •  •  •          •  •    •          •  •
  •  •               •     •            •  •
   •  •            •    •              •    •
  •                 •      •                 •
  
  Strong positive   No relationship    Strong negative
```

**The Correlation Matrix:**

```
              Hours   Score   Sleep   Coffee
  Hours    [  1.00    0.98   -0.45    0.32 ]
  Score    [  0.98    1.00   -0.30    0.28 ]
  Sleep    [ -0.45   -0.30    1.00   -0.55 ]
  Coffee   [  0.32    0.28   -0.55    1.00 ]
```

The diagonal is always 1.00 (every feature is perfectly correlated with itself).

> **Callback to Linear Algebra:** This matrix is closely related to the Gram matrix (**XᵀX**) from Section 2.1 — if you standardize your features first, XᵀX divided by (n−1) *is* the correlation matrix.

#### Correlation ≠ Causation

This is the single most important statistical principle for the rest of your career.

Ice cream sales and drowning deaths are strongly correlated. Does ice cream cause drowning? No. Both increase in summer because of **heat** — a **confounding variable**.

```mermaid
graph TD
    C["☀️ Hot Weather<br/>(confounding variable)"] --> A["🍦 Ice Cream Sales ↑"]
    C --> B["🏊 Drowning Deaths ↑"]
    A -. "correlation<br/>(NOT causation)" .-> B
    
    style C fill:#FF9800,color:#fff
    style A fill:#4CAF50,color:#fff
    style B fill:#F44336,color:#fff
```

> **Interview Insight (Intermediate):** "Explain the difference between correlation and causation with an example."
> Correlation measures the degree to which two variables move together. Causation means one variable *directly influences* the other. Establishing causation requires controlled experiments, not correlation alone.

---

## 2.2.4 Distribution Analysis

### Skewness

Not all data is symmetric. Many real-world distributions lean to one side.

```
  Left-skewed             Symmetric              Right-skewed
  (negative skew)         (zero skew)            (positive skew)
  
       ╭──╮                 ╭──╮                    ╭──╮
      ╱    ╲               ╱    ╲                  ╱    ╲
     ╱      ╲             ╱      ╲                ╱      ╲
  ──╱        ╲──       ──╱        ╲──          ──╱        ╲──────
  
  mean < median        mean ≈ median          mean > median
  
  Example:             Example:               Example:
  Age at retirement    Heights of adults      Household income
```

**Skewness** is a number: ≈ 0 → symmetric, > 0 → right-skewed, < 0 → left-skewed.

**Why it matters for ML:** Skewed features can mislead models that assume symmetric distributions. Common fix: apply a **log transform** to right-skewed data.

### Kurtosis

**Kurtosis** measures whether the data has *heavy tails* (more extreme values than expected) or *light tails*.

```
  Low Kurtosis              Normal                High Kurtosis
  (platykurtic)           (mesokurtic)            (leptokurtic)
  
       ╭────╮                ╭──╮                     ╭╮
      ╱      ╲              ╱    ╲                   ╱  ╲
     ╱        ╲            ╱      ╲                 ╱    ╲
  ──╱          ╲──      ──╱        ╲──          ───╱      ╲───
  
  Flat top, thin tails   "Normal" bell          Sharp peak, fat tails
  Few outliers                                  Many outliers
```

Don't memorize the Greek names. Remember: **high kurtosis = fat tails = more surprises.**

### Outliers

**Why They Matter:** One corrupted sensor reading, one data-entry typo where someone typed 50000 instead of 500 — any of these can drag the mean, inflate the std, and mislead your model.

**The IQR Method:**

```
Lower bound = Q1 - 1.5 × IQR
Upper bound = Q3 + 1.5 × IQR

Anything outside [lower bound, upper bound] is flagged as an outlier.
```

**What to Do With Outliers:**

| Strategy | When to Use |
|----------|------------|
| **Remove** | Clearly erroneous data (sensor malfunction, typo) |
| **Cap / Winsorize** | Replace extreme values with the 1st/99th percentile value |
| **Transform** | Apply log transform to compress the range |
| **Keep** | The value is real and meaningful (fraud detection: outliers ARE the signal) |
| **Investigate** | Before any action — understand *why* it's extreme |

> **Common Mistake:** Automatically removing all outliers without investigating. In fraud detection, the outliers ARE the fraud.

### Normal Distribution

This is the most important distribution in statistics. Nearly every statistical test, most confidence intervals, and many ML algorithms depend on it (also called the **Gaussian distribution** — same thing).

**Plain Language:** Measure the height of 10,000 random adults. Plot a histogram. You get a bell:

```
  Number of
  people
     │
  600│           ╭───╮
     │         ╱│     │╲
  400│       ╱  │     │  ╲
     │     ╱    │     │    ╲
  200│   ╱      │     │      ╲
     │ ╱        │     │        ╲
   0 ├──────────┼─────┼──────────
     150       170   180       200
                  Height (cm)
                    ↑
                   mean
```

A normal distribution is completely defined by just two numbers: **μ** (mean — where the center sits) and **σ** (standard deviation — how wide the bell is).

**Notation:** X ~ N(μ, σ²)

### Gaussian Distribution

The **Gaussian distribution** is another name for the Normal distribution — named after mathematician Carl Friedrich Gauss. In ML literature, you'll see "Gaussian" and "Normal" used interchangeably. They are the same thing.

#### The 68-95-99.7 Rule

```
  68% within 1σ  │  95% within 2σ  │  99.7% within 3σ

       ╭─────────╮
      ╱ 68% data  ╲
  ───╱──────────────╲───
   μ-3σ  μ-σ  μ  μ+σ  μ+3σ
```

- **68%** of data falls within 1 standard deviation of the mean.
- **95%** within 2 standard deviations.
- **99.7%** within 3 standard deviations.

> **Where this shows up:** Anomaly detection systems often flag data points beyond 2σ or 3σ as suspicious.

### Z-Score

**The Problem:** Student A scored 80 in Math (class mean: 70, std: 5). Student B scored 85 in English (class mean: 82, std: 10). Who did better *relative to their class*?

**Formula:** z = (x − μ) / σ

```
Student A (Math):    z = (80 - 70) / 5  = +2.0
Student B (English): z = (85 - 82) / 10 = +0.3
```

Student A is 2 standard deviations above the mean. Student B is 0.3 above. **Student A performed relatively better.**

| Z-Score | Meaning |
|---------|---------|
| z = 0 | Exactly at the mean |
| z = +1 | One std above (better than ~84%) |
| z = +2 | Two stds above (better than ~97.7%) |
| z = -3 | Three stds below — extremely rare |

Converting to z-scores gives the **standard normal distribution** N(0, 1). This is exactly what **standardization** does in ML preprocessing.

```python
import numpy as np
math_scores = np.array([65, 70, 72, 80, 68, 75, 78])
z = (80 - np.mean(math_scores)) / np.std(math_scores, ddof=1)
print(f"Z-score: {z:.2f}")
```

---

## 2.2.5 Statistical Inference

### Confidence Interval

**The Problem:** You survey 200 customers and find 60% are satisfied. Can you claim 60% of *all* customers are satisfied? Not exactly — those 200 are a *sample*, and samples carry uncertainty.

**Plain Language:** A **confidence interval** is a range around your estimate that you're "fairly sure" contains the true population value.

"We are 95% confident that customer satisfaction is between 53% and 67%."

**Technical:**

```
Confidence Interval = x̄ ± z* × (s / √n)

where:
  x̄   = sample mean
  z*  = z-score for desired confidence level (1.96 for 95%)
  s   = sample standard deviation
  n   = sample size
  s/√n = "standard error"
```

**Worked Example:** A food delivery app samples 100 orders: mean = 35 min, std = 8 min.

```
Standard error = 8 / √100 = 0.8
Margin of error = 1.96 × 0.8 = 1.568
CI = 35 ± 1.568 = [33.43, 36.57]
```

"We are 95% confident the true mean delivery time is between 33.4 and 36.6 minutes."

**What Makes Intervals Narrower or Wider?**

| Factor | Effect |
|--------|--------|
| **Larger sample (n)** | **Narrower** — more data, more certainty |
| **Smaller std (s)** | **Narrower** — less variability |
| **Higher confidence level** | **Wider** — being "more sure" requires a bigger net |

> **Where this shows up:** A/B testing is built on confidence intervals. "Version B increased CTR by 2.3% [95% CI: 0.8% to 3.8%]" — because the interval is above zero, the improvement is *statistically significant*.

### Sampling

**Why Sampling Matters:** **How you pick your sample determines whether your conclusions are valid.** A biased sample → biased statistics → biased model → wrong decisions.

```mermaid
graph TD
    S[Sampling Methods] --> P[Probability-Based<br/>every member has a<br/>known chance of selection]
    S --> NP[Non-Probability<br/>selection is not random]
    
    P --> SRS["Simple Random<br/>Everyone equally likely"]
    P --> STRAT["Stratified<br/>Sample from each group<br/>proportionally"]
    P --> SYS["Systematic<br/>Pick every kth item"]
    P --> CLUST["Cluster<br/>Randomly pick groups,<br/>survey entire groups"]
    
    NP --> CONV["Convenience<br/>Whoever's easiest to reach<br/>⚠️ Heavily biased"]
    NP --> JUDG["Judgmental<br/>Expert picks 'representative' cases<br/>⚠️ Expert bias"]
    
    style P fill:#4CAF50,color:#fff
    style NP fill:#F44336,color:#fff
```

**Sampling Bias in ML:**

| Bias Type | ML Consequence |
|-----------|---------------|
| **Selection bias** | Model performs well on represented groups, poorly on others |
| **Survivorship bias** | Model learns from successes only, can't predict failures |
| **Temporal bias** | Model trained on 2019 data fails in 2020 (pandemic shift) |

> **Think About It:** If you train a facial recognition model on a dataset that's 85% one ethnicity, the model will perform significantly worse on other ethnicities — not because the algorithm is biased, but because the *training sample* was.

---

## Common Mistakes

| Mistake | Why It's Wrong | The Fix |
|---------|---------------|---------|
| Using mean for skewed data | Outliers drag the mean away from center | Use median for skewed distributions |
| Confusing std with variance | Variance is in squared units, std is in original units | Report std for interpretability |
| Assuming correlation = causation | Correlation measures co-movement, not cause | Look for confounding variables; use experiments |
| Forgetting Bessel's correction | Using n instead of n−1 underestimates sample variance | Use `ddof=1` in NumPy/Pandas |
| Removing outliers blindly | Outliers may be the signal (fraud, anomalies) | Investigate before removing |
| Ignoring distribution shape | Feeding skewed features into models that assume normality | Visualize first; transform if needed |

---

## Interview Insights

### Beginner

**Q: What's the difference between mean and median? When would you use each?**
> Mean uses all values and is best for symmetric data. Median is the middle value and resists outliers — use it for skewed data like income.

### Intermediate

**Q: Explain correlation vs. causation with an example.**
> Correlation measures linear relationship. Causation means direct influence. Ice cream sales and drowning deaths correlate, but hot weather (confounding variable) drives both. Causation requires experiments like A/B tests.

### Senior / System Design

**Q: You're designing an anomaly detection system for financial transactions. How do statistical concepts apply?**
> Model per-customer spending: mean and std of transaction amounts. Flag beyond 3σ. But transaction amounts are right-skewed — log-transform first or use IQR. Build per-customer baselines, not global ones. Update with moving windows for seasonal drift.

---

## Key Takeaways

1. **Mean** = average (sensitive to outliers). **Median** = middle (robust). **Mode** = most frequent.
2. **Variance** measures spread in squared units. **Std** is its square root.
3. **Quartiles** split data into four parts. **IQR** = Q3 − Q1. **Boxplots** visualize everything at once.
4. **Outliers**: beyond Q1 − 1.5×IQR or Q3 + 1.5×IQR. Investigate before removing.
5. **Covariance** = co-movement (scale-dependent). **Correlation** = normalized to [−1, +1].
6. **Correlation ≠ causation.** Always look for confounders.
7. **Skewness** = lopsidedness. **Kurtosis** = tail heaviness.
8. **Normal distribution**: defined by μ and σ. 68-95-99.7 rule.
9. **Z-score** = (x − μ) / σ. Foundation of standardization.
10. **Confidence intervals** quantify uncertainty. Width shrinks with more data.
11. **Sampling method** determines whether conclusions generalize.

---

## What's Coming Next

**2.3 Probability** — Statistics told you how to *describe* data you already have. Probability tells you how to *reason about uncertainty* — what's likely to happen next, how to update beliefs with new evidence (Bayes' theorem), and the mathematical foundations of every ML model's predictions.

---

### Carry forward to next module

New terms defined in this chapter: Mean (average; sensitive to outliers), Median (middle value; robust), Mode (most frequent), Variance (average squared deviation; spread in squared units), Standard deviation (√variance; spread in original units), Bessel's correction (n−1 denominator for samples), Quartile (Q1/Q2/Q3 — 25th/50th/75th percentiles), Percentile (value below which p% of data falls), IQR (Q3−Q1; middle 50% range), Boxplot (visualization showing median/quartiles/whiskers/outliers), Outlier (extreme value; flagged by IQR or z-score), Covariance (co-movement of two variables; scale-dependent), Correlation / Pearson r (normalized to [−1,+1]; scale-free linear relationship), Correlation matrix (pairwise correlations across all features), Confounding variable (hidden third variable causing spurious correlation), Skewness (asymmetry measure; positive = right tail), Kurtosis (tail heaviness; high = more outliers), Normal / Gaussian distribution (bell curve; μ and σ), 68-95-99.7 rule (data within 1/2/3 std), Z-score ((x−μ)/σ), Standard normal (N(0,1)), Standardization (z-score transform), Confidence interval (range around estimate), Standard error (s/√n), Sampling bias (systematic error in sample selection), Distribution (shape of data spread), Histogram (frequency bar chart).
Notation established: x̄ for sample mean, μ for population mean, σ for population std, s for sample std, σ² for variance, r for Pearson correlation, z for z-score, N(μ,σ²) for normal distribution, Q1/Q2/Q3 for quartiles.
