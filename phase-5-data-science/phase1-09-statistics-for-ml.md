---
title: "Statistics for Machine Learning"
phase: "Phase 1: Data Science Foundations — Module 9 of 10"
prerequisites: "Data Literacy (Module 1), Descriptive Statistics & Probability (Modules 2b, 2c), Python/NumPy/Pandas/Data Cleaning (Module 3), EDA (Module 6), Feature Engineering (Modules 7a, 7b), Preprocessing Pipelines (Module 8)"
estimated_read_time: "1–2 weeks"
learning_objectives:
  - "9.1 — Explain what a hypothesis test actually does, in plain language, and set up null and alternative hypotheses for a given business question"
  - "9.2 — Interpret a p-value correctly — including what it does NOT mean — and apply it to decide whether a result is statistically significant"
  - "9.3 — Choose the right statistical test (t-test, chi-square, ANOVA, correlation test) for a given data comparison and justify the choice"
  - "9.4 — Design and analyze an A/B test end-to-end: sample size, test selection, significance check, and business interpretation"
  - "9.5 — Construct and interpret confidence intervals, and explain how they relate to hypothesis tests and real-world decision-making"
---

# Module 9 — Statistics for Machine Learning

---

# Table of Contents

- [9.1 Why This Module Exists](#91-why-this-module-exists)
  - [9.1.1 The Problem: Is It Real or Is It Noise?](#911-the-problem-is-it-real-or-is-it-noise)
  - [9.1.2 From Description to Inference](#912-from-description-to-inference)
- [9.2 Hypothesis Testing — The Core Framework](#92-hypothesis-testing--the-core-framework)
  - [9.2.1 The Courtroom Analogy](#921-the-courtroom-analogy)
  - [9.2.2 Null and Alternative Hypotheses](#922-null-and-alternative-hypotheses)
  - [9.2.3 The Logic of the Test](#923-the-logic-of-the-test)
  - [9.2.4 Test Statistics](#924-test-statistics)
  - [9.2.5 One-Tailed vs Two-Tailed Tests](#925-one-tailed-vs-two-tailed-tests)
- [9.3 The p-Value — Most Misunderstood Number in Data Science](#93-the-p-value--most-misunderstood-number-in-data-science)
  - [9.3.1 What It Actually Means](#931-what-it-actually-means)
  - [9.3.2 What It Does NOT Mean](#932-what-it-does-not-mean)
  - [9.3.3 Significance Level (α)](#933-significance-level-α)
  - [9.3.4 The Decision Rule](#934-the-decision-rule)
- [9.4 Type I and Type II Errors](#94-type-i-and-type-ii-errors)
  - [9.4.1 The Two Ways You Can Be Wrong](#941-the-two-ways-you-can-be-wrong)
  - [9.4.2 The Trade-Off](#942-the-trade-off)
  - [9.4.3 Statistical Power](#943-statistical-power)
- [9.5 Confidence Intervals — Revisited with Depth](#95-confidence-intervals--revisited-with-depth)
  - [9.5.1 From Module 2b to Here](#951-from-module-2b-to-here)
  - [9.5.2 How Confidence Intervals Relate to Hypothesis Tests](#952-how-confidence-intervals-relate-to-hypothesis-tests)
  - [9.5.3 The 95% Misunderstanding](#953-the-95-misunderstanding)
- [9.6 The t-Test — Comparing Two Groups](#96-the-t-test--comparing-two-groups)
  - [9.6.1 When You Need It](#961-when-you-need-it)
  - [9.6.2 One-Sample t-Test](#962-one-sample-t-test)
  - [9.6.3 Two-Sample Independent t-Test](#963-two-sample-independent-t-test)
  - [9.6.4 Paired t-Test](#964-paired-t-test)
  - [9.6.5 When t-Tests Break — Assumptions](#965-when-t-tests-break--assumptions)
- [9.7 Chi-Square Test — Categorical vs Categorical](#97-chi-square-test--categorical-vs-categorical)
  - [9.7.1 The Problem It Solves](#971-the-problem-it-solves)
  - [9.7.2 Chi-Square Test of Independence](#972-chi-square-test-of-independence)
  - [9.7.3 Worked Example](#973-worked-example)
- [9.8 ANOVA — Comparing More Than Two Groups](#98-anova--comparing-more-than-two-groups)
  - [9.8.1 Why Not Just Run Multiple t-Tests?](#981-why-not-just-run-multiple-t-tests)
  - [9.8.2 How ANOVA Works](#982-how-anova-works)
  - [9.8.3 Worked Example](#983-worked-example)
  - [9.8.4 Post-Hoc Tests — Which Groups Differ?](#984-post-hoc-tests--which-groups-differ)
- [9.9 Correlation Tests](#99-correlation-tests)
  - [9.9.1 Beyond the Correlation Coefficient](#991-beyond-the-correlation-coefficient)
  - [9.9.2 Pearson vs Spearman vs Kendall](#992-pearson-vs-spearman-vs-kendall)
- [9.10 A/B Testing — Statistics in Production](#910-ab-testing--statistics-in-production)
  - [9.10.1 What an A/B Test Actually Is](#9101-what-an-ab-test-actually-is)
  - [9.10.2 Designing an A/B Test](#9102-designing-an-ab-test)
  - [9.10.3 Running the Test — Full Worked Example](#9103-running-the-test--full-worked-example)
  - [9.10.4 Common A/B Testing Mistakes](#9104-common-ab-testing-mistakes)
- [9.11 Sampling Bias — When Your Data Lies](#911-sampling-bias--when-your-data-lies)
  - [9.11.1 Why It Matters More Than Any Test](#9111-why-it-matters-more-than-any-test)
  - [9.11.2 Types of Bias That Break Everything](#9112-types-of-bias-that-break-everything)
- [9.12 Multiple Testing — The Hidden Trap](#912-multiple-testing--the-hidden-trap)
  - [9.12.1 The Problem](#9121-the-problem)
  - [9.12.2 Corrections](#9122-corrections)
- [9.13 Effect Size — Statistical vs Practical Significance](#913-effect-size--statistical-vs-practical-significance)
  - [9.13.1 The Problem with p-Values Alone](#9131-the-problem-with-p-values-alone)
  - [9.13.2 Common Effect Size Measures](#9132-common-effect-size-measures)
- [9.14 Choosing the Right Test — Decision Framework](#914-choosing-the-right-test--decision-framework)
- [9.15 Common Mistakes](#915-common-mistakes)
- [9.16 Practice & Projects](#916-practice--projects)
- [9.17 Interview Questions](#917-interview-questions)
- [Key Takeaways](#key-takeaways)
- [Concept Map — How It All Connects](#concept-map--how-it-all-connects)
- [What's Coming Next](#whats-coming-next)
- [Carry Forward to Next Module](#carry-forward-to-next-module)

---

You've spent the last eight modules learning to collect, clean, explore, transform, and pipeline data. You can take a raw CSV and produce a leak-proof, model-ready dataset. You've computed means, medians, standard deviations, and correlations. You've drawn histograms and heatmaps.

But here's the question none of those tools can answer:

You trained Model A on your pipeline output. Accuracy: 87%. You trained Model B. Accuracy: 89%. Is Model B *actually* better — or did it just get lucky on the particular random split you happened to use?

Or: your company runs two versions of a landing page. Version B gets a 3.2% click-through rate, Version A gets 2.9%. Your manager wants to switch to Version B. Should you? That 0.3 percentage point difference — is it a real improvement, or just the kind of random wobble you'd see even if both pages were identical?

Or: you notice in your EDA that customers who use the mobile app have a 12% higher retention rate than web-only users. Does the app *cause* better retention? Or are mobile users just a different kind of customer?

Descriptive statistics — mean, median, standard deviation — can *describe* what you see. But they can't tell you whether what you see is *real* or *noise*. They can't tell you whether a pattern in your sample reflects a genuine pattern in the population, or is just a fluke of the particular data you happened to collect.

That's what **inferential statistics** does. It's the toolkit for making claims about a population based on a sample, and — critically — for *quantifying how confident you should be* in those claims.

> **Callback to Module 2b (Statistics):** You learned descriptive statistics — mean, median, variance, standard deviation, skewness, correlation. Those tools summarize data you already have. This module builds on top: you'll use those summaries to make *inferences* about data you *haven't* seen — the broader population, the future, the next batch of users. You also met confidence intervals and sampling briefly. Here, they get the full treatment they deserve.

---

# 9.1 Why This Module Exists

---

## 9.1.1 The Problem: Is It Real or Is It Noise?

Every dataset is a **sample** — a small piece of a larger reality. Your 10,000-row dataset of customer purchases is a sample from the millions of purchases that could happen. Your A/B test with 5,000 users per group is a sample from the millions of users who might eventually see your page.

Samples are noisy. Even if two landing pages are *identical* in their true effectiveness, the 5,000 users who saw Version A and the 5,000 who saw Version B will produce *different* click-through rates — just by chance. Maybe the Version B group happened to include more impulse buyers. Maybe Version A was shown more often on a slow Monday. Random variation is baked into every sample.

The central question of inferential statistics is: **given the noise in my sample, is the pattern I see strong enough that it probably reflects something real?**

```
                    Population (true reality)
                    ┌──────────────────────────────────┐
                    │  True click-through rate: 3.0%   │
                    │  (same for both versions —       │
                    │   there's no real difference)     │
                    └──────────────┬───────────────────┘
                                   │
                         ┌─────────┴─────────┐
                         │   Random           │
                         │   Sampling         │
                         └─────────┬──────────┘
                                   │
              ┌────────────────────┼───────────────────┐
              ▼                                        ▼
    Sample A (5,000 users)                   Sample B (5,000 users)
    CTR: 2.9%                                CTR: 3.2%
    
    Observed difference: 0.3 percentage points
    
    Question: Is this difference REAL, or just NOISE?
```

Without inferential statistics, you can't answer that question. You'd either:
- Assume every difference is real (and constantly chase noise), or
- Assume nothing is real until it's enormous (and miss genuine improvements)

Both are bad. Statistics gives you a principled framework for deciding.

---

## 9.1.2 From Description to Inference

Here's the conceptual shift:

| Descriptive Statistics | Inferential Statistics |
|---|---|
| "The mean age in our sample is 35.4" | "We're 95% confident the population mean is between 34.1 and 36.7" |
| "Group B's conversion rate is 0.3% higher" | "The difference is statistically significant (p = 0.02)" |
| "Features X and Y have a correlation of 0.45" | "The correlation is significantly different from zero (p < 0.001)" |
| Summarizes what *is* | Infers what *would be* if you had more data |

Descriptive statistics looks backward at your data. Inferential statistics looks forward to the broader truth your data is a sample of.

---

# 9.2 Hypothesis Testing — The Core Framework

---

## 9.2.1 The Courtroom Analogy

Before the formal definitions, let's build an analogy that makes the whole framework click.

A defendant is on trial. In most legal systems, the starting assumption is **innocent until proven guilty**. The prosecution must present enough evidence to convince the jury *beyond a reasonable doubt* that the defendant is guilty. If the evidence isn't strong enough, the verdict is "not guilty" — which doesn't mean "innocent," it means "not enough evidence to convict."

Hypothesis testing works the same way:

| Courtroom | Hypothesis Testing |
|---|---|
| Defendant is innocent (starting assumption) | The null hypothesis H₀ is true (no effect, no difference) |
| Prosecution presents evidence | You collect data and compute a test statistic |
| "Beyond a reasonable doubt" | Significance level α (typically 0.05) |
| Verdict: Guilty | Reject H₀ — evidence suggests a real effect |
| Verdict: Not Guilty | Fail to reject H₀ — not enough evidence |
| "Not guilty" ≠ "innocent" | "Fail to reject" ≠ "H₀ is true" |

That last row is one of the most important ideas in this entire chapter. We'll come back to it.

---

## 9.2.2 Null and Alternative Hypotheses

Every hypothesis test starts with two competing claims:

**The null hypothesis (H₀):** The boring, default, nothing-interesting-is-happening claim. "There is no difference." "There is no effect." "The drug doesn't work." "Both pages perform the same."

**The alternative hypothesis (H₁ or Hₐ):** The interesting claim you're trying to find evidence for. "There *is* a difference." "The drug works." "Page B is better."

You never *prove* the alternative hypothesis. You either *reject* the null (evidence supports the alternative) or *fail to reject* the null (not enough evidence).

**Examples:**

| Business Question | H₀ (Null) | H₁ (Alternative) |
|---|---|---|
| Is the new landing page better? | CTR_new = CTR_old | CTR_new ≠ CTR_old |
| Does this drug lower blood pressure? | μ_drug = μ_placebo | μ_drug < μ_placebo |
| Are churn rates different by region? | Churn rates are the same across regions | At least one region differs |
| Is there a correlation between ad spend and revenue? | ρ = 0 (no correlation) | ρ ≠ 0 |

> **Think About It:** Why is the null hypothesis always the "nothing is happening" claim? Because it's the safe default. If you're going to change a product, spend money on a new feature, or prescribe a drug, you want to be confident the change *actually works*. The burden of proof is on the claim that something interesting is happening — not on the status quo.

---

## 9.2.3 The Logic of the Test

Here's the reasoning chain — it's an argument by contradiction:

1. **Assume H₀ is true.** "Assume there's no difference between the two pages."
2. **Ask: if H₀ were true, how likely is the data I observed?** "If both pages really have the same CTR, how often would I see a difference as large as 0.3% just by random chance?"
3. **If the answer is "very unlikely" → reject H₀.** "If there's only a 2% chance of seeing this big a difference by luck alone, then luck probably isn't the explanation. There probably *is* a real difference."
4. **If the answer is "quite likely" → fail to reject H₀.** "If there's a 35% chance of seeing this difference by luck, then luck is a perfectly good explanation. I can't claim a real difference."

The number that answers "how likely is this data under H₀" is the **p-value**. But before we get there, let's formalize the tool that measures "how extreme is this data."

---

## 9.2.4 Test Statistics

A **test statistic** is a single number that summarizes how far your observed data is from what you'd expect if H₀ were true.

Different tests produce different test statistics:

| Test | Test Statistic | What It Measures |
|---|---|---|
| t-test | t | How many standard errors the sample mean is from the hypothesized mean |
| Chi-square | χ² | How much observed category counts deviate from expected counts |
| ANOVA | F | Ratio of between-group variance to within-group variance |
| Z-test | z | How many standard deviations the sample statistic is from the hypothesized value |

The bigger the test statistic, the more your data deviates from H₀, and the stronger the evidence against it.

> **Callback to Module 2b:** The z-score you learned — z = (x − μ) / σ — is the simplest test statistic. It measures "how many standard deviations away from the mean is this value?" The t-statistic is the same idea, adjusted for small samples.

---

## 9.2.5 One-Tailed vs Two-Tailed Tests

**Two-tailed test:** You're checking for *any* difference, in either direction. "Is the new page *different* from the old one?" (It could be better or worse.)

**One-tailed test:** You're checking for a difference in a *specific* direction. "Is the new page *better* than the old one?"

```
Two-tailed (H₁: μ ≠ μ₀)              One-tailed right (H₁: μ > μ₀)

        ╭──────╮                              ╭──────╮
       ╱        ╲                            ╱        ╲
      ╱          ╲                          ╱          ╲
   ██╱            ╲██                      ╱            ╲██
   ──┴────────────┴──                    ──┴────────────┴──
   α/2              α/2                                    α

   Reject if too far in                  Reject only if far
   EITHER direction                      to the RIGHT
```

**When to use which:**

- **Two-tailed** is the default. Use it when you'd be interested in the result either way — if the new page is better *or* worse.
- **One-tailed** is appropriate only when a difference in one direction would be treated identically to no difference. This is rare. If your new drug could make patients *worse*, you want to know that — so use two-tailed.

> **Common Mistake:** Using a one-tailed test to get a smaller p-value. If you run a two-tailed test and get p = 0.08, switching to one-tailed gives you p = 0.04 — which crosses the 0.05 threshold. This is statistical malpractice. Decide the direction *before* seeing the data, not after.

---

# 9.3 The p-Value — Most Misunderstood Number in Data Science

---

This single concept trips up more data scientists — in interviews, in practice, and in research papers — than any other. It's worth getting right.

## 9.3.1 What It Actually Means

### Pass 1: Plain Language

Imagine you flip a coin 100 times and get 60 heads. Is the coin fair? 

A fair coin should give you about 50 heads, but random variation means you won't get *exactly* 50 every time. Sometimes you'd get 48, sometimes 53. So is 60 unusual enough to call the coin unfair?

The p-value answers: **if the coin were perfectly fair, what's the probability of getting 60 or more heads just by luck?**

For this example, the p-value is about 0.028 — meaning there's only a 2.8% chance of getting this many heads if the coin is truly fair. That's pretty unusual. You'd be reasonably justified in suspecting the coin is biased.

### Pass 2: Technical

The **p-value** is the probability of observing data *at least as extreme* as what you actually observed, *assuming the null hypothesis is true*.

Formally: p = P(test statistic ≥ observed value | H₀ is true)

It is **not** the probability that H₀ is true. It is **not** the probability that your result happened by chance. It is the probability of *the data* under a *specific assumption*.

### Pass 3: Production Reality

In A/B testing systems, the p-value drives automated decisions worth millions. A product team launches a new checkout flow. After two weeks, the system reports: "Conversion rate increased by 1.2%, p = 0.03." This means: if the new checkout flow had *zero* real effect, there's only a 3% chance of seeing an improvement this large or larger in the data collected. The team decides the improvement is real and rolls out the change.

But here's where it gets dangerous: companies run hundreds of A/B tests. At α = 0.05, 5% of tests with *no real effect* will produce a "significant" result purely by chance. A company running 100 tests a year expects 5 false positives — 5 changes that appear to work but don't. This is why mature A/B testing platforms use multiple testing corrections and focus on effect sizes alongside p-values.

---

## 9.3.2 What It Does NOT Mean

This section exists because these misinterpretations are *everywhere* — in textbooks, in research papers, and in interviews.

| What people say | Why it's wrong | What's actually true |
|---|---|---|
| "There's a 3% chance H₀ is true" | p-value is about the *data*, not about the hypothesis | p = P(data this extreme \| H₀ true), NOT P(H₀ true \| data) |
| "There's a 97% chance the effect is real" | That's 1 − p, and it doesn't mean that | You'd need Bayesian analysis with a prior to get P(H₁ \| data) |
| "The result happened by chance" | The result *always* has some element of chance | The p-value measures how *surprising* the result would be under H₀ |
| "p = 0.04 means 4% probability of a false positive" | The false positive rate depends on the base rate of true effects | p < 0.05 combined with a low prior probability of the effect can still yield a high false positive rate (this is the base rate fallacy again) |
| "p = 0.05 is significant, p = 0.06 is not" | The cutoff is a convention, not a cliff | p = 0.05 and p = 0.06 represent almost identical evidence |

> **Interview Insight:** "What does a p-value of 0.03 mean?" is one of the most common data science interview questions. The correct answer: "If the null hypothesis were true — if there were genuinely no effect — there's a 3% probability of observing data at least as extreme as what we got. It's the probability of the data given the null, not the probability of the null given the data."

---

## 9.3.3 Significance Level (α)

The **significance level α** is the threshold you set *before* running the test. It's the maximum false positive rate you're willing to tolerate.

The convention is α = 0.05 (5%). This means you're accepting a 5% chance of rejecting H₀ when it's actually true (false positive / Type I error).

| α value | Strictness | Typical use |
|---|---|---|
| 0.10 | Lenient | Exploratory research, early-stage screening |
| 0.05 | Standard | Most scientific research, standard A/B tests |
| 0.01 | Strict | Medical trials, high-stakes decisions |
| 0.001 | Very strict | Particle physics (5σ), genetic studies |

**Why 0.05?** It's a convention, not a law of nature. Ronald Fisher suggested it in the 1920s as a "convenient" threshold. It stuck. There's nothing magical about it — but it's what your audience expects, so deviating requires justification.

---

## 9.3.4 The Decision Rule

```mermaid
flowchart TD
    A["Compute test statistic\nfrom your data"] --> B["Calculate p-value"]
    B --> C{"p ≤ α?"}
    C -- "Yes" --> D["Reject H₀\n'Result is statistically significant'\nEvidence supports H₁"]
    C -- "No" --> E["Fail to reject H₀\n'Result is NOT statistically significant'\nInsufficient evidence for H₁"]
    
    style D fill:#2E7D32,color:#fff
    style E fill:#C62828,color:#fff
```

**Critical language note:** You *reject* H₀ or *fail to reject* H₀. You never "accept" H₀. Failing to reject means the evidence wasn't strong enough — not that H₀ is true. Just like "not guilty" doesn't mean "innocent."

---

# 9.4 Type I and Type II Errors

---

## 9.4.1 The Two Ways You Can Be Wrong

Every decision has two possible mistakes. A hypothesis test is a decision — reject or don't reject — so it has two types of errors:

```
                            Reality
                    ┌──────────────┬──────────────┐
                    │  H₀ is TRUE  │ H₀ is FALSE  │
                    │  (no effect) │ (real effect) │
    ┌───────────────┼──────────────┼──────────────┤
    │ Reject H₀     │  TYPE I      │  CORRECT     │
    │ ("significant")│  ERROR ❌    │  ✅           │
    │               │  False       │  True         │
    │               │  Positive    │  Positive     │
    ├───────────────┼──────────────┼──────────────┤
    │ Fail to       │  CORRECT     │  TYPE II      │
    │ reject H₀     │  ✅           │  ERROR ❌    │
    │ ("not signif.")│  True        │  False        │
    │               │  Negative    │  Negative     │
    └───────────────┴──────────────┴──────────────┘
```

**Type I Error (False Positive):** You conclude there's an effect when there isn't one. You roll out a new feature that doesn't actually help. You publish a finding that can't be replicated. You prescribe a drug that doesn't work.

**Type II Error (False Negative):** You miss a real effect. You stick with the old feature when the new one was genuinely better. You don't publish a finding that was real. You reject a drug that actually works.

**Real-world examples that make this stick:**

| Scenario | Type I Error (false alarm) | Type II Error (missed catch) |
|---|---|---|
| Spam filter | Legitimate email sent to spam | Spam arrives in inbox |
| Cancer screening | Healthy person told they might have cancer | Cancer missed, patient not treated |
| A/B test | Ship a change that doesn't help | Miss a change that would have helped |
| Fraud detection | Block a legitimate transaction | Let a fraudulent transaction through |

Which error is worse depends entirely on the context. In cancer screening, Type II (missing cancer) is catastrophic — you'd rather have false alarms. In fraud detection, it depends on the cost: blocking a legitimate customer is annoying, but letting fraud through costs money.

---

## 9.4.2 The Trade-Off

You can't minimize both errors simultaneously. They're on a seesaw.

```
    Lower α (stricter threshold)
    ──────────────────────────────►
    
    Fewer Type I errors (fewer false positives)
    More Type II errors (miss more real effects)
    
    ◄──────────────────────────────
    Higher α (lenient threshold)
    
    More Type I errors (more false positives)
    Fewer Type II errors (catch more real effects)
```

Lowering α from 0.05 to 0.01 means you demand stronger evidence before rejecting H₀. Fewer false alarms — but you also become harder to convince, so you miss more real effects.

The only way to reduce *both* errors simultaneously is to **collect more data**. Larger samples give you more statistical power to detect real effects without increasing false positives.

---

## 9.4.3 Statistical Power

**Power** = 1 − β = probability of correctly rejecting H₀ when it's false = probability of detecting a real effect when one exists.

A test with 80% power (the typical minimum standard) means: if there's a real effect, you have an 80% chance of detecting it and a 20% chance of missing it.

**What affects power:**

| Factor | More power when... | Why |
|---|---|---|
| **Sample size (n)** | Larger | More data reduces noise, making the real signal easier to detect |
| **Effect size** | Larger | A big difference is easier to spot than a tiny one |
| **Significance level (α)** | Higher (more lenient) | Lower bar for rejection → easier to reject H₀ |
| **Variance** | Lower | Less noise means the signal stands out more |

**Power analysis** is the process of calculating how many samples you need *before* running the test to achieve a desired power level. This is critical for A/B test design — we'll cover it in Section 9.10.

---

# 9.5 Confidence Intervals — Revisited with Depth

---

## 9.5.1 From Module 2b to Here

> **Callback to Module 2b, section 2.2.5:** You learned the mechanics of confidence intervals: CI = x̄ ± z* × (s / √n). You computed one for delivery times. Here, we go deeper — what does "95% confident" actually mean, and how do confidence intervals connect to hypothesis tests?

A confidence interval gives you a *range* of plausible values for a population parameter, not just a single point estimate. Instead of saying "the mean delivery time is 35 minutes," you say "the mean delivery time is between 33.4 and 36.6 minutes, with 95% confidence."

Why is the range better than the point? Because the point estimate will *always* be slightly wrong — your sample mean is never exactly the population mean. The interval tells you *how wrong* you might be.

---

## 9.5.2 How Confidence Intervals Relate to Hypothesis Tests

This connection is elegant and practical:

**A 95% confidence interval is the set of all values that a hypothesis test at α = 0.05 would *not* reject.**

If you test H₀: μ = 34 and your 95% CI is [33.4, 36.6], then 34 is *inside* the interval — and the test would fail to reject. But if you test H₀: μ = 32, that's *outside* the interval — and the test would reject.

```
    95% Confidence Interval: [33.4 ————————— 36.6]
    
    H₀: μ = 34        34 is inside CI → fail to reject
    H₀: μ = 37        37 is outside CI → reject
    H₀: μ = 32        32 is outside CI → reject
```

This means confidence intervals are strictly *more informative* than hypothesis tests. A test gives you a binary yes/no. An interval gives you the full range of plausible values, *and* you can read off the test result from it.

> **Interview Insight:** "What's the relationship between a confidence interval and a hypothesis test?" → "They're two views of the same thing. A 95% CI contains all values that wouldn't be rejected by a test at α = 0.05. But the CI is more informative — it tells you the plausible range and magnitude of the effect, while the test only tells you reject or not."

---

## 9.5.3 The 95% Misunderstanding

### Pass 1: Plain Language

"95% confident" does **not** mean "there's a 95% probability the true value is in this interval."

That sounds like it means that, but it doesn't — and the distinction matters.

Before you compute the interval, you don't know where it will land. The *method* you're using will produce an interval that captures the true value 95% of the time, across many repetitions. But once you've computed a *specific* interval — say, [33.4, 36.6] — the true mean either is or isn't inside it. There's no probability about it.

Think of it this way: a factory produces boxes. 95% of the boxes contain a gold coin. You pick a box. Before you open it, there's a 95% chance it has a coin. But the coin is either in there or it's not — the box doesn't have a "95% coin" inside it.

### Pass 2: Technical

The confidence level refers to the *procedure*, not the *specific interval*. If you repeated the experiment many times, each time computing a 95% CI, about 95% of those intervals would contain the true parameter. Any given interval either contains the truth or it doesn't — you just don't know which.

```
    Experiment 1:  ──────[====CI====]────── ← contains μ ✅
    Experiment 2:  ──────[===CI===]──────── ← contains μ ✅
    Experiment 3:  ─────────────[===CI===]─ ← misses μ ❌
    Experiment 4:  ──────[=====CI=====]──── ← contains μ ✅
    Experiment 5:  ────[===CI===]────────── ← contains μ ✅
                              ↑
                              μ (true population mean)
    
    Over many experiments: ~95% of CIs contain μ
```

---

# 9.6 The t-Test — Comparing Two Groups

---

## 9.6.1 When You Need It

Your EDA from Module 6 revealed that male passengers have a different average fare than female passengers. The correlation matrix from Module 8 showed that different preprocessing strategies produce different accuracy scores. You grouped data and saw differences everywhere.

But are those differences *real*?

The **t-test** answers one specific question: **is the mean of one group significantly different from the mean of another group (or from a specific value)?**

It's the workhorse of inferential statistics — the test you'll reach for most often.

There are three flavors:

| Type | Question | Example |
|---|---|---|
| **One-sample** | Is the mean different from a known value? | "Is our average delivery time different from the promised 30 minutes?" |
| **Two-sample independent** | Are the means of two separate groups different? | "Do male and female passengers pay different average fares?" |
| **Paired** | Is there a before/after difference in the *same* subjects? | "Did a training program improve test scores? (Same students, pre vs post)" |

---

## 9.6.2 One-Sample t-Test

**Scenario:** A food delivery company promises an average delivery time of 30 minutes. You sample 50 recent deliveries and find a mean of 32.4 minutes with a standard deviation of 6.8 minutes. Are deliveries significantly slower than promised?

**Hypotheses:**
- H₀: μ = 30 (deliveries meet the promise)
- H₁: μ ≠ 30 (deliveries differ from the promise)

**Intuition:** The sample mean is 32.4, not 30. But samples are noisy. The question is: is 32.4 far enough from 30, given the variability in the data, to be unlikely under H₀?

**The test statistic:**

```
         x̄ − μ₀        32.4 − 30         2.4
t = ─────────── = ─────────────── = ─────────── = 2.496
       s / √n        6.8 / √50         0.962
```

The sample mean is about 2.5 standard errors away from the hypothesized mean. That's a lot.

**Code:**

```python
import numpy as np
from scipy import stats

# Sample data: 50 delivery times (simulated for illustration)
np.random.seed(42)
delivery_times = np.random.normal(loc=32.4, scale=6.8, size=50)

# One-sample t-test: is the mean different from 30?
t_stat, p_value = stats.ttest_1samp(delivery_times, popmean=30)

print(f"Sample mean:   {delivery_times.mean():.2f} minutes")
print(f"Sample std:    {delivery_times.std(ddof=1):.2f} minutes")
print(f"t-statistic:   {t_stat:.3f}")
print(f"p-value:       {p_value:.4f}")

if p_value < 0.05:
    print("→ Reject H₀: Delivery times are significantly different from 30 minutes.")
else:
    print("→ Fail to reject H₀: No significant difference from 30 minutes.")
```

**Interpreting the output:** If t = 2.496 and p = 0.016, then under H₀ (true mean is 30), there's only a 1.6% chance of seeing a sample mean this far from 30. That's below α = 0.05, so you reject H₀. The deliveries are significantly slower than promised.

**But also report the confidence interval — it's more useful:**

```python
# 95% confidence interval for the true mean
ci = stats.t.interval(0.95, df=len(delivery_times)-1,
                       loc=delivery_times.mean(),
                       scale=stats.sem(delivery_times))
print(f"95% CI: [{ci[0]:.2f}, {ci[1]:.2f}] minutes")
# e.g., "95% CI: [30.47, 34.33] minutes"
```

The CI tells you *how much* slower — the true mean is plausibly between 30.5 and 34.3 minutes. That's more actionable than just "it's significantly different."

---

## 9.6.3 Two-Sample Independent t-Test

**Scenario:** You want to know if male and female passengers paid significantly different fares on the Titanic.

**Hypotheses:**
- H₀: μ_male = μ_female (no difference in average fare)
- H₁: μ_male ≠ μ_female (fares differ)

**Intuition:** You compute the mean fare for each group. But two sample means will *always* differ slightly — even if the population means are identical. The t-test asks: is the observed difference *large enough relative to the variability within each group* to be unlikely under H₀?

```python
import pandas as pd
from scipy import stats

# Suppose you have a Titanic DataFrame with 'Sex' and 'Fare' columns
# male_fares = df[df['Sex'] == 'male']['Fare'].dropna()
# female_fares = df[df['Sex'] == 'female']['Fare'].dropna()

# Simulated for illustration:
np.random.seed(42)
male_fares = np.random.exponential(scale=20, size=577)       # mean ~20
female_fares = np.random.exponential(scale=35, size=314)     # mean ~35

# Two-sample independent t-test
t_stat, p_value = stats.ttest_ind(male_fares, female_fares, equal_var=False)
# equal_var=False → Welch's t-test (doesn't assume equal variances; safer default)

print(f"Male mean fare:   £{male_fares.mean():.2f}")
print(f"Female mean fare: £{female_fares.mean():.2f}")
print(f"Difference:       £{female_fares.mean() - male_fares.mean():.2f}")
print(f"t-statistic:      {t_stat:.3f}")
print(f"p-value:          {p_value:.6f}")

if p_value < 0.05:
    print("→ Reject H₀: Fare difference is statistically significant.")
else:
    print("→ Fail to reject H₀: No significant fare difference.")
```

**Why `equal_var=False`?** The standard Student's t-test assumes both groups have the same variance. In practice, they rarely do. **Welch's t-test** (`equal_var=False`) doesn't make this assumption and is the safer default. Use it unless you have a specific reason not to.

---

## 9.6.4 Paired t-Test

**Scenario:** You have 30 employees who took a training course. You have their test scores *before* and *after* the course. Did the training help?

The key difference from the two-sample test: these aren't two independent groups. Each "before" measurement is paired with an "after" measurement *from the same person*. The paired t-test accounts for this by testing whether the *mean difference* (after − before) is significantly different from zero.

```python
np.random.seed(42)
before = np.random.normal(loc=70, scale=10, size=30)
# After training, scores improve by 5 points on average, with noise
after = before + np.random.normal(loc=5, scale=8, size=30)

# Paired t-test
t_stat, p_value = stats.ttest_rel(before, after)

print(f"Mean before:  {before.mean():.1f}")
print(f"Mean after:   {after.mean():.1f}")
print(f"Mean change:  {(after - before).mean():.1f}")
print(f"t-statistic:  {t_stat:.3f}")
print(f"p-value:      {p_value:.4f}")

if p_value < 0.05:
    print("→ Reject H₀: Training significantly improved scores.")
else:
    print("→ Fail to reject H₀: No significant improvement from training.")
```

**Why pairing matters:** Without pairing, the variability *between individuals* (some people naturally score 50, others score 90) swamps the signal. Pairing removes between-person variability by focusing on each person's *change*. This dramatically increases statistical power.

> **Think About It:** You're comparing Model A's accuracy to Model B's accuracy using 5-fold cross-validation. Each fold produces one accuracy score for Model A and one for Model B. Should you use an independent t-test or a paired t-test? Paired — because each pair of scores comes from the *same* fold of data. The folds aren't independent groups.

---

## 9.6.5 When t-Tests Break — Assumptions

The t-test assumes:

1. **Independence:** Observations within each group are independent of each other. (Violated if data has time-series structure or clustering.)
2. **Approximate normality:** The *sampling distribution of the mean* is approximately normal. For large samples (n > 30), the CLT takes care of this regardless of the data's distribution. For small samples, the data itself should be roughly normal.
3. **No extreme outliers:** A few extreme values can dominate the mean and inflate the variance, making the test unreliable.

**What to do when assumptions are violated:**

| Violation | Solution |
|---|---|
| Severe non-normality, small sample | Use a non-parametric test: **Mann-Whitney U** (two independent groups) or **Wilcoxon signed-rank** (paired) |
| Unequal variances | Use **Welch's t-test** (the `equal_var=False` default) |
| Extreme outliers | Investigate outliers first; consider using the median (non-parametric test) instead of the mean |

```python
# Mann-Whitney U test — non-parametric alternative to independent t-test
u_stat, p_value = stats.mannwhitneyu(male_fares, female_fares, alternative='two-sided')
print(f"Mann-Whitney U: {u_stat:.0f}, p-value: {p_value:.6f}")
```

---

# 9.7 Chi-Square Test — Categorical vs Categorical

---

## 9.7.1 The Problem It Solves

The t-test compares *means* — it works for numeric data. But what about categorical data?

In your Titanic EDA, you saw that female survival rate was ~74% and male survival rate was ~19%. Is this difference statistically significant, or could it be random noise?

You can't compute a "mean" of survival and gender — they're categories. You need a test designed for categorical variables: the **chi-square test of independence**.

**The question it answers:** Are two categorical variables *independent* of each other, or is there a significant association between them?

---

## 9.7.2 Chi-Square Test of Independence

**Intuition:** Build a contingency table (cross-tab) of the two variables. Count how many observations fall in each cell. Then ask: are these counts *different* from what you'd expect if the variables were completely independent?

If sex and survival were independent, you'd expect roughly the same survival rate for males and females. If the *observed* counts deviate substantially from these *expected* counts, the variables are probably associated.

**How "expected" counts are computed:**

If 38% of passengers survived overall, and 35% of passengers are female, then — *if survival and sex are independent* — you'd expect 38% × 35% = 13.3% of passengers to be both female and survived. Multiply by the total to get the expected count.

```
Expected count for each cell = (row total × column total) / grand total
```

**The test statistic:**

```
χ² = Σ (Observed − Expected)² / Expected
```

For each cell: how far is the observed count from the expected? Square it, divide by expected. Sum across all cells. Bigger χ² means more deviation from independence.

---

## 9.7.3 Worked Example

**Scenario:** Is there a significant association between passenger class and survival on the Titanic?

```python
import pandas as pd
from scipy.stats import chi2_contingency

# Create a contingency table (using realistic Titanic numbers)
# Rows: Pclass (1, 2, 3)
# Columns: Survived (0, 1)
data = {
    'Died':     [80, 97, 372],
    'Survived': [136, 87, 119]
}
contingency = pd.DataFrame(data, index=['1st Class', '2nd Class', '3rd Class'])
print("Observed counts:")
print(contingency)
print()

# Chi-square test
chi2, p_value, dof, expected = chi2_contingency(contingency)

print(f"Chi-square statistic: {chi2:.2f}")
print(f"Degrees of freedom:  {dof}")
print(f"p-value:             {p_value:.6f}")
print()
print("Expected counts (if class and survival were independent):")
print(pd.DataFrame(expected, 
                   index=contingency.index, 
                   columns=contingency.columns).round(1))

if p_value < 0.05:
    print("\n→ Reject H₀: There IS a significant association between class and survival.")
else:
    print("\n→ Fail to reject H₀: No significant association found.")
```

**Output (with realistic Titanic data):**

```
Observed counts:
             Died  Survived
1st Class     80       136
2nd Class     97        87
3rd Class    372       119

Chi-square statistic: 102.89
Degrees of freedom:  2
p-value:             0.000000

Expected counts (if class and survival were independent):
             Died  Survived
1st Class   131.6     84.4
2nd Class   112.1     71.9
3rd Class   299.3    191.7

→ Reject H₀: There IS a significant association between class and survival.
```

**Reading the expected vs observed:** If class and survival were independent, you'd expect 131.6 first-class passengers to die. Actually, only 80 died — far fewer. First-class passengers survived at much higher rates than expected by chance. Conversely, 372 third-class passengers died versus an expected 299 — far more than expected. The χ² statistic of 102.89 is enormous, and p is essentially zero.

> **When chi-square breaks:** The test requires expected cell counts of at least 5. If any expected count is below 5 (common with rare categories or small samples), use **Fisher's exact test** instead:
> ```python
> # Fisher's exact test — for 2×2 contingency tables with small counts
> odds_ratio, p_value = stats.fisher_exact(contingency_2x2)
> ```

---

# 9.8 ANOVA — Comparing More Than Two Groups

---

## 9.8.1 Why Not Just Run Multiple t-Tests?

You have three marketing channels — Email, Social, Search — and want to know if they produce different conversion rates. Why not just run three t-tests: Email vs Social, Email vs Search, Social vs Search?

Because of the **multiple testing problem**. Each test has a 5% false positive rate. Three tests means your overall chance of *at least one* false positive is:

```
1 − (1 − 0.05)³ = 1 − 0.857 = 0.143 → about 14%
```

With 5 groups, you'd run 10 pairwise tests, and the overall false positive rate climbs to 40%. You'd "discover" differences that don't exist.

**ANOVA** (Analysis of Variance) solves this by testing all groups *simultaneously* with a single test and a single p-value. It asks: **is there *any* significant difference among the group means?**

---

## 9.8.2 How ANOVA Works

ANOVA compares two sources of variability:

1. **Between-group variance:** How much the group means differ from each other.
2. **Within-group variance:** How much individuals vary within each group.

If the groups are truly different, between-group variance should be *large* relative to within-group variance. If all groups are the same, the between-group variance should be about the same as the within-group variance (both just reflecting random noise).

```
      Group A          Group B          Group C
      ┌─────┐          ┌─────┐          ┌─────┐
      │• •  │          │  •  │          │     •│
      │  •  │          │• •  │          │•  •  │
      │ • • │          │ • • │          │ •• • │
      │•  • │          │•  • │          │•   • │
      └──┬──┘          └──┬──┘          └──┬──┘
         ↓                ↓                ↓
        x̄_A              x̄_B              x̄_C

    Between-group variance: How different are x̄_A, x̄_B, x̄_C?
    Within-group variance:  How spread out are points within each box?
    
    F = Between-group variance / Within-group variance
    
    Large F → groups are probably different
    Small F → groups look similar
```

**The F-statistic:**

```
         Between-group variance     MSB     Mean Square Between
F = ────────────────────────── = ───── = ───────────────────────
         Within-group variance      MSW     Mean Square Within
```

Large F → the group means are more spread out than you'd expect from random variation alone → reject H₀.

---

## 9.8.3 Worked Example

**Scenario:** Does customer satisfaction (on a 1–10 scale) differ across three regions: North, South, West?

```python
import numpy as np
from scipy import stats

np.random.seed(42)

# Satisfaction scores by region (simulated)
north = np.random.normal(loc=7.2, scale=1.5, size=80)
south = np.random.normal(loc=6.5, scale=1.8, size=75)
west  = np.random.normal(loc=7.0, scale=1.4, size=90)

# One-way ANOVA
f_stat, p_value = stats.f_oneway(north, south, west)

print(f"North mean: {north.mean():.2f} (n={len(north)})")
print(f"South mean: {south.mean():.2f} (n={len(south)})")
print(f"West mean:  {west.mean():.2f} (n={len(west)})")
print(f"\nF-statistic: {f_stat:.3f}")
print(f"p-value:     {p_value:.4f}")

if p_value < 0.05:
    print("→ Reject H₀: At least one region's mean satisfaction differs significantly.")
else:
    print("→ Fail to reject H₀: No significant difference across regions.")
```

**Critical limitation:** ANOVA tells you "at least one group is different" but doesn't tell you *which* group. For that, you need post-hoc tests.

---

## 9.8.4 Post-Hoc Tests — Which Groups Differ?

After ANOVA rejects H₀, run pairwise comparisons with **correction for multiple testing**. The most common: **Tukey's HSD (Honestly Significant Difference)**.

```python
from scipy.stats import tukey_hsd

# Tukey's HSD — pairwise comparisons with multiple testing correction
result = tukey_hsd(north, south, west)
print(result)

# This will show:
# North vs South: p = ?, significant?
# North vs West:  p = ?, significant?
# South vs West:  p = ?, significant?
```

Tukey's HSD adjusts the p-values so that the overall false positive rate stays at α, even though you're running multiple comparisons. This is the right way to find out which specific groups differ.

> **ANOVA assumptions:** Same as the t-test, plus one: roughly equal variances across groups (homogeneity of variance). If variances are very different, use **Welch's ANOVA** or the non-parametric alternative, the **Kruskal-Wallis test**:
> ```python
> # Kruskal-Wallis — non-parametric alternative to one-way ANOVA
> h_stat, p_value = stats.kruskal(north, south, west)
> ```

---

# 9.9 Correlation Tests

---

## 9.9.1 Beyond the Correlation Coefficient

> **Callback to Module 2b, section 2.2.3:** You learned to compute Pearson's r and interpret it — r near ±1 means a strong linear relationship, r near 0 means no linear relationship. And you learned the critical caveat: correlation ≠ causation.

But there's a question you didn't answer then: **is the correlation statistically significant?**

If you compute r = 0.15 between ad spend and revenue from a sample of 20 months, is that a real (weak) correlation, or could you get r = 0.15 purely by chance from two unrelated variables?

**The correlation test** answers this by testing:
- H₀: ρ = 0 (no correlation in the population)
- H₁: ρ ≠ 0 (there is a correlation)

```python
from scipy import stats

# Pearson correlation with significance test
r, p_value = stats.pearsonr(ad_spend, revenue)

print(f"Pearson r:  {r:.3f}")
print(f"p-value:    {p_value:.4f}")

if p_value < 0.05:
    print(f"→ The correlation of {r:.3f} is statistically significant.")
else:
    print(f"→ The correlation of {r:.3f} is NOT statistically significant.")
```

---

## 9.9.2 Pearson vs Spearman vs Kendall

| Method | Measures | Assumptions | When to use |
|---|---|---|---|
| **Pearson** | Linear relationship | Both variables continuous, roughly normal, no extreme outliers | Default for numeric features with a linear relationship |
| **Spearman** | Monotonic relationship (rank-based) | Ordinal or continuous data, no normality requirement | Skewed data, ordinal variables, non-linear but monotonic relationships |
| **Kendall** | Concordance of pairs (rank-based) | Ordinal or continuous data, works well with small samples and ties | Small sample sizes, many tied values |

```python
# Spearman rank correlation — for non-linear monotonic relationships
rho, p_value = stats.spearmanr(feature_x, feature_y)
print(f"Spearman ρ: {rho:.3f}, p-value: {p_value:.4f}")

# Kendall's tau — robust for small samples and ties
tau, p_value = stats.kendalltau(feature_x, feature_y)
print(f"Kendall τ: {tau:.3f}, p-value: {p_value:.4f}")
```

**When it matters:** Customer ratings (1–5 stars) are ordinal — Pearson assumes equal intervals between 1→2 and 4→5, which may not be true. Spearman only cares about the *ranking*, making it more appropriate for ordinal data.

> **Quick Check:** You compute Pearson r = 0.85 between two features with p < 0.001. Can you conclude one causes the other? No — the same rule applies: correlation (even highly significant correlation) does not establish causation. Significance tells you the correlation is *real*, not that it's *causal*.

---

# 9.10 A/B Testing — Statistics in Production

---

## 9.10.1 What an A/B Test Actually Is

Everything you've learned in this chapter — hypothesis testing, p-values, confidence intervals, choosing the right test — converges in A/B testing. It's the most common real-world application of inferential statistics in tech.

An **A/B test** is a controlled experiment where you randomly split users into two (or more) groups, show each group a different version of something, and use statistics to determine which version performs better.

```mermaid
flowchart LR
    USERS["All Users"] --> RANDOM["Random\nAssignment"]
    RANDOM --> A["Group A (Control)\nSee current version"]
    RANDOM --> B["Group B (Treatment)\nSee new version"]
    A --> MA["Measure:\nConversion Rate"]
    B --> MB["Measure:\nConversion Rate"]
    MA --> STAT["Statistical Test:\nIs the difference\nsignificant?"]
    MB --> STAT
    STAT --> DEC{"Decision"}
    DEC -- "Significant\nimprovement" --> SHIP["Roll out\nnew version"]
    DEC -- "Not\nsignificant" --> KEEP["Keep current\nversion"]

    style USERS fill:#1565C0,color:#fff
    style RANDOM fill:#6A1B9A,color:#fff
    style A fill:#E65100,color:#fff
    style B fill:#2E7D32,color:#fff
    style SHIP fill:#2E7D32,color:#fff
    style KEEP fill:#C62828,color:#fff
```

**Why randomization is essential:** Without random assignment, the groups might differ in ways that affect the outcome. If you show the new page to logged-in users and the old page to visitors, any difference could be because logged-in users are more engaged — not because the page is better. Randomization ensures the *only* systematic difference between groups is the treatment.

---

## 9.10.2 Designing an A/B Test

Before collecting data, you need to decide four things:

### 1. What's the metric? (Primary KPI)

Choose one primary metric. Common choices:

| Business goal | Primary metric |
|---|---|
| More purchases | Conversion rate (% who buy) |
| More engagement | Click-through rate, time on site |
| Better retention | Day-7 or Day-30 return rate |
| More revenue | Revenue per user |

Having *one* primary metric prevents cherry-picking. You can track secondary metrics, but the decision is based on the primary one.

### 2. What's the minimum detectable effect (MDE)?

The smallest improvement worth caring about. If the current conversion rate is 5%, is a 0.01% improvement worth the engineering effort? Probably not. A 0.5% improvement (from 5.0% to 5.5%)? That might be worth millions in annual revenue for a large platform.

**Your MDE determines your sample size.** Smaller effects require more data to detect.

### 3. How many samples do you need?

This is **power analysis** — computing the sample size needed to detect your MDE with a given power (typically 80%) and significance level (typically α = 0.05).

```python
from statsmodels.stats.power import NormalIndPower
import numpy as np

# Parameters
baseline_rate = 0.05          # current conversion rate: 5%
mde = 0.005                   # minimum detectable effect: 0.5 percentage points
alpha = 0.05                  # significance level
power = 0.80                  # desired power

# Effect size (Cohen's h for proportions)
# Cohen's h = 2 * arcsin(sqrt(p1)) - 2 * arcsin(sqrt(p2))
p1 = baseline_rate
p2 = baseline_rate + mde
effect_size = 2 * np.arcsin(np.sqrt(p2)) - 2 * np.arcsin(np.sqrt(p1))

# Sample size per group
analysis = NormalIndPower()
n_per_group = analysis.solve_power(effect_size=effect_size, 
                                    alpha=alpha, 
                                    power=power, 
                                    alternative='two-sided')

print(f"Baseline rate:          {baseline_rate:.1%}")
print(f"Minimum detectable effect: {mde:.1%}")
print(f"Effect size (Cohen's h): {effect_size:.4f}")
print(f"Required sample per group: {int(np.ceil(n_per_group)):,}")
print(f"Total sample needed:       {int(np.ceil(n_per_group)) * 2:,}")
```

For small effects (0.5 percentage points on a 5% baseline), you might need 30,000+ users per group. This is why large tech companies with millions of daily users can test small changes, but small startups can only detect large effects.

### 4. How long should the test run?

At minimum: long enough to reach the required sample size. But also: long enough to cover a full business cycle (weekday + weekend patterns, beginning and end of month). A test that runs only on weekdays might not generalize to weekends.

**Rule of thumb:** At least 1–2 full weeks, even if you reach the sample size sooner.

---

## 9.10.3 Running the Test — Full Worked Example

**Scenario:** An e-commerce site tests a new "Buy Now" button color. The current (control) is blue; the test (treatment) is green. After 2 weeks:

- Control: 15,000 visitors, 720 conversions (4.80%)
- Treatment: 15,200 visitors, 789 conversions (5.19%)

Is the green button significantly better?

```python
import numpy as np
from scipy import stats

# Data
n_control = 15000
n_treatment = 15200
conv_control = 720
conv_treatment = 789

# Conversion rates
rate_control = conv_control / n_control
rate_treatment = conv_treatment / n_treatment
diff = rate_treatment - rate_control

print(f"Control rate:   {rate_control:.2%}")
print(f"Treatment rate: {rate_treatment:.2%}")
print(f"Difference:     {diff:.2%} ({diff/rate_control:.1%} relative lift)")

# Proportions z-test (two-sided)
from statsmodels.stats.proportion import proportions_ztest

count = np.array([conv_treatment, conv_control])
nobs = np.array([n_treatment, n_control])

z_stat, p_value = proportions_ztest(count, nobs, alternative='two-sided')

print(f"\nz-statistic: {z_stat:.3f}")
print(f"p-value:     {p_value:.4f}")

# Confidence interval for the difference
from statsmodels.stats.proportion import confint_proportions_2indep

ci_low, ci_high = confint_proportions_2indep(
    conv_treatment, n_treatment, 
    conv_control, n_control,
    method='wald'
)

print(f"95% CI for difference: [{ci_low:.4f}, {ci_high:.4f}]")
print(f"                       [{ci_low:.2%}, {ci_high:.2%}]")

if p_value < 0.05 and ci_low > 0:
    print("\n→ The green button significantly outperforms the blue button.")
    print("  The entire confidence interval is above zero — the improvement is real.")
elif p_value < 0.05:
    print("\n→ Statistically significant, but CI includes zero — interpret cautiously.")
else:
    print("\n→ Not statistically significant. Keep the current button.")
```

**The report you'd send to the product team:**

> The green "Buy Now" button produced a conversion rate of 5.19% compared to the blue button's 4.80% — an absolute increase of 0.39 percentage points (8.1% relative lift). This difference is statistically significant (z = 2.12, p = 0.034). The 95% confidence interval for the improvement is [0.03%, 0.75%], meaning the true improvement is plausibly between 0.03 and 0.75 percentage points. We recommend rolling out the green button.

Notice: the report includes the p-value *and* the confidence interval *and* the effect size. All three are necessary for a good decision.

---

## 9.10.4 Common A/B Testing Mistakes

**1. Peeking at results early and stopping when p < 0.05.**

This is the most common and most dangerous mistake. If you check the results every day, you'll inevitably hit p < 0.05 at some point — even if there's no real effect. Random fluctuations can temporarily produce "significant" results that disappear as more data arrives.

```
p-value over time (no real effect):

1.0 ─────────────────────────────────────
     
0.5 ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
              ╲    ╱╲                     
0.05─ ─ ─ ─ ─ ╲╱╱ ─ ╲─ ─ ─ ─ ─ ─ ─ ─ ─  ← significance threshold
               ↑       ╲ ╱╲  ╱────────── 
0.0           "It's      ╲╱
           significant!"     "...never mind."
             (day 5)          (day 14)
```

**The fix:** Decide the sample size and test duration *before* starting. Don't check the results until the test is complete. If you must monitor, use sequential testing methods that account for multiple looks.

**2. Stopping the test too early because the result "looks clear."**

Even with a large observed difference, early results are unreliable because the sample is small. Wait for the predetermined sample size.

**3. Running too many variants without correction.**

Testing A vs B vs C vs D vs E with α = 0.05 means a 23% chance of at least one false positive (1 − 0.95⁵). Use Bonferroni correction (divide α by the number of comparisons) or a dedicated multi-armed bandit approach.

**4. Ignoring practical significance.**

A p-value of 0.01 with a 0.02% conversion rate improvement is *statistically* significant but *practically* meaningless. Always ask: is the effect *big enough to matter*?

**5. Non-random assignment.**

"We showed the new page to users on iOS and the old page to Android users." Any difference could be the platform, not the page. Assignment must be random.

---

# 9.11 Sampling Bias — When Your Data Lies

---

## 9.11.1 Why It Matters More Than Any Test

No statistical test can fix a biased sample. If your data doesn't represent the population you're making claims about, your p-values are meaningless.

> **Callback to Module 2b, section 2.2.5:** You met sampling methods and bias types briefly. Here, we go deeper — because in practice, sampling bias destroys more analyses than wrong test choices ever do.

The classic historical example: in the 1936 US presidential election, the *Literary Digest* magazine mailed surveys to 10 million people and got 2.4 million responses predicting Alf Landon would win in a landslide. George Gallup surveyed just 50,000 people and correctly predicted Franklin Roosevelt's victory. The *Digest's* mailing list was drawn from telephone directories and club memberships — skewing toward wealthier voters who favored Landon. The largest sample in polling history produced the wrong answer because *who* was sampled mattered more than *how many*.

---

## 9.11.2 Types of Bias That Break Everything

| Bias | What Happens | ML Consequence | Example |
|---|---|---|---|
| **Selection bias** | Some groups are systematically over- or under-represented | Model performs well on represented groups, poorly on others | Training a hiring model on data from a single office location |
| **Survivorship bias** | You only observe subjects that "survived" a selection process | Model learns from successes only, can't predict failures | Studying only funded startups to predict startup success |
| **Self-selection bias** | Participants choose whether to be in the sample | People who respond differ from people who don't | Analyzing survey responses as if they represent all customers |
| **Temporal bias** | Data from one time period doesn't represent another | Model trained on pre-COVID data fails post-COVID | Building a demand forecasting model with 2019 data, deploying in 2020 |
| **Measurement bias** | The measurement process itself introduces systematic error | Features are consistently over- or under-estimated | Self-reported income (people tend to overstate it) |
| **Look-ahead bias** | Using information that wouldn't be available at prediction time | Model appears accurate in testing but fails in production | Using "days since last purchase" when the prediction must be made *before* a purchase happens |

**The critical mindset:** Before running any test, ask: **"Is my sample representative of the population I'm making claims about?"** If the answer is "no" or "I'm not sure," the test results are suspect regardless of how small the p-value is.

---

# 9.12 Multiple Testing — The Hidden Trap

---

## 9.12.1 The Problem

You test 20 features for correlation with your target variable. All 20 are actually unrelated to the target. At α = 0.05, you expect 20 × 0.05 = **1 false positive** — one feature will appear "significantly correlated" purely by chance.

Now imagine testing 1,000 features (common in genomics, ad-tech, and feature selection for ML). You'd expect 50 false positives. If you report "50 significant features found!" — you might have found mostly noise.

This is the **multiple testing problem**: the more tests you run, the more likely you are to find "significance" by sheer chance.

```
    Number of tests:  1    5    10    20    50    100
    
    P(at least one    5%   23%  40%   64%   92%   99.4%
    false positive):
    
    At 100 tests, you're ALMOST CERTAIN to find at least one
    "significant" result — even if nothing real is going on.
```

---

## 9.12.2 Corrections

**Bonferroni correction (the simplest):**

Divide your significance threshold by the number of tests: α_adjusted = α / m

If you run 20 tests with α = 0.05: α_adjusted = 0.05 / 20 = 0.0025. Only results with p < 0.0025 are considered significant.

**Trade-off:** Very conservative. Reduces false positives aggressively but increases false negatives — you'll miss real effects.

**Benjamini-Hochberg (FDR control):**

Instead of controlling the probability of *any* false positive (like Bonferroni), this controls the **false discovery rate** — the *proportion* of significant results that are false positives.

```python
from statsmodels.stats.multitest import multipletests

# Suppose you ran 20 hypothesis tests and got these p-values
p_values = [0.001, 0.008, 0.012, 0.039, 0.041, 
            0.050, 0.060, 0.074, 0.12, 0.15,
            0.22, 0.28, 0.33, 0.45, 0.52,
            0.61, 0.73, 0.80, 0.88, 0.95]

# Bonferroni correction
reject_bonf, pvals_bonf, _, _ = multipletests(p_values, alpha=0.05, method='bonferroni')
print(f"Bonferroni: {sum(reject_bonf)} significant results")

# Benjamini-Hochberg (FDR)
reject_bh, pvals_bh, _, _ = multipletests(p_values, alpha=0.05, method='fdr_bh')
print(f"Benjamini-Hochberg: {sum(reject_bh)} significant results")

# Without correction
reject_raw = [p < 0.05 for p in p_values]
print(f"Uncorrected: {sum(reject_raw)} significant results")
```

**When to use which:**

| Method | Strictness | Best for |
|---|---|---|
| **Bonferroni** | Very strict | Small number of pre-planned comparisons, high-stakes decisions |
| **Benjamini-Hochberg** | Moderate | Exploratory analysis, feature selection, genomics |
| **No correction** | Only if you run a single test | A single pre-planned A/B test |

> **Interview Insight:** "You test 100 features for significance and find 8 with p < 0.05. How many are likely real?" → "At α = 0.05 with 100 tests, you'd expect 5 false positives by chance alone. So 5 of the 8 might be false. I'd apply Benjamini-Hochberg FDR correction to control the false discovery rate."

---

# 9.13 Effect Size — Statistical vs Practical Significance

---

## 9.13.1 The Problem with p-Values Alone

With enough data, *any* difference becomes statistically significant — even trivially small ones.

Imagine testing whether a new ad color increases click-through rate. Your sample: 10 million users. The control CTR is 2.000%. The treatment CTR is 2.005%. The difference is 0.005 percentage points — completely meaningless in practice. But with 10 million users, the p-value is 0.001. Highly "significant."

Statistical significance tells you "the difference is not zero." It doesn't tell you "the difference matters."

**Effect size** tells you how *big* the difference is, independent of sample size. It separates "real" from "worth caring about."

---

## 9.13.2 Common Effect Size Measures

| Measure | Formula | Use When | Small / Medium / Large |
|---|---|---|---|
| **Cohen's d** | d = (x̄₁ − x̄₂) / s_pooled | Comparing two group means | 0.2 / 0.5 / 0.8 |
| **Pearson r** | Already normalized to [−1, +1] | Measuring correlation strength | 0.1 / 0.3 / 0.5 |
| **Cramér's V** | V = √(χ² / (n × min(r−1, c−1))) | Chi-square test for categorical data | 0.1 / 0.3 / 0.5 |
| **η² (eta-squared)** | η² = SS_between / SS_total | ANOVA — proportion of variance explained | 0.01 / 0.06 / 0.14 |
| **Absolute difference** | x̄₁ − x̄₂ | When the units are meaningful | Domain-dependent |

```python
import numpy as np

def cohens_d(group1, group2):
    """Compute Cohen's d — standardized mean difference."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = group1.var(ddof=1), group2.var(ddof=1)
    # Pooled standard deviation
    s_pooled = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return (group1.mean() - group2.mean()) / s_pooled

d = cohens_d(treatment_scores, control_scores)
print(f"Cohen's d: {d:.3f}")

if abs(d) < 0.2:
    print("→ Negligible effect")
elif abs(d) < 0.5:
    print("→ Small effect")
elif abs(d) < 0.8:
    print("→ Medium effect")
else:
    print("→ Large effect")
```

**The complete picture for any comparison:**

1. **p-value:** Is the difference real? (Or just noise?)
2. **Effect size:** How big is the difference? (Does it matter?)
3. **Confidence interval:** What's the plausible range of the difference?

Report all three. A result with p < 0.001, d = 0.05, and CI = [0.001, 0.010] is statistically significant but practically meaningless. A result with p = 0.04, d = 0.65, and CI = [0.02, 1.28] is moderately significant with a meaningful effect size.

---

# 9.14 Choosing the Right Test — Decision Framework

---

```mermaid
flowchart TD
    START["What are you\ncomparing?"] --> Q1{"How many\ngroups?"}
    
    Q1 -- "1 group vs\na known value" --> T1["One-sample t-test\n(H₀: μ = known value)"]
    
    Q1 -- "2 groups" --> Q2{"Type of\ndata?"}
    
    Q2 -- "Numeric\n(means)" --> Q3{"Same subjects\nor different?"}
    Q3 -- "Different\n(independent)" --> T2["Independent t-test\n(Welch's)"]
    Q3 -- "Same subjects\n(before/after)" --> T3["Paired t-test"]
    
    Q2 -- "Categorical\n(proportions/counts)" --> T4["Chi-square test\nor Z-test for proportions"]
    
    Q1 -- "3+ groups" --> Q4{"Type of\ndata?"}
    Q4 -- "Numeric\n(means)" --> T5["One-way ANOVA\n(then Tukey's HSD)"]
    Q4 -- "Categorical\n(counts)" --> T6["Chi-square test"]
    
    Q1 -- "Relationship\nbetween 2 variables" --> Q5{"Type of\ndata?"}
    Q5 -- "Both numeric" --> T7["Pearson or\nSpearman correlation"]
    Q5 -- "Both categorical" --> T8["Chi-square test\nof independence"]
    Q5 -- "One numeric,\none categorical" --> T9["t-test (2 groups)\nor ANOVA (3+ groups)"]

    style START fill:#1565C0,color:#fff
    style T1 fill:#2E7D32,color:#fff
    style T2 fill:#2E7D32,color:#fff
    style T3 fill:#2E7D32,color:#fff
    style T4 fill:#E65100,color:#fff
    style T5 fill:#6A1B9A,color:#fff
    style T6 fill:#E65100,color:#fff
    style T7 fill:#00838F,color:#fff
    style T8 fill:#E65100,color:#fff
    style T9 fill:#2E7D32,color:#fff
```

**Quick-reference table:**

| Comparison | Data Types | Test | Non-parametric Alternative |
|---|---|---|---|
| 1 sample vs known value | Numeric | One-sample t-test | Wilcoxon signed-rank |
| 2 independent groups | Numeric | Independent t-test (Welch's) | Mann-Whitney U |
| 2 paired groups | Numeric | Paired t-test | Wilcoxon signed-rank |
| 3+ independent groups | Numeric | One-way ANOVA | Kruskal-Wallis |
| 2 categorical variables | Categorical | Chi-square (or Fisher's exact) | — |
| 2 numeric variables | Numeric | Pearson correlation | Spearman / Kendall |
| 2 proportions | Binary | Z-test for proportions | — |

---

# 9.15 Common Mistakes

---

| Mistake | Why It's Wrong | The Fix |
|---|---|---|
| Saying "p = 0.03 means 3% chance H₀ is true" | p measures probability of *data* given H₀, not probability of H₀ given data | Memorize the correct interpretation: "If H₀ were true, there's a 3% chance of seeing data this extreme" |
| Treating p = 0.049 as fundamentally different from p = 0.051 | The 0.05 cutoff is a convention, not a physical boundary | Report exact p-values; interpret borderline results as "suggestive but not conclusive" |
| Running multiple tests without correction | Each test at α = 0.05 adds false positive risk | Apply Bonferroni or Benjamini-Hochberg correction |
| Confusing statistical significance with practical significance | With enough data, even meaningless differences become "significant" | Always report effect size alongside p-value |
| Peeking at A/B test results early | Increases false positive rate dramatically | Pre-register sample size and analysis plan; wait for the full data |
| Using a parametric test on severely non-normal data with small n | t-test assumptions violated | Use non-parametric alternatives (Mann-Whitney, Kruskal-Wallis) |
| Concluding "no effect" from a non-significant result | "Fail to reject" ≠ "H₀ is true" — you might just lack power | Report power analysis; say "insufficient evidence" not "no effect" |
| Assuming significant correlation = causation | Correlation + significance still doesn't establish causation | Only controlled experiments (like A/B tests) can establish causation |

---

# 9.16 Practice & Projects

---

### Quick Checks

**Quick Check 1:** A researcher tests whether a new teaching method improves test scores. 25 students score an average of 78.5 (std = 8.2). The traditional method averages 75. Should the researcher use a one-sample t-test, an independent t-test, or a paired t-test? → One-sample t-test (comparing one sample's mean to a known value of 75).

**Quick Check 2:** You compute Pearson r = 0.22 between two features, with p = 0.12. Is the correlation statistically significant at α = 0.05? → No. p > 0.05, so you fail to reject H₀: ρ = 0. The observed correlation could plausibly be random noise.

**Quick Check 3:** You run an A/B test and find p = 0.003 with an effect size of Cohen's d = 0.02. What should you do? → The result is statistically significant but practically meaningless (d = 0.02 is negligible). Don't ship the change — it won't make a meaningful difference.

---

### Mini Project: A/B Test Analysis

Take the following simulated A/B test data and perform a complete analysis:

```python
import numpy as np
import pandas as pd
from scipy import stats

np.random.seed(42)

# Simulate an A/B test for a subscription service
# Control: current pricing page
# Treatment: redesigned pricing page

n_control = 8000
n_treatment = 8200

# True effect: treatment converts 0.8% better (5.0% vs 5.8%)
control_conversions = np.random.binomial(1, 0.050, n_control)
treatment_conversions = np.random.binomial(1, 0.058, n_treatment)

# Your task:
# 1. Compute conversion rates for both groups
# 2. Perform a z-test for proportions
# 3. Compute the 95% confidence interval for the difference
# 4. Compute Cohen's h (effect size for proportions)
# 5. Write a one-paragraph recommendation: ship or don't ship?
```

### Portfolio Project: Statistical Analysis of a Real Dataset

Choose a dataset (Titanic, Boston Housing, or any Kaggle dataset with at least 1,000 rows and both numeric and categorical features). Perform:

1. **At least one t-test:** Compare a numeric feature across two groups. Report the test statistic, p-value, confidence interval, and effect size.
2. **At least one chi-square test:** Test the association between two categorical features.
3. **At least one ANOVA:** Compare a numeric feature across three or more groups. If significant, run post-hoc tests.
4. **At least one correlation test:** Test whether two numeric features are significantly correlated.
5. **Write a summary:** For each test, state H₀, H₁, the result, and the practical interpretation.

This project practices the full workflow: choose the right test → run it → interpret the results → communicate the findings.

---

# 9.17 Interview Questions

---

### Beginner

**Q: What is a p-value?**
> The p-value is the probability of observing data at least as extreme as what I actually observed, *assuming the null hypothesis is true*. It measures how surprising the data is under the assumption of no effect. A small p-value (below the significance level, typically 0.05) suggests the null hypothesis is unlikely and we reject it. Critically, it is NOT the probability that the null hypothesis is true.

**Q: What's the difference between Type I and Type II errors?**
> Type I error is a false positive — rejecting the null hypothesis when it's actually true (e.g., concluding a drug works when it doesn't). Type II error is a false negative — failing to reject the null when it's actually false (e.g., concluding a drug doesn't work when it does). The significance level α controls the Type I error rate. Power (1 − β) is the probability of avoiding a Type II error.

**Q: What's the difference between a one-sample and a two-sample t-test?**
> A one-sample t-test compares the mean of one sample to a known value (e.g., "Is our average delivery time different from 30 minutes?"). A two-sample t-test compares the means of two independent groups (e.g., "Do male and female customers spend different amounts?"). The paired t-test is a special case of the one-sample test applied to the differences within paired observations.

---

### Intermediate

**Q: You run an A/B test and get p = 0.03. Your manager asks, "So there's a 97% chance the new version is better?" How do you respond?**
> I'd gently correct the interpretation. p = 0.03 means: "If the two versions were truly identical, there's only a 3% chance we'd see a difference this large." It does NOT mean 97% probability the new version is better. To make that claim, we'd need Bayesian analysis with a prior. What I can say is: the evidence is strong enough (below our 0.05 threshold) that the observed improvement is unlikely to be due to chance alone. But I'd also look at the confidence interval and effect size to judge whether the improvement is *practically* meaningful.

**Q: When would you use a non-parametric test instead of a t-test?**
> When the t-test assumptions are seriously violated: severely non-normal data with a small sample size (n < 30), ordinal data (like satisfaction ratings 1–5), or data with extreme outliers that would distort the mean. I'd use Mann-Whitney U instead of an independent t-test, Wilcoxon signed-rank instead of a paired t-test, or Kruskal-Wallis instead of ANOVA. For large samples, the CLT makes the t-test robust to non-normality, so I'd stick with parametric tests.

**Q: What is the multiple testing problem, and how do you address it?**
> When you run many hypothesis tests simultaneously, the probability of at least one false positive increases. With 20 tests at α = 0.05, you expect 1 false positive by chance alone — 5% of 20. To address this, I apply corrections: Bonferroni (divide α by the number of tests) for strict control, or Benjamini-Hochberg for controlling the false discovery rate. In feature selection for ML, where you might test hundreds of features, this is especially important.

---

### Senior / System Design

**Q: How would you design an A/B testing framework for a product team that runs 50+ tests per year?**
> Key components: (1) **Random assignment infrastructure** — a hashing-based system that deterministically assigns users to groups based on user ID and experiment ID, ensuring consistent experience across sessions. (2) **Power analysis upfront** — require product teams to specify their minimum detectable effect and compute required sample sizes before launching. Tests that need more traffic than available should be flagged. (3) **Sequential testing** — instead of fixed-horizon tests, use methods like sequential probability ratio tests or always-valid confidence intervals that allow safe monitoring without inflating false positive rates. (4) **Multiple testing correction** — with 50+ tests, apply FDR control across the portfolio. (5) **Guardrail metrics** — alongside the primary metric, monitor key health metrics (latency, error rate, revenue) and automatically halt tests that degrade guardrails. (6) **Results review** — require reporting of effect sizes and confidence intervals, not just p-values. Flag results that are statistically significant but have negligible effect sizes. (7) **Interaction detection** — when multiple experiments run simultaneously on overlapping users, test for interactions between experiments.

**Q: A model trained on data from January to June achieves 92% accuracy on a random test split. In production during July–August, accuracy drops to 84%. What statistical tools would you use to diagnose this?**
> First, I'd test for **distribution shift** using the Kolmogorov-Smirnov test on each feature's distribution between training data and July–August data. Significant shifts identify which features changed. I'd also use a **chi-square test** on categorical features to check if category proportions shifted. For the target variable, I'd test whether the base rate changed (proportion test). Beyond statistical tests, I'd compute **Population Stability Index (PSI)** for a single-number summary of drift per feature. The root cause is likely temporal bias — patterns in H1 data don't hold in H2 — which could be seasonality, a product change, or a shift in user demographics. The fix involves retraining on more recent data, building time-aware features, or implementing a scheduled retraining pipeline with drift monitoring alerts.

---

# Key Takeaways

---

1. **Inferential statistics bridges samples and populations.** Descriptive statistics summarizes what you have. Inferential statistics tells you what you can conclude about the world from what you have.

2. **Hypothesis testing is argument by contradiction.** Assume no effect (H₀). If the data is very unlikely under that assumption (small p-value), reject it.

3. **A p-value is P(data | H₀), not P(H₀ | data).** This distinction is tested in every data science interview and misunderstood in most research papers.

4. **Statistical significance ≠ practical significance.** With enough data, any tiny difference becomes "significant." Always report effect size and confidence intervals alongside p-values.

5. **Choose the right test by asking three questions:** How many groups? What kind of data? Same subjects or different? The decision flowchart covers every common scenario.

6. **A/B testing is hypothesis testing in production.** Pre-register your analysis plan, compute sample sizes, don't peek early, and report the full picture (p-value + CI + effect size).

7. **Multiple testing inflates false positives.** Running 20 tests at α = 0.05 expects 1 false positive. Correct with Bonferroni (strict) or Benjamini-Hochberg (moderate).

8. **No test can fix a biased sample.** If your data doesn't represent the population, your p-values are meaningless. Sampling design matters more than test selection.

9. **Confidence intervals are more informative than hypothesis tests.** They tell you the plausible range *and* the significance in one object.

10. **"Fail to reject" ≠ "no effect."** You might just not have enough data. Always consider statistical power.

---

## Concept Map — How It All Connects

```
  Module 2b (Descriptive Stats)     Module 2c (Probability)
  ────────────────────────────      ───────────────────────
  Mean, median, std, variance       Probability, distributions,
  Correlation, confidence           CLT, Bayes' theorem
  intervals (intro), sampling       Expected value, variance
          │                                │
          └─────────────┬──────────────────┘
                        │
                 Module 9 (This Module)
                 ─────────────────────
                 INFERENCE LAYER:
                 Using sample statistics
                 to make claims about
                 populations
                        │
          ┌─────────────┼─────────────┐
          │             │             │
    Hypothesis    Confidence      Statistical
    Testing       Intervals       Tests
    (H₀/H₁,      (range of       (t-test, χ²,
     p-values,    plausible       ANOVA, corr.)
     α, power)    values)
          │             │             │
          └─────────────┼─────────────┘
                        │
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
     A/B Testing   Effect Size    Multiple
     (production   (practical     Testing
      experiment    significance)  Correction
      design)
          │             │             │
          └─────────────┼─────────────┘
                        │
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
     Phase 2:     Model           Feature
     Machine      Evaluation      Selection
     Learning     (is Model A     (which features
     (experiment  significantly   are significantly
      design for  better than     correlated with
      model       Model B?)       the target?)
      selection)
```

---

## What's Coming Next

**Phase 1 Wrap-Up / Phase 2: Machine Learning** — You now have the complete data science foundation: data literacy, mathematics, Python tools, SQL, visualization, EDA, feature engineering, preprocessing pipelines, and inferential statistics. You can take raw data, prepare it for modeling, and rigorously evaluate whether your results are real or noise.

Phase 2 turns this foundation into machine learning. The statistical tests from this module become your tools for model evaluation: "Is the accuracy difference between Random Forest and XGBoost statistically significant, or just noise from the random split?" The A/B testing framework becomes your tool for evaluating models in production. The confidence interval becomes your tool for reporting model performance with honest uncertainty bounds. Everything you've learned so far — every module — was preparing you for what comes next.

---

### Carry forward to next module

New terms defined in this chapter: Inferential statistics (making claims about a population based on a sample — the bridge from "what my data shows" to "what's probably true in general"), Hypothesis test (a framework for deciding whether observed data provides enough evidence to reject a default assumption — structured as null vs alternative hypothesis with a significance threshold), Null hypothesis / H₀ (the default "nothing interesting is happening" claim — no effect, no difference — that you attempt to reject), Alternative hypothesis / H₁ (the claim you're trying to find evidence for — that there IS an effect or difference), p-value (the probability of observing data at least as extreme as what you got, assuming H₀ is true — NOT the probability that H₀ is true), Significance level / α (the threshold below which you reject H₀ — conventionally 0.05, meaning you accept a 5% false positive rate), Test statistic (a single number summarizing how far observed data deviates from H₀ — e.g., t-statistic, z-statistic, χ², F-statistic), Type I error / false positive (rejecting H₀ when it's actually true — concluding an effect exists when it doesn't), Type II error / false negative (failing to reject H₀ when it's actually false — missing a real effect), Statistical power (1 − β — the probability of correctly detecting a real effect; typically aimed at 0.80 or higher), Confidence interval (a range of plausible values for a population parameter — a 95% CI means the method captures the true value 95% of the time across repeated experiments), t-test (a test comparing means — one-sample vs known value, two-sample independent for separate groups, paired for before/after on same subjects), Welch's t-test (a variant of the independent t-test that doesn't assume equal variances — the safer default), Chi-square test of independence (tests whether two categorical variables are associated or independent — compares observed cell counts to expected counts under independence), ANOVA / Analysis of Variance (tests whether means differ across three or more groups simultaneously — avoids the multiple testing problem of running many pairwise t-tests), F-statistic (the ratio of between-group variance to within-group variance — large F suggests groups differ), Post-hoc test / Tukey's HSD (pairwise comparisons after ANOVA rejects H₀ — identifies which specific groups differ while correcting for multiple comparisons), A/B test (a controlled experiment with random assignment to control and treatment groups — the gold standard for establishing causation in product decisions), Minimum detectable effect / MDE (the smallest difference worth detecting in an A/B test — determines the required sample size), Power analysis (calculating the sample size needed before running a test to achieve desired power for a given MDE and α), Effect size (a measure of how large an effect is, independent of sample size — e.g., Cohen's d for mean differences, Cramér's V for categorical associations), Cohen's d (standardized mean difference: d = (x̄₁ − x̄₂) / s_pooled — small: 0.2, medium: 0.5, large: 0.8), Statistical significance (p ≤ α — the result is unlikely under H₀; does NOT mean "important" or "large"), Practical significance (whether an effect is large enough to matter in the real world — assessed by effect size, not p-value), Multiple testing problem (the inflation of false positive rate when running many hypothesis tests — corrected by Bonferroni or Benjamini-Hochberg), Bonferroni correction (divide α by the number of tests — strict control of family-wise error rate), Benjamini-Hochberg / FDR (controls the false discovery rate — the expected proportion of rejected nulls that are false positives — less strict than Bonferroni), Sampling bias (systematic error in sample selection that makes the sample unrepresentative of the population — no statistical test can fix this), Non-parametric tests (tests that don't assume a specific distribution — Mann-Whitney U, Wilcoxon signed-rank, Kruskal-Wallis — used when parametric assumptions are violated), Spearman rank correlation (measures monotonic relationship using ranks — appropriate for ordinal data and non-linear monotonic relationships), One-tailed vs two-tailed test (one-tailed tests for a difference in a specific direction; two-tailed tests for any difference — two-tailed is the default).
Notation established: H₀ for null hypothesis, H₁ (or Hₐ) for alternative hypothesis, α for significance level, β for Type II error probability, 1−β for power, p for p-value, t for t-statistic, χ² for chi-square statistic, F for F-statistic (ANOVA), d for Cohen's d effect size, ρ (rho) for population correlation, τ (tau) for Kendall's correlation, n for sample size, df for degrees of freedom, CI for confidence interval, MDE for minimum detectable effect, FDR for false discovery rate.
