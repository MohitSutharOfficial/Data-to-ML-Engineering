---
title: "Data Visualization for Data Science"
phase: "Phase 1: Data Science Foundations — Module 5 of 10"
prerequisites: "Data Literacy (Module 1), Mathematics & Statistics (Module 2), Python/NumPy/Pandas/Data Cleaning (Module 3), SQL Fundamentals & Advanced (Module 4)"
estimated_read_time: "1–2 weeks"
learning_objectives:
  - "Choose the right chart type for a given question — and explain *why* that chart answers it better than the alternatives"
  - "Build publication-quality static charts with Matplotlib, controlling every element (titles, labels, colors, legends, subplots)"
  - "Build interactive charts with Plotly that let viewers explore data themselves"
  - "Read and create statistical charts — box plots, violin plots, heatmaps, pair plots, correlation matrices — and extract real insight from them"
  - "Combine multiple charts into a dashboard layout and tell a coherent data story, not just display numbers"
---

# Module 5 — Data Visualization for Data Science

---

# Table of Contents

- [5.1 Why Visualize Data?](#51-why-visualize-data)
  - [5.1.1 The Anscombe Argument](#511-the-anscombe-argument)
  - [5.1.2 What Visualization Actually Does](#512-what-visualization-actually-does)
  - [5.1.3 The Judgment That Matters Most: Which Chart?](#513-the-judgment-that-matters-most-which-chart)
- [5.2 The Visualization Libraries](#52-the-visualization-libraries)
  - [5.2.1 Matplotlib — The Foundation](#521-matplotlib--the-foundation)
  - [5.2.2 Plotly — The Interactive Layer](#522-plotly--the-interactive-layer)
  - [5.2.3 Seaborn — The Statistical Shortcut (Optional)](#523-seaborn--the-statistical-shortcut-optional)
  - [5.2.4 When to Use Which Library](#524-when-to-use-which-library)
- [5.3 Matplotlib Deep Dive — Your Drawing Toolkit](#53-matplotlib-deep-dive--your-drawing-toolkit)
  - [5.3.1 The Figure–Axes Mental Model](#531-the-figureaxes-mental-model)
  - [5.3.2 Your First Plot — Step by Step](#532-your-first-plot--step-by-step)
  - [5.3.3 Controlling Every Visual Element](#533-controlling-every-visual-element)
  - [5.3.4 Subplots — Multiple Charts, One Figure](#534-subplots--multiple-charts-one-figure)
  - [5.3.5 Saving Figures](#535-saving-figures)
- [5.4 Basic Charts — The Core Five](#54-basic-charts--the-core-five)
  - [5.4.1 Line Chart — Trends Over Time](#541-line-chart--trends-over-time)
  - [5.4.2 Scatter Plot — Relationships Between Two Variables](#542-scatter-plot--relationships-between-two-variables)
  - [5.4.3 Bar Chart — Comparing Categories](#543-bar-chart--comparing-categories)
  - [5.4.4 Histogram — Distribution of a Single Variable](#544-histogram--distribution-of-a-single-variable)
  - [5.4.5 Pie Chart — Part of a Whole (Use Sparingly)](#545-pie-chart--part-of-a-whole-use-sparingly)
- [5.5 Statistical Charts — Seeing the Shape of Data](#55-statistical-charts--seeing-the-shape-of-data)
  - [5.5.1 Box Plot — The Five-Number Summary, Visualized](#551-box-plot--the-five-number-summary-visualized)
  - [5.5.2 Violin Plot — Box Plot + Distribution Shape](#552-violin-plot--box-plot--distribution-shape)
  - [5.5.3 Heatmap — Patterns in a Grid](#553-heatmap--patterns-in-a-grid)
  - [5.5.4 Pair Plot — Every Relationship at a Glance](#554-pair-plot--every-relationship-at-a-glance)
  - [5.5.5 Correlation Matrix — Quantifying Relationships](#555-correlation-matrix--quantifying-relationships)
- [5.6 Making Charts Interactive with Plotly](#56-making-charts-interactive-with-plotly)
  - [5.6.1 Plotly Express — One-Line Charts](#561-plotly-express--one-line-charts)
  - [5.6.2 Plotly Graph Objects — Full Control](#562-plotly-graph-objects--full-control)
  - [5.6.3 Interactivity Features](#563-interactivity-features)
- [5.7 The Chart Selection Framework](#57-the-chart-selection-framework)
  - [5.7.1 The Question-First Method](#571-the-question-first-method)
  - [5.7.2 Decision Flowchart](#572-decision-flowchart)
  - [5.7.3 Common Mistakes in Chart Selection](#573-common-mistakes-in-chart-selection)
- [5.8 Dashboard Basics](#58-dashboard-basics)
  - [5.8.1 What a Dashboard Is (And Isn't)](#581-what-a-dashboard-is-and-isnt)
  - [5.8.2 Building a Multi-Chart Dashboard in Matplotlib](#582-building-a-multi-chart-dashboard-in-matplotlib)
  - [5.8.3 Building an Interactive Dashboard with Plotly](#583-building-an-interactive-dashboard-with-plotly)
- [5.9 Storytelling with Data](#59-storytelling-with-data)
  - [5.9.1 Why Storytelling Matters](#591-why-storytelling-matters)
  - [5.9.2 The Three-Act Structure of a Data Story](#592-the-three-act-structure-of-a-data-story)
  - [5.9.3 Design Principles That Make Data Clear](#593-design-principles-that-make-data-clear)
  - [5.9.4 Common Visualization Lies (And How to Avoid Them)](#594-common-visualization-lies-and-how-to-avoid-them)
- [5.10 Practice & Projects](#510-practice--projects)
- [5.11 Interview Questions](#511-interview-questions)
- [Key Takeaways](#key-takeaways)
- [Concept Map — How It All Connects](#concept-map--how-it-all-connects)
- [What's Coming Next](#whats-coming-next)
- [Carry Forward to Next Module](#carry-forward-to-next-module)

---

You can query data now. You can clean it, reshape it, join tables, aggregate, compute running totals and growth rates. You have _numbers_.

But here's the problem with numbers: **humans are bad at reading tables.**

Show someone a table with 200 rows of monthly revenue by region and ask them, "Which region is growing fastest?" They'll squint, scroll, maybe sort a column, and still not be confident. Show them a line chart — four colored lines, one clearly shooting upward — and they'll point at the answer in half a second. The data didn't change. The _format_ changed, and suddenly the insight is obvious.

That's not a convenience. That's the entire point of data visualization. Not making things "pretty" — making patterns **visible** that are invisible in raw numbers.

This module teaches you two things: the _tools_ (Matplotlib and Plotly) and the _judgment_ (which chart actually answers this question?). The judgment matters more. A perfect bar chart answering the wrong question is worse than an ugly scatter plot answering the right one. We'll spend real time on _when_ to use each chart type and _why_ — and on the surprisingly common ways people lie with charts, sometimes without realizing it.

---

# 5.1 Why Visualize Data?

---

## 5.1.1 The Anscombe Argument

In 1973, statistician Francis Anscombe constructed four datasets that are now famous in every statistics and data science course. Each dataset has the same mean of x, same mean of y, same variance, same correlation coefficient (0.816), and the same linear regression line. By every statistical summary, these four datasets are _identical_.

Plot them, and they couldn't be more different:

```
  Dataset I           Dataset II          Dataset III         Dataset IV
  (Linear)            (Curved)            (Outlier)           (Vertical cluster)

  y │    ·             y │  · ·            y │      ·          y │         ·
    │   · ·              │ ·   ·             │    ·
    │  · · ·             │·     ·            │   ·
    │ ·   ·              │·      ·           │  ·
    │·                   │ ·                 │ · ·
    └──────── x          └──────── x         └──────── x       └──────── x
                                                                  · · · ·
                                                                  (one outlier far right)
```

Dataset I is a clean linear relationship — the kind you'd model without worry. Dataset II is clearly curved — a linear model would be wrong, even though the statistics say "linear." Dataset III has a single outlier distorting the entire regression line. Dataset IV is a cluster of points at one x-value with a single point pulling the line — the "relationship" doesn't exist; one rogue data point manufactured it.

**The takeaway:** Summary statistics lie by omission. They compress data into a few numbers and lose the _shape_. A single chart exposes what ten statistics conceal. This is why you visualize data _before_ you model it — always.

> **Callback to Statistics (Module 2b):** You already know what mean, variance, and correlation measure. Anscombe's quartet proves that knowing those numbers isn't enough. Two datasets can have identical statistics but completely different stories. Visualization is the tool that catches what numbers miss.

---

## 5.1.2 What Visualization Actually Does

Visualization does three things that raw numbers cannot:

1. **Pattern detection.** Trends, cycles, and clusters pop out of a line chart or scatter plot instantly. Buried in a table, they're invisible. A line chart of monthly revenue with a seasonal dip every December is obvious to the eye, impossible to spot by scanning 60 cells.

2. **Outlier spotting.** That one data point where a customer spent ₹5,00,000 when the median is ₹3,000? In a table of 10,000 rows, you'd never notice. In a box plot, it's a lone dot sitting far above the whisker — screaming "investigate me."

3. **Communication.** The CFO doesn't want to look at your Pandas DataFrame. The product manager doesn't want a SQL result set. They want a chart that tells them whether the number went up or down and by how much. Visualization is how data leaves the analyst's notebook and enters business decisions.

> **Think About It:** You're presenting quarterly results. You have the exact numbers: Q1 revenue = ₹42L, Q2 = ₹51L, Q3 = ₹47L, Q4 = ₹63L. You could say those numbers out loud. Or you could show a bar chart where Q4 towers over the rest. Which one makes the CEO _feel_ the growth? Numbers inform. Charts convince.

---

## 5.1.3 The Judgment That Matters Most: Which Chart?

Before we touch any library, internalize this: **the chart type is the most important decision in visualization, and most beginners get it wrong.**

A pie chart for 15 categories? Unreadable. A bar chart for a time series? Misleading — the viewer expects continuity that bars don't show. A line chart comparing three cities' populations at one point in time? Wrong — lines imply change over time.

Every chart answers a _type_ of question:

| Question type | Best chart | Why |
|---|---|---|
| How does something change over time? | **Line chart** | Lines imply continuity — one thing flowing forward |
| How do categories compare? | **Bar chart** | Lengths are the easiest visual encoding for comparison |
| Is there a relationship between two variables? | **Scatter plot** | Position reveals correlation, clusters, outliers |
| What's the distribution of one variable? | **Histogram** | Shows shape — normal, skewed, bimodal |
| What's the spread and are there outliers? | **Box plot** | Five-number summary + outlier flags |
| How do parts relate to a whole? | **Pie chart** (small N) or **stacked bar** | Angles/areas show proportions |
| How do many variables relate to each other? | **Heatmap / pair plot** | Compact view of many relationships at once |

We'll build each of these with real data. But the chart-selection judgment — _"I need a scatter plot here, not a bar chart"_ — is the skill that separates someone who uses visualization from someone who just knows `plt.plot()`.

---

# 5.2 The Visualization Libraries

---

## 5.2.1 Matplotlib — The Foundation

**Matplotlib** is Python's original plotting library, and it's still the one you need to learn first. Every other Python visualization library — Seaborn, Plotly, Pandas' built-in `.plot()` — either wraps Matplotlib or was designed as an alternative to it. Understanding Matplotlib gives you vocabulary that transfers everywhere.

Think of it like this: Matplotlib is Photoshop. You can control _every single pixel_ — axis tick positions, font sizes, line dashes, padding between subplots, where the legend sits. That control comes at a cost: more code for simple charts. But when you need a chart to look exactly right for a paper, a report, or a presentation, Matplotlib is where you end up.

```python
import matplotlib.pyplot as plt

# This is the import you'll see in 99% of code
# "plt" is the universal convention — never import it as anything else
```

> **Why `pyplot`?** Matplotlib has two APIs: the `pyplot` interface (procedural, quick) and the object-oriented interface (explicit, powerful). We'll learn both, but the object-oriented approach (`fig, ax = plt.subplots()`) is what you'll use in serious work. The `pyplot` shortcut (`plt.plot(...)`) is fine for one-off exploration but doesn't scale when you have subplots, dual axes, or complex layouts.

---

## 5.2.2 Plotly — The Interactive Layer

**Plotly** makes charts you can hover over, zoom into, and pan around — in a browser. Where Matplotlib produces a static image (PNG, PDF), Plotly produces an interactive HTML widget.

When does interactivity matter? When you don't know in advance which part of the data the viewer wants to inspect. A dashboard where a manager hovers over a bar to see the exact number. A scatter plot with 10,000 points where the analyst needs to zoom into one cluster. An exploration notebook where you want to check individual data points without writing extra code.

```python
import plotly.express as px       # quick, high-level API (like Seaborn for Plotly)
import plotly.graph_objects as go  # full control (like Matplotlib's OO API)
```

Plotly Express (`px`) is the fast way: one line, sensible defaults, good for exploration. Graph Objects (`go`) gives full control: custom traces, multiple y-axes, annotations.

---

## 5.2.3 Seaborn — The Statistical Shortcut (Optional)

**Seaborn** is built _on top of_ Matplotlib. It adds two things: (1) prettier defaults and (2) one-line statistical charts (box plots, violin plots, pair plots, heatmaps). It's popular in data science because it makes statistical visualization frictionless.

```python
import seaborn as sns

# Seaborn produces Matplotlib figures under the hood
# You can mix Seaborn and Matplotlib in the same chart
```

We'll use Seaborn where it saves significant effort — particularly for pair plots and heatmaps — but this module focuses on Matplotlib and Plotly as the core toolkit. Seaborn is a convenience, not a necessity. Everything it does, you _could_ do with Matplotlib alone; Seaborn just does it in fewer lines.

---

## 5.2.4 When to Use Which Library

```mermaid
flowchart TD
    A["What do you need?"] --> B{"Interactive?"}
    B -- "Yes" --> C["Plotly"]
    B -- "No" --> D{"Statistical chart?\n(box/violin/heatmap/pair)"}
    D -- "Yes" --> E["Seaborn\n(wraps Matplotlib)"]
    D -- "No" --> F{"Need full control\nover every element?"}
    F -- "Yes" --> G["Matplotlib OO API"]
    F -- "No" --> H["Matplotlib pyplot\nor Pandas .plot()"]

    style A fill:#1565C0,color:#fff
    style C fill:#AB47BC,color:#fff
    style E fill:#00897B,color:#fff
    style G fill:#E65100,color:#fff
    style H fill:#F9A825,color:#000
```

| Library | Best for | Output |
|---|---|---|
| **Matplotlib** | Publication-quality static charts, full control, customization | PNG, PDF, SVG |
| **Plotly** | Interactive exploration, dashboards, presentations | HTML widget, browser |
| **Seaborn** | Quick statistical charts with good aesthetics | Matplotlib figure (static) |
| **Pandas `.plot()`** | Quick-and-dirty exploration during analysis | Matplotlib figure (static) |

In practice, most data scientists use all of them depending on the situation. The libraries aren't competitors — they're layers.

---

# 5.3 Matplotlib Deep Dive — Your Drawing Toolkit

---

## 5.3.1 The Figure–Axes Mental Model

Before you write a single line of plotting code, understand the two objects that _everything_ sits on:

```
┌───────────────────────────────────┐
│            FIGURE                 │  ← the canvas (the entire image)
│                                   │
│   ┌───────────────────────┐       │
│   │        AXES           │       │  ← one chart (has its own x-axis, y-axis,
│   │                       │       │     title, data, legend)
│   │   ·  · ·              │       │
│   │  ·     ·  ·           │       │
│   │ ·         ·           │       │
│   └───────────────────────┘       │
│                                   │
│   ┌───────────────────────┐       │
│   │      AXES (second)    │       │  ← another chart in the same figure
│   │   ████ ████ ████      │       │
│   └───────────────────────┘       │
│                                   │
└───────────────────────────────────┘
```

- A **Figure** is the entire image — the window, the canvas, the PNG you'll save. It can contain one or many Axes.
- An **Axes** is a single chart — one set of x/y axes, one title, one legend. (Confusingly, `Axes` is not the plural of "axis." A single chart is called an `Axes` object. The x-axis and y-axis are called `Axis` objects. Matplotlib's naming is a known source of confusion — just accept it.)

**Why this matters:** When people write `plt.plot()`, they're using the `pyplot` shortcut, which creates a Figure and Axes behind the scenes. It works for quick plots, but when you need multiple charts or fine-tuned control, you create them explicitly:

```python
fig, ax = plt.subplots()  # one figure, one axes
```

This is the pattern you should default to. Let's see it in action.

---

## 5.3.2 Your First Plot — Step by Step

Let's plot monthly revenue for a small business. We'll use a realistic dataset:

```python
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Monthly revenue data for a small e-commerce business
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
revenue = [42000, 51000, 47000, 63000, 58000, 72000,
           68000, 75000, 81000, 77000, 89000, 105000]

# --- Step 1: Create the figure and axes ---
fig, ax = plt.subplots(figsize=(10, 6))
# figsize=(width, height) in inches
# Returns TWO objects: the figure and the axes

# --- Step 2: Plot the data ---
ax.plot(months, revenue, marker='o', color='#2196F3', linewidth=2, markersize=6)
# marker='o' puts a dot at each data point
# color can be a hex code, a named color ('blue'), or an RGB tuple
# linewidth and markersize control thickness and dot size

# --- Step 3: Label everything ---
ax.set_title('Monthly Revenue — 2024', fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Month', fontsize=12)
ax.set_ylabel('Revenue (₹)', fontsize=12)

# --- Step 4: Format the y-axis to show readable numbers ---
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'₹{x/1000:.0f}K'))
# Instead of "80000" on the axis, show "₹80K" — much more readable

# --- Step 5: Add a grid for readability ---
ax.grid(True, alpha=0.3, linestyle='--')
# alpha controls transparency (0 = invisible, 1 = solid)
# linestyle='--' makes dashed grid lines (less visually intrusive)

# --- Step 6: Remove top and right borders (cleaner look) ---
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# --- Step 7: Display ---
plt.tight_layout()  # automatically adjusts padding so nothing gets cut off
plt.show()
```

Every line does something visible. Let's break down the decisions:

- **`figsize=(10, 6)`** — landscape format. Most charts look better wider than tall. A 10×6 ratio gives breathing room.
- **`marker='o'`** — with only 12 data points, markers help the viewer see exact months. With 365 days, you'd skip markers (they'd overlap into a blob).
- **`set_major_formatter`** — raw numbers like "80000" force the viewer to count zeros. "₹80K" is immediately understood. Always format axis numbers for your audience.
- **`spines['top'].set_visible(False)`** — the top and right borders of the chart add visual clutter without information. Removing them is a small touch that makes charts look cleaner and more modern.
- **`tight_layout()`** — without this, long axis labels sometimes get clipped at the edge of the saved image. Always call it.

> **Common Mistake:** Using `plt.plot()` instead of `ax.plot()`. Both work for a single chart, but `plt.plot()` is the pyplot shortcut that modifies a hidden "current axes." When you have multiple subplots, this leads to confusion about which chart you're modifying. Always use the `ax.` methods — it's explicit and predictable.

---

## 5.3.3 Controlling Every Visual Element

Matplotlib gives you control over every part of a chart. Here's a reference for the elements you'll customize most often:

### Titles and Labels

```python
ax.set_title('Chart Title', fontsize=16, fontweight='bold', pad=15, loc='left')
# pad = space between title and chart (in points)
# loc = 'center' (default), 'left', or 'right'

ax.set_xlabel('X Axis Label', fontsize=12, labelpad=10)
ax.set_ylabel('Y Axis Label', fontsize=12, labelpad=10)
```

### Colors

```python
# Named colors
ax.plot(x, y, color='steelblue')

# Hex colors (most precise)
ax.plot(x, y, color='#E53935')

# RGB tuples (0-1 range, not 0-255)
ax.plot(x, y, color=(0.2, 0.4, 0.8))

# Built-in colormaps (for multiple series or heatmaps)
colors = plt.cm.viridis(np.linspace(0, 1, 5))  # 5 evenly spaced colors from viridis
```

**Color advice:** Avoid pure red/green together (colorblind-unfriendly). The `viridis`, `plasma`, and `cividis` colormaps are designed to be colorblind-safe and perceptually uniform. Use them when you need a gradient.

### Legends

```python
ax.plot(x, y1, label='Revenue')       # label= sets the legend text
ax.plot(x, y2, label='Expenses')
ax.legend(loc='upper left', fontsize=10, frameon=False)
# loc = position: 'upper left', 'lower right', 'center', 'best' (auto)
# frameon=False removes the box around the legend (cleaner look)
```

### Axis Limits and Ticks

```python
ax.set_xlim(0, 12)           # force x-axis range
ax.set_ylim(0, 120000)       # force y-axis range

ax.set_xticks([0, 3, 6, 9, 12])                    # where ticks appear
ax.set_xticklabels(['Jan', 'Apr', 'Jul', 'Oct', 'Jan'], rotation=45)  # what they say
```

### Annotations

```python
ax.annotate('Peak Revenue',
            xy=(11, 105000),           # point to annotate
            xytext=(8, 110000),        # where to place the text
            arrowprops=dict(arrowstyle='->', color='gray'),
            fontsize=11, color='#333')
```

Annotations are powerful for storytelling — instead of just showing a spike, you _label_ it: "Product launch" or "Holiday season." The chart goes from descriptive to explanatory.

---

## 5.3.4 Subplots — Multiple Charts, One Figure

Real analysis rarely involves a single chart. You want to show revenue _and_ costs _and_ profit margin side by side. Subplots let you arrange multiple Axes in a grid.

```python
# Create a 2x2 grid of charts
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(14, 10))
# axes is a 2D array: axes[0, 0] is top-left, axes[1, 1] is bottom-right

months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
revenue  = [42, 51, 47, 63, 58, 72, 68, 75, 81, 77, 89, 105]
expenses = [38, 42, 45, 48, 50, 55, 58, 60, 62, 65, 68, 72]
profit   = [r - e for r, e in zip(revenue, expenses)]
margin   = [p / r * 100 for p, r in zip(profit, revenue)]

# Top-left: Revenue line chart
axes[0, 0].plot(months, revenue, marker='o', color='#2196F3')
axes[0, 0].set_title('Monthly Revenue (₹K)', fontweight='bold')
axes[0, 0].set_ylabel('₹ (thousands)')

# Top-right: Expenses line chart
axes[0, 1].plot(months, expenses, marker='s', color='#E53935')
axes[0, 1].set_title('Monthly Expenses (₹K)', fontweight='bold')

# Bottom-left: Profit bar chart
colors = ['#4CAF50' if p > 0 else '#E53935' for p in profit]
axes[1, 0].bar(months, profit, color=colors)
axes[1, 0].set_title('Monthly Profit (₹K)', fontweight='bold')
axes[1, 0].set_ylabel('₹ (thousands)')
axes[1, 0].axhline(y=0, color='gray', linewidth=0.8)  # zero line

# Bottom-right: Profit margin line chart
axes[1, 1].plot(months, margin, marker='D', color='#FF9800', linewidth=2)
axes[1, 1].set_title('Profit Margin (%)', fontweight='bold')
axes[1, 1].set_ylabel('Margin %')
axes[1, 1].axhline(y=20, color='gray', linewidth=0.8, linestyle='--',
                    label='20% target')
axes[1, 1].legend(fontsize=9)

# Clean up all subplots
for row in axes:
    for ax in row:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.2)

fig.suptitle('Business Performance Dashboard — 2024',
             fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
```

**Key patterns:**
- `axes[row, col]` to access individual charts in the grid
- Loop through all axes to apply consistent formatting
- `fig.suptitle()` for an overall title above everything
- `axhline()` adds a horizontal reference line — useful for targets, baselines, or zero

> **Quick Check:** What would `fig, axes = plt.subplots(1, 3, figsize=(18, 5))` create? A single row of three charts side by side. Here `axes` is a 1D array: `axes[0]`, `axes[1]`, `axes[2]`. When there's only one row or one column, Matplotlib flattens the array.

---

## 5.3.5 Saving Figures

```python
fig.savefig('revenue_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor='white')
# dpi = dots per inch (150 for screens, 300 for print)
# bbox_inches='tight' crops whitespace
# facecolor='white' ensures the background isn't transparent

# Other formats:
fig.savefig('chart.pdf')   # vector format — scales perfectly, ideal for papers
fig.savefig('chart.svg')   # vector format — editable in design tools
```

**Always call `savefig()` before `show()`.** After `show()`, Matplotlib clears the figure from memory in some backends, and saving will produce a blank image.

---

# 5.4 Basic Charts — The Core Five

---

We'll build each chart type with realistic data, but more importantly, we'll understand _when_ each one is the right answer and _when_ it's the wrong one.

## 5.4.1 Line Chart — Trends Over Time

### When to Use It

A line chart is the right choice when your x-axis represents **time** (or any ordered, continuous variable) and you want to show **how something changes** along that axis. The line connecting the dots implies continuity — "between January and February, revenue moved smoothly from here to there."

That implication is exactly why line charts are _wrong_ for categorical data. A line connecting "Mumbai" to "Delhi" to "Bangalore" implies an order and continuity that doesn't exist.

### When Not to Use It

- Comparing categories at a single point in time (use a bar chart)
- Showing distribution of values (use a histogram)
- Showing relationship between two variables (use a scatter plot)

### Matplotlib Implementation

```python
import matplotlib.pyplot as plt
import numpy as np

# Daily website traffic over 30 days
np.random.seed(42)
days = np.arange(1, 31)
organic  = 1200 + np.cumsum(np.random.randn(30) * 50)   # organic traffic, trending up
paid     = 800 + np.cumsum(np.random.randn(30) * 40)     # paid traffic, noisier
referral = 400 + np.random.randn(30) * 30                # referral traffic, flat

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(days, organic, label='Organic', color='#1976D2', linewidth=2)
ax.plot(days, paid, label='Paid', color='#E53935', linewidth=2, linestyle='--')
ax.plot(days, referral, label='Referral', color='#43A047', linewidth=2, linestyle=':')
# linestyle: '-' solid, '--' dashed, ':' dotted, '-.' dash-dot
# Using different line styles helps in black-and-white printing too

ax.set_title('Daily Website Traffic by Source — June 2024',
             fontsize=15, fontweight='bold')
ax.set_xlabel('Day of Month', fontsize=12)
ax.set_ylabel('Visitors', fontsize=12)
ax.legend(fontsize=11, frameon=False)
ax.grid(True, alpha=0.2)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
```

**What this reveals:** Organic traffic has an upward trend. Paid traffic fluctuates more wildly (perhaps budget changes day to day). Referral traffic is flat with small noise. A single table of 90 numbers (30 days × 3 sources) would take minutes to extract this story. The chart delivers it in seconds.

### Multiple Lines — When It Works and When It Doesn't

Two or three lines on the same chart? Perfect — easy to compare. Seven lines? The chart becomes spaghetti. When you have many series, consider:
- A **small multiples** layout: separate subplots for each series, sharing the same x-axis
- Highlighting one or two key lines and graying out the rest
- Faceting by category

> **Think About It:** If you had 50 product categories' monthly revenue on one line chart, would you learn anything? No — it would be a tangle of overlapping lines. The fix isn't "make the chart bigger." It's "ask a more specific question" — maybe compare the top 5 categories, or show total revenue with a sparkline grid.

---

## 5.4.2 Scatter Plot — Relationships Between Two Variables

### When to Use It

A scatter plot answers: **"Is there a relationship between variable A and variable B?"** Each point represents one observation, plotted by its A-value (x-axis) and B-value (y-axis). Patterns emerge: upward slopes mean positive correlation, clusters mean groups, isolated points mean outliers.

> **Callback to Statistics (Module 2b):** You learned that correlation measures the strength and direction of a linear relationship between two variables. A scatter plot is the _visual_ version of correlation. Before computing `r = 0.82`, plot the data. Anscombe's Quartet showed that `r` can be misleading — the scatter plot never is.

### Matplotlib Implementation

```python
import matplotlib.pyplot as plt
import numpy as np

# Simulated data: advertising spend vs sales revenue
np.random.seed(42)
n = 100
ad_spend = np.random.uniform(10, 100, n)          # ₹10K to ₹100K
sales = 2.5 * ad_spend + np.random.normal(0, 20, n) + 50  # linear-ish relationship
# A few outliers: high spend, low return (bad campaigns)
ad_spend = np.append(ad_spend, [85, 92, 78])
sales = np.append(sales, [80, 95, 70])

fig, ax = plt.subplots(figsize=(10, 7))

ax.scatter(ad_spend[:n], sales[:n], alpha=0.6, color='#1976D2',
           edgecolors='white', s=60, label='Normal campaigns')
# alpha = transparency (0.6 lets overlapping points blend)
# edgecolors = border around each dot (white on blue looks clean)
# s = size of dots in points²

ax.scatter(ad_spend[n:], sales[n:], alpha=0.9, color='#E53935',
           edgecolors='white', s=100, marker='X', label='Underperforming')
# Different color and marker for the outliers — tells a story

# Add a trend line
z = np.polyfit(ad_spend[:n], sales[:n], 1)       # linear fit (degree 1)
p = np.poly1d(z)
x_line = np.linspace(10, 100, 100)
ax.plot(x_line, p(x_line), color='gray', linestyle='--', linewidth=1.5,
        label=f'Trend line (slope={z[0]:.1f})')

ax.set_title('Advertising Spend vs Sales Revenue', fontsize=15, fontweight='bold')
ax.set_xlabel('Ad Spend (₹ thousands)', fontsize=12)
ax.set_ylabel('Sales Revenue (₹ thousands)', fontsize=12)
ax.legend(fontsize=10, frameon=False)
ax.grid(True, alpha=0.15)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
```

**What the viewer learns immediately:** There's a positive relationship (more spend → more sales), but three red X marks show campaigns that spent a lot and got very little back. Those are the ones the marketing team needs to investigate. The trend line quantifies the typical relationship: each additional ₹1K in spend generates roughly ₹2.5K in sales.

### Encoding a Third Variable

Scatter plots can carry more information through color and size:

```python
# Adding a third dimension: marker size = number of customers, color = region
sizes = np.random.randint(20, 200, n)  # number of customers

ax.scatter(ad_spend[:n], sales[:n], s=sizes, c=sales[:n],
           cmap='viridis', alpha=0.7, edgecolors='gray')
plt.colorbar(label='Sales Revenue')
# c=values + cmap=colormap maps values to colors
# s=sizes makes dot size proportional to another variable (a "bubble chart")
```

A scatter plot with size and color encoding becomes a **bubble chart** — four dimensions of data in a single 2D chart. But be careful: more encodings means more cognitive load. If the pattern isn't clear with two variables, adding two more won't help.

---

## 5.4.3 Bar Chart — Comparing Categories

### When to Use It

A bar chart is the right choice when you're comparing **discrete categories** — cities, products, departments, months treated as distinct buckets. The length of each bar encodes the value, and humans are very good at comparing lengths.

### When Not to Use It

- Time series with many points (use a line chart — bars lose the continuity)
- Continuous distributions (use a histogram)
- Relationships between two continuous variables (use a scatter plot)

### Vertical Bar Chart

```python
import matplotlib.pyplot as plt

# Revenue by product category
categories = ['Electronics', 'Clothing', 'Books', 'Home & Kitchen', 'Sports']
revenue = [458, 312, 189, 267, 143]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(categories, revenue, color=['#1976D2', '#26A69A', '#FF7043',
                                          '#AB47BC', '#66BB6A'],
              edgecolor='white', linewidth=1.5)

# Add value labels on top of each bar
for bar, val in zip(bars, revenue):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
            f'₹{val}K', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_title('Revenue by Product Category — Q4 2024',
             fontsize=15, fontweight='bold')
ax.set_ylabel('Revenue (₹ thousands)', fontsize=12)
ax.set_ylim(0, max(revenue) * 1.15)  # extra space for labels
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', alpha=0.2)  # horizontal grid only — guides the eye to bars

plt.tight_layout()
plt.show()
```

**Design choice:** Value labels on top of bars eliminate the need to read the y-axis precisely. The viewer sees "₹458K" immediately, not "somewhere between 450 and 460." This is a small addition that dramatically improves readability.

### Horizontal Bar Chart

When category names are long, flip the chart:

```python
fig, ax = plt.subplots(figsize=(10, 6))

# Sort by value — always sort bar charts unless there's a natural order
sorted_indices = np.argsort(revenue)
sorted_categories = [categories[i] for i in sorted_indices]
sorted_revenue = [revenue[i] for i in sorted_indices]

ax.barh(sorted_categories, sorted_revenue, color='#1976D2', edgecolor='white')
# barh = horizontal bars

for i, val in enumerate(sorted_revenue):
    ax.text(val + 3, i, f'₹{val}K', va='center', fontsize=11)

ax.set_title('Revenue by Category (sorted)', fontsize=15, fontweight='bold')
ax.set_xlabel('Revenue (₹ thousands)', fontsize=12)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
```

> **Common Mistake:** Unsorted bar charts. Unless there's a natural order (Jan → Dec, age groups 18–24 → 65+), _always_ sort bars by value. An unsorted bar chart forces the viewer to visually rearrange the bars to find the biggest or smallest — work the chart should do for them.

### Grouped and Stacked Bar Charts

**Grouped bars** compare sub-categories side by side:

```python
import numpy as np
import matplotlib.pyplot as plt

categories = ['Electronics', 'Clothing', 'Books']
q3 = [380, 290, 175]
q4 = [458, 312, 189]

x = np.arange(len(categories))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(x - width/2, q3, width, label='Q3', color='#90CAF9', edgecolor='white')
ax.bar(x + width/2, q4, width, label='Q4', color='#1565C0', edgecolor='white')

ax.set_xticks(x)
ax.set_xticklabels(categories)
ax.set_ylabel('Revenue (₹K)')
ax.set_title('Q3 vs Q4 Revenue by Category', fontweight='bold')
ax.legend(frameon=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
```

**Stacked bars** show parts of a whole:

```python
fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(categories, q3, label='Q3', color='#90CAF9', edgecolor='white')
ax.bar(categories, q4, bottom=q3, label='Q4', color='#1565C0', edgecolor='white')
# bottom=q3 stacks Q4 on top of Q3

ax.set_ylabel('Total Revenue (₹K)')
ax.set_title('Cumulative Revenue by Category (Q3 + Q4)', fontweight='bold')
ax.legend(frameon=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
```

Use grouped bars when comparing individual values matters. Use stacked bars when the total matters and you also want to see composition.

---

## 5.4.4 Histogram — Distribution of a Single Variable

### When to Use It

A histogram answers: **"What does the distribution of this variable look like?"** Is it normal? Skewed? Bimodal (two peaks)? Are there outliers? Unlike a bar chart (discrete categories), a histogram divides a _continuous_ range into bins and counts how many observations fall into each bin.

> **Callback to Statistics (Module 2b):** You learned about normal distributions, skewness, and kurtosis — measures that describe the _shape_ of data. A histogram is those measures _visualized_. A right-skewed histogram looks like a mountain with a long tail stretching right. Seeing it is far more intuitive than reading "skewness = 1.3."

### The Bin Size Decision

The number of bins is the most important choice in a histogram. Too few bins — the shape is oversimplified. Too many bins — every bin has one or two observations and the shape is just noise.

```python
import matplotlib.pyplot as plt
import numpy as np

np.random.seed(42)
# Simulated data: employee salaries at a company (right-skewed)
salaries = np.concatenate([
    np.random.normal(50000, 12000, 800),    # most employees: ₹50K avg
    np.random.normal(120000, 20000, 150),   # senior staff: ₹120K avg
    np.random.normal(250000, 30000, 50)     # executives: ₹250K avg
])
salaries = salaries[salaries > 0]  # remove any negative values

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Too few bins
axes[0].hist(salaries, bins=5, color='#90CAF9', edgecolor='white')
axes[0].set_title('5 bins — too coarse', fontweight='bold')
axes[0].set_xlabel('Salary (₹)')
axes[0].set_ylabel('Count')

# Good number of bins
axes[1].hist(salaries, bins=30, color='#1976D2', edgecolor='white')
axes[1].set_title('30 bins — reveals shape', fontweight='bold')
axes[1].set_xlabel('Salary (₹)')

# Too many bins
axes[2].hist(salaries, bins=100, color='#0D47A1', edgecolor='white')
axes[2].set_title('100 bins — too noisy', fontweight='bold')
axes[2].set_xlabel('Salary (₹)')

for ax in axes:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

fig.suptitle('The Bin Size Effect on Histograms', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**What 30 bins reveals:** The salary distribution has _three peaks_ — one around ₹50K (most employees), one around ₹120K (senior staff), and a small bump around ₹250K (executives). This is a **multimodal** distribution. With 5 bins, you'd never see the executive bump. With 100 bins, the noise drowns out the signal.

**Rules of thumb for bin count:**
- Sturges' rule: `bins = 1 + log₂(n)` — works for roughly normal data
- Square root rule: `bins = √n` — simple and often good enough
- Or just try a few values and pick the one that reveals shape without noise

### Overlapping Histograms

Comparing two distributions:

```python
fig, ax = plt.subplots(figsize=(10, 6))

np.random.seed(42)
male_height = np.random.normal(175, 7, 500)    # cm
female_height = np.random.normal(162, 6, 500)  # cm

ax.hist(male_height, bins=30, alpha=0.6, color='#1976D2', label='Male', edgecolor='white')
ax.hist(female_height, bins=30, alpha=0.6, color='#E91E63', label='Female', edgecolor='white')
# alpha < 1 makes bars semi-transparent so overlapping regions are visible

ax.set_title('Height Distribution by Gender', fontsize=15, fontweight='bold')
ax.set_xlabel('Height (cm)', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.legend(fontsize=11, frameon=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
```

The overlap region shows where the distributions intersect — heights where you can't easily distinguish between groups from height alone. This visual is far more informative than saying "mean difference is 13 cm."

---

## 5.4.5 Pie Chart — Part of a Whole (Use Sparingly)

### The Honest Truth About Pie Charts

Pie charts have one job: showing **parts of a whole** when you have a **small number of categories** (2–5). They're terrible at that job compared to bar charts, and yet they're everywhere because people find them aesthetically familiar.

Why are they bad?

1. **Humans are poor at comparing angles.** Is a 23% slice visually distinguishable from a 27% slice? Not without labels. Bars of those lengths are trivially distinguishable.
2. **They don't scale.** More than 5–6 slices and the chart becomes a rainbow-colored mess.
3. **They can't show change over time.** You can't animate a pie chart to show Q1 vs Q4 composition. You'd need two pie charts side by side, and comparing slices across two circles is nearly impossible.

### When to Use It Anyway

- You have 2–4 categories and want to show **proportion** (60/40 split, market share)
- Your audience expects a pie chart (sometimes communication beats precision)
- You always include percentage labels (never make the viewer estimate angles)

```python
import matplotlib.pyplot as plt

labels = ['Organic', 'Paid Ads', 'Referral', 'Direct']
sizes = [45, 30, 15, 10]
colors = ['#1976D2', '#E53935', '#43A047', '#FF9800']
explode = (0.05, 0, 0, 0)  # slightly separate the largest slice

fig, ax = plt.subplots(figsize=(8, 8))

wedges, texts, autotexts = ax.pie(
    sizes,
    labels=labels,
    colors=colors,
    explode=explode,
    autopct='%1.0f%%',           # show percentage inside each slice
    startangle=90,               # start from 12 o'clock position
    pctdistance=0.75,
    wedgeprops=dict(edgecolor='white', linewidth=2)
)

# Style the percentage text
for autotext in autotexts:
    autotext.set_fontsize(13)
    autotext.set_fontweight('bold')
    autotext.set_color('white')

ax.set_title('Website Traffic Sources — 2024', fontsize=15, fontweight='bold', pad=20)

plt.tight_layout()
plt.show()
```

### The Better Alternative: Horizontal Bar Chart

The same data, more readable:

```python
fig, ax = plt.subplots(figsize=(8, 4))

sorted_idx = np.argsort(sizes)
sorted_labels = [labels[i] for i in sorted_idx]
sorted_sizes = [sizes[i] for i in sorted_idx]

bars = ax.barh(sorted_labels, sorted_sizes, color='#1976D2', edgecolor='white')
for bar, val in zip(bars, sorted_sizes):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f'{val}%', va='center', fontsize=12, fontweight='bold')

ax.set_xlabel('Percentage of Traffic', fontsize=12)
ax.set_title('Website Traffic Sources — 2024', fontsize=15, fontweight='bold')
ax.set_xlim(0, max(sizes) + 8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
```

Same information, easier to read, easier to compare. This is almost always the better choice.

> **Interview Insight:** "When would you use a pie chart?" is a mild trick question. A strong answer: "Almost never. Pie charts work only for 2–4 categories where the exact proportions are labeled. For anything else, a sorted bar chart is more readable. The one exception is when the audience specifically expects a pie chart — like an executive summary where the 60/40 split is the whole message."

---

# 5.5 Statistical Charts — Seeing the Shape of Data

---

These charts go beyond "how much" and answer "how is it _distributed_?" and "how are variables _related_?" They're the charts you'll use most heavily in EDA (Module 6) and feature engineering (Module 7).

## 5.5.1 Box Plot — The Five-Number Summary, Visualized

### Why Box Plots Exist

You've computed the median, quartiles, and identified outliers with code. A box plot puts all of that into a single visual that you can read in seconds. It's the Swiss Army knife of distribution charts — compact enough to compare dozens of groups side by side, informative enough to catch skewness and outliers at a glance.

### The Anatomy

```
                      Outlier
                        ●

     ─────────────── Upper Whisker (Q3 + 1.5 × IQR, or max if smaller)
    │                │
    │     ┌──────────┐
    │     │          │
    │     │    ──────│────── Median (Q2, 50th percentile)
    │     │          │
    │     └──────────┘
    │                │
     ─────────────── Lower Whisker (Q1 - 1.5 × IQR, or min if larger)

          ↑──────────↑
              IQR
      (Interquartile Range
        = Q3 - Q1)
```

- **Box:** spans Q1 to Q3 — the middle 50% of the data
- **Line inside box:** the median (not the mean)
- **Whiskers:** extend to the farthest data point within 1.5 × IQR from the box
- **Dots beyond whiskers:** outliers

> **Callback to Statistics (Module 2b):** Q1, Q3, and IQR are exactly the quartile and percentile concepts you learned. The 1.5 × IQR rule for outliers is the Tukey fence — a simple, robust outlier detection method. A box plot is just that rule, drawn.

### Matplotlib Implementation

```python
import matplotlib.pyplot as plt
import numpy as np

np.random.seed(42)

# Exam scores across four sections
section_A = np.random.normal(72, 10, 40)
section_B = np.random.normal(68, 15, 40)  # wider spread
section_C = np.concatenate([np.random.normal(80, 5, 35), [30, 25, 95, 98, 99]])  # outliers
section_D = np.random.normal(75, 8, 40)

data = [section_A, section_B, section_C, section_D]
labels = ['Section A', 'Section B', 'Section C', 'Section D']

fig, ax = plt.subplots(figsize=(10, 7))

bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False,
                medianprops=dict(color='#E53935', linewidth=2),
                flierprops=dict(marker='o', markerfacecolor='#E53935',
                                markersize=6, alpha=0.6))

# Color each box
colors = ['#BBDEFB', '#C8E6C9', '#FFE0B2', '#E1BEE7']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_edgecolor('#333')

ax.set_title('Exam Scores by Section', fontsize=15, fontweight='bold')
ax.set_ylabel('Score', fontsize=12)
ax.grid(axis='y', alpha=0.2)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
```

**What the viewer learns instantly:**
- Section B has the widest spread (biggest box) — inconsistent performance
- Section C has outliers on both ends — a few students scored very high or very low
- Section A and D have similar medians, but A's spread is slightly larger
- All of this in one glance, without computing a single statistic manually

### When to Use Box Plots

- Comparing distributions across categories (exam scores by class, salaries by department)
- Spotting outliers quickly
- Checking symmetry/skewness (if the median line isn't centered in the box, the distribution is skewed)

### When Not to Use Box Plots

- When you need to see the _exact shape_ of the distribution (bimodal distributions look normal in box plots — the two peaks are hidden). Use a violin plot or histogram instead.
- When your audience isn't technical. Box plots require explanation for non-data people. A histogram is more intuitive.

---

## 5.5.2 Violin Plot — Box Plot + Distribution Shape

### The Problem Box Plots Hide

A box plot tells you the median, spread, and outliers. But it hides the _shape_ of the distribution. Consider two datasets:

```
Dataset 1: evenly spread          Dataset 2: bimodal (two clusters)
     ┌────────┐                        ┌────────┐
     │   ──   │  ← same box!          │   ──   │  ← same box!
     └────────┘                        └────────┘
```

Both could produce the same box plot — same Q1, Q3, median. But the first is roughly uniform and the second has two peaks with a gap in between. A violin plot reveals the difference.

### What a Violin Plot Shows

A violin plot replaces the box with a _kernel density estimate_ (KDE) — a smoothed histogram — mirrored on both sides. Where the violin is wide, many data points cluster. Where it's narrow, data is sparse.

```python
import matplotlib.pyplot as plt
import numpy as np

np.random.seed(42)

# Bimodal distribution (hidden by box plot, revealed by violin)
bimodal = np.concatenate([np.random.normal(40, 5, 300),
                          np.random.normal(70, 5, 300)])
normal = np.random.normal(55, 12, 600)
skewed = np.random.exponential(15, 600) + 20

data = [normal, bimodal, skewed]
labels = ['Normal', 'Bimodal', 'Right-Skewed']

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Box plots — bimodal and normal look similar
axes[0].boxplot(data, labels=labels, patch_artist=True,
                boxprops=dict(facecolor='#BBDEFB'),
                medianprops=dict(color='#E53935', linewidth=2))
axes[0].set_title('Box Plots — Shape is Hidden', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Value')

# Violin plots — shape is revealed
parts = axes[1].violinplot(data, positions=[1, 2, 3], showmeans=False,
                           showmedians=True, showextrema=True)
for pc in parts['bodies']:
    pc.set_facecolor('#1976D2')
    pc.set_alpha(0.7)
parts['cmedians'].set_color('#E53935')
parts['cmedians'].set_linewidth(2)

axes[1].set_xticks([1, 2, 3])
axes[1].set_xticklabels(labels)
axes[1].set_title('Violin Plots — Shape is Visible', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Value')

for ax in axes:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.2)

plt.tight_layout()
plt.show()
```

**The bimodal distribution** has a violin with two bulges — two clusters of data at different values. The box plot compresses this into a single box with a misleading median. The right-skewed distribution has a violin with a long thin tail stretching upward, while the box plot just shows a few dots.

### Seaborn Makes Violins Easier

```python
import seaborn as sns
import pandas as pd
import numpy as np

np.random.seed(42)

# Create a DataFrame (Seaborn expects tidy data)
df = pd.DataFrame({
    'Score': np.concatenate([np.random.normal(72, 10, 100),
                             np.random.normal(68, 15, 100),
                             np.random.normal(78, 8, 100)]),
    'Section': ['A'] * 100 + ['B'] * 100 + ['C'] * 100
})

fig, ax = plt.subplots(figsize=(10, 7))
sns.violinplot(x='Section', y='Score', data=df, ax=ax,
               palette='muted', inner='quartile')
# inner='quartile' draws quartile lines inside the violin (combines violin + box info)
# palette='muted' uses a pleasant, muted color scheme

ax.set_title('Score Distribution by Section', fontsize=15, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
```

> **When to use violin vs box:** Use box plots when you're comparing many groups (10+ categories) — violins get crowded. Use violin plots when the _shape_ of the distribution matters — bimodality, heavy tails, asymmetry. In EDA, violin plots are often the better default because they show more information.

---

## 5.5.3 Heatmap — Patterns in a Grid

### When to Use It

A heatmap answers: **"What patterns exist in a matrix of values?"** Each cell in the grid is colored by its value. Heatmaps shine when you have a two-dimensional table and want to spot high, low, or clustered values at a glance.

Common uses:
- **Correlation matrices** (which features are correlated?)
- **Confusion matrices** (where does a classifier make mistakes?)
- **Time × category** tables (sales by month and product, user activity by hour and day)

### Seaborn Implementation

```python
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Weekly website traffic by day and hour
np.random.seed(42)
days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
hours = [f'{h}:00' for h in range(6, 23)]  # 6 AM to 10 PM

# Simulate: more traffic during work hours, less on weekends
traffic = np.random.poisson(50, (len(hours), len(days)))
# Boost work-hour traffic on weekdays
for i, h in enumerate(range(6, 23)):
    for j, d in enumerate(days[:5]):  # weekdays
        if 9 <= h <= 17:  # 9 AM to 5 PM
            traffic[i, j] += np.random.poisson(80)
    for j in [5, 6]:  # weekends
        if 10 <= h <= 15:  # later start, shorter peak
            traffic[i, j] += np.random.poisson(40)

df_traffic = pd.DataFrame(traffic, index=hours, columns=days)

fig, ax = plt.subplots(figsize=(10, 10))

sns.heatmap(df_traffic, annot=True, fmt='d', cmap='YlOrRd',
            linewidths=0.5, linecolor='white',
            cbar_kws={'label': 'Visitors'},
            ax=ax)
# annot=True shows the number in each cell
# fmt='d' formats as integer
# cmap='YlOrRd' goes from yellow (low) to red (high)
# linewidths creates white gaps between cells for readability

ax.set_title('Website Traffic: Hour × Day of Week', fontsize=15, fontweight='bold')
ax.set_ylabel('Hour', fontsize=12)
ax.set_xlabel('Day', fontsize=12)

plt.tight_layout()
plt.show()
```

**What the viewer learns:** Traffic peaks during weekday work hours (9 AM – 5 PM) — the deep red cluster in the upper-left quadrant. Weekends have lower traffic with a later, shorter peak. This pattern would take minutes to extract from a table of 119 numbers (17 hours × 7 days) but is obvious from the color pattern in under three seconds.

### Heatmap Design Tips

- **Choose the right colormap.** `YlOrRd` (yellow → red) for "more is hotter." `coolwarm` or `RdBu` for diverging data (positive and negative values centered on zero). `viridis` for continuous, colorblind-safe gradients.
- **Show numbers (`annot=True`) when the grid is small enough** — 10×10 or less. For larger grids, the numbers become unreadable and clutter the chart.
- **Order matters.** If rows and columns aren't naturally ordered (like they are with hours and days), consider sorting them by row/column totals or clustering similar ones together.

---

## 5.5.4 Pair Plot — Every Relationship at a Glance

### The Problem

You have a dataset with 6 numeric features. You want to check: are any of them correlated? Are any distributions skewed? Are there clusters?

You _could_ make 15 individual scatter plots (6 choose 2) and 6 histograms. Or you could make one pair plot that contains all of them.

### What It Shows

A pair plot is a grid of charts: every numeric variable plotted against every other numeric variable. The diagonal shows each variable's distribution (histogram or KDE). The off-diagonal cells show scatter plots for each pair.

```python
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Simulated housing data
n = 200
df = pd.DataFrame({
    'Area (sqft)': np.random.normal(1500, 400, n).clip(500),
    'Bedrooms': np.random.choice([1, 2, 3, 4], n, p=[0.1, 0.3, 0.4, 0.2]),
    'Age (years)': np.random.exponential(10, n).clip(0, 50),
    'Price (₹L)': None  # will compute
})
# Price is a function of area and bedrooms (with noise)
df['Price (₹L)'] = (df['Area (sqft)'] * 0.04
                    + df['Bedrooms'] * 8
                    + np.random.normal(0, 5, n))

# Pair plot
g = sns.pairplot(df, diag_kind='kde', plot_kws={'alpha': 0.5, 's': 30},
                 corner=True)
# diag_kind='kde' uses density curves on the diagonal (smoother than histograms)
# corner=True shows only the lower triangle (the upper would be a mirror)
# alpha=0.5 makes overlapping scatter points visible

g.figure.suptitle('Housing Features — Pairwise Relationships',
                  fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
```

**What you learn from one pair plot:**
- Area vs Price: clear positive relationship (scatter tilts upward)
- Bedrooms vs Price: also positive, but discrete (vertical clusters at 1, 2, 3, 4)
- Age vs Price: no clear relationship (cloud shape)
- Age distribution: right-skewed (most houses are young, few are old)
- Area distribution: roughly normal

All six distributions and all 15 pairwise relationships — in a single chart. This is why pair plots are a staple of EDA.

### Adding Color by Category

```python
# Add a categorical variable
df['Type'] = np.random.choice(['Apartment', 'Villa'], n, p=[0.7, 0.3])

g = sns.pairplot(df, hue='Type', diag_kind='kde',
                 palette={'Apartment': '#1976D2', 'Villa': '#E53935'},
                 plot_kws={'alpha': 0.5, 's': 40},
                 corner=True)
g.figure.suptitle('Housing Features by Type', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
```

Now each point is colored by type (Apartment vs Villa), and the diagonal KDE curves separate. You might see that villas cluster at higher areas and prices — a relationship within a relationship that the uncolored version masked.

### Limitations

Pair plots scale poorly. With 10 numeric features, you get a 10×10 grid of 100 tiny charts. At that point, use a correlation matrix (next section) to identify the interesting pairs, then make individual scatter plots for those.

---

## 5.5.5 Correlation Matrix — Quantifying Relationships

### What It Answers

"Which pairs of variables in my dataset have the strongest relationships?" The correlation matrix is a table where every cell shows the Pearson correlation coefficient (_r_) between two variables. Combined with a heatmap, it becomes a visual guide: scan for hot/cold cells, then investigate those pairs with scatter plots.

> **Callback to Statistics (Module 2b):** Pearson correlation (_r_) ranges from −1 (perfect negative linear relationship) to +1 (perfect positive). Zero means no _linear_ relationship — but there could still be a curved one! Always pair a correlation matrix with scatter plots to catch non-linear patterns.

### Implementation

```python
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)
n = 500

# Simulated dataset: student performance
df = pd.DataFrame({
    'Study Hours': np.random.normal(5, 2, n).clip(0),
    'Sleep Hours': np.random.normal(7, 1.5, n).clip(3, 12),
    'Attendance %': np.random.normal(75, 15, n).clip(0, 100),
    'Assignment Score': None,
    'Exam Score': None,
    'Stress Level': None
})
# Create realistic correlations
df['Assignment Score'] = (df['Study Hours'] * 8
                          + df['Attendance %'] * 0.3
                          + np.random.normal(0, 8, n)).clip(0, 100)
df['Exam Score'] = (df['Study Hours'] * 6
                    + df['Sleep Hours'] * 3
                    + df['Attendance %'] * 0.2
                    + np.random.normal(0, 10, n)).clip(0, 100)
df['Stress Level'] = (10 - df['Sleep Hours']
                      + df['Study Hours'] * 0.5
                      + np.random.normal(0, 2, n)).clip(0, 10)

# Compute correlation matrix
corr = df.corr()

# Plot
fig, ax = plt.subplots(figsize=(10, 8))

mask = np.triu(np.ones_like(corr, dtype=bool))  # mask upper triangle (it's a mirror)

sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, vmin=-1, vmax=1,
            mask=mask, square=True,
            linewidths=1, linecolor='white',
            cbar_kws={'label': 'Correlation Coefficient'},
            ax=ax)
# center=0 ensures white is at zero (diverging colormap)
# vmin=-1, vmax=1 forces the color scale to the full range
# mask=mask hides the upper triangle and the redundant diagonal

ax.set_title('Feature Correlation Matrix — Student Performance',
             fontsize=15, fontweight='bold', pad=15)

plt.tight_layout()
plt.show()
```

**Reading the matrix:**
- **Study Hours ↔ Assignment Score: ~0.75** — strong positive. More study → higher scores. Expected.
- **Study Hours ↔ Exam Score: ~0.60** — moderate positive. Study helps, but sleep and attendance also matter.
- **Sleep Hours ↔ Stress Level: ~−0.50** — moderate negative. Less sleep → more stress.
- **Sleep Hours ↔ Study Hours: ~0.01** — no relationship. Students who study more don't necessarily sleep less (contrary to the stereotype).

**Key design decisions:**
- Use a **diverging colormap** (`coolwarm`, `RdBu`) centered at zero: red for positive, blue for negative, white for no correlation.
- **Mask the upper triangle** — it's a mirror of the lower triangle and adds no information.
- Show **numbers in cells** (`annot=True`) — color alone doesn't convey precision.
- Use `.2f` format — two decimal places is enough for correlations.

### Production Use

Correlation matrices are the first chart data scientists make during EDA. They tell you:
- Which features are **redundant** (highly correlated features carry the same information — you might drop one)
- Which features **predict the target** (high correlation with the outcome variable)
- Which features are **independent** (low correlation — they capture different information)

This directly feeds into feature selection (Module 7) and model building.

> **Common Mistake:** Treating correlation as causation. Study Hours and Exam Score are correlated, but does studying _cause_ higher scores? Maybe. Or maybe motivated students both study more _and_ score higher because of a third factor (interest in the subject). Correlation matrices show _associations_, not _causes_. This distinction matters enormously in data science.

---

# 5.6 Making Charts Interactive with Plotly

---

Matplotlib produces images. Plotly produces _applications_ — charts you can hover over, zoom into, pan, and explore. This section shows you how to build the same charts in Plotly and when interactivity actually helps.

## 5.6.1 Plotly Express — One-Line Charts

Plotly Express (`px`) is the high-level API: one function call, sensible defaults, interactive by default.

```python
import plotly.express as px
import pandas as pd
import numpy as np

# Same monthly revenue data
df = pd.DataFrame({
    'Month': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
    'Revenue': [42, 51, 47, 63, 58, 72, 68, 75, 81, 77, 89, 105],
    'Expenses': [38, 42, 45, 48, 50, 55, 58, 60, 62, 65, 68, 72]
})

# Line chart — one line of code
fig = px.line(df, x='Month', y='Revenue',
              title='Monthly Revenue — 2024',
              markers=True)
fig.update_layout(yaxis_title='Revenue (₹K)', template='plotly_white')
fig.show()
```

That's it. Hover over any point to see the exact value. Zoom into a range. Pan to explore. Download as PNG. All built in.

### Scatter Plot

```python
np.random.seed(42)
n = 200
df_scatter = pd.DataFrame({
    'Ad Spend (₹K)': np.random.uniform(10, 100, n),
    'Sales (₹K)': None,
    'Region': np.random.choice(['North', 'South', 'East', 'West'], n)
})
df_scatter['Sales (₹K)'] = (2.5 * df_scatter['Ad Spend (₹K)']
                             + np.random.normal(0, 20, n) + 50)

fig = px.scatter(df_scatter, x='Ad Spend (₹K)', y='Sales (₹K)',
                 color='Region',             # color by category
                 size='Sales (₹K)',           # bubble size by value
                 hover_data=['Region'],       # extra info on hover
                 title='Ad Spend vs Sales by Region',
                 trendline='ols')             # add ordinary least squares trendline
fig.update_layout(template='plotly_white')
fig.show()
```

`trendline='ols'` adds a regression line per group — something that would take 15 lines in Matplotlib.

### Bar Chart

```python
fig = px.bar(df, x='Month', y=['Revenue', 'Expenses'],
             barmode='group',
             title='Revenue vs Expenses by Month',
             color_discrete_sequence=['#1976D2', '#E53935'])
fig.update_layout(template='plotly_white', yaxis_title='₹ (thousands)')
fig.show()
```

### Histogram

```python
np.random.seed(42)
scores = np.concatenate([np.random.normal(72, 10, 200),
                         np.random.normal(55, 12, 200)])
df_scores = pd.DataFrame({
    'Score': scores,
    'Group': ['Group A'] * 200 + ['Group B'] * 200
})

fig = px.histogram(df_scores, x='Score', color='Group',
                   nbins=30, barmode='overlay', opacity=0.7,
                   title='Score Distribution by Group')
fig.update_layout(template='plotly_white')
fig.show()
```

### Box Plot and Violin Plot

```python
# Box plot
fig = px.box(df_scores, x='Group', y='Score',
             title='Score Distribution — Box Plot',
             color='Group', points='outliers')
fig.show()

# Violin plot
fig = px.violin(df_scores, x='Group', y='Score',
                title='Score Distribution — Violin Plot',
                color='Group', box=True, points='all')
# box=True overlays a mini box plot inside the violin
# points='all' shows every data point alongside the violin
fig.show()
```

---

## 5.6.2 Plotly Graph Objects — Full Control

When Plotly Express isn't flexible enough — multiple trace types, dual y-axes, custom annotations — use Graph Objects:

```python
import plotly.graph_objects as go

months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
revenue =  [42, 51, 47, 63, 58, 72, 68, 75, 81, 77, 89, 105]
expenses = [38, 42, 45, 48, 50, 55, 58, 60, 62, 65, 68, 72]
profit =   [r - e for r, e in zip(revenue, expenses)]

fig = go.Figure()

# Bar chart for profit
fig.add_trace(go.Bar(
    x=months, y=profit,
    name='Profit',
    marker_color=['#4CAF50' if p > 0 else '#E53935' for p in profit],
    text=[f'₹{p}K' for p in profit],
    textposition='outside'
))

# Line chart for revenue (overlaid)
fig.add_trace(go.Scatter(
    x=months, y=revenue,
    name='Revenue',
    mode='lines+markers',
    line=dict(color='#1976D2', width=3),
    marker=dict(size=8),
    yaxis='y2'  # use secondary y-axis
))

fig.update_layout(
    title='Revenue & Profit — 2024',
    yaxis=dict(title='Profit (₹K)'),
    yaxis2=dict(title='Revenue (₹K)', overlaying='y', side='right'),
    template='plotly_white',
    barmode='relative',
    legend=dict(x=0.01, y=0.99)
)

fig.show()
```

**Dual y-axes** — bars on the left axis (profit), line on the right axis (revenue) — a common dashboard pattern. Plotly makes this straightforward with `yaxis='y2'` and `overlaying='y'`.

---

## 5.6.3 Interactivity Features

Plotly charts include these interactive features by default:

| Feature | What it does | When it helps |
|---|---|---|
| **Hover** | Shows exact values when you hover over a point | Always — no more "reading" values off axes |
| **Zoom** | Click and drag to zoom into a region | Scatter plots with many points, time series |
| **Pan** | Shift+drag to move the view | After zooming, to navigate around |
| **Legend toggle** | Click a legend item to show/hide that series | Comparing specific subsets |
| **Download** | Camera icon to save as PNG | Quick exports for presentations |

You can customize hover text:

```python
fig = px.scatter(df_scatter, x='Ad Spend (₹K)', y='Sales (₹K)',
                 color='Region',
                 hover_name='Region',
                 hover_data={'Ad Spend (₹K)': ':.1f',
                             'Sales (₹K)': ':.1f'})
# hover_name makes the region the title of the tooltip
# hover_data with format strings controls how numbers display
```

> **When interactivity doesn't help:** Printed reports, academic papers, slide decks where you control the story. For those, Matplotlib's static output is better — the viewer can't wander off exploring irrelevant corners of the data when you need them focused on one insight.

---

# 5.7 The Chart Selection Framework

---

This is the section that matters more than any syntax. Knowing `ax.bar()` is easy. Knowing _when a bar chart is wrong_ is what separates a data analyst from someone who just knows a library.

## 5.7.1 The Question-First Method

Never start with "I want to make a scatter plot." Start with **"What question am I answering?"**

The question determines the chart:

| Your question starts with... | Chart type | Example |
|---|---|---|
| "How did ___ change over time?" | **Line chart** | Revenue over 12 months |
| "How do these categories compare?" | **Bar chart** | Sales by product category |
| "Is there a relationship between A and B?" | **Scatter plot** | Ad spend vs conversions |
| "What does the distribution look like?" | **Histogram** | Customer age distribution |
| "Are there outliers? What's the spread?" | **Box plot** | Salary distribution by department |
| "What's the shape of the distribution?" | **Violin plot** | Response time by server |
| "What patterns exist in this grid?" | **Heatmap** | Correlation matrix, confusion matrix |
| "How do many variables relate?" | **Pair plot** | EDA on a new dataset |
| "What proportion does each part make up?" | **Pie / stacked bar** | Market share (only 2–5 segments) |

> **Think About It:** Someone asks you, "Can you make a pie chart of monthly revenue?" Before you say yes, think: what question is the pie chart answering? If it's "what proportion of annual revenue did each month contribute," maybe — but a bar chart would be clearer. If it's "how did revenue change over the year," a pie chart is _actively wrong_. The line chart is the answer.

---

## 5.7.2 Decision Flowchart

```mermaid
flowchart TD
    Q["What question are you answering?"]
    Q --> T{"Involves time\nor sequence?"}
    T -- "Yes" --> LINE["Line Chart"]
    T -- "No" --> C{"Comparing\ncategories?"}
    C -- "Yes" --> BC{"How many\ncategories?"}
    BC -- "2-5, proportions matter" --> PIE["Pie / Donut Chart"]
    BC -- "Any number, values matter" --> BAR["Bar Chart"]
    C -- "No" --> R{"Relationship\nbetween 2 variables?"}
    R -- "Yes" --> SCAT["Scatter Plot"]
    R -- "No" --> D{"Distribution\nof one variable?"}
    D -- "Yes" --> DS{"Need exact shape\nor just summary?"}
    DS -- "Shape" --> HIST["Histogram / Violin"]
    DS -- "Summary + outliers" --> BOX["Box Plot"]
    D -- "No" --> M{"Pattern in a\nmatrix/grid?"}
    M -- "Yes" --> HEAT["Heatmap"]
    M -- "No" --> PAIR["Pair Plot\n(explore all at once)"]

    style Q fill:#1565C0,color:#fff
    style LINE fill:#2E7D32,color:#fff
    style BAR fill:#E65100,color:#fff
    style SCAT fill:#6A1B9A,color:#fff
    style HIST fill:#00838F,color:#fff
    style BOX fill:#AD1457,color:#fff
    style HEAT fill:#F57F17,color:#fff
    style PAIR fill:#4527A0,color:#fff
    style PIE fill:#757575,color:#fff
```

This isn't a rigid algorithm — it's a mental shortcut. Some questions legitimately support multiple chart types. But when a beginner reaches for a pie chart to show time-series data, this flowchart catches the error.

---

## 5.7.3 Common Mistakes in Chart Selection

**Mistake 1: Line chart for categories.**
"Revenue by city" — you draw a line connecting Mumbai → Delhi → Bangalore → Chennai. The line implies that there's a continuous progression from Mumbai to Chennai. There isn't. Use a bar chart.

**Mistake 2: Pie chart for too many categories.**
A 12-slice pie chart for monthly revenue. Can you visually distinguish 8% from 9%? No. Use a bar chart.

**Mistake 3: Bar chart for distribution.**
"Show the distribution of customer ages" — you create a bar for each unique age (18, 19, 20, ..., 65). This _technically_ works but misses the point. Ages are continuous; a histogram with bins (18–25, 25–35, ...) reveals the shape. Individual bars make it look categorical.

**Mistake 4: Scatter plot with categorical variables.**
Plotting "department" on x-axis vs "salary" on y-axis as a scatter plot. The x-axis has five labels; the dots stack vertically into columns. A box plot or violin plot is designed for this comparison.

**Mistake 5: 3D charts.**
Almost never necessary. A 3D bar chart adds no information over a 2D one — it just makes bars harder to compare because of perspective distortion. 3D scatter plots are legitimate _only_ in interactive environments (Plotly) where the viewer can rotate them. In static charts, use color or size to encode the third dimension.

---

# 5.8 Dashboard Basics

---

## 5.8.1 What a Dashboard Is (And Isn't)

A **dashboard** is a collection of charts on a single page that together answer a _set of related questions_ about one topic. "How is the business doing?" is answered by revenue trend + expenses breakdown + profit margin + customer growth — not by any single chart.

A dashboard is **not** every chart you've ever made thrown onto one page. A bad dashboard has 15 charts that don't relate to each other, making the viewer work harder, not easier. A good dashboard has 4–6 charts that tell a coherent story, with consistent colors, aligned axes, and a clear visual hierarchy.

### Principles of Good Dashboards

1. **One topic, one dashboard.** Sales performance dashboard. Customer behavior dashboard. Not "everything" dashboard.
2. **Most important metric at the top or top-left.** Eyes start there. Put the headline number (total revenue, key KPI) where it's seen first.
3. **Consistent color coding.** If "Revenue" is blue in one chart, it must be blue in every chart on that page.
4. **Aligned time axes.** If one chart shows Jan–Dec, every time-based chart on the same dashboard should show Jan–Dec. Misaligned time ranges confuse the viewer.
5. **White space is not wasted space.** Cramming charts together makes the dashboard feel overwhelming. Give each chart breathing room.

---

## 5.8.2 Building a Multi-Chart Dashboard in Matplotlib

```python
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ---- Data ----
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
revenue = [42, 51, 47, 63, 58, 72, 68, 75, 81, 77, 89, 105]
expenses = [38, 42, 45, 48, 50, 55, 58, 60, 62, 65, 68, 72]
profit = [r - e for r, e in zip(revenue, expenses)]
channels = ['Organic', 'Paid', 'Referral', 'Direct']
channel_rev = [45, 30, 15, 10]
products = ['Electronics', 'Clothing', 'Books', 'Home', 'Sports']
product_rev = [458, 312, 189, 267, 143]

# ---- Layout using GridSpec ----
fig = plt.figure(figsize=(18, 12))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)
# 2 rows, 3 columns — gives us 6 slots for charts

BLUE = '#1976D2'
RED = '#E53935'
GREEN = '#43A047'

# --- Top-left: Revenue & Expenses (spans 2 columns) ---
ax1 = fig.add_subplot(gs[0, :2])  # row 0, columns 0-1
ax1.plot(months, revenue, marker='o', color=BLUE, linewidth=2, label='Revenue')
ax1.plot(months, expenses, marker='s', color=RED, linewidth=2, label='Expenses')
ax1.fill_between(months, expenses, revenue, alpha=0.1, color=GREEN)
ax1.set_title('Revenue vs Expenses (₹K)', fontsize=14, fontweight='bold')
ax1.legend(frameon=False, fontsize=10)
ax1.grid(True, alpha=0.15)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# --- Top-right: Channel distribution (pie, since only 4 categories) ---
ax2 = fig.add_subplot(gs[0, 2])
colors_channel = [BLUE, RED, GREEN, '#FF9800']
ax2.pie(channel_rev, labels=channels, autopct='%1.0f%%',
        colors=colors_channel, startangle=90,
        wedgeprops=dict(edgecolor='white', linewidth=2))
ax2.set_title('Traffic Sources', fontsize=14, fontweight='bold')

# --- Bottom-left: Monthly profit bars ---
ax3 = fig.add_subplot(gs[1, 0])
profit_colors = [GREEN if p > 0 else RED for p in profit]
ax3.bar(months, profit, color=profit_colors, edgecolor='white')
ax3.axhline(y=0, color='gray', linewidth=0.8)
ax3.set_title('Monthly Profit (₹K)', fontsize=14, fontweight='bold')
ax3.tick_params(axis='x', rotation=45)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

# --- Bottom-center: Product revenue (horizontal bar) ---
ax4 = fig.add_subplot(gs[1, 1])
sorted_idx = np.argsort(product_rev)
ax4.barh([products[i] for i in sorted_idx],
         [product_rev[i] for i in sorted_idx],
         color=BLUE, edgecolor='white')
for i, val in enumerate([product_rev[j] for j in sorted_idx]):
    ax4.text(val + 5, i, f'₹{val}K', va='center', fontsize=10)
ax4.set_title('Revenue by Product (₹K)', fontsize=14, fontweight='bold')
ax4.set_xlim(0, max(product_rev) + 60)
ax4.spines['top'].set_visible(False)
ax4.spines['right'].set_visible(False)

# --- Bottom-right: KPI summary (text-based) ---
ax5 = fig.add_subplot(gs[1, 2])
ax5.axis('off')  # no axes — just text

total_rev = sum(revenue)
total_profit = sum(profit)
avg_margin = np.mean([p/r*100 for p, r in zip(profit, revenue)])
best_month = months[np.argmax(revenue)]

kpis = [
    ('Total Revenue', f'₹{total_rev}K', BLUE),
    ('Total Profit', f'₹{total_profit}K', GREEN),
    ('Avg Margin', f'{avg_margin:.1f}%', '#FF9800'),
    ('Best Month', best_month, '#AB47BC')
]

for i, (label, value, color) in enumerate(kpis):
    y_pos = 0.85 - i * 0.22
    ax5.text(0.5, y_pos, value, fontsize=24, fontweight='bold',
             color=color, ha='center', va='center', transform=ax5.transAxes)
    ax5.text(0.5, y_pos - 0.08, label, fontsize=11, color='gray',
             ha='center', va='center', transform=ax5.transAxes)

ax5.set_title('Key Metrics', fontsize=14, fontweight='bold')

fig.suptitle('Business Performance Dashboard — 2024',
             fontsize=20, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()
```

**`GridSpec`** gives you precise control over the layout — `gs[0, :2]` means "first row, spanning columns 0 and 1" — letting you create unequal-sized charts. The KPI panel (bottom-right) uses `axis('off')` to create a text-only summary card, a common dashboard pattern.

---

## 5.8.3 Building an Interactive Dashboard with Plotly

```python
from plotly.subplots import make_subplots
import plotly.graph_objects as go

months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
revenue =  [42, 51, 47, 63, 58, 72, 68, 75, 81, 77, 89, 105]
expenses = [38, 42, 45, 48, 50, 55, 58, 60, 62, 65, 68, 72]
profit =   [r - e for r, e in zip(revenue, expenses)]
products = ['Electronics', 'Clothing', 'Books', 'Home', 'Sports']
product_rev = [458, 312, 189, 267, 143]

fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Revenue & Expenses', 'Product Revenue',
                    'Monthly Profit', 'Profit Trend'),
    vertical_spacing=0.12,
    horizontal_spacing=0.1
)

# Top-left: Revenue & Expenses lines
fig.add_trace(go.Scatter(x=months, y=revenue, name='Revenue',
                         line=dict(color='#1976D2', width=3),
                         mode='lines+markers'), row=1, col=1)
fig.add_trace(go.Scatter(x=months, y=expenses, name='Expenses',
                         line=dict(color='#E53935', width=3),
                         mode='lines+markers'), row=1, col=1)

# Top-right: Product revenue horizontal bar
fig.add_trace(go.Bar(y=products, x=product_rev, name='Products',
                     orientation='h', marker_color='#1976D2',
                     text=[f'₹{v}K' for v in product_rev],
                     textposition='outside'), row=1, col=2)

# Bottom-left: Profit bar chart
fig.add_trace(go.Bar(x=months, y=profit, name='Profit',
                     marker_color=['#4CAF50' if p > 0 else '#E53935' for p in profit],
                     text=[f'₹{p}K' for p in profit],
                     textposition='outside'), row=2, col=1)

# Bottom-right: Cumulative profit line
cum_profit = [sum(profit[:i+1]) for i in range(len(profit))]
fig.add_trace(go.Scatter(x=months, y=cum_profit, name='Cumulative Profit',
                         fill='tozeroy', line=dict(color='#43A047', width=2),
                         fillcolor='rgba(67, 160, 71, 0.2)'), row=2, col=2)

fig.update_layout(
    title_text='Interactive Business Dashboard — 2024',
    title_font_size=20,
    template='plotly_white',
    height=700,
    showlegend=True
)
fig.show()
```

Every chart in this dashboard is interactive — hover, zoom, pan. The viewer can explore the data at their own pace. For shared dashboards (sent as HTML files or hosted on a server), Plotly is the standard choice.

> **Forward link (Module 6 – EDA):** Dashboards aren't just for final presentations. During EDA, a quick dashboard with distribution charts, scatter plots, and a correlation heatmap gives you a comprehensive first look at a new dataset — all on one screen. The dashboard-building skills here directly power your EDA workflow.

---

# 5.9 Storytelling with Data

---

## 5.9.1 Why Storytelling Matters

You've built the charts. They're beautiful. They're interactive. And your stakeholder glances at them for three seconds and says, "So what?"

Charts don't speak for themselves. A chart says "this line went up." A _story_ says "we launched the new pricing model in March and revenue increased 34% over the next quarter — here's the trend, here's how it compares to the previous year, and here's why I believe the pricing change caused it."

The difference between a data analyst and a data _scientist_ is often this: the analyst shows charts, the scientist tells stories with data. The charts are evidence, not the conclusion.

---

## 5.9.2 The Three-Act Structure of a Data Story

Every good data presentation follows a structure:

**Act 1: Context.** What's the situation? What question were we investigating? Why does it matter?

> "The marketing team spent ₹15L on paid campaigns last quarter. The question: did it work?"

**Act 2: Evidence.** The charts, the analysis, the numbers. This is where your visualizations live. But even here, _order_ matters — lead with the most important finding, support it with details.

> "Here's the scatter plot: ad spend vs conversions. There's a clear positive relationship — except for these three campaigns [highlighted in red] that spent heavily and got almost nothing."

**Act 3: Insight and recommendation.** What does this mean? What should we _do_?

> "The three underperforming campaigns all targeted the same demographic with the same creative. My recommendation: reallocate that budget to channels that are working and A/B test new creative for that segment."

Without Act 3, you're just showing pictures. Without Act 1, the pictures have no context. Without Act 2, you're just making claims. All three are necessary.

---

## 5.9.3 Design Principles That Make Data Clear

### 1. Maximize the Data-Ink Ratio

This principle comes from Edward Tufte: every drop of ink on the chart should represent data. Gridlines, borders, backgrounds, decorative elements — they're "non-data ink." Minimize them.

- Remove top and right spines (we've been doing this)
- Use light, dashed gridlines (not heavy solid ones)
- Remove chart backgrounds (white or transparent)
- Don't add a box around the legend

### 2. Use Color with Purpose

Color should encode information, not decorate. Use **one color** for a single-series chart. Use **different colors** only when you're comparing groups. Use **color intensity** (light to dark) for sequential data. Use **contrasting colors** (red/blue) for diverging data.

Bad: a bar chart where each bar is a different color of the rainbow for no reason.
Good: a bar chart where all bars are blue except the one you're highlighting, which is red.

### 3. Label Directly

When possible, label data points directly instead of using a legend. The viewer doesn't have to look away from the data to decode what a color means.

```python
# Instead of a legend:
ax.plot(months, revenue, color='#1976D2')
ax.text(11, revenue[-1] + 2, 'Revenue', color='#1976D2', fontweight='bold')

ax.plot(months, expenses, color='#E53935')
ax.text(11, expenses[-1] + 2, 'Expenses', color='#E53935', fontweight='bold')
```

### 4. Highlight What Matters

If the story is "Q4 revenue broke the record," make Q4 visually prominent:

```python
colors = ['#90CAF9'] * 11 + ['#1565C0']  # Q4 is darker blue
ax.bar(months, revenue, color=colors)
ax.annotate('Record: ₹105K', xy=(11, 105), xytext=(8, 110),
            arrowprops=dict(arrowstyle='->', color='#333'),
            fontsize=12, fontweight='bold', color='#1565C0')
```

The darker bar and annotation _tell the viewer where to look_. Without them, the chart says "here are 12 bars." With them, it says "this bar is the story."

---

## 5.9.4 Common Visualization Lies (And How to Avoid Them)

Charts can mislead — sometimes intentionally, often accidentally. These are the most common traps:

### 1. Truncated Y-Axis

A bar chart where the y-axis starts at 95 instead of 0. A difference between 97 and 99 looks like a 10x gap. Starting at 0 shows it for what it is: a 2% difference.

```
  Misleading:                 Honest:
  y starts at 95              y starts at 0

  99 ██████████████            99 ███████████████████████████
  97 ████████                  97 ██████████████████████████
     ↑                            ↑
     Looks like 2x difference     Looks like 2% difference (which it is)
```

**Rule:** For bar charts, _always_ start the y-axis at 0. For line charts, truncation is sometimes acceptable (the viewer expects to see trends, not absolute magnitudes), but label it clearly.

### 2. Cherry-Picked Time Range

Showing revenue from March to August (upward trend) but not the January-to-March decline. The data isn't wrong, but the story is incomplete.

**Rule:** Always show enough context. If there's a seasonal pattern, show a full year. If you're showing growth, show the full period including any dips.

### 3. Dual Axes That Imply Correlation

Two unrelated lines on dual y-axes that happen to move in the same direction. "Ice cream sales and drowning deaths both increase in summer" — but one doesn't cause the other (temperature drives both).

**Rule:** Dual y-axes are fine for genuinely related metrics (revenue and expenses, temperature and energy consumption). Never use them to imply a relationship between unrelated variables.

### 4. 3D Charts That Distort Proportions

3D pie charts make slices at the front appear larger due to perspective. 3D bar charts make bars at the back look smaller. These effects distort the data without adding information.

**Rule:** Use 2D charts. Always. The only exception is an interactive 3D scatter plot in Plotly where the viewer can rotate it.

### 5. Misleading Color Scales

A heatmap where the color scale isn't centered properly. If values range from −10 to +50 and the colormap center is at 0, negative values get a tiny portion of the color range and look insignificant even when they're meaningful.

**Rule:** For diverging data, center the colormap at the meaningful middle point (usually 0). Use `center=0` in Seaborn's heatmap or `zmid=0` in Plotly.

> **Think About It:** You're preparing a chart for a quarterly review. Revenue grew from ₹42L to ₹51L (21.4% growth). If you start the y-axis at ₹40L, the bar looks impressively taller. If you start at 0, it looks like a modest increase. Which do you show? The honest answer is: start at 0 _and_ annotate the percentage growth. Let the data speak honestly and add the context that makes it meaningful.

---

# 5.10 Practice & Projects

---

## Tiny Practice — Chart Selection

For each scenario, identify the best chart type _before_ thinking about code:

1. You have daily stock prices for 6 months. You want to show the trend.
2. You have customer satisfaction scores (1–5) broken down by 4 age groups. You want to compare distributions.
3. You have a 10×10 correlation matrix. You want to identify strong relationships.
4. You have the percentage of revenue from 5 product lines. You want to show composition.
5. You have advertising spend (₹) and conversion rate (%) for 200 campaigns. You want to check if more spending leads to more conversions.

> **Answers:** 1. Line chart. 2. Box plot or violin plot. 3. Heatmap (with `annot=True`). 4. Stacked bar or pie chart (pie only because it's 5 categories). 5. Scatter plot.

## Mini Project — EDA Visualization Dashboard

Pick any publicly available dataset (the Iris dataset, the Titanic dataset, or any CSV you've used in Pandas practice). Create a dashboard with:
- At least one histogram or violin plot (distribution)
- At least one scatter plot (relationship)
- A correlation heatmap
- One bar chart summarizing a categorical breakdown
- Proper titles, labels, and a color scheme that's consistent across all charts

## Portfolio Project — Sales Analytics Dashboard

Using a retail sales dataset (e.g., the Superstore dataset available on Kaggle):
1. Create a Matplotlib dashboard with 6+ charts covering: revenue trends, product category comparison, regional performance, profit margins, and customer segments.
2. Recreate the dashboard in Plotly with interactivity.
3. Write a 5-paragraph narrative interpreting the dashboard — the "data story."

## Industry-Style Project — A/B Test Visualization Report

Simulate or find an A/B test dataset. Create a visualization report that includes:
- Distribution of the outcome metric for control vs treatment (overlapping histograms or violin plots)
- Time series of the metric over the test duration (line chart)
- Confidence interval visualization
- A summary chart highlighting the key finding

This mimics what product analysts at technology companies do daily — communicate test results to product managers who make launch decisions based on these charts.

---

# 5.11 Interview Questions

---

## Beginner

**Q: When would you use a scatter plot vs a line chart?**
> A scatter plot shows the relationship between two variables — each point is an independent observation plotted by its x and y values. A line chart shows how one variable changes over an ordered axis (usually time). Use a scatter plot for "is A related to B?" Use a line chart for "how did A change from January to December?" The line implies continuity; the scatter doesn't.

**Q: What's wrong with this chart? (Shows a pie chart with 12 monthly slices)**
> Too many slices. Pie charts work for 2–5 categories at most, because humans are bad at comparing angles. For 12 months, a bar chart or line chart would be far more readable. Additionally, if the question is about trends over time, a pie chart is fundamentally the wrong chart type — it shows composition at a point in time, not change over time.

**Q: Why should bar charts start at zero?**
> Because bar length encodes value. If the y-axis starts at 95, a bar at 97 and a bar at 99 look drastically different in length, even though the actual difference is tiny. Starting at 0 ensures the visual proportion matches the data proportion. Line charts have more flexibility here because viewers read the _slope_ of the line, not the absolute position.

## Intermediate

**Q: What are the pros and cons of Matplotlib vs Plotly?**
> Matplotlib: full control over every visual element, mature ecosystem, outputs static images (PNG, PDF) perfect for papers and reports. Downside: verbose code for simple charts, no built-in interactivity. Plotly: interactive by default (hover, zoom, pan), great for dashboards and exploration, outputs HTML widgets. Downside: less fine-grained control over pixel-level details, heavier (JavaScript-based), and static exports aren't as polished. In practice, use Matplotlib for publication and Plotly for exploration and sharing.

**Q: Explain the difference between a histogram and a bar chart.**
> A histogram shows the distribution of a _continuous_ variable by dividing the range into bins and counting observations in each bin. Bars touch each other because the bins are adjacent intervals on a continuous scale. A bar chart compares _categorical_ data — each bar is a distinct, unrelated category. Bars have gaps between them. The distinction matters: using a bar chart for continuous data hides the distribution shape, and using a histogram for categorical data doesn't make sense (there's no continuous axis to bin).

**Q: How do you handle a scatter plot with 100,000 points where most overlap?**
> Several techniques: (1) Reduce opacity (`alpha=0.1`) so dense areas appear darker. (2) Use hexbin plots (`ax.hexbin()`) which bin the 2D space into hexagons and color by count. (3) Use 2D histograms (`ax.hist2d()`) for the same effect with square bins. (4) Sample a random subset for the plot (10,000 points often shows the same pattern). (5) In Plotly, use `scattergl` trace type which uses WebGL for GPU-accelerated rendering. The goal is to see _density_, not individual points.

## Senior

**Q: How would you design a real-time dashboard for monitoring a production ML model?**
> Key metrics to visualize: (1) prediction distribution over time (histogram/violin rolling daily — catches data drift), (2) model latency (line chart with percentiles — p50, p95, p99), (3) error rate (line chart with alerting threshold line), (4) feature distribution drift (heatmap of KS-test p-values per feature over time), (5) business metrics downstream (conversion rate, revenue impact). The dashboard should auto-refresh, have configurable time windows, and highlight anomalies automatically. Plotly Dash or Grafana are common tools. The key design principle: the person on-call at 3 AM should understand the dashboard in 10 seconds and know if something needs attention.

**Q: What principles would you follow when creating visualizations for a non-technical audience?**
> (1) One chart, one message — don't overload. (2) Use chart types they already know (bar, line, pie) — not violin plots or heatmaps. (3) Annotate the key finding directly on the chart — don't make them figure it out. (4) Use real language in titles: "Revenue grew 23% in Q4" not "Q4 Revenue (₹L)." (5) Remove all unnecessary complexity: no gridlines, no dual axes, no jargon in labels. (6) Choose colors with clear semantic meaning: green for good, red for bad, gray for context. (7) Always include context: a number alone means nothing — compare it to a target, a previous period, or a benchmark. The goal is zero interpretation effort.

---

# Key Takeaways

1. **Visualize before you model.** Anscombe's Quartet proves that summary statistics can lie. A chart reveals what numbers hide — outliers, clusters, non-linear patterns, bimodal distributions.

2. **The chart type is the most important decision.** Line for time trends. Bar for category comparisons. Scatter for relationships. Histogram for distributions. Box/violin for spread and outliers. Heatmap for matrices. Start with the _question_, not the chart.

3. **Matplotlib** is your precision tool — full control, static output, publication quality. Learn the Figure-Axes model (`fig, ax = plt.subplots()`) and use the object-oriented API.

4. **Plotly** is your interactive tool — hover, zoom, explore. Use Plotly Express for quick exploration and Graph Objects for full control. Best for dashboards and shared analysis.

5. **Seaborn** is your statistical shortcut — pair plots, heatmaps, and violin plots in one line. It wraps Matplotlib; use it where it saves effort.

6. **Design matters.** Remove clutter (non-data ink). Use color purposefully. Label directly. Highlight what matters. Start bar chart y-axes at zero.

7. **Storytelling completes the loop.** Charts are evidence, not conclusions. Every data presentation needs context (why?), evidence (charts), and insight (so what?).

8. **Charts can lie.** Truncated axes, cherry-picked time ranges, misleading dual axes, 3D distortion — learn to spot these in others' charts and avoid them in your own.

9. **Correlation matrices** are the first chart in any EDA — they show which features relate to each other and which predict the target. Always pair them with scatter plots to catch non-linear relationships.

10. **Dashboards tell a story through layout.** 4–6 related charts, consistent colors, aligned time axes, most important metric at the top. A dashboard answers a set of related questions about one topic.

---

## Concept Map — How It All Connects

```
  Module 3 (Pandas)                    Module 4 (SQL)
  ───────────────                      ──────────────
  DataFrames, .describe(),             Query results, aggregations,
  groupby, data cleaning               window functions
          │                                    │
          └───────────── data ────────────────┘
                          │
                    Module 5 (Visualization)
                    ────────────────────────
                    Matplotlib → static charts (publication)
                    Plotly → interactive charts (exploration)
                    Seaborn → statistical charts (convenience)
                          │
                    Chart selection judgment:
                    question → chart type → library → design
                          │
                    Storytelling: context → evidence → insight
                          │
                          ▼
                    Module 6: Exploratory Data Analysis
                    (visualization + statistics + judgment
                     combined into a structured workflow)
```

---

## What's Coming Next

**Module 6: Exploratory Data Analysis (EDA)** — You now have all the individual tools: statistics to quantify data, Pandas to manipulate it, SQL to query it, and visualization to see it. EDA is where you combine everything into a _workflow_ — a systematic process for understanding a new dataset. You'll go from "I just got this CSV" to "I understand every feature, I know what's missing, I see the patterns, and I know what to investigate further." EDA is the bridge between data preparation and modeling — and it's where data scientists spend more time than anywhere else.

---

### Carry forward to next module

New terms defined in this chapter: Anscombe's Quartet (four datasets with identical summary statistics but completely different visual patterns — demonstrates why visualization before modeling is essential), Figure (the entire Matplotlib image — the canvas that contains one or more Axes), Axes (a single chart within a Matplotlib Figure — has its own x-axis, y-axis, title, data, and legend — confusingly named, not the plural of "axis"), pyplot (Matplotlib's procedural shortcut interface — `plt.plot()` — convenient but less explicit than the object-oriented API), Object-oriented API (Matplotlib's explicit interface using `fig, ax = plt.subplots()` — preferred for multi-chart layouts and production code), figsize (the dimensions of a Matplotlib Figure in inches — `figsize=(width, height)`), subplot (one chart within a multi-chart Figure layout — created with `plt.subplots(nrows, ncols)` or `GridSpec`), GridSpec (Matplotlib's flexible grid system for creating complex subplot layouts with unequal-sized charts), Line chart (shows trends over a continuous/ordered axis — implies continuity between points — best for time series), Scatter plot (shows relationship between two continuous variables — each point is one observation — reveals correlation, clusters, and outliers), Bar chart (compares discrete categories by bar length — horizontal bars for long category names — always sort unless a natural order exists), Histogram (shows distribution of a continuous variable by dividing the range into bins — bars touch because bins are contiguous intervals), Bin (a range of values in a histogram — bin count controls resolution: too few hides shape, too many shows noise), Pie chart (shows parts of a whole using slice angles — effective only for 2–5 categories with labels — almost always worse than a bar chart), Box plot (visualizes the five-number summary: min, Q1, median, Q3, max — whiskers extend to 1.5×IQR — points beyond are outliers), Violin plot (combines box plot information with a kernel density estimate showing the full shape of the distribution — reveals bimodality that box plots hide), Kernel density estimate / KDE (a smoothed histogram — estimates the probability density function from discrete data — used in violin plots and Seaborn distribution charts), Heatmap (a grid of colored cells where color intensity encodes value — used for correlation matrices, confusion matrices, and time × category data), Pair plot (a grid of scatter plots for every pair of numeric variables plus distribution plots on the diagonal — a standard EDA first step), Correlation matrix (a symmetric table where each cell shows the Pearson correlation coefficient between two variables — visualized as a heatmap), Colormap / cmap (a mapping from data values to colors — sequential: viridis, plasma — diverging: coolwarm, RdBu — categorical: Set1, tab10), Data-ink ratio (Tufte's principle: maximize the proportion of ink representing data vs decoration — remove unnecessary gridlines, borders, and backgrounds), Plotly Express / px (Plotly's high-level API for creating interactive charts with one function call and sensible defaults), Plotly Graph Objects / go (Plotly's low-level API for full control over traces, layout, annotations, and multi-axis charts), Dual y-axes (two y-axes on the same chart — left and right — used to overlay related metrics with different scales), Dashboard (a collection of related charts on one page answering a set of questions about one topic — 4–6 charts with consistent design), Storytelling with data (the practice of combining context, evidence (charts), and insight into a narrative that drives decisions — charts are evidence, not conclusions), Truncated y-axis (a y-axis that doesn't start at 0 — exaggerates small differences in bar charts — acceptable with caution in line charts), Bubble chart (a scatter plot where dot size encodes a third variable — effectively four dimensions: x, y, size, and optionally color), Small multiples (a set of small charts with the same axes showing different subsets of data — alternative to many overlapping lines on one chart), Annotation (text and arrow added to a chart pointing to a specific data point — transforms a descriptive chart into an explanatory one).
Notation established: `import matplotlib.pyplot as plt` with alias `plt`, `import plotly.express as px` and `import plotly.graph_objects as go` for Plotly, `import seaborn as sns` for Seaborn, `fig, ax = plt.subplots()` for single chart creation, `fig, axes = plt.subplots(nrows, ncols)` for multi-chart grids, `ax.plot()` / `ax.bar()` / `ax.scatter()` / `ax.hist()` / `ax.boxplot()` for Matplotlib chart types, `sns.heatmap()` / `sns.pairplot()` / `sns.violinplot()` for Seaborn statistical charts, `px.line()` / `px.scatter()` / `px.bar()` / `px.histogram()` / `px.box()` / `px.violin()` for Plotly Express charts, `fig.savefig('name.png', dpi=150, bbox_inches='tight')` for saving Matplotlib figures, `df.corr()` for computing a correlation matrix from a Pandas DataFrame.
