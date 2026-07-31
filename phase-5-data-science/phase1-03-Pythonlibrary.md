---
title: "Python for Data Science — NumPy, Pandas & Data Cleaning"
phase: "Phase 1: Data Science Foundations — Module 3 of 10"
prerequisites: "Data Literacy (Module 1), Mathematics for Data Science (Module 2: Linear Algebra, Statistics, Probability)"
estimated_read_time: "75–90 min"
learning_objectives:
  - "Create, reshape, index, and slice NumPy arrays — and explain why they're faster than Python lists"
  - "Use broadcasting to perform operations between arrays of different shapes without writing loops"
  - "Load, filter, group, merge, and reshape data with Pandas DataFrames confidently"
  - "Detect and handle missing values, duplicates, and outliers in a real dataset"
  - "Apply encoding, scaling, and normalization to prepare raw data for ML models"
---

# Module 3 — Python for Data Science

---

You now have the math: vectors and matrices from Linear Algebra, mean and variance from Statistics, distributions from Probability. You can work through a problem on paper.

But nobody does data science on paper.

A real dataset has 100,000 rows and 50 columns. You need to:
- Load it from a CSV file
- Find and fix missing values in 12 different columns
- Compute the correlation matrix across all 50 features
- Merge it with another dataset from a different source
- Scale every numeric column to the same range
- Do all of this in seconds, not weeks

This chapter introduces the three tools that make that possible: **NumPy** (fast numerical arrays), **Pandas** (data manipulation), and **Data Cleaning** techniques (turning messy raw data into something a model can actually use).

This is a *code-heavy* chapter. That's intentional — these are tools, and tools are learned by using them.

---

# 3.1 NumPy

---

## 3.1.1 Arrays

### Arrays

#### Why NumPy Exists

Try this in plain Python:

```python
# Add two lists of 1 million numbers, element by element
a = list(range(1_000_000))
b = list(range(1_000_000))

result = []
for i in range(len(a)):
    result.append(a[i] + b[i])
```

This loop takes about 150–200 milliseconds. Now try NumPy:

```python
import numpy as np

a = np.arange(1_000_000)
b = np.arange(1_000_000)

result = a + b    # No loop. One line.
```

This takes about **2–3 milliseconds**. That's 50–100× faster.

**Why?** Two reasons:

1. **Contiguous memory:** Python lists store pointers to objects scattered across memory. NumPy arrays store raw numbers packed tightly together.

2. **Vectorized C code:** When you write `a + b`, NumPy calls a pre-compiled C function that processes all additions at the hardware level.

```
  Python list (scattered)          NumPy array (contiguous)
  
  ┌───┐   ┌───────┐               ┌───┬───┬───┬───┬───┬───┐
  │ * ├──→│  42   │               │ 42│ 17│  3│ 99│ 55│ 28│
  ├───┤   └───────┘               └───┴───┴───┴───┴───┴───┘
  │ * ├──→│  17   │ (somewhere)    ↑ all packed together in memory
  ├───┤   └───────┘                 → CPU reads them in one fast sweep
  │ * ├──→│   3   │ (elsewhere)
  └───┘   └───────┘
  ↑ pointers to scattered objects
    → CPU chases pointers, slow
```

> **Where this shows up:** Every ML library — scikit-learn, TensorFlow, PyTorch — is built on top of NumPy arrays.

#### Creating Arrays

```python
import numpy as np

# 1D array (a vector)
v = np.array([10, 20, 30, 40])
print(v)          # [10 20 30 40]
print(type(v))    # <class 'numpy.ndarray'>

# 2D array (a matrix)
m = np.array([[1, 2, 3],
              [4, 5, 6]])
print(m)
# [[1 2 3]
#  [4 5 6]]
```

> **Callback:** In Section 2.1, you learned that a vector is a list of numbers and a matrix is a grid. `np.array([10, 20, 30])` is a vector. `np.array([[1,2],[3,4]])` is a matrix. Same concepts, now in code.

**Built-in Generators:**

```python
np.zeros((3, 4))        # 3×4 matrix of all zeros
np.ones((2, 3))         # 2×3 matrix of all ones
np.full((2, 2), 7)      # 2×2 matrix filled with 7
np.eye(3)               # 3×3 identity matrix (1s on diagonal)
np.arange(0, 10, 2)     # [0, 2, 4, 6, 8] — like range(), but returns an array
np.linspace(0, 1, 5)    # [0.0, 0.25, 0.5, 0.75, 1.0] — 5 evenly spaced points
```

| Function | Purpose |
|----------|---------|
| `np.zeros` | Initialize weights, create empty result arrays |
| `np.ones` | Bias terms, masking |
| `np.eye` | Identity matrix for linear algebra |
| `np.arange` | Integer sequences (like Python's `range`) |
| `np.linspace` | Evenly spaced floats (great for plotting x-axes) |

---

### Dimensions

**Dimensions** = the number of axes an array has. Also called `ndim`.

```python
a = np.array([1, 2, 3])         # 1D — a vector
print(a.ndim)                    # 1

b = np.array([[1, 2], [3, 4]])   # 2D — a matrix
print(b.ndim)                    # 2

c = np.zeros((2, 3, 4))          # 3D — a "block" of matrices
print(c.ndim)                    # 3
```

```
  1D: ndim=1             2D: ndim=2             3D: ndim=3

  [1, 2, 3, 4, 5]       [[1, 2, 3],            [[[block 0     ],
                          [4, 5, 6]]              [             ]],
  just a row              rows × columns         [[block 1     ],
                                                   [             ]]]
                                                blocks × rows × cols
```

---

### Shape

**Shape** is the single most important attribute of a NumPy array. It tells you the size along each axis — and getting it wrong is the #1 source of bugs in data science code.

```python
a = np.array([1, 2, 3, 4, 5])
print(a.shape)      # (5,)     — 1D array with 5 elements

b = np.array([[1, 2, 3],
              [4, 5, 6]])
print(b.shape)      # (2, 3)   — 2 rows, 3 columns

c = np.zeros((2, 3, 4))
print(c.shape)      # (2, 3, 4)
```

> **Common Mistake:** Confusing `(5,)` (1D array with 5 elements) with `(5, 1)` (2D column vector) and `(1, 5)` (2D row vector). They look similar when printed but behave differently in matrix multiplication. When your matrix multiply fails with a shape error, check this first.

---

### Reshape

**Reshape** rearranges the same data into a new shape without changing the values.

```python
a = np.arange(12)        # [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
print(a.shape)            # (12,)

b = a.reshape(3, 4)       # 3 rows, 4 columns
print(b)
# [[ 0  1  2  3]
#  [ 4  5  6  7]
#  [ 8  9 10 11]]

c = a.reshape(2, 2, 3)    # 2 blocks of 2×3
print(c.shape)             # (2, 2, 3)
```

**The golden rule:** total number of elements must stay the same. 12 elements → valid reshapes include (3,4), (4,3), (2,6), (6,2), (2,2,3), (12,). Trying (3,5) = 15 slots → **error**.

**The `-1` shortcut:** Let NumPy figure out one dimension for you:

```python
a = np.arange(12)
print(a.reshape(3, -1))     # (3, 4)  — "3 rows, figure out columns"
print(a.reshape(-1, 6))     # (2, 6)  — "figure out rows, 6 columns"
print(a.reshape(-1, 1))     # (12, 1) — column vector
```

---

## 3.1.2 Indexing & Selection

### Indexing

#### 1D Indexing (Just Like Python Lists)

```python
a = np.array([10, 20, 30, 40, 50])

print(a[0])       # 10   — first element (zero-indexed)
print(a[-1])      # 50   — last element
```

#### 2D Indexing — Row, Column

```python
m = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

print(m[0, 0])      # 1     — row 0, column 0
print(m[1, 2])      # 6     — row 1, column 2
print(m[2])          # [7 8 9] — entire row 2
print(m[:, 1])       # [2 5 8] — entire column 1 (all rows, column 1)
```

```
  m = [[1, 2, 3],        m[:, 1] = column 1
       [4, 5, 6],
       [7, 8, 9]]               [2]
                                 [5]
       ↑                        [8]
  m[1, 2] = 6
```

#### Boolean Indexing — Filtering With Conditions

This is one of NumPy's most powerful features:

```python
scores = np.array([45, 78, 92, 33, 67, 88, 51])

# Create a boolean mask
mask = scores >= 60
print(mask)          # [False  True  True False  True  True False]

# Use the mask to filter
print(scores[mask])  # [78 92 67 88] — only values ≥ 60

# Or in one line:
print(scores[scores >= 60])   # [78 92 67 88]
```

> **Where this shows up:** Boolean indexing is how you filter datasets in practice — select all rows where a condition is true. Pandas inherits this directly from NumPy.

#### Fancy Indexing — Picking Specific Positions

```python
a = np.array([10, 20, 30, 40, 50])

indices = [0, 2, 4]
print(a[indices])    # [10 30 50] — pick elements at positions 0, 2, 4
```

---

### Slicing

```python
a = np.array([10, 20, 30, 40, 50])

print(a[1:4])     # [20, 30, 40]  — from index 1 to 3 (4 excluded)
print(a[::2])     # [10, 30, 50]  — every 2nd element
print(a[::-1])    # [50, 40, 30, 20, 10] — reversed

# 2D slicing
m = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

print(m[0:2, 1:3])   # [[2 3], [5 6]] — submatrix: rows 0–1, columns 1–2
```

---

## 3.1.3 Operations

### Broadcasting

#### The Problem

You want to add 10 to every element of an array:

```python
a = np.array([1, 2, 3])
print(a + 10)        # [11 12 13] — NumPy "broadcasts" 10 to match a's shape
```

#### How Broadcasting Works

When two arrays have different shapes, NumPy tries to **stretch** the smaller one to match:

**Rule 1:** If arrays have different numbers of dimensions, pad the smaller shape with 1s on the left.  
**Rule 2:** If shapes differ in a dimension, the one with size 1 is stretched to match the other.  
**Rule 3:** If shapes differ in a dimension and neither is 1 → **error**.

**Visual Examples:**

```python
col = np.array([[1],
                [2],
                [3]])        # shape (3, 1)

row = np.array([10, 20, 30]) # shape (3,) → treated as (1, 3)

result = col + row
print(result)
# [[11 21 31]
#  [12 22 32]
#  [13 23 33]]
```

```
  col (3×1)      row (1×3)        result (3×3)

  ┌───┐          ┌──────────┐     ┌──────────┐
  │ 1 │    +     │10  20  30│  =  │11  21  31│
  │ 2 │          └──────────┘     │12  22  32│
  │ 3 │          (stretched       │13  23  33│
  └───┘           down)           └──────────┘
  (stretched right)
```

> **Where this shows up:** When you standardize a dataset — `(X - X.mean(axis=0)) / X.std(axis=0)` — the means and stds are 1D arrays (one value per column), and X is a 2D matrix. Broadcasting applies the right mean/std to every row automatically.

> **Common Mistake:** Broadcasting silently succeeds even when you *don't* want it to. Always check `.shape` after operations.

---

### Matrix Operations

Everything from Section 2.1, now in code:

```python
A = np.array([[1, 2],
              [3, 4]])

B = np.array([[5, 6],
              [7, 8]])

# Element-wise operations (NOT matrix multiplication)
print(A + B)        # [[ 6  8], [10 12]]
print(A * B)        # [[ 5 12], [21 32]]  — element-wise!
print(A ** 2)       # [[ 1  4], [ 9 16]]

# Matrix multiplication (the real one from linear algebra)
print(A @ B)        # [[19 22], [43 50]]
# or equivalently:
print(np.matmul(A, B))
# or:
print(np.dot(A, B))   # same for 2D arrays

# Transpose
print(A.T)          # [[1 3], [2 4]]

# Inverse
print(np.linalg.inv(A))   # [[-2.   1. ], [ 1.5 -0.5]]

# Determinant
print(np.linalg.det(A))   # -2.0

# Eigenvalues
vals, vecs = np.linalg.eig(A)
print("Eigenvalues:", vals)    # [-0.37228132  5.37228132]
```

> **Critical distinction:** `*` is element-wise multiplication. `@` is matrix multiplication. Mixing them up is one of the most common bugs in ML code.

---

### Random Numbers

```python
# Set seed for reproducibility — same "random" numbers every time
np.random.seed(42)

# Uniform random between 0 and 1
print(np.random.rand(3))        # [0.374, 0.950, 0.731]

# Normal distribution, mean=0, std=1
print(np.random.randn(3))       # [-0.138, 0.647, 1.523]

# Random integers
print(np.random.randint(1, 7, size=10))   # 10 dice rolls

# Random choice from an array
print(np.random.choice([10, 20, 30, 40], size=3, replace=False))

# Shuffle in place
a = np.array([1, 2, 3, 4, 5])
np.random.shuffle(a)
print(a)                         # [3, 1, 5, 2, 4] (randomized order)
```

**Why seeds matter:** In ML, you need *reproducible* experiments. Setting a seed ensures your train/test split, weight initialization, and data shuffling are identical every run.

---

## 3.1.4 Scientific Computing

### Linear Algebra Functions

```python
A = np.array([[4, 7], [1, 2]])

# Inverse
print(np.linalg.inv(A))

# Determinant
print(np.linalg.det(A))

# Eigenvalues
eigenvalues, eigenvectors = np.linalg.eig(A)

# Solve linear system Ax = b
b = np.array([1, 0])
x = np.linalg.solve(A, b)    # More stable than inv(A) @ b
```

---

### Statistics Functions

```python
data = np.array([23, 45, 12, 67, 34, 89, 56])

print(np.mean(data))          # 46.57  — average
print(np.median(data))        # 45.0   — middle value
print(np.std(data, ddof=1))   # 26.24  — sample std (Bessel's correction!)
print(np.var(data, ddof=1))   # 688.62 — sample variance
print(np.min(data))           # 12
print(np.max(data))           # 89
print(np.percentile(data, 75))# 61.5   — 75th percentile (Q3)
```

**Axis parameter — the key to working with matrices:**

```python
m = np.array([[1, 2, 3],
              [4, 5, 6]])

print(np.mean(m))             # 3.5  — mean of ALL elements
print(np.mean(m, axis=0))     # [2.5 3.5 4.5]  — mean of each COLUMN
print(np.mean(m, axis=1))     # [2.0 5.0]      — mean of each ROW
```

```
  axis=0: collapse downward (compute per column)
  
  [[1, 2, 3],       ↓  ↓  ↓
   [4, 5, 6]]    → [2.5, 3.5, 4.5]

  axis=1: collapse rightward (compute per row)
  
  [[1, 2, 3],  →  [2.0]
   [4, 5, 6]]  →  [5.0]
```

> **Think About It:** `axis=0` collapses the row dimension. `axis=1` collapses the column dimension.

---

### Performance Optimization

```python
# Use vectorized operations, NEVER Python loops
# ❌ Slow
result = []
for x in data:
    result.append(x ** 2 + 2 * x + 1)

# ✅ Fast (100x or more)
result = data ** 2 + 2 * data + 1

# Use np.where for conditional assignment
ages = np.array([15, 22, 17, 30, 12])
category = np.where(ages >= 18, "adult", "minor")
# ['minor', 'adult', 'minor', 'adult', 'minor']
```

---

## 3.1.5 Practice

### 100+ NumPy Problems

Here are foundational exercises to build muscle memory. Work through them in a Jupyter notebook:

**Level 1 — Creation & Inspection (10 problems):**
1. Create a 1D array of the first 20 even numbers
2. Create a 5×5 identity matrix
3. Create a 3×4 matrix filled with random integers between 1 and 100
4. Find the shape, ndim, and dtype of each array above
5. Create an array of 50 evenly spaced values between 0 and 2π

**Level 2 — Indexing & Slicing (15 problems):**
6. Extract the diagonal of a 5×5 random matrix
7. Reverse a 1D array
8. Extract every other column from a matrix
9. Use boolean indexing to find all values > 50 in a random array
10. Replace all negative values in an array with zero

**Level 3 — Operations & Broadcasting (15 problems):**
11. Normalize a matrix: subtract column means, divide by column stds
12. Compute the dot product of two random vectors of length 100
13. Multiply a 3×4 matrix by a 4×2 matrix
14. Add a row vector to every row of a matrix (broadcasting)
15. Compute the Euclidean distance between two vectors

**Level 4 — Statistics (10 problems):**
16. Compute mean, std, min, max along each axis of a 2D array
17. Find the row with the highest sum in a matrix
18. Compute the correlation matrix of a 5-column dataset
19. Count how many values are within 1 std of the mean
20. Simulate rolling two dice 10,000 times and compute the distribution of sums

> Continue building up to 100+ problems using Kaggle's "100 NumPy Exercises" or similar collections. The goal is fluency — knowing the right function without looking it up.

---

# 3.2 Pandas

---

NumPy is fast but limited: it works with *homogeneous* numerical arrays. Real datasets have mixed types, labeled columns, missing values, and complex operations. **Pandas** (short for "Panel Data") is built *on top of* NumPy. It adds labels, mixed types, missing-value handling, and a rich API for data manipulation.

---

## 3.2.1 Core Objects

### Series

A **Series** is a labeled 1D array — like one column of a spreadsheet.

```python
import pandas as pd

ages = pd.Series([25, 30, 22, 28], index=["Alice", "Bob", "Charlie", "Diana"])
print(ages)
# Alice      25
# Bob        30
# Charlie    22
# Diana      28
# dtype: int64

print(ages["Bob"])       # 30 — access by label
print(ages[1])           # 30 — access by position
print(ages.mean())       # 26.25
```

A Series = a NumPy array + an index (labels for each element).

### DataFrame

A **DataFrame** is a labeled 2D table — the **primary object** in data science.

```python
data = {
    "Name":    ["Alice", "Bob", "Charlie", "Diana"],
    "Age":     [25, 30, 22, 28],
    "City":    ["Mumbai", "Delhi", "Mumbai", "Bangalore"],
    "Salary":  [50000, 70000, 45000, 65000]
}

df = pd.DataFrame(data)
print(df)
#       Name  Age       City  Salary
# 0    Alice   25     Mumbai   50000
# 1      Bob   30      Delhi   70000
# 2  Charlie   22     Mumbai   45000
# 3    Diana   28  Bangalore   65000
```

**Inspecting a DataFrame:**

```python
print(df.shape)        # (4, 4)   — 4 rows, 4 columns
print(df.dtypes)       # data types of each column
print(df.info())       # summary: columns, non-null counts, dtypes, memory
print(df.describe())   # statistics: count, mean, std, min, 25%, 50%, 75%, max
print(df.head(2))      # first 2 rows
print(df.tail(2))      # last 2 rows
print(df.columns)      # Index(['Name', 'Age', 'City', 'Salary'], dtype='object')
```

`df.info()` is your *first command* on any new dataset.

---

## 3.2.2 Reading Data

### CSV

```python
df = pd.read_csv("sales_data.csv")

# With useful parameters:
df = pd.read_csv(
    "messy_data.csv",
    sep=",",                    # delimiter (default is comma)
    header=0,                   # which row is the header
    na_values=["NA", "N/A", ""], # treat these strings as missing
    parse_dates=["date_col"],   # auto-parse dates
    dtype={"zip_code": str},    # force specific column types
    nrows=1000                  # read only first 1000 rows
)
```

### Excel

```python
df = pd.read_excel("report.xlsx", sheet_name="Sheet1")
```

### SQL

```python
import sqlite3
conn = sqlite3.connect("company.db")
df = pd.read_sql("SELECT * FROM employees WHERE department = 'Sales'", conn)
```

| Function | Format | Key Parameters |
|----------|--------|---------------|
| `read_csv()` | CSV, TSV | `sep`, `header`, `names`, `na_values`, `parse_dates` |
| `read_excel()` | .xlsx, .xls | `sheet_name`, `header` |
| `read_sql()` | SQL query | Connection object, query string |
| `read_json()` | JSON | `orient` |

---

## 3.2.3 Combining Data

### Merge

Real-world data lives in multiple tables. **Merge** does SQL-style joins:

```python
customers = pd.DataFrame({
    "cust_id": [1, 2, 3],
    "name": ["Alice", "Bob", "Charlie"]
})

orders = pd.DataFrame({
    "order_id": [101, 102, 103, 104],
    "cust_id": [1, 2, 2, 4],
    "amount": [500, 300, 450, 200]
})

# Inner join — only matching rows
merged = pd.merge(customers, orders, on="cust_id", how="inner")
print(merged)
#    cust_id   name  order_id  amount
# 0        1  Alice       101     500
# 1        2    Bob       102     300
# 2        2    Bob       103     450
```

| `how=` | SQL Equivalent | What It Keeps |
|--------|---------------|---------------|
| `"inner"` | INNER JOIN | Only matching rows |
| `"left"` | LEFT JOIN | All left + matching right |
| `"right"` | RIGHT JOIN | All right + matching left |
| `"outer"` | FULL OUTER JOIN | All from both |

> **Common Mistake:** Always check `.shape` after merging. Accidental many-to-many joins can explode row count.

### Join

```python
# Join on index (instead of a column)
df1.join(df2, how="left")
```

### Concat

```python
df1 = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
df2 = pd.DataFrame({"A": [5, 6], "B": [7, 8]})

# Stack vertically (add more rows)
pd.concat([df1, df2], axis=0)

# Stack horizontally (add more columns)
pd.concat([df1, df2], axis=1)
```

> **Where this shows up:** In production ML pipelines, features are often spread across multiple database tables. Merging them correctly is a core data engineering skill.

---

## 3.2.4 Transformations

### GroupBy

**Split** the data into groups → **Apply** a function to each → **Combine** the results.

```python
df.groupby("City")["Salary"].mean()
# City
# Bangalore    65000
# Delhi        70000
# Mumbai       47500
```

**Multiple Aggregations:**

```python
df.groupby("City").agg(
    avg_salary=("Salary", "mean"),
    max_salary=("Salary", "max"),
    count=("Salary", "count")
)
```

---

### Pivot

**Long to Wide:**

```python
sales = pd.DataFrame({
    "Month": ["Jan", "Jan", "Feb", "Feb"],
    "Product": ["A", "B", "A", "B"],
    "Revenue": [100, 200, 150, 250]
})

sales.pivot(index="Month", columns="Product", values="Revenue")
# Product    A    B
# Month
# Feb      150  250
# Jan      100  200
```

---

### Melt

**Wide to Long (the reverse):**

```python
wide = pd.DataFrame({
    "Name": ["Alice", "Bob"],
    "Math": [90, 85],
    "Science": [88, 92]
})

pd.melt(wide, id_vars="Name", value_vars=["Math", "Science"],
        var_name="Subject", value_name="Score")
#     Name  Subject  Score
# 0  Alice     Math     90
# 1    Bob     Math     85
# 2  Alice  Science     88
# 3    Bob  Science     92
```

> **When to use which:** Most ML models want data in **long format**. Humans prefer **wide format**.

---

### Apply

Run any function on rows or columns:

```python
# Apply to a column (Series)
df["Salary_in_lakhs"] = df["Salary"].apply(lambda x: x / 100000)

# Apply to each row (axis=1)
df["Summary"] = df.apply(lambda row: f"{row['Name']} from {row['City']}", axis=1)
```

---

### Lambda

Lambda functions are anonymous, one-line functions — used extensively with `apply()`:

```python
df["Age_group"] = df["Age"].apply(lambda x: "Senior" if x >= 30 else "Junior")
```

---

### Map

Transform values in a Series using a dictionary or function:

```python
city_codes = {"Mumbai": "MUM", "Delhi": "DEL", "Bangalore": "BLR"}
df["City_code"] = df["City"].map(city_codes)
```

---

### Replace

Swap specific values:

```python
df["City"] = df["City"].replace({"Mumbai": "Bombay", "Bangalore": "Bengaluru"})
```

---

## 3.2.5 Data Analysis

### Sorting

```python
# Sort by salary, highest first
df.sort_values("Salary", ascending=False)

# Sort by city (alphabetical), then by age within each city
df.sort_values(["City", "Age"], ascending=[True, False])
```

---

### Filtering

```python
# All employees in Mumbai
mumbai = df[df["City"] == "Mumbai"]

# Salary above 50000
high_earners = df[df["Salary"] > 50000]

# Multiple conditions: use & (and), | (or), ~ (not)
# MUST wrap each condition in parentheses
senior_mumbai = df[(df["City"] == "Mumbai") & (df["Age"] > 25)]
```

> **Common Mistake:** `loc` includes both endpoints: `df.loc[0:2]` returns rows 0, 1, AND 2. `iloc` excludes the end: `df.iloc[0:2]` returns rows 0 and 1 only.

---

### Missing Values

```python
# Count missing values per column
print(df.isnull().sum())

# Percentage missing
print(df.isnull().mean() * 100)
```

(Full treatment in Section 3.3.1 below.)

---

### Duplicates

```python
# Find duplicates
print(df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()
```

(Full treatment in Section 3.3.2 below.)

---

### Datetime

```python
# Parse dates during read
df = pd.read_csv("orders.csv", parse_dates=["order_date"])

# Or convert after loading
df["order_date"] = pd.to_datetime(df["order_date"])

# Extract components
df["year"]  = df["order_date"].dt.year
df["month"] = df["order_date"].dt.month
df["day"]   = df["order_date"].dt.day_name()    # "Monday", "Tuesday", ...

# Time differences
df["days_since_order"] = (pd.Timestamp.now() - df["order_date"]).dt.days

# Resampling time series (e.g., daily → monthly totals)
monthly = df.set_index("order_date").resample("M")["amount"].sum()
```

> **Where this shows up:** Time-based features (day of week, month, days since last event) are some of the most powerful features in churn prediction and demand forecasting.

---

### Categorical Data

```python
df["City"] = df["City"].astype("category")
print(df["City"].cat.categories)   # Index(['Bangalore', 'Delhi', 'Mumbai'])
print(df["City"].cat.codes)        # [2, 1, 2, 0] — integer codes
```

Converting to `category` dtype saves memory and speeds up groupby operations.

---

### MultiIndex

```python
# Hierarchical index
df_multi = df.set_index(["City", "Name"])
print(df_multi.loc["Mumbai"])       # All rows in Mumbai
print(df_multi.loc[("Mumbai", "Alice")])  # Specific row
```

---

### Performance Optimization

| Technique | When | Speedup |
|-----------|------|---------|
| Use `category` dtype for string columns | Repeated values (cities, countries) | 2–10× memory savings |
| Avoid `iterrows()` | Always | Use vectorized ops or `apply()` instead |
| Use `.values` or `.to_numpy()` to drop to NumPy | Heavy numerical computation | Removes Pandas overhead |
| Read only needed columns | Large CSVs | `usecols=["col1", "col2"]` |
| Use `query()` for complex filtering | Readability + slight speed gain | `df.query("Age > 25 and City == 'Mumbai'")` |

---

# 3.3 Data Cleaning

---

A common saying: you'll spend **60–80% of your time cleaning data**. Every issue below, if left unfixed, will *silently corrupt your model's predictions*.

---

## 3.3.1 Cleaning Missing Values

```python
# Detect
print(df.isnull().sum())           # count per column
print(df.isnull().mean() * 100)    # percentage per column
```

**Decision Guide:**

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
```

```python
# Drop rows with any missing value
df_clean = df.dropna()

# Drop rows where specific column is missing
df_clean = df.dropna(subset=["Salary"])

# Fill numerical with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill categorical with mode
df["City"] = df["City"].fillna(df["City"].mode()[0])

# Forward fill (for time series)
df["Temperature"] = df["Temperature"].fillna(method="ffill")
```

> **Common Mistake:** Imputing missing values using statistics from the entire dataset (including the test set). This causes **data leakage**. Always compute imputation values from the *training set only*.

---

## 3.3.2 Removing Duplicates

```python
# Find duplicates
print(df.duplicated().sum())           # count
print(df[df.duplicated()])             # view them

# Remove duplicates
df = df.drop_duplicates()              # exact duplicate rows
df = df.drop_duplicates(subset=["Name", "City"])  # based on subset
df = df.drop_duplicates(keep="last")   # keep last occurrence
```

> **Think About It:** Not all duplicates are errors. In clickstream data, a user clicking twice could be genuine or a logging bug. Context determines the action.

---

## 3.3.3 Outlier Detection

### The IQR Method

```python
Q1 = df["Salary"].quantile(0.25)
Q3 = df["Salary"].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Flag outliers
outliers = df[(df["Salary"] < lower_bound) | (df["Salary"] > upper_bound)]
print(f"Found {len(outliers)} outliers")

# Remove outliers
df_clean = df[(df["Salary"] >= lower_bound) & (df["Salary"] <= upper_bound)]

# Or cap them (Winsorization)
df["Salary"] = df["Salary"].clip(lower=lower_bound, upper=upper_bound)
```

### The Z-Score Method

```python
from scipy.stats import zscore

z_scores = zscore(df["Salary"].dropna())
outliers = df[abs(z_scores) > 3]   # more than 3 std from mean
```

---

## 3.3.4 Encoding

Models need numbers. "Mumbai", "Delhi", "Bangalore" are strings. You need to convert them.

**Label Encoding — Categories → Integers:**

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df["City_encoded"] = le.fit_transform(df["City"])
# Mumbai → 2, Delhi → 1, Bangalore → 0
```

**Problem:** The model may interpret 2 > 1 > 0 as an ordering. For nominal data, this is wrong.

**One-Hot Encoding — Categories → Binary Columns:**

```python
df_encoded = pd.get_dummies(df, columns=["City"], drop_first=True)
#    Age  Salary  City_Delhi  City_Mumbai
# 0   25   50000           0            1
# 1   30   70000           1            0
# 2   22   45000           0            1
# 3   28   65000           0            0
```

| Method | When | Watch Out |
|--------|------|-----------|
| **Label Encoding** | Ordinal data (Low < Medium < High) | Don't use for nominal data |
| **One-Hot Encoding** | Nominal data (cities, colors) | Explodes column count with high cardinality |
| **Ordinal Encoding** | Known order (education level) | Must specify order correctly |

---

## 3.3.5 Scaling

### Why Scale?

Age (18–65) and Income (20,000–5,000,000). If fed raw into a distance-based algorithm (KNN, SVM), income completely dominates.

---

## 3.3.6 Normalization

**Normalization (Min-Max Scaling)** → Range [0, 1]:

```
x_scaled = (x - x_min) / (x_max - x_min)
```

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
df[["Age", "Salary"]] = scaler.fit_transform(df[["Age", "Salary"]])
# Age now ranges 0 to 1. Salary now ranges 0 to 1.
```

**When to use:** When you need a bounded range (neural networks with sigmoid activations often expect inputs in [0, 1]).

**Weakness:** Sensitive to outliers. One extreme value compresses everything else.

---

## 3.3.7 Standardization

**Standardization (Z-Score Scaling)** → Mean 0, Std 1:

```
x_scaled = (x - mean) / std
```

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df[["Age", "Salary"]] = scaler.fit_transform(df[["Age", "Salary"]])
# Age now has mean ≈ 0 and std ≈ 1. Salary now has mean ≈ 0 and std ≈ 1.
```

> **Callback to Section 2.2:** This is exactly the z-score transformation.

**When to use:** When the algorithm assumes normally-distributed features (linear regression, logistic regression, SVM, PCA).

**Comparison:**

| | Normalization | Standardization |
|---|---|---|
| **Range** | [0, 1] | Unbounded (centered at 0) |
| **Formula** | (x − min) / (max − min) | (x − mean) / std |
| **Sensitive to outliers** | Yes | Less so |
| **Best for** | Neural networks, image pixels | Linear models, SVM, PCA |

---

## 3.3.8 Feature Cleaning

Combining cleaning steps for different feature types:

```python
# Identify column types
numeric_cols = df.select_dtypes(include=[np.number]).columns
categorical_cols = df.select_dtypes(include=["object"]).columns

# Clean numeric features
for col in numeric_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].median())

# Clean categorical features
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].mode()[0])
    df[col] = df[col].str.strip().str.title()
```

---

## 3.3.9 Date Cleaning

```python
# Convert string to datetime
df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
# errors="coerce" → unparseable dates become NaT (Not a Time) instead of crashing

# Handle mixed date formats
df["Date"] = pd.to_datetime(df["Date"], infer_datetime_format=True)

# Extract useful features
df["year"] = df["Date"].dt.year
df["month"] = df["Date"].dt.month
df["day_of_week"] = df["Date"].dt.dayofweek  # 0=Monday, 6=Sunday
```

---

## 3.3.10 String Cleaning

```python
# Inconsistent formatting
df["City"] = df["City"].str.strip()        # remove leading/trailing whitespace
df["City"] = df["City"].str.lower()        # "Mumbai" → "mumbai"
df["City"] = df["City"].str.title()        # "mumbai" → "Mumbai"
df["City"] = df["City"].str.replace(r'\s+', ' ', regex=True)  # collapse multiple spaces

# Extract patterns
df["Phone_area"] = df["Phone"].str.extract(r'(\d{3})')  # first 3 digits
```

---

## 3.3.11 Data Validation

The final safety check before your data enters a model:

```python
# Assert expected ranges
assert df["Age"].between(0, 120).all(), "Invalid age values found!"
assert df["Salary"].ge(0).all(), "Negative salary found!"

# Check data types
assert df["Age"].dtype in [np.int64, np.float64], "Age should be numeric!"

# Check for unexpected categories
valid_cities = {"Mumbai", "Delhi", "Bangalore", "Chennai"}
unexpected = set(df["City"].unique()) - valid_cities
if unexpected:
    print(f"⚠️  Unexpected cities: {unexpected}")
```

---

## The Complete Cleaning Pipeline

A realistic end-to-end workflow:

```python
import pandas as pd
import numpy as np

def clean_dataset(filepath):
    """End-to-end cleaning pipeline for a raw CSV."""
    
    # 1. Load
    df = pd.read_csv(filepath, na_values=["NA", "N/A", "", "null"])
    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # 2. Drop duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicates")
    
    # 3. Fix data types
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    
    # 4. Handle missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=["object"]).columns
    
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])
    
    # 5. Clean strings
    for col in categorical_cols:
        df[col] = df[col].str.strip().str.title()
    
    # 6. Handle outliers (IQR method on numeric columns)
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df[col] = df[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)
    
    # 7. Report
    print(f"Clean: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Missing values remaining: {df.isnull().sum().sum()}")
    
    return df
```

---

## Common Mistakes

| Mistake | Why It Hurts | The Fix |
|---------|-------------|---------|
| Using `*` instead of `@` for matrix multiplication | Gets element-wise product | Always use `@` |
| Ignoring the `axis` parameter | `mean()` without axis averages everything | Specify `axis=0` or `axis=1` |
| Modifying a slice and expecting the original to change | Pandas sometimes returns copies | Use `.loc` for assignment |
| Computing imputation stats on the full dataset | Data leakage | Fit imputers on train set only |
| One-hot encoding before train/test split | Category mismatch between sets | Fit encoder on training data |
| Using `iterrows()` for everything | 100× slower than vectorized ops | Use vectorized operations or `apply()` |
| Not checking `.shape` after merges | Many-to-many joins explode row count | Always verify shape after merge |

---

## Interview Insights

### Beginner

**Q: What's the difference between `loc` and `iloc`?**
> `loc` selects by label and is inclusive. `iloc` selects by integer position and excludes the end.

**Q: How do you handle missing values?**
> Assess with `df.isnull().sum()`. Drop columns >50% missing. For numeric: fill with median. For categorical: fill with mode. Always compute from training set only.

### Intermediate

**Q: Explain broadcasting in NumPy.**
> Broadcasting lets NumPy operate on arrays of different shapes by stretching the smaller one. Rules: compare dimensions right-to-left; sizes must match or one must be 1.

**Q: When would you use standardization vs. normalization?**
> Standardization for algorithms assuming normality (linear models, SVM, PCA). Normalization for bounded inputs (neural networks, image pixels).

### Senior

**Q: A Pandas pipeline takes 40 minutes for 10M rows. How do you speed it up?**
> Replace `iterrows()` with vectorized ops. Convert strings to `category` dtype. Use `usecols` and `dtype` in `read_csv`. Consider chunked processing, Polars, or Dask.

---

## Key Takeaways

### NumPy
1. NumPy arrays store data in **contiguous memory** — 50–100× faster than Python lists.
2. **Shape** is everything. Check it constantly.
3. **Broadcasting** stretches smaller arrays to match larger ones.
4. Use `@` for matrix multiplication, `*` for element-wise.
5. Always use **vectorized operations** instead of Python loops.

### Pandas
6. **DataFrame** = labeled 2D table. **Series** = one labeled column.
7. `df.info()` is your first command on any dataset.
8. `loc` = label-based. `iloc` = position-based.
9. **Merge** = SQL joins. Always check `.shape` afterward.
10. **GroupBy** = split → apply → combine.

### Data Cleaning
11. 60–80% of real data science work is cleaning.
12. **Missing values:** median for numeric, mode for categorical. Train set only.
13. **Duplicates:** check before and after cleaning.
14. **Outliers:** IQR or z-score. Investigate before removing.
15. **Encoding:** one-hot for nominal, ordinal for ordered.
16. **Scaling:** standardization for linear models, normalization for neural nets.

---

## What's Coming Next

**Module 4: SQL for Data Science** — You just learned to manipulate data in Python with Pandas. SQL does many of the same operations — filtering, grouping, joining — but *directly on databases*. The two tools are complementary, not competing.

---

### Carry forward to next module

New terms defined in this chapter: NumPy / ndarray (n-dimensional array — contiguous memory block of homogeneous numbers), Vectorized operation (operation on entire array via compiled C code, no loops), Shape (tuple describing size of each dimension), Reshape (reinterpreting data into different shape without copying), Broadcasting (NumPy's rules for stretching smaller arrays to match larger ones), Boolean indexing / mask (True/False array filtering), Fancy indexing (integer array to pick specific elements), axis parameter (axis=0 collapses rows; axis=1 collapses columns), Pandas Series (labeled 1D array), Pandas DataFrame (labeled 2D table), loc (label-based selection — inclusive), iloc (position-based selection — exclusive end), merge (SQL-style join on shared column), concat (stacking DataFrames vertically or horizontally), GroupBy (split-apply-combine), pivot (long → wide), melt (wide → long), apply (custom function across rows/columns), Data cleaning (detecting and fixing errors in raw data), Imputation (filling missing values), Data leakage (test set information leaking into training), Duplicate removal (dropping repeated rows), Outlier detection (IQR or z-score method), Label encoding (categories → integers — for ordinal data), One-hot encoding (categories → binary columns — for nominal data), Normalization / min-max scaling ([0,1] range), Standardization / z-score scaling (mean=0, std=1), Data validation (asserting expected ranges and types).
Notation established: `df` for DataFrame, `np` for NumPy, `axis=0` for column-wise, `axis=1` for row-wise, `ddof=1` for sample statistics.
