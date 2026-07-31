---
title: "NumPy for Data Science"
phase: "Phase 1: Data Science Foundations — Module 3a of 10 (Python: NumPy)"
prerequisites: "Data Literacy (Module 1), Linear Algebra (Module 2a), Statistics (Module 2b), Probability (Module 2c)"
estimated_read_time: "1–2 weeks"
learning_objectives:
  - "Create, reshape, index, and slice NumPy arrays — and explain why they're faster than Python lists"
  - "Read an array's shape and predict the result of any reshape, transpose, or broadcast"
  - "Use broadcasting to perform operations between arrays of different shapes without writing loops"
  - "Apply vectorized operations and boolean indexing to replace slow Python loops with fast NumPy idioms"
  - "Use NumPy's linear algebra, statistics, and random-number tools to implement the math from Modules 2a–2c in code"
---

# Module 3a — NumPy for Data Science

---

You spent three chapters learning the math of data science — vectors and matrices in Linear Algebra, means and standard deviations in Statistics, distributions and expected values in Probability. You can work through any of those problems on paper.

But nobody does data science on paper.

A real dataset has 100,000 rows and 50 columns. You need to compute the mean of each column, standardize every value, multiply matrices together, generate random samples — and you need all of this to finish in *seconds*, not hours.

Plain Python can't do this. Try adding two lists of a million numbers:

```python
a = list(range(1_000_000))
b = list(range(1_000_000))

result = []
for i in range(len(a)):
    result.append(a[i] + b[i])
```

This takes 150–200 milliseconds. That might sound fast — until you realize you'll do operations like this thousands of times in a single data pipeline. At that rate, a five-minute analysis becomes an all-night job.

**NumPy** (Numerical Python) is a library that replaces Python lists with a new data structure — the **array** — that stores numbers packed tightly in memory and operates on them using pre-compiled C code. The same million-number addition, in NumPy, takes 2–3 milliseconds. That's 50–100× faster, with *one line of code* instead of a loop.

Every major data science and ML library — Pandas, scikit-learn, TensorFlow, PyTorch — is built on top of NumPy arrays. Learning NumPy is learning the language that the entire ecosystem speaks.

---

# 3.1 Arrays

---

## 3.1.1 Why NumPy Arrays Are Fast

Before you learn *how* to use arrays, you should understand *why* they exist — because that "why" will guide every decision you make with them.

Python lists are wonderfully flexible. You can mix types: `[42, "hello", 3.14, True]`. Each element is a full Python object stored somewhere in memory, and the list itself stores *pointers* to those objects.

That flexibility has a cost. When you write `a[i] + b[i]` in a loop, Python has to:

1. Follow the pointer to find `a[i]` in memory
2. Check its type (is it an int? a float? a string?)
3. Follow the pointer to find `b[i]`
4. Check *its* type
5. Find the right addition function for those types
6. Create a new Python object for the result
7. Store a pointer to it

Multiply that by a million iterations and the overhead is crushing.

NumPy takes a different approach: *give up flexibility, gain speed.*

A NumPy array stores raw numbers — all the same type — packed side by side in a single block of memory. No pointers. No type-checking. When you write `a + b`, NumPy hands the entire block to a pre-compiled C function that blasts through the addition at hardware speed.

```
  Python list (scattered)              NumPy array (contiguous)

  ┌───┐   ┌───────┐                   ┌────┬────┬────┬────┬────┬────┐
  │ * ├──→│  42   │                   │ 42 │ 17 │  3 │ 99 │ 55 │ 28 │
  ├───┤   └───────┘                   └────┴────┴────┴────┴────┴────┘
  │ * ├──→│  17   │ (somewhere)        ↑ all packed together in one block
  ├───┤   └───────┘                      → CPU reads them in one fast sweep
  │ * ├──→│   3   │ (elsewhere)
  └───┘   └───────┘
  ↑ pointers chasing across memory
    → CPU stalls waiting for data
```

Two forces drive the speedup:

| Force | What it means |
|-------|-------------|
| **Contiguous memory** | Data is packed end-to-end. The CPU loads entire chunks into cache at once instead of chasing scattered pointers. |
| **Vectorized C code** | Operations like `+`, `*`, `np.sum()` call compiled C/Fortran routines that process the whole array without Python's per-element overhead. |

> **Where this shows up:** When a scikit-learn model calls `.fit(X, y)`, X and y are NumPy arrays. The training loop — computing predictions, losses, gradients — runs in vectorized C code under the hood. That's why training on 100,000 rows takes seconds, not days.

---

## 3.1.2 Creating Arrays

```python
import numpy as np

# From a Python list — 1D array (a vector)
v = np.array([10, 20, 30, 40])
print(v)          # [10 20 30 40]
print(type(v))    # <class 'numpy.ndarray'>

# From nested lists — 2D array (a matrix)
m = np.array([[1, 2, 3],
              [4, 5, 6]])
print(m)
# [[1 2 3]
#  [4 5 6]]
```

> **Callback:** In Linear Algebra (Module 2a), you learned that a vector is an ordered list of numbers and a matrix is a rectangular grid. `np.array([10, 20, 30])` is a vector in code. `np.array([[1,2],[3,4]])` is a matrix in code. The same concepts — now executable.

**Built-in generators — because typing out large arrays by hand is insane:**

```python
np.zeros((3, 4))         # 3×4 matrix of all zeros
np.ones((2, 3))          # 2×3 matrix of all ones
np.full((2, 2), 7)       # 2×2 matrix filled with 7
np.eye(3)                # 3×3 identity matrix (1s on diagonal)
np.arange(0, 10, 2)      # [0, 2, 4, 6, 8] — like range(), returns an array
np.linspace(0, 1, 5)     # [0.0, 0.25, 0.5, 0.75, 1.0] — 5 evenly spaced points
```

| Function | What it creates | Where you'll use it |
|----------|----------------|-------------------|
| `np.zeros(shape)` | Array of all zeros | Initialize weights, create empty result arrays |
| `np.ones(shape)` | Array of all ones | Bias terms, masking, baseline arrays |
| `np.full(shape, val)` | Array filled with `val` | Custom initialization |
| `np.eye(n)` | n×n identity matrix | Linear algebra (A × I = A) |
| `np.arange(start, stop, step)` | Integer sequence | Loop replacements, integer ranges |
| `np.linspace(start, stop, num)` | Evenly spaced floats | Plotting x-axes, smooth curves |

> **Quick Check:** What's the difference between `np.arange(0, 1, 0.1)` and `np.linspace(0, 1, 10)`? Both give you roughly 10 numbers between 0 and 1 — but `arange` may not include the endpoint (it depends on floating-point arithmetic), while `linspace` *guarantees* it includes both endpoints. When exact endpoints matter (plotting, interpolation), use `linspace`.

### Data Types (dtype)

Every element in a NumPy array has the same type. NumPy picks one automatically, but you can control it:

```python
a = np.array([1, 2, 3])
print(a.dtype)          # int64 — 64-bit integers (default on most systems)

b = np.array([1.0, 2.0, 3.0])
print(b.dtype)          # float64 — 64-bit floats

c = np.array([1, 2, 3], dtype=np.float32)
print(c.dtype)          # float32 — uses half the memory of float64
```

> **Where this shows up:** Deep learning frameworks (PyTorch, TensorFlow) often use `float32` instead of `float64` for training — half the memory, faster GPU computation, and the precision loss rarely matters. Knowing how to control dtype saves memory and speeds up pipelines on large datasets.

---

## 3.1.3 Dimensions

**Dimensions** (also called **axes**) = the number of directions an array extends in. NumPy calls this `ndim`.

```python
a = np.array([1, 2, 3])             # 1D — a vector
print(a.ndim)                        # 1

b = np.array([[1, 2], [3, 4]])       # 2D — a matrix
print(b.ndim)                        # 2

c = np.zeros((2, 3, 4))             # 3D — a "stack" of matrices
print(c.ndim)                        # 3
```

```
  1D: ndim = 1                2D: ndim = 2             3D: ndim = 3

  [1, 2, 3, 4, 5]           [[1, 2, 3],             [[[block 0       ],
                               [4, 5, 6]]               [              ]],
  A line of numbers          A grid of numbers         [[block 1       ],
  (a vector)                 (a table / matrix)         [              ]]]

                                                      A stack of grids
                                                      (e.g., color image:
                                                       height × width × 3 channels)
```

| ndim | Common name | Real-world example |
|------|------------|-------------------|
| 0 | Scalar | A single number: temperature = 36.5 |
| 1 | Vector | One row of features for a single data point |
| 2 | Matrix | A dataset: rows = samples, columns = features |
| 3 | 3D tensor | A color image: height × width × 3 (RGB channels) |
| 4 | 4D tensor | A batch of images: batch_size × height × width × channels |

> **Think About It:** Why would you ever need 4 dimensions? Because neural networks process images in *batches*. You don't feed one image at a time — you feed 32 or 64 images together for efficiency. That batch of 64 color images is a 4D array: `(64, 224, 224, 3)`.

---

## 3.1.4 Shape

Shape is the single most important attribute of a NumPy array. If you had to memorize one thing from this entire chapter, it would be: **check `.shape` constantly.** Shape errors are the #1 source of bugs in data science code — and they're often silent, producing wrong results instead of crashing.

### Pass 1: Plain Language

Think of shape as the *dimensions* of a box.

A 1D array is a line of numbers — its shape is just how long it is. `(5,)` means "5 numbers in a line."

A 2D array is a grid — its shape tells you rows × columns. `(3, 4)` means "3 rows, 4 columns."

A 3D array is a stack of grids — `(2, 3, 4)` means "2 grids, each with 3 rows and 4 columns."

Reading a shape is just reading the dimensions of the box from the outside in: how many layers? how many rows in each layer? how many columns in each row?

### Pass 2: Technical

```python
a = np.array([1, 2, 3, 4, 5])
print(a.shape)      # (5,)     — 1D array with 5 elements

b = np.array([[1, 2, 3],
              [4, 5, 6]])
print(b.shape)      # (2, 3)   — 2 rows, 3 columns

c = np.zeros((2, 3, 4))
print(c.shape)      # (2, 3, 4) — 2 blocks, 3 rows each, 4 columns each
```

Shape is a *tuple*. Each position in the tuple corresponds to one axis:
- `shape[0]` → size along axis 0 (number of rows for 2D)
- `shape[1]` → size along axis 1 (number of columns for 2D)
- `shape[2]` → size along axis 2 (depth for 3D)

**The trailing-comma trap:** `(5,)` is a *tuple with one element*. It means "1D array with 5 elements." This is different from `(5, 1)` which means "2D array with 5 rows and 1 column" — a column vector. And `(1, 5)` means "2D array with 1 row and 5 columns" — a row vector. They look similar when printed but behave very differently in operations like matrix multiplication.

```python
a = np.array([1, 2, 3, 4, 5])           # shape (5,)   — 1D
b = np.array([[1, 2, 3, 4, 5]])          # shape (1, 5) — 2D row vector
c = np.array([[1], [2], [3], [4], [5]])  # shape (5, 1) — 2D column vector

# These three arrays contain the same numbers but have different shapes
print(a.shape)  # (5,)
print(b.shape)  # (1, 5)
print(c.shape)  # (5, 1)
```

### Pass 3: Production Reality

In ML pipelines, shape mismatches are the most common crash — and the most dangerous ones are the ones that *don't* crash. Broadcasting (covered soon) will silently stretch arrays to make shapes "compatible," sometimes producing a result that looks fine but is mathematically wrong.

Real debugging workflow:

```python
# Before any operation, check shapes
print(f"X_train shape: {X_train.shape}")    # e.g., (8000, 50)
print(f"weights shape: {weights.shape}")     # e.g., (50,) or (50, 1)?

# After any reshape, merge, or operation, check shapes again
predictions = X_train @ weights
print(f"predictions shape: {predictions.shape}")   # Should be (8000,) or (8000, 1)
```

> **Common Mistake:** Scikit-learn expects `X` to be 2D `(n_samples, n_features)` and `y` to be 1D `(n_samples,)`. If you pass a 1D array as X, you'll get a shape error. If you pass a 2D array as y `(n_samples, 1)`, some models will warn and others will silently misbehave. Always check.

---

## 3.1.5 Reshape

Reshape rearranges the same data into a new shape. No values are changed — they're just reinterpreted.

```python
a = np.arange(12)          # [ 0  1  2  3  4  5  6  7  8  9 10 11]
print(a.shape)              # (12,)

b = a.reshape(3, 4)        # 3 rows, 4 columns
print(b)
# [[ 0  1  2  3]
#  [ 4  5  6  7]
#  [ 8  9 10 11]]

c = a.reshape(2, 2, 3)     # 2 blocks of 2×3
print(c.shape)              # (2, 2, 3)
```

**The golden rule:** the total number of elements must stay the same. 12 elements → valid reshapes include `(3, 4)`, `(4, 3)`, `(2, 6)`, `(6, 2)`, `(2, 2, 3)`, `(12,)`. Trying `(3, 5)` = 15 slots → error.

**The `-1` shortcut — let NumPy do the arithmetic:**

```python
a = np.arange(12)

a.reshape(3, -1)       # (3, 4)   — "3 rows, you figure out the columns"
a.reshape(-1, 6)       # (2, 6)   — "you figure out rows, 6 columns"
a.reshape(-1, 1)       # (12, 1)  — column vector
a.reshape(1, -1)       # (1, 12)  — row vector
a.reshape(-1)          # (12,)    — flatten to 1D
```

You can only use `-1` for *one* dimension — NumPy can solve for one unknown, not two.

**Reshapes you'll use constantly in ML:**

| Pattern | What it does | When you need it |
|---------|-------------|-----------------|
| `x.reshape(-1, 1)` | 1D → column vector | Passing a single feature to scikit-learn |
| `x.reshape(1, -1)` | 1D → row vector | Passing a single sample for prediction |
| `x.reshape(-1)` or `x.ravel()` | Any shape → flat 1D | Flattening predictions, converting matrix back to vector |
| `image.reshape(height, width, channels)` | 1D → image shape | Reconstructing images from flat arrays |

> **Views vs. copies:** `reshape()` usually returns a *view* — the same data in memory, just interpreted differently. Modifying the reshaped array modifies the original. If you need an independent copy, use `a.reshape(3, 4).copy()`. This matters when you're working with large arrays and don't want accidental mutations.

---

# 3.2 Indexing & Selection

---

## 3.2.1 Basic Indexing

### 1D — Just Like Python Lists

```python
a = np.array([10, 20, 30, 40, 50])

print(a[0])       # 10   — first element (0-indexed)
print(a[-1])      # 50   — last element
print(a[2])       # 30   — third element
```

### 2D — Row, Column

```python
m = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

print(m[0, 0])      # 1     — row 0, column 0
print(m[1, 2])      # 6     — row 1, column 2
print(m[2])          # [7 8 9] — entire row 2 (shorthand for m[2, :])
print(m[:, 1])       # [2 5 8] — entire column 1 (all rows, column 1)
```

```
  m = [[1, 2, 3],          m[1, 2] → 6
       [4, 5, 6],
       [7, 8, 9]]          m[:, 1] → column 1 → [2, 5, 8]
                                                   ↓  ↓  ↓
       ↑ row axis (axis 0)               slice every row, pick col 1
       → column axis (axis 1)
```

---

## 3.2.2 Slicing

Slicing extracts a *range* of elements. Syntax: `start:stop:step` — start is included, stop is excluded.

```python
a = np.array([10, 20, 30, 40, 50])

print(a[1:4])       # [20 30 40]      — index 1, 2, 3 (not 4)
print(a[:3])        # [10 20 30]      — first 3 elements
print(a[2:])        # [30 40 50]      — from index 2 to end
print(a[::2])       # [10 30 50]      — every 2nd element
print(a[::-1])      # [50 40 30 20 10] — reversed
```

**2D slicing — submatrices:**

```python
m = np.array([[1,  2,  3,  4],
              [5,  6,  7,  8],
              [9, 10, 11, 12]])

print(m[0:2, 1:3])
# [[2 3]
#  [6 7]]
# Rows 0–1, columns 1–2 — a 2×2 submatrix
```

```
  Full matrix:                 m[0:2, 1:3]:
  [[ 1,  2,  3,  4],          [[ 2,  3],
   [ 5,  6,  7,  8],           [ 6,  7]]
   [ 9, 10, 11, 12]]
         ↑  ↑
       col 1 to 2 (3 excluded)
   rows 0 to 1 (2 excluded)
```

> **Important:** NumPy slices return *views*, not copies. This means changes to a slice affect the original array:
>
> ```python
> a = np.array([10, 20, 30, 40, 50])
> b = a[1:4]
> b[0] = 999
> print(a)       # [10, 999, 30, 40, 50] — the original changed!
> ```
>
> This is intentional — it avoids copying large arrays and saves memory. If you need an independent copy, use `a[1:4].copy()`.

---

## 3.2.3 Boolean Indexing

This is one of NumPy's most powerful features — and it carries directly into Pandas, where you'll use it every day.

The idea: instead of specifying *which positions* to select, you specify a *condition*, and NumPy returns all elements where the condition is True.

```python
scores = np.array([45, 78, 92, 33, 67, 88, 51])

# Step 1: Create a boolean mask
mask = scores >= 60
print(mask)          # [False  True  True False  True  True False]

# Step 2: Use the mask to filter
print(scores[mask])  # [78 92 67 88] — only values where mask is True
```

The mask is an array of True/False values — the same length as the original. When you index with it, NumPy keeps only the elements where the mask is True.

**One-liner (how you'll usually write it):**

```python
passing = scores[scores >= 60]       # [78 92 67 88]
```

**Combining conditions:**

```python
# Use & for AND, | for OR, ~ for NOT
# MUST wrap each condition in parentheses — this is not optional
mid_range = scores[(scores >= 50) & (scores <= 80)]   # [78 67 51]
extreme   = scores[(scores < 40) | (scores > 85)]     # [33 92 88]
not_low   = scores[~(scores < 50)]                     # [78 92 67 88 51]
```

> **Common Mistake:** Using Python's `and` / `or` instead of `&` / `|` with arrays. Python's `and` checks truthiness of the *whole* array, not element-by-element. NumPy needs `&` and `|` for element-wise boolean operations.

> **Where this shows up:** When you write `df[df["age"] > 30]` in Pandas, that's boolean indexing — the exact same mechanism, inherited from NumPy. Mastering it here means you'll be fluent with data filtering in Pandas.

---

## 3.2.4 Fancy Indexing

**Fancy indexing** lets you select specific elements by passing an array of *indices*:

```python
a = np.array([10, 20, 30, 40, 50])

indices = [0, 2, 4]
print(a[indices])       # [10 30 50] — elements at positions 0, 2, 4

# Also works with 2D — pick specific rows
m = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

print(m[[0, 2]])        # [[1 2 3], [7 8 9]] — rows 0 and 2
```

Unlike slicing, fancy indexing returns a *copy*, not a view. Changes to the result don't affect the original.

> **Where this shows up:** When you shuffle a dataset and need to reorder rows — `X_shuffled = X[shuffle_indices]` — that's fancy indexing.

---

# 3.3 Operations

---

## 3.3.1 Broadcasting

Broadcasting is the mechanism that makes NumPy code concise and fast — and it's also the source of the sneakiest bugs. It deserves a careful look.

### Pass 1: Plain Language

You have a table of test scores — 4 students, 3 exams — and you want to add 5 bonus points to every score. Without broadcasting, you'd need a loop. With broadcasting, you just write:

```python
scores + 5
```

NumPy "broadcasts" the single number 5 to match the shape of the scores table, effectively pretending 5 is a table of the same size, filled with 5s.

That's broadcasting: NumPy automatically stretches a smaller array to match a bigger one, so you can combine them without writing loops.

### Pass 2: Technical — The Three Rules

When two arrays have different shapes, NumPy applies three rules to decide if they're compatible:

**Rule 1:** If the arrays have different numbers of dimensions, pad the smaller shape with 1s *on the left*.

**Rule 2:** If the sizes differ in any dimension, the array with size 1 in that dimension is *stretched* to match the other.

**Rule 3:** If the sizes differ and *neither* is 1 → error. Broadcasting is impossible.

**Example 1: Scalar + Array**

```python
a = np.array([1, 2, 3])        # shape (3,)
b = 10                          # shape ()  — a scalar

# Rule 1: pad b's shape → (1,) → (1,) vs (3,)
# Rule 2: stretch b from (1,) to (3,) → [10, 10, 10]
# Result: [11, 12, 13]     shape (3,)
```

**Example 2: Column + Row**

```python
col = np.array([[1],
                [2],
                [3]])           # shape (3, 1)

row = np.array([10, 20, 30])   # shape (3,) → Rule 1 pads to (1, 3)

# Now comparing (3, 1) vs (1, 3):
# Rule 2, axis 0: stretch row from 1 to 3
# Rule 2, axis 1: stretch col from 1 to 3
# Result shape: (3, 3)

result = col + row
print(result)
# [[11 21 31]
#  [12 22 32]
#  [13 23 33]]
```

```
  col (3×1)       row (1×3)          result (3×3)

  ┌───┐           ┌──────────┐       ┌──────────┐
  │ 1 │     +     │10  20  30│   =   │11  21  31│
  │ 2 │           └──────────┘       │12  22  32│
  │ 3 │           (stretched ↓)      │13  23  33│
  └───┘                              └──────────┘
  (stretched →)
```

**Example 3: Incompatible shapes**

```python
a = np.array([1, 2, 3])       # shape (3,)
b = np.array([1, 2])          # shape (2,)

# Comparing (3,) vs (2,): sizes differ and neither is 1 → ERROR
a + b    # ValueError: operands could not be broadcast together
```

**Broadcasting compatibility check — work right to left:**

```
  Shape A:  (8, 1, 6, 1)
  Shape B:      (7, 1, 5)
  --------------------------
  Padded B: (1, 7, 1, 5)     ← Rule 1: pad left with 1s
  
  Compare dimension by dimension (right to left):
  A:  1  vs  B:  5  →  stretch A to 5  ✓
  A:  6  vs  B:  1  →  stretch B to 6  ✓
  A:  1  vs  B:  7  →  stretch A to 7  ✓
  A:  8  vs  B:  1  →  stretch B to 8  ✓
  
  Result shape: (8, 7, 6, 5)
```

### Pass 3: Production Reality

Broadcasting makes standardization — the most common preprocessing step — a one-liner:

```python
# X has shape (10000, 50) — 10,000 samples, 50 features
# X.mean(axis=0) has shape (50,) — one mean per column
# X.std(axis=0)  has shape (50,) — one std per column

X_standardized = (X - X.mean(axis=0)) / X.std(axis=0)
# Broadcasting: (10000, 50) - (50,) → (50,) is broadcast to (10000, 50)
#               Each column gets its own mean subtracted
```

Without broadcasting, you'd need a loop over 50 columns. Broadcasting does it in one line, and it runs at C speed.

**The silent-failure trap:** Broadcasting always *tries* to make shapes work. Sometimes it succeeds when you didn't want it to:

```python
# Intended: add a bias term to each row
predictions = model_output + bias
# If bias has shape (1, 10) but you expected (10,), it still works
# But if bias accidentally has shape (10, 1), broadcasting produces
# a (10, 10) matrix instead of a (10,) vector — no error, wrong result

# Always verify:
print(f"predictions shape: {predictions.shape}")
```

> **Common Mistake:** Broadcasting silently succeeds even when you don't want it to. The fix is simple: always print `.shape` after operations involving arrays of different sizes. Build the habit now and it will save you hours of debugging later.

---

## 3.3.2 Element-wise Operations

The default in NumPy: operators work *element by element*.

```python
A = np.array([[1, 2],
              [3, 4]])

B = np.array([[5, 6],
              [7, 8]])

print(A + B)        # [[ 6,  8], [10, 12]]   — element-wise addition
print(A - B)        # [[-4, -4], [-4, -4]]
print(A * B)        # [[ 5, 12], [21, 32]]   — element-wise multiplication!
print(A / B)        # [[0.2, 0.33], [0.43, 0.5]]
print(A ** 2)       # [[ 1,  4], [ 9, 16]]   — element-wise square
print(np.sqrt(A))   # [[1.0, 1.41], [1.73, 2.0]]
print(np.exp(A))    # exponential of each element
print(np.log(A))    # natural log of each element
```

These are all **universal functions** (ufuncs) — they operate on every element simultaneously in compiled C code.

---

## 3.3.3 Matrix Operations

Everything you learned in Linear Algebra (Module 2a), now in code.

```python
A = np.array([[1, 2],
              [3, 4]])

B = np.array([[5, 6],
              [7, 8]])

# ━━━ Matrix multiplication ━━━
print(A @ B)             # [[19, 22], [43, 50]]
# or equivalently:
print(np.matmul(A, B))   # same result
print(np.dot(A, B))      # same for 2D (but @ is cleaner)

# ━━━ Transpose ━━━
print(A.T)               # [[1, 3], [2, 4]] — rows become columns

# ━━━ Inverse ━━━
print(np.linalg.inv(A))  # [[-2.0, 1.0], [1.5, -0.5]]

# ━━━ Determinant ━━━
print(np.linalg.det(A))  # -2.0

# ━━━ Eigenvalues ━━━
vals, vecs = np.linalg.eig(A)
print("Eigenvalues:", vals)    # [-0.372, 5.372]
```

> **Critical distinction that will haunt you if you forget it:**
>
> `*` is **element-wise** multiplication. Each element multiplied by the element in the same position.
>
> `@` is **matrix** multiplication. The dot product of rows and columns, following the rules from Linear Algebra.
>
> ```python
> A * B    # [[ 5, 12], [21, 32]]  ← element-wise
> A @ B    # [[19, 22], [43, 50]]  ← matrix multiplication
> ```
>
> Mixing them up is one of the most common bugs in ML code. If your neural network produces garbage, check this first.

**Solving linear systems — the right way:**

```python
# Solve Ax = b
A = np.array([[4, 7], [1, 2]])
b = np.array([1, 0])

# ❌ Mathematically correct but numerically fragile:
x = np.linalg.inv(A) @ b

# ✅ Numerically stable — use this:
x = np.linalg.solve(A, b)
```

`np.linalg.solve` uses specialized algorithms (LU decomposition) that are both faster and more numerically stable than computing the inverse explicitly.

---

## 3.3.4 Random Numbers

Randomness is woven into nearly every ML workflow — shuffling data, splitting train/test sets, initializing neural network weights, sampling from distributions.

```python
# ━━━ Set seed for reproducibility ━━━
np.random.seed(42)
# Same seed → same "random" numbers every time
# Critical for reproducible experiments

# ━━━ Uniform random numbers between 0 and 1 ━━━
print(np.random.rand(3))            # [0.374, 0.950, 0.731]
print(np.random.rand(2, 3))         # 2×3 matrix of random floats

# ━━━ Normal distribution (mean=0, std=1) ━━━
print(np.random.randn(3))           # [-0.138, 0.647, 1.523]
print(np.random.randn(2, 3))        # 2×3 matrix of normally distributed values

# ━━━ Random integers ━━━
print(np.random.randint(1, 7, size=10))     # 10 dice rolls (1 through 6)

# ━━━ Random choice from an array ━━━
print(np.random.choice(['red', 'blue', 'green'], size=5))
print(np.random.choice([10, 20, 30], size=3, replace=False))  # no repeats

# ━━━ Shuffle an array in place ━━━
a = np.array([1, 2, 3, 4, 5])
np.random.shuffle(a)
print(a)                             # [3, 1, 5, 2, 4] — randomized
```

**Why seeds matter:** In ML, you need reproducible experiments. If you change your model architecture and accuracy drops, you need to know whether that's because of your change or because the random train/test split was different. Setting a seed fixes the randomness so that only your intentional changes affect the result.

**The modern API — `np.random.default_rng()`:**

```python
rng = np.random.default_rng(seed=42)

print(rng.random(3))                    # uniform [0, 1)
print(rng.standard_normal(3))           # standard normal
print(rng.integers(1, 7, size=10))      # random integers
print(rng.choice([10, 20, 30], size=3)) # random choice
```

The new `Generator` API is recommended for new code — it produces higher-quality random numbers and avoids some subtle issues with the old `np.random.seed()` approach. Both work fine; you'll see both in codebases.

---

# 3.4 Scientific Computing

---

## 3.4.1 Linear Algebra Functions

NumPy's `linalg` module gives you the full linear algebra toolkit from Module 2a:

```python
A = np.array([[4, 7], [1, 2]])

np.linalg.inv(A)          # Inverse (if it exists)
np.linalg.det(A)          # Determinant
np.linalg.eig(A)          # Eigenvalues and eigenvectors
np.linalg.solve(A, b)     # Solve Ax = b (preferred over inv(A) @ b)
np.linalg.norm(v)          # Length (magnitude) of a vector
np.linalg.matrix_rank(A)  # Rank of a matrix
```

| Function | What it computes | Callback |
|----------|-----------------|----------|
| `inv(A)` | A⁻¹ such that A × A⁻¹ = I | Module 2a — Inverse |
| `det(A)` | Scalar measuring "how much A scales space" | Module 2a — Determinant |
| `eig(A)` | Directions (eigenvectors) and factors (eigenvalues) | Module 2a — Eigenvalues |
| `solve(A, b)` | x where Ax = b | Linear systems |
| `norm(v)` | √(v₁² + v₂² + ...) — the vector's length | Module 2a — Vector magnitude |

---

## 3.4.2 Statistics Functions

All the descriptive statistics from Module 2b — computed in a single function call on arrays of any size:

```python
data = np.array([23, 45, 12, 67, 34, 89, 56])

np.mean(data)              # 46.57  — average
np.median(data)            # 45.0   — middle value
np.std(data, ddof=1)       # 26.24  — sample standard deviation
np.var(data, ddof=1)       # 688.62 — sample variance
np.min(data)               # 12
np.max(data)               # 89
np.percentile(data, 75)    # 61.5   — 75th percentile (Q3)
np.percentile(data, [25, 50, 75])  # Q1, median, Q3 in one call
```

> **The `ddof=1` detail:** By default, `np.std()` and `np.var()` use `ddof=0` (population formula — divides by N). For sample statistics, set `ddof=1` (Bessel's correction — divides by N−1). Callback to Module 2b: you learned why N−1 is needed for unbiased estimates from samples.

---

## 3.4.3 The `axis` Parameter

The `axis` parameter is where many learners get confused — and where the confusion causes real bugs. It controls *which dimension gets collapsed* when you compute a statistic.

### Pass 1: Plain Language

Imagine a spreadsheet with students as rows and subjects as columns:

```
         Math  Science  English
Alice      80      90       70
Bob        60      85       75
Charlie    90      70       80
```

"Mean of each *column*" → average Math score, average Science score, average English score. You collapse the rows (students) and get one number per column.

"Mean of each *row*" → Alice's average, Bob's average, Charlie's average. You collapse the columns (subjects) and get one number per row.

### Pass 2: Technical

```python
m = np.array([[80, 90, 70],
              [60, 85, 75],
              [90, 70, 80]])

np.mean(m)               # 76.67  — mean of ALL elements (no axis)

np.mean(m, axis=0)       # [76.67, 81.67, 75.0] — mean of each COLUMN
                         # Collapsed axis 0 (rows) → one value per column

np.mean(m, axis=1)       # [80.0, 73.33, 80.0]  — mean of each ROW
                         # Collapsed axis 1 (columns) → one value per row
```

```
  axis=0: collapse rows (compute per column)

  [[80, 90, 70],      ↓     ↓      ↓
   [60, 85, 75],
   [90, 70, 80]]   → [76.67, 81.67, 75.0]

  Output shape: the row dimension disappears → (3,)  [was (3, 3)]


  axis=1: collapse columns (compute per row)

  [[80, 90, 70],  →  [80.0]
   [60, 85, 75],  →  [73.33]
   [90, 70, 80]]  →  [80.0]

  Output shape: the column dimension disappears → (3,)  [was (3, 3)]
```

**The shape rule:** `axis=k` removes dimension `k` from the shape. If the input has shape `(3, 4, 5)`:
- `axis=0` → result shape `(4, 5)`
- `axis=1` → result shape `(3, 5)`
- `axis=2` → result shape `(3, 4)`

### Pass 3: Production Reality

In real ML pipelines, `axis=0` is the workhorse. Datasets are organized as `(n_samples, n_features)` — rows are samples, columns are features. When you standardize:

```python
# X shape: (10000, 50) — 10,000 samples, 50 features
col_means = X.mean(axis=0)    # shape (50,) — one mean per feature
col_stds  = X.std(axis=0)     # shape (50,) — one std per feature

X_standardized = (X - col_means) / col_stds
# Broadcasting: (10000, 50) - (50,) → each column standardized independently
```

Getting the axis wrong here — using `axis=1` instead of `axis=0` — would compute the mean of each *sample* across features, which is usually meaningless. Your code would run without errors, your model would train on garbage, and you might not discover the mistake until much later.

> **Memory trick:** `axis=0` collapses the **first** dimension. For a 2D table, that's rows. So `axis=0` gives you one result *per column*. `axis=1` collapses columns, giving one result per row.

---

## 3.4.4 Performance: Vectorization

The single most important performance principle in NumPy: **never use Python loops when a vectorized operation exists.**

```python
data = np.random.randn(1_000_000)

# ❌ Slow — Python loop (≈ 500ms)
result = []
for x in data:
    result.append(x ** 2 + 2 * x + 1)

# ✅ Fast — vectorized (≈ 5ms, 100× faster)
result = data ** 2 + 2 * data + 1
```

**Conditional assignment — `np.where`:**

Instead of an if/else loop:

```python
ages = np.array([15, 22, 17, 30, 12])

# ❌ Slow
categories = []
for age in ages:
    categories.append("adult" if age >= 18 else "minor")

# ✅ Fast — vectorized conditional
categories = np.where(ages >= 18, "adult", "minor")
# ['minor', 'adult', 'minor', 'adult', 'minor']
```

`np.where(condition, value_if_true, value_if_false)` — the vectorized if/else.

**Other useful vectorized tools:**

```python
# Clip values to a range
salaries = np.array([20000, 50000, 150000, 300000])
clipped = np.clip(salaries, 25000, 200000)   # [25000, 50000, 150000, 200000]

# Cumulative sum
np.cumsum([1, 2, 3, 4])       # [1, 3, 6, 10]

# Sort
np.sort([3, 1, 4, 1, 5])      # [1, 1, 3, 4, 5]

# Unique values
np.unique([1, 2, 2, 3, 3, 3]) # [1, 2, 3]

# Argmax / argmin — index of the max/min value
scores = np.array([78, 92, 65, 88])
np.argmax(scores)              # 1 — position of 92
np.argmin(scores)              # 2 — position of 65
```

> **Where this shows up:** `np.argmax` is how classification models pick the predicted class. A model outputs probabilities `[0.1, 0.7, 0.2]` for three classes — `np.argmax` returns `1`, meaning class 1 is the prediction.

> **Trap — `np.vectorize`:** Despite the name, `np.vectorize` does NOT make code faster. It's a convenience wrapper that still loops in Python. If you need true speed, use NumPy's built-in ufuncs or broadcasting.

---

# 3.5 Practice

---

## 100+ NumPy Problems

Build muscle memory. Work through these in a Jupyter notebook — don't just read them.

**Level 1 — Creation & Inspection (15 problems)**

1. Create a 1D array of the first 20 even numbers (starting from 2).
2. Create a 5×5 identity matrix.
3. Create a 3×4 matrix filled with random integers between 1 and 100.
4. Find the shape, ndim, and dtype of each array above.
5. Create an array of 50 evenly spaced values between 0 and 2π.
6. Create a 10-element array of all 7s.
7. Create a 3×3 matrix with values 1 through 9.
8. Create a 1D array from 10 to 1 (descending).
9. Create a 4×4 matrix of zeros, then set the diagonal to `[1, 2, 3, 4]`.
10. Create a random 5×5 matrix and find its data type.
11. Convert an array of integers to floats.
12. Create a 2×3×4 array of ones.
13. Create an array where every 3rd value from 0 to 30 is selected.
14. Generate 100 random numbers from a standard normal distribution.
15. Create a Boolean array of length 10 alternating True and False.

**Level 2 — Indexing & Slicing (15 problems)**

16. Extract the last 3 elements of a 1D array.
17. Extract the diagonal of a 5×5 random matrix.
18. Reverse a 1D array (without using Python's `reversed`).
19. Extract every other column from a 4×6 matrix.
20. Use boolean indexing to find all values > 50 in a random array.
21. Replace all negative values in an array with zero.
22. Extract the second row and third column of a 3×4 matrix.
23. Select rows 1 and 3 from a 5×3 matrix using fancy indexing.
24. Create a 5×5 matrix and extract the 2×2 submatrix from the bottom-right corner.
25. Given an array of exam scores, find all scores between 60 and 80 (inclusive).
26. Set all values greater than 90 in an array to 90 (capping).
27. Extract every other element from a 2D array (both dimensions).
28. Use `np.where` to replace values below the mean with -1 and above with +1.
29. Find the indices of all values equal to the maximum.
30. Create a boolean mask for values within 1 standard deviation of the mean.

**Level 3 — Operations & Broadcasting (20 problems)**

31. Add 10 to every element of a 3×4 matrix.
32. Subtract the column mean from every element in a matrix (center each column).
33. Normalize a matrix: subtract column means, divide by column stds.
34. Compute the dot product of two random vectors of length 100.
35. Multiply a 3×4 matrix by a 4×2 matrix (matrix multiplication).
36. Verify that A × A⁻¹ = I for a random invertible 3×3 matrix.
37. Compute the Euclidean distance between two vectors.
38. Add a row vector [1, 2, 3] to every row of a 5×3 matrix.
39. Multiply each row of a matrix by a different scalar.
40. Compute the outer product of two vectors.
41. Create a multiplication table (10×10) using broadcasting.
42. Given two arrays of shapes (3, 1) and (1, 4), predict the result shape, then verify.
43. Standardize a dataset: for each column, compute (x − mean) / std.
44. Compute element-wise maximum of two arrays.
45. Compute the pairwise difference between all elements of two 1D arrays (result should be 2D).
46. Apply the sigmoid function 1/(1 + e^(-x)) to an array.
47. Compute the softmax of a 1D array.
48. Create a distance matrix: given n points in 2D, compute all pairwise distances.
49. Verify broadcasting rules: try adding arrays of shapes (3, 4) and (4,), (3, 4) and (3,).
50. Compute the cosine similarity between two vectors.

**Level 4 — Statistics & Linear Algebra (20 problems)**

51. Compute mean, std, min, max along each axis of a 2D array.
52. Find the row with the highest sum in a matrix.
53. Compute the correlation matrix of a 5-column random dataset.
54. Count how many values are within 1 standard deviation of the mean.
55. Simulate rolling two dice 10,000 times and compute the distribution of sums.
56. Compute the covariance matrix of a random 100×5 dataset.
57. Find the eigenvalues and eigenvectors of a 3×3 matrix.
58. Solve the system of equations: 2x + y = 5, x - y = 1.
59. Compute the rank of a matrix.
60. Verify that eigenvector decomposition works: A = V × diag(λ) × V⁻¹.
61. Generate 1000 samples from a normal distribution with mean=50, std=10, then verify the statistics.
62. Compute the 25th, 50th, and 75th percentiles of an array.
63. Find the index of the value closest to a given target.
64. Compute a running/moving average of a 1D array with window size 5.
65. Generate random data that follows a binomial distribution, then compute its mean and variance.
66. Compute the determinant of a 4×4 matrix.
67. Create a diagonal matrix from a vector, then extract the diagonal back.
68. Compute the Frobenius norm of a matrix.
69. Implement linear regression: solve for weights w in Xw = y using `np.linalg.lstsq`.
70. Simulate the Central Limit Theorem: take means of samples from a uniform distribution, show they're normally distributed.

> Continue building to 100+ problems. The goal is fluency — knowing the right function without looking it up. Resources: [100 NumPy Exercises](https://github.com/rougier/numpy-100) and similar collections on Kaggle.

---

# Common Mistakes

| Mistake | Why It Hurts | The Fix |
|---------|-------------|---------|
| Using `*` for matrix multiplication | Gets element-wise product, not matrix product | Use `@` or `np.matmul()` |
| Forgetting `axis` in aggregation functions | `np.mean(X)` averages everything into one number | Specify `axis=0` (per column) or `axis=1` (per row) |
| Confusing `(5,)` with `(5, 1)` or `(1, 5)` | Different behaviors in matrix operations and broadcasting | Check `.shape` explicitly |
| Modifying a slice and expecting the original unchanged | Slices are views — changes propagate | Use `.copy()` when you need independence |
| Using `np.vectorize` expecting C-level speed | It's still a Python loop under the hood | Use built-in ufuncs and broadcasting |
| Using `ddof=0` for sample statistics | Underestimates variance/std from a sample | Use `ddof=1` for sample statistics |
| Not setting a random seed | Results change every run, can't reproduce bugs | Always `np.random.seed()` or use `default_rng(seed=)` |
| Broadcasting producing wrong shape silently | No error, just wrong results | Print `.shape` after every operation during debugging |

---

# Interview Insights

## Beginner

**Q: What's the difference between a Python list and a NumPy array?**
> Lists are flexible (mixed types, scattered memory) but slow for numerical operations. NumPy arrays are homogeneous (one type), stored contiguously in memory, and support vectorized operations — making them 50–100× faster for math. Every ML library is built on NumPy arrays.

**Q: What does `.shape` tell you?**
> It's a tuple showing the size along each dimension. `(100, 5)` means 100 rows and 5 columns. It's the first thing you check when debugging any array operation.

## Intermediate

**Q: Explain broadcasting in NumPy.**
> Broadcasting lets NumPy operate on arrays of different shapes by stretching the smaller one. Rules: compare dimensions right-to-left; sizes must match or one must be 1. Example: standardizing a dataset — subtract a (50,) mean vector from a (10000, 50) matrix. The mean is broadcast across all 10,000 rows.

**Q: When would you use `np.linalg.solve` instead of computing the inverse?**
> Always, when solving Ax = b. `solve` is faster and numerically more stable. Computing the inverse explicitly can amplify floating-point errors, especially for ill-conditioned matrices.

## Senior

**Q: A colleague's NumPy code is slower than expected despite being "vectorized." What would you check?**
> Common culprits: (1) unnecessary copies from fancy indexing where slicing would work, (2) repeated concatenation (each `np.concatenate` allocates new memory — pre-allocate instead), (3) using `np.vectorize` which is syntactic sugar over a Python loop, (4) not using appropriate dtypes (float64 when float32 suffices), (5) array creation inside a loop instead of pre-allocation.

---

# Key Takeaways

1. NumPy arrays store data in **contiguous memory** and use **vectorized C code** — 50–100× faster than Python lists for numerical work.
2. **Shape** is the most important attribute. Check it constantly. Shape `(5,)` ≠ `(5, 1)` ≠ `(1, 5)`.
3. **Reshape** rearranges data without changing values. Total elements must stay the same. Use `-1` to let NumPy compute one dimension.
4. **Boolean indexing** (`arr[arr > 5]`) filters arrays by condition — this is the foundation for data filtering in Pandas.
5. **Broadcasting** stretches smaller arrays to match larger ones. Three rules: pad with 1s on left, stretch 1s to match, error if neither is 1.
6. `*` is element-wise. `@` is matrix multiplication. Never confuse them.
7. **`axis=0`** collapses rows (one result per column). **`axis=1`** collapses columns (one result per row).
8. **Never use Python loops** when a vectorized operation exists. Use `np.where` for conditional logic, built-in ufuncs for math.
9. **Set a random seed** for reproducible experiments.
10. Everything from Linear Algebra and Statistics (Modules 2a–2b) has a NumPy function — `linalg.solve`, `linalg.eig`, `np.mean`, `np.std`, `np.corrcoef`.

---

## What's Coming Next

**Module 3b: Pandas for Data Science** — NumPy handles raw numerical arrays brilliantly, but real datasets aren't just grids of numbers. They have column names, mixed types (names are strings, ages are integers, prices are floats), missing values, and operations like "group by city and compute the average salary." Pandas builds on top of NumPy to handle all of this. Every DataFrame is built on NumPy arrays under the hood — so everything you just learned still applies.

---

### Carry forward to next module

New terms defined in this chapter: NumPy (library for fast numerical computing in Python, built on C), ndarray (n-dimensional array — NumPy's core data structure, contiguous memory block of homogeneous numbers), Vectorized operation (operation applied to an entire array at once via compiled C code, no Python loops), Contiguous memory (data stored end-to-end in memory, enabling fast CPU cache access), dtype (data type of array elements — int64, float64, float32, etc.), ndim (number of dimensions/axes an array has), Shape (tuple describing the size along each dimension, e.g. (3, 4) = 3 rows × 4 columns), Reshape (reinterpreting an array's data into a different shape without changing values; total elements must stay the same), View (a reference to the same underlying data — modifying a view modifies the original), Copy (an independent duplicate of the data — changes don't propagate), Broadcasting (NumPy's rules for stretching smaller arrays to match larger ones: pad shape with 1s on left, stretch size-1 dimensions, error if neither is 1), Boolean indexing / mask (using a True/False array to filter elements), Fancy indexing (using an integer array to select specific elements by position — returns a copy), axis parameter (specifies which dimension to collapse: axis=0 collapses rows, axis=1 collapses columns), Element-wise operation (operation applied independently to each element: +, -, *, /, **), Matrix multiplication / @ operator (dot-product-based multiplication following linear algebra rules, distinct from element-wise *), ufunc / universal function (NumPy function that operates element-wise on arrays at C speed), np.where (vectorized conditional: np.where(cond, if_true, if_false)), Seed / np.random.seed (fixes the random number generator's state for reproducibility), np.linalg (NumPy's linear algebra module: inv, det, eig, solve, norm).
Notation established: `np` for NumPy, `axis=0` for column-wise / collapse rows, `axis=1` for row-wise / collapse columns, `@` for matrix multiplication, `ddof=1` for sample statistics (Bessel's correction), `.shape` / `.ndim` / `.dtype` as primary inspection attributes.
