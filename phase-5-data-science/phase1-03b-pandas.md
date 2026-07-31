---
title: "Pandas for Data Science"
phase: "Phase 1: Data Science Foundations — Module 3b of 10 (Python: Pandas)"
prerequisites: "Data Literacy (Module 1), Mathematics (Module 2), NumPy (Module 3a)"
estimated_read_time: "1–2 weeks"
learning_objectives:
  - "Create, inspect, and navigate Series and DataFrames — and explain how they relate to NumPy arrays"
  - "Load data from CSV, Excel, SQL, and JSON — handling messy real-world files with appropriate parameters"
  - "Merge, join, and concatenate DataFrames confidently — and diagnose shape explosions from bad joins"
  - "Use groupby, pivot, melt, apply, and lambda to reshape and transform data for any analysis"
  - "Filter, sort, and select data fluently with loc, iloc, boolean indexing, and query — and know when to use which"
---

# Module 3b — Pandas for Data Science

---

NumPy gave you speed. You can crunch a million numbers in milliseconds, compute means along any axis, broadcast operations across entire arrays — all without a single Python loop.

But try loading a real dataset and the cracks show immediately.

Open any CSV file from a real project and you'll find: a "Name" column (strings), an "Age" column (integers), a "Salary" column (floats), a "Hire Date" column (dates), and a "Department" column (categories). Some cells are blank. Some rows are duplicated. The column headers have trailing spaces. And you need to compute the average salary *by department*, *for employees hired after 2020*, *excluding interns*.

NumPy can't do this. It stores one data type per array — you can't mix strings and numbers in the same structure. It has no concept of column names. It doesn't know what a missing value is. And "group by department" isn't an operation it supports.

**Pandas** (short for "Panel Data," a term from econometrics) is built directly on top of NumPy. Under the hood, every column in a Pandas table is a NumPy array. But Pandas wraps those arrays with *labels* (column names, row indices), *mixed-type support* (different columns can have different dtypes), *missing-value handling* (NaN), and a rich API for the operations you actually need: filtering, grouping, merging, reshaping, and more.

This is arguably the single most-used tool in the entire data science workflow. A data scientist who can't use Pandas fluently is like a writer who can't type — technically possible, but painfully slow and error-prone.

---

# 3.2 Core Objects

---

## 3.2.1 Series

A **Series** is a labeled 1D array — think of it as one column of a spreadsheet, with a name for each row.

```python
import pandas as pd

ages = pd.Series([25, 30, 22, 28], index=["Alice", "Bob", "Charlie", "Diana"])
print(ages)
# Alice      25
# Bob        30
# Charlie    22
# Diana      28
# dtype: int64
```

A Series = a NumPy array + an index. The data is stored as a NumPy array under the hood (you can access it with `ages.values` or `ages.to_numpy()`), but the index adds labels that let you access elements by name:

```python
print(ages["Bob"])       # 30 — access by label
print(ages[1])           # 30 — access by position (still works)
print(ages.mean())       # 26.25 — NumPy-style operations work directly
print(ages.dtype)        # int64 — same dtypes as NumPy
```

You'll rarely create Series manually. They appear naturally whenever you select a single column from a DataFrame.

---

## 3.2.2 DataFrame

The **DataFrame** is the central object in data science. Everything else orbits around it.

### Pass 1: Plain Language

A DataFrame is a spreadsheet in Python. It has rows, columns, headers, and cells — just like what you see in Excel or Google Sheets. But instead of clicking and dragging, you manipulate it with code. And instead of maxing out at a million rows, a DataFrame handles tens of millions (and with the right techniques, hundreds of millions).

### Pass 2: Technical

A DataFrame is a 2D labeled data structure with:
- **Columns** — each is a Series (a NumPy array with a name)
- **Index** — labels for each row (defaults to 0, 1, 2, ...)
- **Mixed types** — each column can have a different dtype (int, float, string, datetime, etc.)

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

**The inspection toolkit — your first five commands on any new DataFrame:**

```python
print(df.shape)        # (4, 4)   — 4 rows, 4 columns
print(df.dtypes)       # data type of each column
print(df.info())       # summary: columns, non-null counts, dtypes, memory usage
print(df.describe())   # statistics for numeric columns: count, mean, std, min, quartiles, max
print(df.head(3))      # first 3 rows (default is 5)
```

`df.info()` is *the* first command you run on any dataset. It tells you, in one glance: how many rows, how many columns, which columns have missing values, and what types each column is. More than half of all data bugs can be caught by reading `df.info()` carefully.

```python
# Other useful inspection methods
print(df.tail(3))          # last 3 rows
print(df.columns)          # column names
print(df.index)            # row labels
print(df.values)           # underlying NumPy array (2D)
print(df.nunique())        # number of unique values per column
print(df["City"].value_counts())  # frequency count for a column
```

### Pass 3: Production Reality

In real pipelines, you rarely construct DataFrames from dictionaries. You load them from files:

```python
df = pd.read_csv("customer_data.csv")
print(df.shape)       # (250000, 47) — a quarter million rows, 47 features
print(df.info())      # Are there nulls? Mixed types? Memory usage?
print(df.head())      # Does it look right? Headers correct? Data sensible?
```

This load-inspect-validate cycle happens at the start of every data science task. Skipping it is how people build models on corrupted data and don't discover it until production.

> **Callback to NumPy:** A DataFrame column is a Series, which wraps a NumPy array. When you write `df["Age"].mean()`, Pandas calls `np.mean()` on the underlying array. When you write `df["Age"].values`, you get back a raw NumPy array. The speed you learned in Module 3a is still there — Pandas just adds a more convenient interface on top.

---

## 3.2.3 Selecting Columns

```python
# Single column — returns a Series
print(df["Age"])
# 0    25
# 1    30
# 2    22
# 3    28
# Name: Age, dtype: int64

# Multiple columns — returns a DataFrame
print(df[["Name", "Salary"]])
#       Name  Salary
# 0    Alice   50000
# 1      Bob   70000
# 2  Charlie   45000
# 3    Diana   65000
```

> **Common Mistake:** `df["Age"]` returns a Series. `df[["Age"]]` (double brackets) returns a DataFrame with one column. They look similar when printed, but behave differently in operations. If a function expects a DataFrame and you pass a Series (or vice versa), you'll get confusing errors. Check the type.

**Adding new columns:**

```python
# From a calculation
df["Salary_Monthly"] = df["Salary"] / 12

# From a condition
df["Senior"] = df["Age"] >= 28

# From an external list (must match length)
df["Rating"] = [4.5, 3.8, 4.2, 4.0]
```

**Removing columns:**

```python
df = df.drop(columns=["Rating"])              # drop one column
df = df.drop(columns=["Rating", "Senior"])    # drop multiple
```

---

# 3.3 Reading Data

---

Real data lives in files and databases, not Python dictionaries. Pandas can read from dozens of formats. Here are the ones you'll use daily.

## 3.3.1 CSV

CSV (Comma-Separated Values) is the most common format in data science. Simple, universal, and easy to break.

```python
# Basic read
df = pd.read_csv("sales_data.csv")
```

Real-world CSVs are messy. Here are the parameters that save you:

```python
df = pd.read_csv(
    "messy_data.csv",
    sep=",",                        # delimiter — use "\t" for TSV files
    header=0,                       # which row is the header (0 = first row)
    names=["id", "name", "value"],  # override column names entirely
    na_values=["NA", "N/A", "", "null", "-"],  # treat these as missing
    parse_dates=["order_date"],     # auto-parse these columns as datetime
    dtype={"zip_code": str},        # force specific types (zip codes aren't numbers!)
    usecols=["id", "name", "value"],# read only these columns (saves memory)
    nrows=1000,                     # read only first 1000 rows (for exploration)
    encoding="utf-8"                # handle non-ASCII characters
)
```

| Parameter | Problem it solves |
|-----------|------------------|
| `sep` | File uses tabs, semicolons, or pipes instead of commas |
| `na_values` | Missing data represented as "NA", "N/A", empty string, etc. |
| `parse_dates` | Date columns loaded as strings instead of datetime objects |
| `dtype` | Zip codes, phone numbers, IDs treated as numbers (leading zeros lost) |
| `usecols` | File has 200 columns but you only need 5 |
| `nrows` | File has 50 million rows; you want a quick look first |
| `encoding` | File has accented characters, Chinese/Arabic text, etc. |

> **Common Mistake:** Loading zip codes or phone numbers without `dtype=str`. The integer `01onal` loses its leading zero and becomes `1234` instead of `01234`. Once lost, you can't get it back.

**Reading large files in chunks:**

```python
# When the file is too large for memory
chunks = pd.read_csv("huge_file.csv", chunksize=50000)
for chunk in chunks:
    # Process each 50,000-row chunk
    process(chunk)
```

## 3.3.2 Excel

```python
df = pd.read_excel("report.xlsx", sheet_name="Sheet1")

# Read a specific range
df = pd.read_excel("report.xlsx", sheet_name="Sales", header=2, usecols="B:F")
```

> **Note:** Excel files need the `openpyxl` library installed (`pip install openpyxl`). CSVs don't need any extra libraries — one reason CSVs are preferred in data pipelines.

## 3.3.3 SQL

```python
import sqlite3

conn = sqlite3.connect("company.db")
df = pd.read_sql("SELECT * FROM employees WHERE department = 'Sales'", conn)
conn.close()
```

You can pass any valid SQL query. This means you can do filtering, joining, and aggregation in SQL *before* loading into Pandas — useful when the database is too large to load entirely.

## 3.3.4 JSON

```python
df = pd.read_json("api_response.json")

# For nested JSON, you may need:
import json
with open("nested.json") as f:
    data = json.load(f)
df = pd.json_normalize(data, record_path=["results"])
```

## 3.3.5 Writing Data

```python
df.to_csv("output.csv", index=False)          # index=False avoids saving row numbers
df.to_excel("output.xlsx", index=False)
df.to_json("output.json", orient="records")
```

> **Always pass `index=False` when saving to CSV** unless you specifically need the row index. Otherwise you get an unnamed extra column of numbers when you read it back.

| Function | Format | Key Parameters |
|----------|--------|---------------|
| `read_csv()` | CSV, TSV | `sep`, `header`, `na_values`, `parse_dates`, `dtype`, `usecols`, `nrows` |
| `read_excel()` | .xlsx, .xls | `sheet_name`, `header`, `usecols` |
| `read_sql()` | SQL query | Connection object, query string |
| `read_json()` | JSON | `orient`, or use `json_normalize` for nested data |

---

# 3.4 Selection: loc, iloc, and Filtering

---

This section is an interview staple and a daily-use skill. Three tools, three use cases — and mixing them up causes bugs that are hard to spot.

## 3.4.1 `loc` — Label-Based Selection

`loc` selects by **labels** (the actual names of rows and columns). Both endpoints are **inclusive**.

```python
df = pd.DataFrame({
    "Name":   ["Alice", "Bob", "Charlie", "Diana", "Eve"],
    "Age":    [25, 30, 22, 28, 35],
    "Salary": [50000, 70000, 45000, 65000, 80000]
})

# Single cell
df.loc[0, "Name"]              # "Alice" — row label 0, column "Name"

# Single row (returns a Series)
df.loc[2]                       # Charlie's entire row

# Row range (INCLUSIVE on both ends)
df.loc[1:3]                     # Rows labeled 1, 2, AND 3

# Specific rows and columns
df.loc[0:2, ["Name", "Salary"]]
#      Name  Salary
# 0   Alice   50000
# 1     Bob   70000
# 2  Charlie  45000

# All rows, specific columns
df.loc[:, "Age"]               # All ages (same as df["Age"])
```

## 3.4.2 `iloc` — Position-Based Selection

`iloc` selects by **integer position** (0-indexed). The end is **exclusive** — just like Python lists and NumPy slicing.

```python
# Single cell
df.iloc[0, 0]                  # "Alice" — row 0, column 0

# Row range (EXCLUSIVE end — like Python/NumPy)
df.iloc[1:3]                   # Rows at positions 1 and 2 (NOT 3)

# Specific rows and columns by position
df.iloc[0:2, [0, 2]]          # First 2 rows, columns 0 and 2
#    Name  Salary
# 0  Alice  50000
# 1  Bob    70000

# Last row
df.iloc[-1]                    # Eve's row
```

## 3.4.3 The Critical Difference

```python
df.loc[1:3]       # Rows with LABELS 1, 2, 3 — three rows (inclusive)
df.iloc[1:3]      # Rows at POSITIONS 1, 2   — two rows (exclusive end)
```

With the default integer index (0, 1, 2, ...), labels and positions happen to be the same numbers. This makes it easy to confuse `loc` and `iloc` and not notice — until the index changes:

```python
# After filtering or sorting, the index may not be 0, 1, 2, ...
filtered = df[df["Age"] > 25]
print(filtered.index)    # [1, 3, 4] — original row labels preserved

filtered.loc[3]          # ✅ Diana's row (label 3 exists)
filtered.iloc[3]         # ❌ IndexError — only 3 rows, positions 0, 1, 2
```

> **Rule of thumb:** Use `loc` when you know the row/column *names*. Use `iloc` when you know the *positions*. When in doubt, `loc` is safer for labeled data.

| | `loc` | `iloc` |
|---|---|---|
| **Selects by** | Labels (names) | Integer positions |
| **End point** | Inclusive | Exclusive |
| **Column reference** | Column names | Column numbers |
| **After filtering** | Uses original labels | Uses new positions (0, 1, 2...) |
| **Use when** | You know row/column names | You know row/column numbers |

## 3.4.4 Boolean Filtering

This is boolean indexing from NumPy, applied to DataFrames. You'll use it more than any other selection method.

```python
# All employees in Mumbai
mumbai = df[df["City"] == "Mumbai"]

# Salary above 50000
high_earners = df[df["Salary"] > 50000]

# Multiple conditions — use & (and), | (or), ~ (not)
# MUST wrap each condition in parentheses
senior_mumbai = df[(df["City"] == "Mumbai") & (df["Age"] > 25)]
not_delhi = df[df["City"] != "Delhi"]
```

**How it works under the hood:**

```python
# Step 1: The condition creates a boolean Series
mask = df["Salary"] > 50000
print(mask)
# 0    False
# 1     True
# 2    False
# 3     True
# 4     True

# Step 2: The boolean Series filters the DataFrame
print(df[mask])    # only rows where mask is True
```

> **Callback to NumPy:** This is identical to `arr[arr > 50]` from Module 3a. Pandas inherited this mechanism directly from NumPy.

## 3.4.5 `query()` — Readable Filtering

For complex conditions, `query()` is often more readable:

```python
# These are equivalent:
df[(df["Age"] > 25) & (df["City"] == "Mumbai")]
df.query("Age > 25 and City == 'Mumbai'")

# query() with variables
min_age = 25
df.query("Age > @min_age")    # @ references Python variables
```

`query()` uses a string expression — easier to read for complex conditions, and slightly faster for large DataFrames.

---

# 3.5 Combining Data

---

Real-world data almost never lives in a single table. Customer information is in one table, their orders in another, product details in a third. You need to combine them — and doing it wrong is one of the easiest ways to corrupt an analysis.

## 3.5.1 Merge — SQL-Style Joins

**Merge** combines two DataFrames by matching values in a shared column — exactly like SQL joins.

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

# Inner join — only rows that match in BOTH tables
merged = pd.merge(customers, orders, on="cust_id", how="inner")
print(merged)
#    cust_id   name  order_id  amount
# 0        1  Alice       101     500
# 1        2    Bob       102     300
# 2        2    Bob       103     450
```

Notice: Charlie (cust_id=3) has no orders → dropped. Customer 4 has an order but isn't in the customers table → dropped. Only matching rows survive an inner join.

```
  Customers              Orders                Inner Join Result
  ┌────┬─────────┐       ┌─────┬────┬──────┐   ┌────┬───────┬─────┬──────┐
  │ id │ name    │       │oid  │ id │ amt  │   │ id │ name  │ oid │ amt  │
  ├────┼─────────┤       ├─────┼────┼──────┤   ├────┼───────┼─────┼──────┤
  │  1 │ Alice   │──────→│ 101 │  1 │  500 │   │  1 │ Alice │ 101 │  500 │
  │  2 │ Bob     │──┬───→│ 102 │  2 │  300 │   │  2 │ Bob   │ 102 │  300 │
  │  3 │ Charlie │  └───→│ 103 │  2 │  450 │   │  2 │ Bob   │ 103 │  450 │
  └────┴─────────┘       │ 104 │  4 │  200 │   └────┴───────┴─────┴──────┘
       ↑                 └─────┴────┴──────┘
  Charlie dropped               ↑
  (no matching order)       Customer 4 dropped
                           (no matching customer)
```

**The four join types:**

| `how=` | SQL equivalent | What it keeps |
|--------|---------------|---------------|
| `"inner"` | INNER JOIN | Only rows that match in both tables |
| `"left"` | LEFT JOIN | All rows from left table + matching right rows (NaN if no match) |
| `"right"` | RIGHT JOIN | All rows from right table + matching left rows (NaN if no match) |
| `"outer"` | FULL OUTER JOIN | All rows from both tables (NaN where no match) |

```python
# Left join — keep all customers, even if they have no orders
left_merged = pd.merge(customers, orders, on="cust_id", how="left")
print(left_merged)
#    cust_id     name  order_id  amount
# 0        1    Alice     101.0   500.0
# 1        2      Bob     102.0   300.0
# 2        2      Bob     103.0   450.0
# 3        3  Charlie       NaN     NaN    ← Charlie kept, no orders → NaN
```

**When column names differ between tables:**

```python
pd.merge(customers, orders, left_on="customer_id", right_on="cust_id", how="inner")
```

**The shape-explosion trap — many-to-many joins:**

```python
# If both tables have duplicate keys, the merge produces the cartesian product
# Table A: cust_id [1, 1] — 2 rows with id=1
# Table B: cust_id [1, 1, 1] — 3 rows with id=1
# Inner join: 2 × 3 = 6 rows for id=1 alone!
```

> **Common Mistake:** Always check `.shape` after a merge. If the result has *more* rows than either input table, you probably have an unintentional many-to-many join. This silently inflates counts, averages, and sums.

```python
print(f"Before: {customers.shape}, {orders.shape}")
print(f"After merge: {merged.shape}")
# If after > before in unexpected ways → investigate
```

## 3.5.2 Join — Merge on Index

`join()` is a convenience method that merges on the *index* instead of a column:

```python
df1 = pd.DataFrame({"A": [1, 2, 3]}, index=["x", "y", "z"])
df2 = pd.DataFrame({"B": [4, 5, 6]}, index=["x", "y", "w"])

df1.join(df2, how="left")
#    A    B
# x  1  4.0
# y  2  5.0
# z  3  NaN    ← "z" not in df2 → NaN
```

In practice, `merge()` is more common because you usually want to join on a column, not the index.

## 3.5.3 Concat — Stacking DataFrames

`concat` stacks DataFrames together — vertically (more rows) or horizontally (more columns).

```python
df1 = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
df2 = pd.DataFrame({"A": [5, 6], "B": [7, 8]})

# Stack vertically — add more rows (axis=0, the default)
vertical = pd.concat([df1, df2], axis=0, ignore_index=True)
#    A  B
# 0  1  3
# 1  2  4
# 2  5  7
# 3  6  8

# Stack horizontally — add more columns (axis=1)
horizontal = pd.concat([df1, df2], axis=1)
#    A  B  A  B
# 0  1  3  5  7
# 1  2  4  6  8
```

> **Use `ignore_index=True`** when concatenating vertically. Without it, both DataFrames keep their original indices (0, 1, 0, 1), leading to duplicate index values that cause confusing behavior later.

**When to use which:**

| Operation | Use when | Key difference |
|-----------|----------|---------------|
| `merge()` | Combining tables with a shared column (like SQL joins) | Matches on values in a column |
| `join()` | Combining tables on their index | Convenience wrapper for merge-on-index |
| `concat()` | Stacking same-shaped tables (e.g., monthly files) | No matching — just glues them together |

> **Where this shows up:** In production ML pipelines, features are often spread across multiple database tables — user demographics in one, transaction history in another, engagement metrics in a third. Merging them correctly is a core data engineering skill. Getting a join wrong can cause data leakage (test data bleeding into training), duplicated rows (inflated metrics), or dropped rows (biased samples).

---

# 3.6 Transformations

---

## 3.6.1 Sorting

```python
# Sort by one column
df.sort_values("Salary", ascending=False)           # highest salary first

# Sort by multiple columns
df.sort_values(["City", "Age"], ascending=[True, False])
# First by city (A→Z), then within each city by age (oldest first)

# Sort by index
df.sort_index()
```

> **Note:** `sort_values()` returns a new DataFrame by default — the original is unchanged. To modify in place, pass `inplace=True`. But in practice, chaining (assigning the result back) is preferred over `inplace` for clarity.

---

## 3.6.2 GroupBy — Split-Apply-Combine

This is one of the most powerful operations in Pandas. If you've used SQL's `GROUP BY`, this is the same idea — but more flexible.

**The concept:** You *split* the data into groups based on a column, *apply* a function to each group, and *combine* the results back into a single table.

```python
df = pd.DataFrame({
    "City":   ["Mumbai", "Delhi", "Mumbai", "Bangalore", "Delhi"],
    "Dept":   ["Sales", "Sales", "Engineering", "Sales", "Engineering"],
    "Salary": [50000, 70000, 45000, 65000, 80000]
})

# Average salary by city
df.groupby("City")["Salary"].mean()
# City
# Bangalore    65000.0
# Delhi        75000.0
# Mumbai       47500.0
```

```
  Split                          Apply (mean)         Combine

  Mumbai:    [50000, 45000]  →   47500.0         ┐
  Delhi:     [70000, 80000]  →   75000.0         ├→  Result
  Bangalore: [65000]         →   65000.0         ┘
```

**Multiple aggregations at once:**

```python
df.groupby("City")["Salary"].agg(["mean", "max", "min", "count"])
#              mean    max    min  count
# Bangalore  65000  65000  65000      1
# Delhi      75000  80000  70000      2
# Mumbai     47500  50000  45000      2
```

**Named aggregations — cleaner, more readable:**

```python
df.groupby("City").agg(
    avg_salary=("Salary", "mean"),
    max_salary=("Salary", "max"),
    headcount=("Salary", "count")
)
```

**Grouping by multiple columns:**

```python
df.groupby(["City", "Dept"])["Salary"].mean()
# City        Dept
# Bangalore   Sales          65000.0
# Delhi       Engineering    80000.0
#             Sales          70000.0
# Mumbai      Engineering    45000.0
#             Sales          50000.0
```

**`transform` vs `agg` — adding group statistics back to each row:**

`agg` reduces each group to a single value. `transform` returns a result the *same size* as the input — it broadcasts the group result back to every row in that group.

```python
# Add a column: each employee's salary relative to their city's average
df["city_avg"] = df.groupby("City")["Salary"].transform("mean")
df["salary_vs_avg"] = df["Salary"] - df["city_avg"]
```

This is how you compute things like "how does each employee compare to their city's average?" without a manual merge.

> **Where this shows up:** GroupBy is the foundation of feature engineering in ML. "Average transaction amount per customer," "number of logins in the last 30 days per user," "standard deviation of sensor readings per device" — all are groupby operations that become model features.

---

## 3.6.3 Pivot — Long to Wide

**Pivot** reshapes data from long format (many rows, few columns) to wide format (fewer rows, more columns).

```python
sales = pd.DataFrame({
    "Month":   ["Jan", "Jan", "Feb", "Feb"],
    "Product": ["A", "B", "A", "B"],
    "Revenue": [100, 200, 150, 250]
})

sales.pivot(index="Month", columns="Product", values="Revenue")
# Product    A    B
# Month
# Feb      150  250
# Jan      100  200
```

```
  Long format (original):        Wide format (pivoted):

  Month | Product | Revenue      Month |  A  |  B
  ------+---------+--------      ------+-----+----
  Jan   |    A    |   100   →    Jan   | 100 | 200
  Jan   |    B    |   200        Feb   | 150 | 250
  Feb   |    A    |   150
  Feb   |    B    |   250
```

If the long format has duplicate combinations (e.g., two entries for Jan + Product A), `pivot` will raise an error. Use `pivot_table` instead — it can aggregate duplicates:

```python
df.pivot_table(index="Month", columns="Product", values="Revenue", aggfunc="sum")
```

---

## 3.6.4 Melt — Wide to Long

**Melt** is the reverse of pivot — it "unpivots" wide data into long format.

```python
wide = pd.DataFrame({
    "Name":    ["Alice", "Bob"],
    "Math":    [90, 85],
    "Science": [88, 92]
})

long = pd.melt(wide, id_vars="Name", value_vars=["Math", "Science"],
               var_name="Subject", value_name="Score")
print(long)
#     Name  Subject  Score
# 0  Alice     Math     90
# 1    Bob     Math     85
# 2  Alice  Science     88
# 3    Bob  Science     92
```

```
  Wide format:                   Long format (melted):

  Name  | Math | Science         Name  | Subject | Score
  ------+------+---------   →    ------+---------+------
  Alice |  90  |   88           Alice |  Math   |  90
  Bob   |  85  |   92           Bob   |  Math   |  85
                                Alice | Science |  88
                                Bob   | Science |  92
```

**When to use which:**
- Most **ML models** want long format — each row is one observation.
- Most **humans** prefer wide format — easier to scan and compare.
- **Plotting libraries** often expect long format for grouped charts.

---

## 3.6.5 Apply

`apply()` lets you run *any* function on each row or column. It's the escape hatch when no built-in method exists.

```python
# Apply to a column (Series) — function runs on each element
df["Salary_Lakhs"] = df["Salary"].apply(lambda x: x / 100000)

# Apply to each row (axis=1) — function receives a row as a Series
df["Summary"] = df.apply(
    lambda row: f"{row['Name']} from {row['City']}", axis=1
)
```

**When to use `apply` vs vectorized operations:**

```python
# ✅ Vectorized — always prefer this
df["Salary_Lakhs"] = df["Salary"] / 100000

# ⚠️ apply — use only when no vectorized option exists
# Example: calling a function that can't be vectorized
def complex_classification(row):
    if row["Age"] > 30 and row["Salary"] > 60000:
        return "Senior High"
    elif row["Age"] > 30:
        return "Senior Low"
    else:
        return "Junior"

df["Category"] = df.apply(complex_classification, axis=1)
```

> **Performance reality:** `apply` with `axis=1` (row-wise) is essentially a Python loop — much slower than vectorized operations. For the example above, `np.select` or `np.where` would be faster. Use `apply` as a last resort, not a first choice.

---

## 3.6.6 Lambda Functions

Lambdas are anonymous one-line functions, used extensively with `apply()`, `map()`, and other Pandas methods:

```python
# Instead of defining a named function:
def double(x):
    return x * 2
df["Double_Salary"] = df["Salary"].apply(double)

# Use a lambda:
df["Double_Salary"] = df["Salary"].apply(lambda x: x * 2)

# More examples:
df["Age_Group"] = df["Age"].apply(lambda x: "Senior" if x >= 30 else "Junior")
df["Name_Upper"] = df["Name"].apply(lambda x: x.upper())
```

Lambdas are best for simple, one-expression transforms. For anything more complex, define a regular function — it's more readable and debuggable.

---

## 3.6.7 Map and Replace

**`map()`** transforms a Series using a dictionary or function — great for recoding values:

```python
city_codes = {"Mumbai": "MUM", "Delhi": "DEL", "Bangalore": "BLR"}
df["City_Code"] = df["City"].map(city_codes)
# Mumbai → MUM, Delhi → DEL, Bangalore → BLR
# Any city NOT in the dict → NaN
```

**`replace()`** swaps specific values — works on both Series and DataFrames:

```python
df["City"] = df["City"].replace({"Mumbai": "Bombay", "Bangalore": "Bengaluru"})
# Only the specified values change; everything else stays the same
```

| Method | What it does | Unmapped values |
|--------|-------------|-----------------|
| `map(dict)` | Replaces values using a dictionary | Become NaN |
| `replace(dict)` | Swaps specific values | Stay unchanged |

---

# 3.7 Data Analysis Tools

---

## 3.7.1 Missing Values

Missing values are represented as `NaN` (Not a Number) in Pandas. They're contagious — any operation involving NaN produces NaN — and they appear in every real dataset.

```python
# Detect missing values
print(df.isnull().sum())           # count of NaN per column
print(df.isnull().mean() * 100)    # percentage missing per column

# Check for any missing value
print(df.isnull().any())           # True/False per column
```

**Quick fixes (details in Module 3c — Data Cleaning):**

```python
# Drop rows with any missing value
df_clean = df.dropna()

# Drop rows where a specific column is missing
df_clean = df.dropna(subset=["Salary"])

# Fill with a value
df["Age"] = df["Age"].fillna(df["Age"].median())       # numeric → median
df["City"] = df["City"].fillna(df["City"].mode()[0])    # categorical → mode
```

> **Forward reference:** Module 3c covers missing values in depth — when to drop vs fill, which fill strategy for which data type, and how to avoid data leakage when imputing.

---

## 3.7.2 Duplicates

```python
# Count duplicates
print(df.duplicated().sum())

# View duplicate rows
print(df[df.duplicated()])

# Remove duplicates
df = df.drop_duplicates()                                 # exact duplicate rows
df = df.drop_duplicates(subset=["Name", "City"])          # duplicates based on specific columns
df = df.drop_duplicates(keep="last")                      # keep last occurrence instead of first
```

> **Think About It:** Not all duplicates are errors. A user clicking the same button twice could be a genuine double-click or a logging bug. The same customer appearing twice could be two family members sharing an account. Always *investigate* duplicates before deleting them.

---

## 3.7.3 Datetime

Time-based data is everywhere — transaction timestamps, signup dates, sensor readings. Pandas has first-class datetime support.

```python
# Parse dates when reading
df = pd.read_csv("orders.csv", parse_dates=["order_date"])

# Or convert after loading
df["order_date"] = pd.to_datetime(df["order_date"])

# Extract components
df["year"]       = df["order_date"].dt.year
df["month"]      = df["order_date"].dt.month
df["day"]        = df["order_date"].dt.day
df["day_name"]   = df["order_date"].dt.day_name()     # "Monday", "Tuesday"...
df["hour"]       = df["order_date"].dt.hour
df["quarter"]    = df["order_date"].dt.quarter

# Time differences
df["days_since"] = (pd.Timestamp.now() - df["order_date"]).dt.days

# Resampling time series (e.g., daily → monthly totals)
monthly = df.set_index("order_date").resample("M")["amount"].sum()
```

> **Where this shows up:** Time-based features are among the most powerful in ML models. "Day of week" captures weekly patterns (restaurant orders spike on Friday). "Days since last purchase" predicts churn. "Hour of day" detects fraud patterns. These features come from Pandas' datetime tools.

---

## 3.7.4 Categorical Data

Columns with a limited set of repeating values — cities, departments, product categories — can be converted to the `category` dtype for significant memory savings and faster operations.

```python
df["City"] = df["City"].astype("category")

print(df["City"].cat.categories)    # Index(['Bangalore', 'Delhi', 'Mumbai'])
print(df["City"].cat.codes)         # [2, 1, 2, 0, 1] — integer codes

# Ordered categories
df["Size"] = pd.Categorical(
    df["Size"], categories=["S", "M", "L", "XL"], ordered=True
)
# Now S < M < L < XL — comparisons work
print(df[df["Size"] > "M"])
```

| Benefit | How much |
|---------|---------|
| Memory savings | 2–10× for string columns with repeated values |
| Faster groupby | Grouping on integers is faster than grouping on strings |
| Ordered comparisons | Can do `>`, `<` on ordered categories (e.g., Low < Medium < High) |

---

## 3.7.5 MultiIndex

A **MultiIndex** (hierarchical index) lets you have multiple levels of row labels — like nested row headers in a spreadsheet.

```python
# Create from groupby (natural way — this is where MultiIndex usually appears)
result = df.groupby(["City", "Dept"])["Salary"].mean()
print(result)
# City        Dept
# Bangalore   Sales          65000.0
# Delhi       Engineering    80000.0
#             Sales          70000.0
# Mumbai      Engineering    45000.0
#             Sales          50000.0

# Access with tuples
print(result.loc[("Delhi", "Sales")])         # 70000.0
print(result.loc["Delhi"])                     # Both Delhi departments

# Reset the MultiIndex back to regular columns
result_flat = result.reset_index()
# Now it's a regular DataFrame with City, Dept, Salary columns
```

> **Practical tip:** MultiIndex is powerful but can be confusing. When in doubt, use `.reset_index()` to flatten it back into a regular DataFrame — most operations are easier on flat DataFrames.

---

## 3.7.6 String Operations

Pandas provides vectorized string operations through the `.str` accessor — no loops needed:

```python
# Case
df["Name"].str.lower()             # "alice", "bob"...
df["Name"].str.upper()             # "ALICE", "BOB"...
df["Name"].str.title()             # "Alice", "Bob"...

# Whitespace
df["City"].str.strip()             # remove leading/trailing spaces
df["City"].str.replace(r'\s+', ' ', regex=True)  # collapse multiple spaces

# Searching
df["Name"].str.contains("li")      # [True, False, True, False, False]
df["Name"].str.startswith("A")     # [True, False, False, False, False]

# Splitting
df["Full_Name"].str.split(" ", expand=True)   # splits into separate columns

# Length
df["Name"].str.len()               # [5, 3, 7, 5, 3]

# Extracting patterns (regex)
df["Phone"].str.extract(r'(\d{3})')  # first 3 digits
```

All `.str` methods return Series/DataFrames — they're vectorized, so they run on the entire column at once without a Python loop.

---

# 3.8 Performance Habits

---

You'll work with large datasets. The difference between a 30-second analysis and a 30-minute one often comes down to a few habits.

| Technique | When to use | Impact |
|-----------|------------|--------|
| Use `category` dtype for string columns | Columns with repeated values (cities, categories) | 2–10× memory savings |
| Avoid `iterrows()` | Always | Use vectorized ops or `apply()` — `iterrows` is 100× slower |
| Use `.values` or `.to_numpy()` | Heavy numerical computation | Removes Pandas overhead, drops to raw NumPy speed |
| Read only needed columns | Large CSVs | `usecols=["col1", "col2"]` — don't load 200 columns when you need 5 |
| Use `query()` for complex filtering | Readability + speed | `df.query("Age > 25 and City == 'Mumbai'")` |
| Use `nrows` for exploration | First look at a large file | `pd.read_csv("big.csv", nrows=1000)` |
| Specify `dtype` in `read_csv` | Prevent incorrect type inference | Avoids string-to-number conversion issues, saves memory |
| Use `inplace` sparingly | Never in chained operations | Assign results to new variables for clarity and safety |

**The `iterrows` trap — a real performance comparison:**

```python
# ❌ iterrows — processes one row at a time in Python (≈ 30 seconds for 1M rows)
for index, row in df.iterrows():
    df.loc[index, "Bonus"] = row["Salary"] * 0.1

# ✅ Vectorized — processes entire column at once in C (≈ 0.01 seconds)
df["Bonus"] = df["Salary"] * 0.1
```

That's a 3,000× speed difference. For a million-row dataset, the loop takes half a minute while the vectorized version finishes before you can blink.

> **When apply() is acceptable:** Sometimes your logic is genuinely too complex for vectorized operations — conditional logic that depends on multiple columns in non-trivial ways, calling external APIs per row, etc. In these cases, `apply(axis=1)` is fine. Just know it's slower than vectorized alternatives and try vectorized first.

---

# 3.9 Practice

---

## Problems by Category

**Level 1 — DataFrame Creation & Inspection (10 problems)**

1. Create a DataFrame from a dictionary with 5 columns and 10 rows of realistic data (students: name, age, grade, city, score).
2. Find the shape, dtypes, and memory usage of a DataFrame.
3. Display the first and last 3 rows.
4. Count unique values in each column.
5. Get descriptive statistics for numeric columns.
6. Check if any column has missing values.
7. Rename two columns.
8. Change the data type of a column from int to float.
9. Sort a DataFrame by two columns.
10. Reset the index after filtering.

**Level 2 — Selection & Filtering (15 problems)**

11. Select a single column as a Series, and as a one-column DataFrame.
12. Use `loc` to select rows 5 through 10 and columns "Name" and "Score".
13. Use `iloc` to select the last 5 rows and first 3 columns.
14. Filter all rows where Score > 80.
15. Filter rows where City is "Mumbai" AND Age > 20.
16. Filter rows where City is either "Mumbai" or "Delhi" (use `isin()`).
17. Select rows where a string column contains a specific substring.
18. Create a new column based on a condition (pass/fail based on score).
19. Use `query()` to replicate a complex boolean filter.
20. After filtering, demonstrate the difference between `loc[3]` and `iloc[3]`.
21. Find the row with the maximum value in a specific column.
22. Select every 3rd row from a DataFrame.
23. Select all numeric columns programmatically.
24. Select columns whose names start with a specific prefix.
25. Use `nlargest()` and `nsmallest()` to find top/bottom N rows.

**Level 3 — Merging & Combining (10 problems)**

26. Create two DataFrames with a shared column and perform an inner join.
27. Perform left, right, and outer joins on the same data — compare the results.
28. Merge two DataFrames where the shared column has different names.
29. Concatenate three DataFrames vertically with `ignore_index=True`.
30. Concatenate two DataFrames horizontally.
31. Merge and check: did the number of rows change unexpectedly? Investigate why.
32. Create a many-to-many join scenario and observe the row count explosion.
33. Join two DataFrames on their index.
34. Merge three tables in sequence (customers → orders → products).
35. After merging, identify and handle the resulting NaN values.

**Level 4 — GroupBy & Transformations (15 problems)**

36. Group by one column and compute mean, sum, and count.
37. Group by two columns and compute aggregated statistics.
38. Use `.agg()` with named aggregations to compute multiple stats.
39. Use `.transform()` to add a column with each group's mean.
40. Compute each value's percentage of its group's total.
41. Pivot a long-format sales table into wide format.
42. Melt a wide-format grade table into long format.
43. Use `apply()` with a custom function on each row.
44. Use `map()` to replace city names with country codes.
45. Perform a GroupBy and filter: keep only groups with more than 3 members.
46. Compute a running total within each group.
47. Find the top 2 values in each group (combine groupby with `nlargest`).
48. Create a cross-tabulation of two categorical columns.
49. Use `pivot_table` with an aggregation function to handle duplicate entries.
50. Chain multiple operations: read → filter → group → aggregate → sort → save.

**Level 5 — Datetime & Advanced (10 problems)**

51. Parse a column of mixed date formats into datetime.
52. Extract year, month, day of week from a datetime column.
53. Compute the number of days between two date columns.
54. Resample daily data to monthly totals.
55. Find the busiest day of the week from a timestamp column.
56. Create a date range and use it as an index.
57. Convert a column to category dtype and verify the memory savings.
58. Create a MultiIndex DataFrame and select data from a specific level.
59. Read a CSV with specific dtypes, parse_dates, and na_values — all in one call.
60. Compare performance: `iterrows()` loop vs vectorized operation on 100,000 rows.

---

# Common Mistakes

| Mistake | Why It Hurts | The Fix |
|---------|-------------|---------|
| Using `loc` expecting exclusive endpoints | `loc[0:3]` returns 4 rows, not 3 | Remember: `loc` is inclusive, `iloc` is exclusive |
| Modifying a slice expecting the original to change | Pandas sometimes returns copies, sometimes views | Use `df.loc[rows, cols] = value` for assignment |
| Forgetting `ignore_index=True` in `concat` | Duplicate index values cause confusing downstream errors | Always pass `ignore_index=True` for vertical concatenation |
| Not checking `.shape` after merges | Many-to-many joins silently explode row count | Print shape before and after every merge |
| Using `iterrows()` for everything | 100–1000× slower than vectorized alternatives | Use vectorized operations, then `apply()`, then `iterrows()` as last resort |
| Loading entire large files for exploration | Wastes memory and time | Use `nrows=1000` and `usecols` for initial exploration |
| Forgetting `index=False` in `to_csv()` | Creates an unnamed extra column when re-reading | Always pass `index=False` unless you need the index saved |
| Using `apply(lambda x: ...)` for simple math | Unnecessary overhead | `df["col"] * 2` is both faster and more readable than `df["col"].apply(lambda x: x * 2)` |
| Filtering with `and`/`or` instead of `&`/`|` | Python's `and`/`or` don't work element-wise on Series | Use `&`, `|`, `~` with parentheses around each condition |

---

# Interview Insights

## Beginner

**Q: What's the difference between `loc` and `iloc`?**
> `loc` selects by label (row/column names) and is inclusive on both ends. `iloc` selects by integer position and excludes the endpoint — matching Python's standard slicing behavior. After filtering, the index labels may not be sequential, so `loc[3]` gets the row *labeled* 3 while `iloc[3]` gets the row at *position* 3 — they may be different rows.

**Q: How do you handle missing values in Pandas?**
> Detect with `df.isnull().sum()`. Drop with `df.dropna()`. Fill with `df.fillna()` — median for numeric, mode for categorical. The key nuance: always compute fill values from the *training set only* to avoid data leakage.

## Intermediate

**Q: Explain the split-apply-combine pattern in GroupBy.**
> GroupBy splits the DataFrame into groups based on one or more columns, applies a function to each group independently (mean, sum, custom function), and combines the results into a single output. It's the Python equivalent of SQL's GROUP BY. Use `.agg()` for reducing groups to single rows and `.transform()` for broadcasting group results back to every row.

**Q: What's the difference between `merge`, `join`, and `concat`?**
> `merge` combines tables on shared *column values* — like SQL joins. `join` combines on the *index*. `concat` stacks tables together without any matching — just glues rows or columns. Use `merge` for relational joins, `concat` for combining files with the same structure.

## Senior

**Q: A Pandas pipeline takes 40 minutes on 10 million rows. How do you speed it up?**
> Systematic approach: (1) Profile to find the bottleneck — usually `iterrows()` or row-wise `apply()`. (2) Replace with vectorized operations or `np.where` / `np.select`. (3) Use `category` dtype for repeated strings. (4) Read only needed columns with `usecols` and specify `dtype` to avoid inference. (5) Consider chunked processing with `chunksize`. (6) For truly large data, evaluate Polars (Rust-based, faster than Pandas) or Dask (parallel Pandas). (7) Move heavy aggregation into SQL before loading into Python.

**Q: How do you prevent data leakage when working with Pandas?**
> Data leakage happens when information from the test set influences training. Common sources: (1) Computing fill values (mean, median) on the *full* dataset instead of training set only. (2) Fitting encoders or scalers on the full dataset. (3) Feature engineering using future information (e.g., "total orders" includes orders that haven't happened yet at prediction time). The fix: always split first, then fit transformations on the training set only, and apply (transform) on the test set.

---

# Key Takeaways

1. **DataFrame** = labeled 2D table built on NumPy arrays. **Series** = one column of a DataFrame.
2. `df.info()` is your **first command** on any dataset — it reveals columns, types, null counts, and memory usage in one call.
3. **`loc`** = label-based, inclusive endpoints. **`iloc`** = position-based, exclusive endpoint. Know which you're using.
4. **Boolean filtering** (`df[df["col"] > value]`) is the primary selection tool. Use `&`, `|`, `~` with parentheses.
5. **Merge** = SQL-style joins on column values. Always check `.shape` afterward — unexpected row count means a bad join.
6. **Concat** = stacking same-structure tables. Use `ignore_index=True` for vertical stacking.
7. **GroupBy** = split-apply-combine. Use `.agg()` to reduce, `.transform()` to broadcast back.
8. **Pivot** = long → wide. **Melt** = wide → long. ML models prefer long format.
9. **Never use `iterrows()`** when a vectorized operation exists. The performance gap is 100–1000×.
10. **Datetime features** (day of week, month, days since event) are among the most powerful features in ML — and they come from Pandas' `.dt` accessor.

---

## What's Coming Next

**Module 3c: Data Cleaning with Pandas** — You now know how to load, inspect, select, merge, group, and reshape data. But real data is *messy*: missing values in 12 columns, duplicates hiding in 50,000 rows, outliers skewing every average, dates in three different formats, and categories misspelled six different ways. The next chapter turns cleaning from an ad-hoc struggle into a repeatable, systematic skill.

---

### Carry forward to next module

New terms defined in this chapter: Pandas (Python library for data manipulation, built on NumPy), Series (labeled 1D array — one column of a DataFrame, wraps a NumPy array with an index), DataFrame (labeled 2D table — the central object in data science, rows × columns with mixed types), Index (row labels — defaults to 0, 1, 2, ... but can be set to any unique labels), dtype (data type of a column — int64, float64, object for strings, category, datetime64), df.info() (first command on any dataset — shows columns, types, null counts, memory), df.describe() (summary statistics for numeric columns — count, mean, std, min, quartiles, max), loc (label-based selection — inclusive on both endpoints), iloc (position-based selection — exclusive endpoint, like Python slicing), Boolean filtering (df[df["col"] > value] — uses boolean Series to select rows), query() (string-based filtering — df.query("Age > 25") — readable alternative to boolean indexing), read_csv / read_excel / read_sql / read_json (functions to load data from various formats), usecols (parameter to load only specific columns — saves memory on large files), parse_dates (parameter to auto-parse date columns on load), na_values (parameter to specify which strings represent missing data), merge (SQL-style join — combines DataFrames on shared column values; types: inner, left, right, outer), join (merge on index instead of column), concat (stacking DataFrames vertically or horizontally — no matching, just gluing), ignore_index (parameter for concat — resets index to 0, 1, 2, ... after stacking), GroupBy / split-apply-combine (split data into groups by a column, apply a function, combine results), agg (reduce each group to a single row — mean, sum, count, etc.), transform (return result same size as input — broadcasts group result back to every row), pivot (reshape long → wide format), melt (reshape wide → long format), pivot_table (pivot with aggregation for duplicate entries), apply (run a custom function on each row or column), lambda (anonymous one-line function — used with apply, map, etc.), map (transform Series values using a dictionary or function — unmapped values become NaN), replace (swap specific values — unmapped values stay unchanged), sort_values (sort by column values), drop_duplicates (remove duplicate rows), dropna (remove rows/columns with missing values), fillna (replace NaN with a specified value), to_datetime (convert strings to datetime dtype), dt accessor (.dt.year, .dt.month, etc. — extract datetime components), resample (aggregate time series to different frequency — daily → monthly, etc.), category dtype (memory-efficient type for columns with repeated values), MultiIndex (hierarchical row index — multiple levels of labels), str accessor (.str.lower(), .str.contains(), etc. — vectorized string operations), iterrows (row-by-row loop — avoid, 100–1000× slower than vectorized ops), NaN / Not a Number (Pandas representation of missing values — contagious in operations), data leakage (information from test set influencing training — caused by fitting on full dataset instead of train only).
Notation established: `df` for DataFrame, `pd` for Pandas, `df.loc[row, col]` for label-based access, `df.iloc[row, col]` for position-based access, `df[condition]` for boolean filtering, `df.groupby("col")["target"].agg()` for grouped aggregation.
