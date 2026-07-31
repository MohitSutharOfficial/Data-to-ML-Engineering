---
title: "SQL Fundamentals for Data Science"
phase: "Phase 1: Data Science Foundations — Module 4a of 10 (SQL Fundamentals)"
prerequisites: "Data Literacy (Module 1), Mathematics (Module 2), Python/NumPy/Pandas/Data Cleaning (Module 3)"
estimated_read_time: "1–2 weeks"
learning_objectives:
  - "Write SELECT queries that filter, sort, group, and aggregate data from a relational database — and understand the exact order SQL processes each clause"
  - "Use WHERE, GROUP BY, HAVING, ORDER BY, LIMIT, and CASE to answer real analytical questions in a single query"
  - "Combine data from multiple tables using INNER, LEFT, RIGHT, and FULL JOINs — and diagnose the most common join mistakes"
  - "Use UNION to stack result sets and understand the difference between UNION and UNION ALL"
  - "Translate between SQL and Pandas fluently — knowing when each tool is the right choice"
---

# Module 4a — SQL Fundamentals for Data Science

---

You've spent the last three modules manipulating data in Python. Load a CSV. Filter rows. Group by a column. Merge two DataFrames. You can do all of this in Pandas now, and you can do it well.

So here's the uncomfortable question: **why learn another language to do the same things?**

Because the data doesn't live in a CSV file.

In any real company — a bank, a startup, an e-commerce platform, a hospital — the data lives in a **database**. Millions of rows of customer transactions, product catalogs, user events, employee records, all sitting in tables managed by a database system like PostgreSQL, MySQL, or SQL Server. When a data scientist needs data, they don't download a CSV from somebody's laptop. They write a query against the database and pull exactly the rows and columns they need.

That query language is **SQL** — Structured Query Language (usually pronounced "sequel," though "S-Q-L" is also fine). It was invented in the 1970s at IBM and is, remarkably, still the dominant way to talk to databases fifty years later. Python frameworks come and go. SQL stays.

Here's the split in a typical data science workflow:

```
   Database (where data lives)          Python (where analysis happens)
   ┌─────────────────────────┐          ┌──────────────────────────┐
   │  millions of rows       │          │  cleaned, filtered       │
   │  across many tables     │── SQL ──→│  subset of rows          │
   │  customers, orders,     │  query   │  ready for analysis      │
   │  products, events...    │          │  in a Pandas DataFrame   │
   └─────────────────────────┘          └──────────────────────────┘
```

SQL handles the **extraction** — pulling the right data from the right tables, filtering it, joining it, aggregating it. Pandas handles the **transformation and analysis** — reshaping, feature engineering, visualization, feeding into models. You'll almost always use both together. Learning one without the other leaves you half-equipped.

> **Callback to Pandas (Module 3b):** Remember `pd.read_sql("SELECT * FROM employees", conn)`? You were already using SQL in Module 3b — you just didn't have to write interesting queries yet. This module gives you the query-writing skill that makes that function powerful.

And there's one more reason SQL matters that has nothing to do with technical capability: **interviews**. SQL is tested in virtually every data science and analytics interview. Not as a bonus — as a hard requirement. If you can't write a GROUP BY query with a HAVING clause on a whiteboard, you don't move to the next round.

---

# 4.1 The Relational Model — How Databases Think

---

Before writing a single query, you need to understand what you're querying.

A **relational database** stores data in **tables** (also called *relations*). Each table has **columns** (also called *fields* or *attributes*) and **rows** (also called *records* or *tuples*). If this sounds like a DataFrame — it is. The concept is identical. The vocabulary is different.

| Pandas | SQL | Meaning |
|--------|-----|---------|
| DataFrame | Table | A 2D structure of rows and columns |
| Column | Column / Field | A named attribute with a single data type |
| Row | Row / Record | One observation / one entity |
| Index | Primary Key | A unique identifier for each row |
| `dtype` | Data Type (INT, VARCHAR, DATE...) | What kind of values a column holds |

A typical company database might have dozens or hundreds of tables. Here's a simplified e-commerce example that we'll use throughout this chapter:

```
   ┌──────────────────────────────────────────────────────────────────┐
   │                    E-Commerce Database                          │
   │                                                                  │
   │  customers               orders                products         │
   │  ┌─────────────────┐     ┌──────────────────┐  ┌─────────────┐ │
   │  │ customer_id (PK)│◄────│ customer_id (FK) │  │ product_id  │ │
   │  │ name            │     │ order_id (PK)    │  │ name        │ │
   │  │ email           │     │ product_id (FK)──│─►│ category    │ │
   │  │ city            │     │ quantity         │  │ price       │ │
   │  │ signup_date     │     │ order_date       │  │             │ │
   │  └─────────────────┘     │ total_amount     │  └─────────────┘ │
   │                          └──────────────────┘                   │
   └──────────────────────────────────────────────────────────────────┘
```

**Primary Key (PK):** A column (or combination of columns) that uniquely identifies each row. `customer_id` is 1, 2, 3... — no duplicates allowed. Every table should have one.

**Foreign Key (FK):** A column that references the primary key of *another* table. `orders.customer_id` points back to `customers.customer_id`, creating a link between the tables. This is how relational databases connect information across tables — instead of repeating the customer's name and email in every order row, they store the `customer_id` and look up the rest when needed.

> **Why this design?** Imagine storing the customer's full name, email, and city in every single order row. If a customer changes their email, you'd have to update hundreds of rows. Miss one, and now you have inconsistent data. The relational model stores each fact *once* and links tables with keys. This is called **normalization** — and it's why real-world data is always spread across multiple tables.

Here's the data we'll work with. Keep this reference handy — every example in this chapter queries these tables.

**customers:**

| customer_id | name | email | city | signup_date |
|------------|------|-------|------|-------------|
| 1 | Aarav | aarav@email.com | Mumbai | 2023-01-15 |
| 2 | Priya | priya@email.com | Delhi | 2023-03-22 |
| 3 | Rahul | rahul@email.com | Mumbai | 2022-11-10 |
| 4 | Sneha | sneha@email.com | Bangalore | 2024-01-05 |
| 5 | Vikram | vikram@email.com | Chennai | 2023-07-18 |

**orders:**

| order_id | customer_id | product_id | quantity | order_date | total_amount |
|----------|------------|------------|----------|------------|-------------|
| 101 | 1 | 201 | 2 | 2024-01-10 | 3000 |
| 102 | 2 | 202 | 1 | 2024-01-15 | 800 |
| 103 | 1 | 203 | 1 | 2024-02-20 | 15000 |
| 104 | 3 | 201 | 3 | 2024-02-28 | 4500 |
| 105 | 2 | 204 | 1 | 2024-03-05 | 25000 |
| 106 | 5 | 202 | 2 | 2024-03-10 | 1600 |
| 107 | 1 | 205 | 1 | 2024-04-01 | 500 |
| 108 | 3 | 203 | 1 | 2024-04-15 | 15000 |

**products:**

| product_id | name | category | price |
|-----------|------|----------|-------|
| 201 | Wireless Mouse | Electronics | 1500 |
| 202 | Notebook Set | Stationery | 800 |
| 203 | Mechanical Keyboard | Electronics | 15000 |
| 204 | Monitor 27" | Electronics | 25000 |
| 205 | Desk Lamp | Home | 500 |

Notice: Sneha (customer 4) has never placed an order. This is deliberate — it will matter when we get to JOINs.

---

# 4.2 SELECT — Your First Query

---

Every SQL query starts with the same word: `SELECT`. It's the verb that says "give me this data."

```sql
SELECT name, city
FROM customers;
```

**Result:**

| name | city |
|------|------|
| Aarav | Mumbai |
| Priya | Delhi |
| Rahul | Mumbai |
| Sneha | Bangalore |
| Vikram | Chennai |

That's it. You asked for two columns from the `customers` table, and you got them. No loops. No method chains. You told the database *what* you want, not *how* to get it.

This is the fundamental difference between SQL and Python. Python is **imperative** — you describe the steps. SQL is **declarative** — you describe the result, and the database figures out the steps.

```python
# Pandas (imperative) — you describe HOW
df[["name", "city"]]

# SQL (declarative) — you describe WHAT
# SELECT name, city FROM customers
```

Both produce the same output. But the mental model is different: in Pandas, you're chaining operations on a DataFrame object. In SQL, you're writing a *question* and the database answers it.

**Selecting all columns:**

```sql
SELECT *
FROM customers;
```

The asterisk `*` means "every column." It's useful for quick exploration — the equivalent of `df.head()` in Pandas. But in production queries, always name the columns explicitly. `SELECT *` pulls everything, even columns you don't need, wasting bandwidth and making your query fragile (if someone adds a column to the table later, your output changes unexpectedly).

**Aliases — renaming columns in the output:**

```sql
SELECT name AS customer_name, city AS location
FROM customers;
```

| customer_name | location |
|--------------|----------|
| Aarav | Mumbai |
| Priya | Delhi |
| ... | ... |

`AS` renames a column in the results. It doesn't change the actual table — just what the output header says. Useful for clarity, especially in complex queries with calculated columns.

**Computed columns:**

```sql
SELECT name, price, price * 1.18 AS price_with_gst
FROM products;
```

| name | price | price_with_gst |
|------|-------|---------------|
| Wireless Mouse | 1500 | 1770.00 |
| Notebook Set | 800 | 944.00 |
| Mechanical Keyboard | 15000 | 17700.00 |
| Monitor 27" | 25000 | 29500.00 |
| Desk Lamp | 500 | 590.00 |

You can do arithmetic, string operations, and function calls directly in SELECT. The database computes the result on the fly — no new column is permanently added to the table.

**DISTINCT — removing duplicate values:**

```sql
SELECT DISTINCT city
FROM customers;
```

| city |
|------|
| Mumbai |
| Delhi |
| Bangalore |
| Chennai |

Without `DISTINCT`, Mumbai would appear twice (Aarav and Rahul both live there). `DISTINCT` collapses duplicates — like `df["city"].unique()` in Pandas.

---

# 4.3 WHERE — Filtering Rows

---

`SELECT` picks columns. `WHERE` picks rows.

```sql
SELECT name, city
FROM customers
WHERE city = 'Mumbai';
```

| name | city |
|------|------|
| Aarav | Mumbai |
| Rahul | Mumbai |

Only rows where the condition is true survive. Everything else is excluded. This is the SQL equivalent of `df[df["city"] == "Mumbai"]` in Pandas.

**Comparison operators:**

| Operator | Meaning | Example |
|----------|---------|---------|
| `=` | Equal | `WHERE city = 'Mumbai'` |
| `!=` or `<>` | Not equal | `WHERE city != 'Delhi'` |
| `>` | Greater than | `WHERE price > 1000` |
| `<` | Less than | `WHERE quantity < 3` |
| `>=` | Greater than or equal | `WHERE total_amount >= 5000` |
| `<=` | Less than or equal | `WHERE price <= 800` |

> **Watch the single quotes.** String values in SQL use **single quotes** (`'Mumbai'`), not double quotes. Numbers don't need quotes at all (`price > 1000`). Using the wrong quoting is one of the most common syntax errors for beginners.

**Combining conditions — AND, OR, NOT:**

```sql
-- Customers in Mumbai who signed up after 2023
SELECT name, city, signup_date
FROM customers
WHERE city = 'Mumbai' AND signup_date > '2023-01-01';
```

| name | city | signup_date |
|------|------|-------------|
| Aarav | Mumbai | 2023-01-15 |

Rahul signed up on 2022-11-10 — before the cutoff — so he's excluded.

```sql
-- Customers in Mumbai OR Delhi
SELECT name, city
FROM customers
WHERE city = 'Mumbai' OR city = 'Delhi';
```

```sql
-- Customers NOT in Mumbai
SELECT name, city
FROM customers
WHERE NOT city = 'Mumbai';
-- Or equivalently: WHERE city != 'Mumbai'
```

> **Pandas comparison:** `df[(df["city"] == "Mumbai") & (df["signup_date"] > "2023-01-01")]` — nearly identical logic, different syntax. Note that Pandas uses `&` and `|` (bitwise operators), while SQL uses the words `AND` and `OR`.

**IN — checking against a list:**

```sql
SELECT name, city
FROM customers
WHERE city IN ('Mumbai', 'Delhi', 'Chennai');
```

This is cleaner than writing `city = 'Mumbai' OR city = 'Delhi' OR city = 'Chennai'`. The Pandas equivalent is `df[df["city"].isin(["Mumbai", "Delhi", "Chennai"])]`.

**BETWEEN — range check:**

```sql
SELECT order_id, total_amount
FROM orders
WHERE total_amount BETWEEN 1000 AND 5000;
```

`BETWEEN` is **inclusive** on both ends — it includes 1000 and 5000. It's equivalent to `total_amount >= 1000 AND total_amount <= 5000`.

**LIKE — pattern matching for strings:**

```sql
-- Names that start with 'A'
SELECT name FROM customers WHERE name LIKE 'A%';

-- Names that end with 'a'
SELECT name FROM customers WHERE name LIKE '%a';

-- Names containing 'ra' anywhere
SELECT name FROM customers WHERE name LIKE '%ra%';
```

| Pattern | Meaning |
|---------|---------|
| `'A%'` | Starts with A |
| `'%a'` | Ends with a |
| `'%ra%'` | Contains "ra" anywhere |
| `'_a%'` | Second character is 'a' (`_` matches exactly one character) |

`%` is a wildcard for any number of characters (including zero). `_` is a wildcard for exactly one character. The Pandas equivalent is `df[df["name"].str.startswith("A")]` or `df[df["name"].str.contains("ra")]`.

**IS NULL — checking for missing values:**

```sql
-- Find customers with no email (hypothetical)
SELECT name FROM customers WHERE email IS NULL;
```

You cannot use `= NULL` — it won't work. `NULL` in SQL is not a value; it's the *absence* of a value. You can't compare something to nothing using `=`. You have to use `IS NULL` or `IS NOT NULL`.

> **Callback to Data Cleaning (Module 3c):** This is the same concept as Pandas' `NaN`. Remember how `df["col"] == NaN` doesn't work? You have to use `df["col"].isna()`. Same principle — missing values are a special case in both SQL and Pandas.

---

# 4.4 ORDER BY — Sorting Results

---

```sql
SELECT name, price
FROM products
ORDER BY price DESC;
```

| name | price |
|------|-------|
| Monitor 27" | 25000 |
| Mechanical Keyboard | 15000 |
| Wireless Mouse | 1500 |
| Notebook Set | 800 |
| Desk Lamp | 500 |

`ASC` (ascending, smallest first) is the default. `DESC` (descending, largest first) puts the highest values on top.

**Sorting by multiple columns:**

```sql
SELECT category, name, price
FROM products
ORDER BY category ASC, price DESC;
```

| category | name | price |
|----------|------|-------|
| Electronics | Monitor 27" | 25000 |
| Electronics | Mechanical Keyboard | 15000 |
| Electronics | Wireless Mouse | 1500 |
| Home | Desk Lamp | 500 |
| Stationery | Notebook Set | 800 |

First sorts by category alphabetically. Within each category, sorts by price from highest to lowest. Identical logic to `df.sort_values(["category", "price"], ascending=[True, False])` in Pandas.

---

# 4.5 LIMIT — Capping the Results

---

```sql
SELECT name, price
FROM products
ORDER BY price DESC
LIMIT 3;
```

| name | price |
|------|-------|
| Monitor 27" | 25000 |
| Mechanical Keyboard | 15000 |
| Wireless Mouse | 1500 |

`LIMIT` caps the number of rows returned. Combined with `ORDER BY`, it answers questions like "top 3 most expensive products" or "5 most recent orders."

This is `df.head(3)` in Pandas — but in SQL, `LIMIT` without `ORDER BY` returns an *arbitrary* set of rows, not the "first" rows (tables don't have an inherent order). Always sort first.

> **Dialect note:** `LIMIT` works in PostgreSQL, MySQL, and SQLite. In SQL Server, you use `TOP` instead: `SELECT TOP 3 name, price FROM products ORDER BY price DESC`. In Oracle, you use `FETCH FIRST 3 ROWS ONLY`. The concept is identical — the keyword changes.

**OFFSET — skipping rows (pagination):**

```sql
-- Skip the first 2 results, then show the next 3
SELECT name, price
FROM products
ORDER BY price DESC
LIMIT 3 OFFSET 2;
```

| name | price |
|------|-------|
| Wireless Mouse | 1500 |
| Notebook Set | 800 |
| Desk Lamp | 500 |

This skips the top 2 (Monitor and Keyboard) and returns the next 3. `OFFSET` is how web applications implement pagination — page 1 is `LIMIT 10 OFFSET 0`, page 2 is `LIMIT 10 OFFSET 10`, and so on.

---

# 4.6 Aggregate Functions — Summarizing Data

---

So far, every query has returned individual rows. But often you don't want individual rows — you want a **summary**. How many orders were placed? What's the average order amount? What's the highest price?

SQL provides **aggregate functions** that collapse many rows into a single value.

| Function | What it does | Pandas equivalent |
|----------|-------------|-------------------|
| `COUNT(*)` | Number of rows | `len(df)` or `df.shape[0]` |
| `COUNT(column)` | Number of non-NULL values in a column | `df["col"].count()` |
| `SUM(column)` | Total of all values | `df["col"].sum()` |
| `AVG(column)` | Average (mean) | `df["col"].mean()` |
| `MIN(column)` | Smallest value | `df["col"].min()` |
| `MAX(column)` | Largest value | `df["col"].max()` |

```sql
SELECT
    COUNT(*) AS total_orders,
    SUM(total_amount) AS revenue,
    AVG(total_amount) AS avg_order_value,
    MIN(total_amount) AS smallest_order,
    MAX(total_amount) AS largest_order
FROM orders;
```

| total_orders | revenue | avg_order_value | smallest_order | largest_order |
|-------------|---------|----------------|---------------|--------------|
| 8 | 65400 | 8175.00 | 500 | 25000 |

One row. Five numbers. The entire `orders` table — eight rows — collapsed into a single summary.

**COUNT(*) vs COUNT(column):** `COUNT(*)` counts all rows, including those with NULL values. `COUNT(email)` counts only rows where `email` is not NULL. If you want to know how many rows exist, use `COUNT(*)`. If you want to know how many rows have a non-missing value in a specific column, use `COUNT(column)`.

**COUNT(DISTINCT column):**

```sql
SELECT COUNT(DISTINCT customer_id) AS unique_customers
FROM orders;
```

| unique_customers |
|-----------------|
| 4 |

Eight orders were placed by four unique customers. `COUNT(DISTINCT ...)` counts unique values — the SQL equivalent of `df["customer_id"].nunique()`.

---

# 4.7 GROUP BY — The Analytical Powerhouse

---

## 4.7.1 Why GROUP BY Exists

Aggregate functions are useful, but they summarize the *entire* table into one row. What if you want the total revenue **per customer**? Or the average order value **per product category**? Or the number of orders **per month**?

You need to split the data into groups, compute a summary for each group, and return one row per group. This is **GROUP BY** — and it's arguably the single most important SQL clause for data science.

```sql
SELECT customer_id, COUNT(*) AS num_orders, SUM(total_amount) AS total_spent
FROM orders
GROUP BY customer_id;
```

| customer_id | num_orders | total_spent |
|------------|-----------|-------------|
| 1 | 3 | 18500 |
| 2 | 2 | 25800 |
| 3 | 2 | 19500 |
| 5 | 1 | 1600 |

The database splits the orders table into groups — one group per `customer_id` — then computes `COUNT(*)` and `SUM(total_amount)` for each group independently.

```
  orders table                              GROUP BY customer_id
  ┌─────┬──────┬──────────┐
  │ oid │ c_id │ amount   │                 c_id=1: [3000, 15000, 500]
  ├─────┼──────┼──────────┤                   → COUNT=3, SUM=18500
  │ 101 │  1   │  3000    │──┐
  │ 102 │  2   │   800    │──│──┐           c_id=2: [800, 25000]
  │ 103 │  1   │ 15000    │──┤  │             → COUNT=2, SUM=25800
  │ 104 │  3   │  4500    │──│──│──┐
  │ 105 │  2   │ 25000    │──│──┤  │        c_id=3: [4500, 15000]
  │ 106 │  5   │  1600    │──│──│──│──┐       → COUNT=2, SUM=19500
  │ 107 │  1   │   500    │──┘  │  │  │
  │ 108 │  3   │ 15000    │     │  │  │     c_id=5: [1600]
  └─────┴──────┴──────────┘     └──┘  │       → COUNT=1, SUM=1600
                                      └
```

> **Callback to Pandas (Module 3b):** This is exactly `df.groupby("customer_id")["total_amount"].agg(["count", "sum"])` — the split-apply-combine pattern you already learned. SQL's GROUP BY *is* Pandas' groupby. Same concept, different language.

## 4.7.2 The Golden Rule of GROUP BY

**Every column in SELECT must be either:**
1. **In the GROUP BY clause**, or
2. **Inside an aggregate function** (COUNT, SUM, AVG, MIN, MAX)

```sql
-- ✅ Correct: customer_id is in GROUP BY, COUNT and SUM are aggregates
SELECT customer_id, COUNT(*) AS num_orders, SUM(total_amount) AS total_spent
FROM orders
GROUP BY customer_id;

-- ❌ Wrong: order_id is NOT in GROUP BY and NOT in an aggregate
SELECT customer_id, order_id, SUM(total_amount)
FROM orders
GROUP BY customer_id;
```

Why is the second query wrong? After grouping by `customer_id`, customer 1 has three orders (101, 103, 107). Which `order_id` should the database return in the single output row for customer 1? It can't pick — the question doesn't make sense. SQL forces you to either group by it or aggregate it.

> **Think About It:** Some databases (MySQL in older versions) will *silently run* the invalid query and pick an arbitrary value for the ungrouped column. This is dangerous — it produces results that look correct but aren't. PostgreSQL and SQL Server correctly reject it with an error.

## 4.7.3 Grouping by Multiple Columns

```sql
SELECT customer_id, product_id, SUM(quantity) AS total_qty
FROM orders
GROUP BY customer_id, product_id
ORDER BY customer_id, total_qty DESC;
```

| customer_id | product_id | total_qty |
|------------|-----------|-----------|
| 1 | 201 | 2 |
| 1 | 203 | 1 |
| 1 | 205 | 1 |
| 2 | 204 | 1 |
| 2 | 202 | 1 |
| 3 | 201 | 3 |
| 3 | 203 | 1 |
| 5 | 202 | 2 |

Each unique (customer_id, product_id) combination becomes its own group. Customer 1 bought product 201 twice, product 203 once, and product 205 once — three separate groups.

---

# 4.8 HAVING — Filtering After Grouping

---

`WHERE` filters individual rows *before* grouping. But what if you want to filter the *groups themselves* — like "only show customers who placed more than one order"?

You can't put `COUNT(*) > 1` in a WHERE clause. The WHERE clause runs before GROUP BY — at that point, the counts haven't been computed yet. SQL won't even let you try:

```sql
-- ❌ This will error
SELECT customer_id, COUNT(*) AS num_orders
FROM orders
WHERE COUNT(*) > 1        -- aggregate functions not allowed in WHERE
GROUP BY customer_id;
```

That's what `HAVING` is for. HAVING filters *after* grouping — it sees the aggregated results.

```sql
-- ✅ Correct
SELECT customer_id, COUNT(*) AS num_orders
FROM orders
GROUP BY customer_id
HAVING COUNT(*) > 1;
```

| customer_id | num_orders |
|------------|-----------|
| 1 | 3 |
| 2 | 2 |
| 3 | 2 |

Vikram (customer 5) had only 1 order — filtered out by HAVING.

**WHERE vs HAVING — the complete picture:**

| | WHERE | HAVING |
|---|---|---|
| **Filters** | Individual rows | Groups (after aggregation) |
| **Runs** | Before GROUP BY | After GROUP BY |
| **Can use aggregates?** | No | Yes |
| **Can use regular columns?** | Yes | Only grouped/aggregated columns |

```sql
-- Both in action: filter rows first, then filter groups
SELECT customer_id, SUM(total_amount) AS total_spent
FROM orders
WHERE order_date >= '2024-02-01'       -- only orders from Feb onwards (row filter)
GROUP BY customer_id
HAVING SUM(total_amount) > 5000;       -- only customers who spent >5000 (group filter)
```

| customer_id | total_spent |
|------------|-------------|
| 1 | 15500 |
| 2 | 25000 |
| 3 | 19500 |

First, WHERE removed all January orders (101, 102). Then GROUP BY computed totals per customer. Then HAVING removed Vikram (total_spent = 1600 < 5000).

> **Think About It:** The order matters for performance too. WHERE removes rows *before* grouping, which means the database has fewer rows to group. If you can filter with WHERE instead of HAVING, do it — the query runs faster.

---

# 4.9 The SQL Order of Execution

---

This is the single most important conceptual diagram in this chapter. SQL clauses are written in one order but *executed* in a completely different order. Understanding this execution order will prevent entire categories of bugs.

**Writing order** (what you type):
```sql
SELECT → FROM → WHERE → GROUP BY → HAVING → ORDER BY → LIMIT
```

**Execution order** (what the database actually does):

```mermaid
flowchart TD
    A["1. FROM\nIdentify the table(s)"] --> B["2. WHERE\nFilter individual rows"]
    B --> C["3. GROUP BY\nForm groups"]
    C --> D["4. HAVING\nFilter groups"]
    D --> E["5. SELECT\nChoose columns, compute expressions"]
    E --> F["6. ORDER BY\nSort results"]
    F --> G["7. LIMIT\nCap the number of rows"]

    style A fill:#1565C0,color:#fff
    style B fill:#2E7D32,color:#fff
    style C fill:#E65100,color:#fff
    style D fill:#AD1457,color:#fff
    style E fill:#6A1B9A,color:#fff
    style F fill:#00838F,color:#fff
    style G fill:#4E342E,color:#fff
```

Why does this matter? Because it explains rules that seem arbitrary:

- **Why can't you use column aliases in WHERE?** Because WHERE runs *before* SELECT. The alias doesn't exist yet.
  ```sql
  -- ❌ Fails — price_with_gst isn't defined when WHERE runs
  SELECT price * 1.18 AS price_with_gst FROM products WHERE price_with_gst > 1000;

  -- ✅ Works — repeat the expression in WHERE
  SELECT price * 1.18 AS price_with_gst FROM products WHERE price * 1.18 > 1000;
  ```

- **Why can't you use aggregates in WHERE?** Because WHERE runs *before* GROUP BY. Groups haven't formed yet, so there's nothing to aggregate.

- **Why CAN you use aliases in ORDER BY?** Because ORDER BY runs *after* SELECT. The alias exists by then.
  ```sql
  -- ✅ Works — ORDER BY sees the alias from SELECT
  SELECT price * 1.18 AS price_with_gst FROM products ORDER BY price_with_gst DESC;
  ```

> **Mnemonic:** **F**rom **W**here **G**roup **H**aving **S**elect **O**rder **L**imit → "**F**ried **W**ings **G**et **H**ot **S**auce **O**n **L**ast**.**" The sauce goes on at the very end.

---

# 4.10 CASE — Conditional Logic Inside Queries

---

CASE is SQL's version of if-else. It lets you create new categories, label data, or compute values conditionally — all inside a query.

```sql
SELECT
    name,
    price,
    CASE
        WHEN price >= 10000 THEN 'Premium'
        WHEN price >= 1000  THEN 'Mid-Range'
        ELSE 'Budget'
    END AS price_tier
FROM products;
```

| name | price | price_tier |
|------|-------|-----------|
| Wireless Mouse | 1500 | Mid-Range |
| Notebook Set | 800 | Budget |
| Mechanical Keyboard | 15000 | Premium |
| Monitor 27" | 25000 | Premium |
| Desk Lamp | 500 | Budget |

CASE evaluates each WHEN condition in order. The first one that's true wins. If none are true, ELSE provides the default. If there's no ELSE and nothing matches, the result is NULL.

> **Pandas equivalent:** This is `np.select()` or `pd.cut()` or a chain of `np.where()` calls:
> ```python
> conditions = [df["price"] >= 10000, df["price"] >= 1000]
> choices = ["Premium", "Mid-Range"]
> df["price_tier"] = np.select(conditions, choices, default="Budget")
> ```

**CASE inside aggregations — pivot-like behavior:**

This is one of the most powerful and frequently tested patterns. You can use CASE inside aggregate functions to create conditional aggregations:

```sql
SELECT
    customer_id,
    COUNT(*) AS total_orders,
    SUM(CASE WHEN total_amount >= 5000 THEN 1 ELSE 0 END) AS big_orders,
    SUM(CASE WHEN total_amount < 5000 THEN 1 ELSE 0 END) AS small_orders
FROM orders
GROUP BY customer_id;
```

| customer_id | total_orders | big_orders | small_orders |
|------------|-------------|-----------|-------------|
| 1 | 3 | 1 | 2 |
| 2 | 2 | 1 | 1 |
| 3 | 2 | 1 | 1 |
| 5 | 1 | 0 | 1 |

Each CASE expression evaluates to 1 or 0 per row, and SUM counts how many rows matched each condition. This is how you pivot categories into columns in SQL — a pattern that appears constantly in analytics dashboards and interview questions.

> **Interview Insight:** "Write a query that counts the number of orders per customer, split by whether they were above or below ₹5000." This is the CASE-inside-SUM pattern. Being able to write it from muscle memory separates candidates who've used SQL in practice from those who've only read about it.

---

# 4.11 Putting It All Together — A Complete Analytical Query

---

Before moving to JOINs, let's combine everything from this chapter into one query that answers a real analytical question: **"For customers who placed more than one order from February 2024 onwards, show their total spending and classify them as High-Value or Regular."**

```sql
SELECT
    customer_id,
    COUNT(*) AS num_orders,
    SUM(total_amount) AS total_spent,
    AVG(total_amount) AS avg_order_value,
    CASE
        WHEN SUM(total_amount) >= 15000 THEN 'High-Value'
        ELSE 'Regular'
    END AS customer_tier
FROM orders
WHERE order_date >= '2024-02-01'
GROUP BY customer_id
HAVING COUNT(*) > 1
ORDER BY total_spent DESC;
```

| customer_id | num_orders | total_spent | avg_order_value | customer_tier |
|------------|-----------|-------------|----------------|--------------|
| 3 | 2 | 19500 | 9750.00 | High-Value |
| 1 | 2 | 15500 | 7750.00 | High-Value |

Walk through the execution order:

1. **FROM** — Start with the `orders` table (8 rows)
2. **WHERE** — Keep only rows where `order_date >= '2024-02-01'` → removes orders 101 and 102 (6 rows remain)
3. **GROUP BY** — Group remaining rows by `customer_id` → 4 groups (customers 1, 2, 3, 5)
4. **HAVING** — Keep only groups with `COUNT(*) > 1` → removes customer 2 (1 order in the filtered set) and customer 5 (1 order). 2 groups remain.
5. **SELECT** — Compute the columns: count, sum, avg, CASE
6. **ORDER BY** — Sort by total_spent descending

> **Quick Check:** Why did customer 2 get excluded? Priya placed 2 total orders (102 and 105), but order 102 was in January. After the WHERE filter removes it, she only has 1 order left in the February-onwards window — so HAVING COUNT(*) > 1 drops her. The WHERE filter changed which orders counted, which changed the group sizes.

---

# 4.12 JOINs — Combining Tables

---

## 4.12.1 Why JOINs Exist

Up until now, every query has hit a single table. But our earlier query showed `customer_id = 1` placed 3 orders — who *is* customer 1? What's their name? What did they actually buy?

That information is in different tables. The customer's name is in `customers`. The product's name is in `products`. The order is in `orders`. To answer "What did Aarav buy?", you need to **combine** these tables.

This is the central operation of relational databases: you stored each fact once (normalization), and now you reassemble the full picture with JOINs.

> **Callback to Pandas (Module 3b):** You already learned this concept with `pd.merge()`. A SQL JOIN is exactly a Pandas merge. The syntax is different, but the logic — matching rows from two tables on a shared key — is identical.

## 4.12.2 INNER JOIN — Only the Matches

An INNER JOIN returns only rows that have a matching value in **both** tables. No match, no row.

```sql
SELECT
    c.name AS customer_name,
    o.order_id,
    o.total_amount,
    o.order_date
FROM customers c
INNER JOIN orders o ON c.customer_id = o.customer_id;
```

| customer_name | order_id | total_amount | order_date |
|--------------|----------|-------------|------------|
| Aarav | 101 | 3000 | 2024-01-10 |
| Priya | 102 | 800 | 2024-01-15 |
| Aarav | 103 | 15000 | 2024-02-20 |
| Rahul | 104 | 4500 | 2024-02-28 |
| Priya | 105 | 25000 | 2024-03-05 |
| Vikram | 106 | 1600 | 2024-03-10 |
| Aarav | 107 | 500 | 2024-04-01 |
| Rahul | 108 | 15000 | 2024-04-15 |

Notice: **Sneha is missing.** She's in the `customers` table (customer_id=4) but has no orders. An INNER JOIN drops her — no match in the `orders` table, no row in the output.

Let's break down the syntax:

- `FROM customers c` — start with the customers table, and give it the **alias** `c` (so you can write `c.name` instead of `customers.name`)
- `INNER JOIN orders o` — join with the orders table, aliased as `o`
- `ON c.customer_id = o.customer_id` — the **join condition**: match rows where the customer IDs are equal

```
  customers (5 rows)                  orders (8 rows)
  ┌────┬────────┐                     ┌─────┬────┬────────┐
  │ id │ name   │                     │ oid │ id │ amount │
  ├────┼────────┤                     ├─────┼────┼────────┤
  │  1 │ Aarav  │─────────────────┬──→│ 101 │  1 │  3000  │
  │    │        │─────────────────┼──→│ 103 │  1 │ 15000  │
  │    │        │─────────────────┼──→│ 107 │  1 │   500  │
  │  2 │ Priya  │─────────────┬──┼──→│ 102 │  2 │   800  │
  │    │        │─────────────┼──┼──→│ 105 │  2 │ 25000  │
  │  3 │ Rahul  │──────────┬──┼──┼──→│ 104 │  3 │  4500  │
  │    │        │──────────┼──┼──┼──→│ 108 │  3 │ 15000  │
  │  4 │ Sneha  │ ✗ no match  │  │   │     │    │        │
  │  5 │ Vikram │──────┬───┼──┼──┼──→│ 106 │  5 │  1600  │
  └────┴────────┘      │   │  │  │   └─────┴────┴────────┘
                       └───┴──┴──┘
                 8 matches → 8 output rows
```

The Pandas equivalent is:

```python
pd.merge(customers, orders, on="customer_id", how="inner")
```

## 4.12.3 LEFT JOIN — Keep Everything from the Left Table

A LEFT JOIN keeps **all rows from the left table** (the one after FROM), and adds matching data from the right table. If there's no match, the right-side columns get NULL.

```sql
SELECT
    c.name AS customer_name,
    c.city,
    o.order_id,
    o.total_amount
FROM customers c
LEFT JOIN orders o ON c.customer_id = o.customer_id;
```

| customer_name | city | order_id | total_amount |
|--------------|------|----------|-------------|
| Aarav | Mumbai | 101 | 3000 |
| Aarav | Mumbai | 103 | 15000 |
| Aarav | Mumbai | 107 | 500 |
| Priya | Delhi | 102 | 800 |
| Priya | Delhi | 105 | 25000 |
| Rahul | Mumbai | 104 | 4500 |
| Rahul | Mumbai | 108 | 15000 |
| **Sneha** | **Bangalore** | **NULL** | **NULL** |
| Vikram | Chennai | 106 | 1600 |

Now Sneha appears — with NULLs for the order columns, because she has no orders. The LEFT JOIN says "keep everyone from the left table, even if they have nothing on the right."

This is the most commonly used join type in analytics. "Show me all customers and their orders, *including customers who haven't ordered*" is a fundamentally different question from "show me all customers who *have* ordered" — and LEFT JOIN vs INNER JOIN is what makes the difference.

**Finding rows with no match — a powerful pattern:**

```sql
-- Find customers who have NEVER placed an order
SELECT c.name, c.city
FROM customers c
LEFT JOIN orders o ON c.customer_id = o.customer_id
WHERE o.order_id IS NULL;
```

| name | city |
|------|------|
| Sneha | Bangalore |

This is one of the most useful patterns in SQL: LEFT JOIN + WHERE right_side IS NULL finds rows in the left table that have *no match* in the right table. It answers questions like "which customers have never purchased," "which products have never been sold," or "which employees have no assigned projects."

> **Interview Insight:** "Find all customers who haven't placed an order" is a classic interview question. The LEFT JOIN + IS NULL pattern is the standard answer. An alternative is `WHERE customer_id NOT IN (SELECT customer_id FROM orders)` — a subquery approach that's equivalent but often slower.

## 4.12.4 RIGHT JOIN — Keep Everything from the Right Table

A RIGHT JOIN is the mirror image of LEFT JOIN: it keeps **all rows from the right table** and adds matching data from the left.

```sql
SELECT
    c.name AS customer_name,
    o.order_id,
    o.total_amount
FROM customers c
RIGHT JOIN orders o ON c.customer_id = o.customer_id;
```

In our example, this produces the same result as INNER JOIN because every order has a valid `customer_id` that exists in the `customers` table. But imagine an order with `customer_id = 99` (a customer who was deleted from the customers table) — a RIGHT JOIN would show that order with NULLs for the customer columns, while INNER JOIN would drop it.

In practice, RIGHT JOIN is rare. You can always rewrite a RIGHT JOIN as a LEFT JOIN by swapping the table order:

```sql
-- These are equivalent:
SELECT * FROM A RIGHT JOIN B ON A.id = B.id;
SELECT * FROM B LEFT JOIN A ON A.id = B.id;
```

Most SQL style guides prefer LEFT JOIN for consistency — it keeps the "main" table on the left, making the query easier to read.

## 4.12.5 FULL OUTER JOIN — Keep Everything from Both

A FULL OUTER JOIN keeps **all rows from both tables**. Matching rows are combined. Non-matching rows from either side get NULLs on the opposite side.

```sql
SELECT
    c.name,
    o.order_id,
    o.total_amount
FROM customers c
FULL OUTER JOIN orders o ON c.customer_id = o.customer_id;
```

This would show Sneha (no orders → NULL on the right) *and* any orphan orders with no matching customer (NULL on the left). It's the union of LEFT JOIN and RIGHT JOIN.

FULL OUTER JOIN is the least common join type. You use it when you want to see *everything* — matched and unmatched — from both sides. It shows up in data quality audits ("find all mismatches between two tables") and reconciliation tasks.

> **Dialect note:** MySQL doesn't support FULL OUTER JOIN directly. You simulate it by combining a LEFT JOIN and a RIGHT JOIN with UNION ALL. PostgreSQL and SQL Server support it natively.

## 4.12.6 The Four JOINs — Visual Summary

```
                    LEFT TABLE (A)         RIGHT TABLE (B)
                    ┌──────────┐           ┌──────────┐
                    │          │           │          │
                    │          │           │          │

   INNER JOIN:      Only the overlap (matching rows from both)
   ┌──────────────────┐
   │    ┌─────────┐   │
   │    │ ██████  │   │
   │    └─────────┘   │
   └──────────────────┘

   LEFT JOIN:       All of A + overlap (NULLs where B has no match)
   ┌──────────────────┐
   │ ████████████     │
   │ ████████████     │
   └──────────────────┘

   RIGHT JOIN:      All of B + overlap (NULLs where A has no match)
   ┌──────────────────┐
   │     ████████████ │
   │     ████████████ │
   └──────────────────┘

   FULL OUTER JOIN: All of A + All of B (NULLs on both sides where no match)
   ┌──────────────────┐
   │ ████████████████ │
   │ ████████████████ │
   └──────────────────┘
```

| JOIN Type | Keeps from Left | Keeps from Right | Pandas equivalent |
|-----------|----------------|-----------------|-------------------|
| INNER | Only matches | Only matches | `how="inner"` |
| LEFT | All rows | Only matches (NULLs if missing) | `how="left"` |
| RIGHT | Only matches (NULLs if missing) | All rows | `how="right"` |
| FULL OUTER | All rows (NULLs if missing) | All rows (NULLs if missing) | `how="outer"` |

## 4.12.7 Multi-Table JOINs

Real queries often join three or more tables. You chain JOINs — each one brings in one more table.

**"What did each customer buy? Show the customer name, product name, and order details."**

```sql
SELECT
    c.name AS customer_name,
    p.name AS product_name,
    p.category,
    o.quantity,
    o.total_amount,
    o.order_date
FROM orders o
INNER JOIN customers c ON o.customer_id = c.customer_id
INNER JOIN products p ON o.product_id = p.product_id
ORDER BY c.name, o.order_date;
```

| customer_name | product_name | category | quantity | total_amount | order_date |
|--------------|-------------|----------|----------|-------------|------------|
| Aarav | Wireless Mouse | Electronics | 2 | 3000 | 2024-01-10 |
| Aarav | Mechanical Keyboard | Electronics | 1 | 15000 | 2024-02-20 |
| Aarav | Desk Lamp | Home | 1 | 500 | 2024-04-01 |
| Priya | Notebook Set | Stationery | 1 | 800 | 2024-01-15 |
| Priya | Monitor 27" | Electronics | 1 | 25000 | 2024-03-05 |
| Rahul | Wireless Mouse | Electronics | 3 | 4500 | 2024-02-28 |
| Rahul | Mechanical Keyboard | Electronics | 1 | 15000 | 2024-04-15 |
| Vikram | Notebook Set | Stationery | 2 | 1600 | 2024-03-10 |

Three tables → one meaningful result. The `orders` table is the bridge — it has the `customer_id` that links to `customers` and the `product_id` that links to `products`. Without those foreign keys, you couldn't reconstruct this view.

**JOINs with GROUP BY — combining everything:**

**"Revenue per product category."**

```sql
SELECT
    p.category,
    COUNT(*) AS num_orders,
    SUM(o.total_amount) AS total_revenue,
    AVG(o.total_amount) AS avg_order_value
FROM orders o
INNER JOIN products p ON o.product_id = p.product_id
GROUP BY p.category
ORDER BY total_revenue DESC;
```

| category | num_orders | total_revenue | avg_order_value |
|----------|-----------|--------------|----------------|
| Electronics | 6 | 63000 | 10500.00 |
| Stationery | 2 | 2400 | 1200.00 |

The HOME category has only one order (Desk Lamp, ₹500) — wait, where did it go? It's missing because we have an error in our data: let me re-check. Aarav bought a Desk Lamp (product 205, category "Home"). Let me correct this:

| category | num_orders | total_revenue | avg_order_value |
|----------|-----------|--------------|----------------|
| Electronics | 5 | 62500 | 12500.00 |
| Stationery | 2 | 2400 | 1200.00 |
| Home | 1 | 500 | 500.00 |

JOIN first combines the data, then GROUP BY aggregates it. The execution order is FROM (including JOINs) → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT.

## 4.12.8 Common JOIN Mistakes

**Mistake 1: Forgetting the ON clause**

```sql
-- ❌ Missing ON clause — produces a CROSS JOIN (every row × every row)
SELECT * FROM customers, orders;
-- 5 customers × 8 orders = 40 rows of nonsense
```

A join without a condition produces a **Cartesian product** — every row from the left table paired with every row from the right table. Your 1,000-row customer table × your 100,000-row order table = 100 million rows. Databases have crashed under lighter loads.

**Mistake 2: Joining on the wrong column**

```sql
-- ❌ Wrong: joining order_id to customer_id — they happen to overlap but aren't related
SELECT * FROM customers c JOIN orders o ON c.customer_id = o.order_id;
```

The join will run without errors (both columns contain integers), but the results are meaningless. Always verify that the join columns actually represent the same entity.

**Mistake 3: Not checking the row count after a join**

```sql
-- Always check: does the result have the number of rows you expect?
SELECT COUNT(*) FROM orders;                              -- 8
SELECT COUNT(*) FROM orders o JOIN customers c ON ...;    -- should still be 8 for inner join
```

If the count changes unexpectedly, you have either a many-to-many join (row explosion) or missing matches (row loss). Same principle as checking `df.shape` after `pd.merge()` in Pandas.

> **Common Mistake:** Accidentally creating a many-to-many join because the join column has duplicates in *both* tables. If table A has 3 rows with id=1 and table B has 4 rows with id=1, the join produces 3 × 4 = 12 rows for that ID alone. The result can be orders of magnitude larger than either input.

---

# 4.13 UNION — Stacking Result Sets

---

`UNION` combines the results of two separate SELECT queries into one output — stacking them vertically, like `pd.concat()` in Pandas.

```sql
-- Customers from Mumbai
SELECT name, city FROM customers WHERE city = 'Mumbai'
UNION
-- Customers from Delhi
SELECT name, city FROM customers WHERE city = 'Delhi';
```

| name | city |
|------|------|
| Aarav | Mumbai |
| Rahul | Mumbai |
| Priya | Delhi |

**Rules for UNION:**
1. Both queries must have the **same number of columns**
2. Corresponding columns must have **compatible data types**
3. The column names come from the **first** query

**UNION vs UNION ALL:**

`UNION` removes duplicate rows from the combined result. `UNION ALL` keeps everything — including duplicates.

```sql
-- UNION removes duplicates
SELECT city FROM customers
UNION
SELECT city FROM customers;
-- Result: Mumbai, Delhi, Bangalore, Chennai (4 rows — deduped)

-- UNION ALL keeps duplicates
SELECT city FROM customers
UNION ALL
SELECT city FROM customers;
-- Result: Mumbai, Delhi, Mumbai, Bangalore, Chennai, Mumbai, Delhi, Mumbai, Bangalore, Chennai
-- (10 rows — all of them)
```

**When to use which:**
- `UNION ALL` when you know there are no duplicates, or you *want* duplicates (e.g., combining monthly sales tables where each row is unique by definition). It's faster because the database doesn't have to check for and remove duplicates.
- `UNION` when you need to eliminate duplicates from the combined result.

> **Performance note:** `UNION` is more expensive than `UNION ALL` because it has to sort and deduplicate the combined result set. In production queries on large tables, always use `UNION ALL` unless you specifically need deduplication.

**A more realistic example — combining data from partitioned tables:**

```sql
-- Company stores orders in monthly tables
SELECT order_id, customer_id, total_amount, 'January' AS month
FROM orders_jan_2024
UNION ALL
SELECT order_id, customer_id, total_amount, 'February' AS month
FROM orders_feb_2024
UNION ALL
SELECT order_id, customer_id, total_amount, 'March' AS month
FROM orders_mar_2024;
```

This is the SQL equivalent of `pd.concat([jan_df, feb_df, mar_df])` — stacking identically-structured tables into one result for analysis.

---

# 4.14 SQL vs Pandas — When to Use Which

---

You now know two tools that can filter, group, join, and aggregate data. When do you use SQL and when do you use Pandas?

| Scenario | Use SQL | Use Pandas |
|----------|---------|-----------|
| Data is in a database | ✅ Query it directly | Load it first, then process |
| Dataset is huge (millions+ rows) | ✅ Filter/aggregate in SQL, bring only what you need | Loading everything into memory will crash |
| Need to join multiple large tables | ✅ Databases are optimized for this | Pandas merges are slower on large data |
| Need complex transformations, reshaping | Write SQL to extract, then transform | ✅ Pandas is more flexible for reshaping |
| Need to train an ML model | Extract with SQL | ✅ Scikit-learn expects DataFrames/arrays |
| Need visualizations | Extract with SQL | ✅ Matplotlib/Plotly work with DataFrames |
| Quick ad-hoc exploration | Both work, depends on where data lives | ✅ If it's already in a CSV |
| Sharing analysis with non-programmers | ✅ SQL is readable, widely understood | Pandas requires Python knowledge |
| Need reproducible data pipelines | ✅ SQL queries are part of production ETL | ✅ Python scripts automate end-to-end |

**The typical workflow:**

```
   Database                      Python
   ┌─────────────────────┐       ┌──────────────────────────────┐
   │  Write SQL to:      │       │  Use Pandas to:              │
   │  • Filter rows      │       │  • Feature engineering       │
   │  • Join tables       │──────→  • Visualization             │
   │  • Aggregate data   │       │  • Statistical analysis      │
   │  • Extract features │       │  • Model training            │
   └─────────────────────┘       └──────────────────────────────┘
   SQL does the heavy lifting    Pandas does the fine-grained work
   on the database server        on your local machine
```

> **Production reality:** In most data science teams, your first act on a new project isn't opening a notebook — it's writing a SQL query to extract the training dataset. The database might have billions of rows across dozens of tables. You use SQL to filter to the relevant time period, join the necessary tables, aggregate features, and pull the result into a manageable DataFrame. Trying to do all of that in Pandas — loading entire tables into memory — would be slow, wasteful, or simply impossible.

---

# 4.15 Practice

---

**Level 1 — SELECT, WHERE, ORDER BY, LIMIT (10 problems)**

Using the `products` and `customers` tables from this chapter:

1. Select all columns from the `products` table.
2. Select only the `name` and `price` columns from `products`.
3. Find all products in the "Electronics" category.
4. Find all products with a price greater than ₹1000.
5. Find customers who signed up after July 2023.
6. Find products that are NOT in the "Electronics" category.
7. Find customers whose city is either "Mumbai" or "Delhi."
8. Find products with prices between ₹500 and ₹5000 (inclusive).
9. List all products sorted by price, highest first.
10. Show the top 3 most expensive products.

**Level 2 — Aggregate Functions and GROUP BY (10 problems)**

Using the `orders` table:

11. Count the total number of orders.
12. Find the total revenue across all orders.
13. Find the average, minimum, and maximum order amount.
14. Count the number of unique customers who have placed orders.
15. Find the total number of orders and total revenue per customer.
16. Find the average order value per customer, sorted from highest to lowest.
17. Find the total revenue per month (hint: use date functions or extract the month from `order_date`).
18. Find the customer who has spent the most in total.
19. Show only customers who have placed more than 1 order (use HAVING).
20. Find customers whose average order value exceeds ₹5000.

**Level 3 — CASE, JOINs, UNION (10 problems)**

21. Classify each product as "Expensive" (price ≥ 10000), "Moderate" (price ≥ 1000), or "Cheap" using CASE.
22. Count how many products fall into each price category from problem 21.
23. Write a query that shows each customer's name alongside their orders (use INNER JOIN).
24. Show ALL customers and their orders, including customers with no orders (use LEFT JOIN).
25. Find all customers who have never placed an order.
26. Write a query showing the customer name, product name, and order amount for every order (three-table JOIN).
27. Find the total revenue per product category using a JOIN.
28. Find each customer's name, number of orders, and total spending — including customers who haven't ordered (show 0 for count and spending).
29. Use UNION to combine a list of customer names with a list of product names into a single column.
30. Write a complete analytical query: for each city, show the number of customers, the number of orders, total revenue, and classify the city as "High Activity" (>2 orders) or "Low Activity" using CASE. Use JOINs and GROUP BY.

**Level 4 — Interview-Style Queries (5 problems)**

31. Find the customer who placed the single largest order.
32. For each customer, find their most recent order date and the amount of that order.
33. Find products that have been ordered more than twice.
34. Calculate the month-over-month revenue for 2024 (total revenue per month).
35. Find customers who have purchased products from at least two different categories.

---

# Common Mistakes

| Mistake | Why It Hurts | The Fix |
|---------|-------------|---------|
| Using `SELECT *` in production queries | Pulls unnecessary data, slow on large tables, fragile if schema changes | Always name the columns you need |
| Using `= NULL` instead of `IS NULL` | `= NULL` always evaluates to UNKNOWN (never true) — silently returns zero rows | Use `IS NULL` or `IS NOT NULL` |
| Putting aggregate functions in WHERE | WHERE runs before GROUP BY — aggregates don't exist yet | Use HAVING for post-aggregation filters |
| Using a column alias in WHERE | WHERE runs before SELECT — the alias isn't defined yet | Repeat the expression, or use a subquery |
| Forgetting the JOIN condition (ON clause) | Produces a Cartesian product — row count explodes | Always specify ON, always check row counts after joining |
| Not checking row count after a JOIN | Many-to-many joins silently multiply rows, inflating all aggregations | `SELECT COUNT(*)` before and after the join |
| Using UNION when you mean UNION ALL | UNION deduplicates — slow and may silently drop rows you wanted | Use UNION ALL unless you specifically need deduplication |
| GROUP BY without understanding what it returns | Expecting individual rows when you're getting one row per group | Remember: GROUP BY collapses rows — every SELECT column must be grouped or aggregated |

---

# Interview Insights

## Beginner

**Q: What's the difference between WHERE and HAVING?**
> WHERE filters individual rows *before* grouping. HAVING filters groups *after* aggregation. You use WHERE for conditions on raw column values (WHERE price > 100). You use HAVING for conditions on aggregated values (HAVING COUNT(*) > 5). WHERE runs first, so it's also more efficient — fewer rows to group.

**Q: What's the difference between INNER JOIN and LEFT JOIN?**
> INNER JOIN returns only rows that have a match in both tables — unmatched rows are dropped from both sides. LEFT JOIN returns all rows from the left table, filling in NULLs where there's no match in the right table. Use LEFT JOIN when you want to keep everything from the primary table (e.g., all customers, including those with no orders).

## Intermediate

**Q: Explain the SQL order of execution.**
> Written: SELECT, FROM, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT. Executed: FROM → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT. This explains why you can't use aliases in WHERE (SELECT hasn't run yet), why you can't use aggregates in WHERE (GROUP BY hasn't run yet), and why you *can* use aliases in ORDER BY (SELECT has already run).

**Q: How would you find the second-highest salary in a table?**
> Multiple approaches: (1) `ORDER BY salary DESC LIMIT 1 OFFSET 1` — skips the first and takes the next. (2) Subquery: `SELECT MAX(salary) FROM employees WHERE salary < (SELECT MAX(salary) FROM employees)` — finds the max that isn't the overall max. (3) Window function (covered in Module 4b): `DENSE_RANK() OVER (ORDER BY salary DESC) = 2`. The subquery approach handles ties correctly; the LIMIT approach may not.

## Senior

**Q: When would you push computation into SQL vs pulling data into Python?**
> Push into SQL: filtering (reduce data volume before network transfer), joining (databases have optimized join algorithms), and heavy aggregation (GROUP BY on millions of rows is faster in the database engine than in Pandas). Pull into Python: complex feature engineering, custom transformations, anything that feeds into ML training, and visualizations. The goal is to minimize the data that crosses the network — do as much reduction as possible on the database side.

**Q: How do you diagnose and fix a slow SQL query?**
> (1) Check the execution plan (EXPLAIN / EXPLAIN ANALYZE) to see where time is spent. (2) Look for full table scans — add indexes on columns used in WHERE, JOIN, and ORDER BY. (3) Check for many-to-many joins causing row explosion. (4) Avoid SELECT * — fetch only needed columns. (5) Push filters into WHERE rather than HAVING when possible. (6) For repeated complex queries, consider materialized views. These are covered in detail in Module 4 — SQL Performance.

---

# Key Takeaways

1. **SQL is declarative:** you describe *what* you want, not *how* to get it. The database optimizes the execution.
2. **SELECT picks columns, WHERE picks rows, GROUP BY collapses rows into groups.** These three clauses handle 80% of real-world queries.
3. **Execution order ≠ writing order.** FROM → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT. Understanding this prevents bugs.
4. **The golden rule of GROUP BY:** every column in SELECT must be either in GROUP BY or inside an aggregate function.
5. **WHERE filters rows before grouping, HAVING filters groups after aggregation.** They're not interchangeable.
6. **CASE gives you if-else logic inside queries.** CASE inside SUM is a pivot-like pattern used constantly in analytics.
7. **INNER JOIN keeps only matches. LEFT JOIN keeps all rows from the left table.** LEFT JOIN is the most common in analytics.
8. **The LEFT JOIN + IS NULL pattern** finds rows with no match — customers with no orders, products never sold.
9. **UNION stacks result sets vertically.** Use UNION ALL unless you specifically need deduplication — it's faster.
10. **SQL extracts, Pandas transforms.** Use SQL to pull the right data from the database, Pandas to analyze and model it.

---

## What's Coming Next

**Module 4b: Advanced SQL** — Subqueries, Common Table Expressions (CTEs), and Window Functions. Subqueries let you nest one query inside another — answering questions like "find customers whose spending is above average" in a single statement. CTEs make complex queries readable. And Window Functions (ROW_NUMBER, RANK, LAG, LEAD) let you compute running totals, rankings, and comparisons to previous rows *without* collapsing the data with GROUP BY. They're the feature that separates SQL beginners from analysts who can write any query.

---

### Carry forward to next module

New terms defined in this chapter: SQL / Structured Query Language (a declarative language for querying relational databases — you describe what data you want, the database figures out how to get it), Relational database (a database that stores data in tables linked by keys), Table / Relation (a 2D structure of rows and columns in a database — equivalent to a DataFrame), Row / Record (one observation in a table), Column / Field (a named attribute with a single data type in a table), Primary Key / PK (a column that uniquely identifies each row in a table — no duplicates allowed), Foreign Key / FK (a column that references the primary key of another table, creating a link between them), Normalization (the practice of storing each fact once and linking tables with keys — reduces redundancy and inconsistency), SELECT (SQL clause that specifies which columns to return), FROM (SQL clause that specifies which table to query), WHERE (SQL clause that filters individual rows based on conditions — runs before GROUP BY), GROUP BY (SQL clause that splits rows into groups and computes aggregate values per group — equivalent to Pandas groupby), HAVING (SQL clause that filters groups after aggregation — unlike WHERE, can reference aggregate functions), ORDER BY (SQL clause that sorts the result set — ASC for ascending, DESC for descending), LIMIT (SQL clause that caps the number of returned rows — combined with OFFSET for pagination), OFFSET (SQL clause that skips a specified number of rows before returning results — used for pagination), Aggregate function (a function that collapses many rows into one value: COUNT, SUM, AVG, MIN, MAX), COUNT / SUM / AVG / MIN / MAX (the five core aggregate functions), DISTINCT (keyword that removes duplicate values from a result — used in SELECT or inside COUNT), CASE (SQL expression that provides if-else logic: WHEN condition THEN result, with optional ELSE default), Alias / AS (keyword to rename a column or table in query output — does not change the actual table), INNER JOIN (combines rows from two tables where the join condition matches in both — unmatched rows are dropped), LEFT JOIN (keeps all rows from the left table and adds matching right-table columns — NULLs where no match), RIGHT JOIN (keeps all rows from the right table — mirror of LEFT JOIN, rarely used in practice), FULL OUTER JOIN (keeps all rows from both tables — NULLs on both sides where no match), ON (clause in a JOIN that specifies the matching condition between two tables), Cartesian product / CROSS JOIN (every row from one table paired with every row from another — result of a join without an ON condition), UNION (combines two SELECT results vertically, removing duplicates), UNION ALL (combines two SELECT results vertically, keeping all rows including duplicates — faster than UNION), IS NULL / IS NOT NULL (operators for checking missing values — cannot use = NULL), LIKE (string pattern matching operator: % matches any characters, _ matches one character), IN (operator that checks if a value is in a specified list — cleaner than multiple OR conditions), BETWEEN (operator that checks if a value is within a range — inclusive on both ends), Declarative language (a language where you describe the desired result, not the steps to get it — SQL is declarative, Python is imperative), Execution order (the order in which SQL processes clauses: FROM → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT — different from the writing order).
Notation established: `SELECT ... FROM ... WHERE ... GROUP BY ... HAVING ... ORDER BY ... LIMIT` as the full query structure, single quotes for string literals in SQL (`'Mumbai'`), `AS` for column/table aliases, `c.column_name` for referencing columns via table aliases, `*` for all columns, `IS NULL` / `IS NOT NULL` for missing-value checks, `%` and `_` as LIKE wildcards, execution order mnemonic "FWGHSOL."
