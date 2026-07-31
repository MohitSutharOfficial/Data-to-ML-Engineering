---
title: "Advanced SQL for Data Science"
phase: "Phase 1: Data Science Foundations — Module 4b of 10 (SQL Advanced)"
prerequisites: "Data Literacy (Module 1), Mathematics (Module 2), Python/NumPy/Pandas/Data Cleaning (Module 3), SQL Fundamentals (Module 4a)"
estimated_read_time: "1–2 weeks"
learning_objectives:
  - "Write subqueries in WHERE, FROM, and SELECT — and recognize when a subquery is the cleanest solution vs a JOIN"
  - "Refactor deeply nested subqueries into readable Common Table Expressions (CTEs) — and chain multiple CTEs in a single query"
  - "Use window functions (ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD) to rank, compare, and analyze rows without collapsing data"
  - "Compute running totals, moving averages, and period-over-period changes using window frames"
  - "Understand views and indexes — what they do, when to create them, and how they affect query performance"
---

# Module 4b — Advanced SQL for Data Science

---

You can now write a SELECT query that filters, groups, joins, and aggregates. For most everyday questions — "total revenue by city," "customers who haven't ordered," "top 5 products by sales" — you have the tools.

But try to answer this: **"For each customer, show their most recent order and how much more (or less) they spent compared to their previous order."**

Think about it for a moment. You need each customer's orders in chronological order. You need to look at the *current* row and the *previous* row simultaneously. And you need to do this *per customer*, not across the whole table.

GROUP BY can't help — it collapses rows into one per group, and you need to keep every order visible. Self-JOINs could work, but they get tangled fast. Subqueries could work, but the nesting becomes a nightmare.

This is the kind of question where SQL beginners hit a wall and switch to Pandas. This chapter removes that wall. By the end, you'll answer questions like this in four lines of SQL — and you'll wonder how you ever got by without window functions.

We'll cover three major tools:

1. **Subqueries** — nesting one query inside another
2. **CTEs** — making complex queries readable
3. **Window functions** — the single most powerful analytical SQL feature

Then we'll close with **views** and **indexes** — the database-side tools that make your queries reusable and fast.

We're still using the same e-commerce database from Module 4a (customers, orders, products). If you need a refresher on the data, flip back to section 4.1.

---

# 4.16 Subqueries — A Query Inside a Query

---

## 4.16.1 The Problem That Creates Subqueries

"Find all customers who have spent more than the average total order amount."

You know how to compute the average: `SELECT AVG(total_amount) FROM orders` → 8175. And you know how to filter: `WHERE total_amount > 8175`. But you can't hardcode 8175 — the average changes as new orders come in. You need the database to compute the average *and* use it as a filter, all in one query.

A **subquery** (also called an **inner query** or **nested query**) is a SELECT statement embedded inside another SQL statement. The inner query runs first, produces a result, and the outer query uses that result.

```sql
SELECT order_id, customer_id, total_amount
FROM orders
WHERE total_amount > (SELECT AVG(total_amount) FROM orders);
```

| order_id | customer_id | total_amount |
|----------|------------|-------------|
| 103 | 1 | 15000 |
| 105 | 2 | 25000 |
| 108 | 3 | 15000 |

The subquery `(SELECT AVG(total_amount) FROM orders)` runs first and returns a single number: 8175. Then the outer query becomes effectively `WHERE total_amount > 8175`. The database does both steps for you.

> **Callback to Pandas (Module 3b):** This is the same pattern as `df[df["total_amount"] > df["total_amount"].mean()]`. Pandas lets you inline the computation naturally. In SQL, you need the subquery syntax to achieve the same thing.

## 4.16.2 Three Places Subqueries Live

Subqueries can appear in three positions, each serving a different purpose.

### In WHERE — Filtering with a Computed Value

You've just seen this. The subquery returns a value (or a set of values) that the outer WHERE clause uses for comparison.

**Scalar subquery** (returns one value):

```sql
-- Orders above average
SELECT * FROM orders
WHERE total_amount > (SELECT AVG(total_amount) FROM orders);
```

**List subquery with IN** (returns multiple values):

```sql
-- Find customer details for customers who have placed orders
SELECT name, city
FROM customers
WHERE customer_id IN (SELECT DISTINCT customer_id FROM orders);
```

| name | city |
|------|------|
| Aarav | Mumbai |
| Priya | Delhi |
| Rahul | Mumbai |
| Vikram | Chennai |

Sneha is missing — she has no orders. The subquery returns the list `(1, 2, 3, 5)`, and the outer query filters `customers` to only those IDs.

> **Think About It:** This achieves the same result as `SELECT DISTINCT c.name, c.city FROM customers c INNER JOIN orders o ON c.customer_id = o.customer_id`. Two tools, same answer. When should you use which? The JOIN approach is generally preferred — it's more readable, and the database can optimize it better. Use the IN subquery when you just need a yes/no existence check and don't need any columns from the inner table.

**EXISTS** (returns true/false):

```sql
-- Customers who have at least one order
SELECT name, city
FROM customers c
WHERE EXISTS (
    SELECT 1 FROM orders o
    WHERE o.customer_id = c.customer_id
);
```

`EXISTS` doesn't care *what* the subquery returns — only whether it returns *any rows at all*. `SELECT 1` is a convention; you could write `SELECT *` or `SELECT 42` — it doesn't matter. If the subquery finds at least one matching row, EXISTS returns true.

The opposite — `WHERE NOT EXISTS (...)` — finds rows with no match. It's an alternative to the LEFT JOIN + IS NULL pattern from Module 4a:

```sql
-- Customers with NO orders (three equivalent approaches):

-- 1. LEFT JOIN + IS NULL (from Module 4a)
SELECT c.name FROM customers c
LEFT JOIN orders o ON c.customer_id = o.customer_id
WHERE o.order_id IS NULL;

-- 2. NOT IN
SELECT name FROM customers
WHERE customer_id NOT IN (SELECT customer_id FROM orders);

-- 3. NOT EXISTS
SELECT name FROM customers c
WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id);
```

All three return Sneha. Which is "best"? For small tables, it doesn't matter. For large tables, EXISTS and the LEFT JOIN approach are generally faster than NOT IN — especially if the subquery column could contain NULLs (NOT IN with NULLs produces surprising results; we'll cover that in the common mistakes section).

### In FROM — Creating a Temporary Table

A subquery in FROM creates a temporary result set that the outer query treats like a table. This is called a **derived table** or **inline view**.

```sql
-- Step 1: Compute total spending per customer (inner query)
-- Step 2: Find the average of those totals (outer query)
SELECT AVG(customer_total) AS avg_customer_spending
FROM (
    SELECT customer_id, SUM(total_amount) AS customer_total
    FROM orders
    GROUP BY customer_id
) AS customer_totals;
```

| avg_customer_spending |
|----------------------|
| 16350.00 |

Why can't you do this in one step? Because `AVG(SUM(total_amount))` — nesting aggregate functions — isn't allowed in SQL. You have to compute the SUM first (inner query), then compute the AVG of those sums (outer query). The derived table bridges the gap.

> **Note the `AS customer_totals` alias.** Most databases require you to name the derived table, even if you never reference the name. PostgreSQL and MySQL both enforce this. Forgetting the alias is a common syntax error.

### In SELECT — Computing a Per-Row Value

A subquery in the SELECT clause computes a value for each row of the outer query. This is called a **correlated subquery** when it references the outer query's columns.

```sql
SELECT
    c.name,
    c.city,
    (SELECT COUNT(*) FROM orders o WHERE o.customer_id = c.customer_id) AS num_orders,
    (SELECT SUM(total_amount) FROM orders o WHERE o.customer_id = c.customer_id) AS total_spent
FROM customers c;
```

| name | city | num_orders | total_spent |
|------|------|-----------|-------------|
| Aarav | Mumbai | 3 | 18500 |
| Priya | Delhi | 2 | 25800 |
| Rahul | Mumbai | 2 | 19500 |
| Sneha | Bangalore | 0 | NULL |
| Vikram | Chennai | 1 | 1600 |

Each subquery runs *once per row* of the outer query. For Aarav, it counts orders where `customer_id = 1`. For Priya, `customer_id = 2`. And so on. This is a **correlated subquery** — the inner query references `c.customer_id` from the outer query, so it can't run independently.

> **Performance warning:** Correlated subqueries in SELECT run once per row. For a 5-row customers table, that's fine. For a million-row table, each subquery executes a million times. In production, this is usually rewritten as a LEFT JOIN with GROUP BY — same result, much faster:
> ```sql
> SELECT c.name, c.city, COUNT(o.order_id) AS num_orders, COALESCE(SUM(o.total_amount), 0) AS total_spent
> FROM customers c
> LEFT JOIN orders o ON c.customer_id = o.customer_id
> GROUP BY c.name, c.city;
> ```

## 4.16.3 Subquery Summary

| Position | What it does | Example pattern |
|----------|-------------|----------------|
| **WHERE** | Filters rows using a computed value or set | `WHERE col > (SELECT AVG(...))` |
| **FROM** | Creates a temporary table for the outer query | `FROM (SELECT ... GROUP BY ...) AS t` |
| **SELECT** | Computes a per-row value from another table | `(SELECT COUNT(*) FROM ... WHERE ...)` |

---

# 4.17 Common Table Expressions (CTEs) — Readable Complex Queries

---

## 4.17.1 The Readability Problem

Subqueries get the job done, but they nest. And nested queries are hard to read.

```sql
-- "Find customers whose total spending is above the average customer spending"
SELECT customer_id, customer_total
FROM (
    SELECT customer_id, SUM(total_amount) AS customer_total
    FROM orders
    GROUP BY customer_id
) AS customer_totals
WHERE customer_total > (
    SELECT AVG(customer_total)
    FROM (
        SELECT customer_id, SUM(total_amount) AS customer_total
        FROM orders
        GROUP BY customer_id
    ) AS customer_totals_2
);
```

This works. It's also miserable to read. The same subquery — computing total spending per customer — appears *twice*. If you need to change the logic, you have to change it in two places. If you miss one, you have a bug.

**CTEs fix this.** A CTE (Common Table Expression) lets you name a subquery and define it *before* the main query, then reference it by name — as many times as you want.

## 4.17.2 The WITH Clause

```sql
WITH customer_totals AS (
    SELECT customer_id, SUM(total_amount) AS total_spent
    FROM orders
    GROUP BY customer_id
)
SELECT customer_id, total_spent
FROM customer_totals
WHERE total_spent > (SELECT AVG(total_spent) FROM customer_totals);
```

| customer_id | total_spent |
|------------|-------------|
| 1 | 18500 |
| 2 | 25800 |
| 3 | 19500 |

Same result as the nested version. But the logic is defined once, named clearly, and referenced twice — once in the main query and once in the subquery. If the business logic changes (say, you want to exclude refunded orders), you change it in one place.

**How to read it:** Think of `WITH ... AS (...)` as "let me define a temporary named table first, then use it." The CTE exists only for the duration of the query — it's not saved permanently, and it's invisible to other queries.

> **Pandas analogy:** A CTE is like assigning an intermediate DataFrame to a variable:
> ```python
> # Without CTE (inline everything):
> df[df["total"] > df["total"].mean()]
>
> # With CTE (named intermediate):
> customer_totals = df.groupby("customer_id")["total_amount"].sum().reset_index()
> customer_totals[customer_totals["total_amount"] > customer_totals["total_amount"].mean()]
> ```
> Same logic, but the named intermediate is far easier to debug and modify.

## 4.17.3 Chaining Multiple CTEs

The real power of CTEs emerges when you chain several of them. Each CTE can reference the ones defined before it, building up complex logic step by step.

**"For each customer, show their name, total spending, spending rank, and whether they're above or below the average."**

```sql
WITH customer_spending AS (
    -- Step 1: Total spending per customer
    SELECT
        c.name,
        c.customer_id,
        COALESCE(SUM(o.total_amount), 0) AS total_spent
    FROM customers c
    LEFT JOIN orders o ON c.customer_id = o.customer_id
    GROUP BY c.name, c.customer_id
),
spending_stats AS (
    -- Step 2: Compute the average across all customers
    SELECT AVG(total_spent) AS avg_spent
    FROM customer_spending
)
-- Step 3: Combine and classify
SELECT
    cs.name,
    cs.total_spent,
    ss.avg_spent,
    CASE
        WHEN cs.total_spent > ss.avg_spent THEN 'Above Average'
        WHEN cs.total_spent = 0 THEN 'No Orders'
        ELSE 'Below Average'
    END AS spending_category
FROM customer_spending cs, spending_stats ss
ORDER BY cs.total_spent DESC;
```

| name | total_spent | avg_spent | spending_category |
|------|-----------|---------|------------------|
| Priya | 25800 | 13080.00 | Above Average |
| Rahul | 19500 | 13080.00 | Above Average |
| Aarav | 18500 | 13080.00 | Above Average |
| Vikram | 1600 | 13080.00 | Below Average |
| Sneha | 0 | 13080.00 | No Orders |

Three steps, each clearly labeled with a comment, each building on the previous one. Compare this to the equivalent triple-nested subquery — the CTE version reads like pseudocode.

**Syntax rules for chained CTEs:**
- Separate multiple CTEs with **commas** (not another `WITH`)
- Each CTE can reference any CTE defined *before* it (but not after — no forward references)
- The final SELECT comes after the last CTE — no comma before it

```sql
WITH
    cte_1 AS (SELECT ...),          -- first CTE
    cte_2 AS (SELECT ... FROM cte_1),  -- references cte_1
    cte_3 AS (SELECT ... FROM cte_2)   -- references cte_2
SELECT * FROM cte_3;                -- final query
```

> **Interview Insight:** CTEs are tested indirectly in SQL interviews. The interviewer gives a complex question; you write it as nested subqueries (correct but ugly) or as clean CTEs (correct and impressive). Using CTEs signals that you've written production SQL, not just textbook exercises.

## 4.17.4 CTEs vs Subqueries — When to Use Which

| | Subqueries | CTEs |
|---|---|---|
| **Readability** | Can get deeply nested and hard to follow | Linear, top-to-bottom, clearly named |
| **Reusability** | Must duplicate the subquery if needed twice | Define once, reference many times |
| **Performance** | Usually identical — the optimizer treats them the same | Usually identical (some databases materialize CTEs, which can be faster or slower) |
| **Best for** | Simple, one-off computations in WHERE | Multi-step logic, repeated references, complex analytical queries |

**Rule of thumb:** If your subquery is simple and appears once, inline it. If it's complex, appears more than once, or the query has multiple logical steps, use CTEs.

---

# 4.18 Window Functions — The Game Changer

---

## 4.18.1 The Problem GROUP BY Can't Solve

Here's a question that sounds simple: **"Show every order, along with the customer's total spending across all their orders."**

With GROUP BY, you can compute each customer's total:

```sql
SELECT customer_id, SUM(total_amount) AS total_spent
FROM orders
GROUP BY customer_id;
```

But this collapses the data — you get one row per customer, and the individual orders vanish. You wanted to see every order *and* the customer total side by side.

You could join this result back to the original table:

```sql
SELECT o.*, ct.total_spent
FROM orders o
JOIN (
    SELECT customer_id, SUM(total_amount) AS total_spent
    FROM orders
    GROUP BY customer_id
) ct ON o.customer_id = ct.customer_id;
```

This works, but it's clunky. You're querying the orders table twice — once to get the details, once to compute the total — and then joining them back together.

**Window functions do this in a single, clean step.**

```sql
SELECT
    order_id,
    customer_id,
    total_amount,
    SUM(total_amount) OVER (PARTITION BY customer_id) AS customer_total
FROM orders;
```

| order_id | customer_id | total_amount | customer_total |
|----------|------------|-------------|---------------|
| 101 | 1 | 3000 | 18500 |
| 103 | 1 | 15000 | 18500 |
| 107 | 1 | 500 | 18500 |
| 102 | 2 | 800 | 25800 |
| 105 | 2 | 25000 | 25800 |
| 104 | 3 | 4500 | 19500 |
| 108 | 3 | 15000 | 19500 |
| 106 | 5 | 1600 | 1600 |

Every row is preserved. No collapsing. But a new column — `customer_total` — shows the SUM for that customer's group, repeated on every row in the group.

That's the core idea: **a window function computes a value across a set of rows related to the current row, without reducing the number of rows.**

## 4.18.2 Understanding the OVER Clause

### Pass 1: Plain Language

Imagine you're in a classroom and the teacher says: "I want every student to see their own score *and* the class average next to it." GROUP BY would give you the class average — but destroy the individual scores. A window function keeps every student's score on the table and writes the class average in a new column next to each one.

The "window" is the set of rows the function looks at. `PARTITION BY customer_id` says "the window for each row is all the rows with the same customer_id." Like saying "compute the average *within each department*" — each department is its own window.

### Pass 2: Technical

The `OVER` clause is what turns a regular aggregate into a window function. It defines:

1. **PARTITION BY** — which groups (partitions) to compute within. Like GROUP BY, but without collapsing.
2. **ORDER BY** — how to sort rows within each partition. Required for ranking and cumulative functions.
3. **Frame** — which specific rows within the partition to include (for running totals, moving averages). Optional.

```sql
function_name(...) OVER (
    PARTITION BY column_1, column_2    -- define groups (optional)
    ORDER BY column_3                   -- sort within groups (optional for some functions)
    ROWS BETWEEN ... AND ...            -- define the frame (optional)
)
```

If you omit PARTITION BY, the entire result set is treated as one partition. If you omit ORDER BY, the function processes all rows in the partition with no particular order (fine for SUM, COUNT, AVG — meaningless for RANK or LAG).

### Pass 3: Production Reality

Window functions are the backbone of analytical SQL in production systems. Revenue dashboards compute running totals and period-over-period growth. Recommendation systems rank items per user. Fraud detection compares each transaction to the customer's historical average. A/B testing pipelines compute cumulative conversion rates over time. Without window functions, each of these would require either multiple self-joins or pulling the data into Python — slower, harder to maintain, and impossible to push down to the database engine for optimization.

---

## 4.18.3 Ranking Functions — ROW_NUMBER, RANK, DENSE_RANK

These three functions all assign a number to each row within a partition. They differ in how they handle **ties** — rows with the same value.

### ROW_NUMBER()

Assigns a unique sequential number to each row within a partition. **No ties — ever.** If two rows have the same value, one gets 1 and the other gets 2 (which one is arbitrary unless you add a tiebreaker in ORDER BY).

```sql
SELECT
    order_id,
    customer_id,
    total_amount,
    ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY total_amount DESC) AS rn
FROM orders;
```

| order_id | customer_id | total_amount | rn |
|----------|------------|-------------|----|
| 103 | 1 | 15000 | 1 |
| 101 | 1 | 3000 | 2 |
| 107 | 1 | 500 | 3 |
| 105 | 2 | 25000 | 1 |
| 102 | 2 | 800 | 2 |
| 108 | 3 | 15000 | 1 |
| 104 | 3 | 4500 | 2 |
| 106 | 5 | 1600 | 1 |

Within each customer's partition, orders are ranked by amount (highest first). Aarav's three orders get 1, 2, 3. Priya's two get 1, 2. And so on.

**The killer use case — "top N per group":**

"Find each customer's most expensive order."

```sql
WITH ranked_orders AS (
    SELECT
        o.*,
        c.name AS customer_name,
        ROW_NUMBER() OVER (PARTITION BY o.customer_id ORDER BY o.total_amount DESC) AS rn
    FROM orders o
    JOIN customers c ON o.customer_id = c.customer_id
)
SELECT customer_name, order_id, total_amount, order_date
FROM ranked_orders
WHERE rn = 1;
```

| customer_name | order_id | total_amount | order_date |
|--------------|----------|-------------|------------|
| Aarav | 103 | 15000 | 2024-02-20 |
| Priya | 105 | 25000 | 2024-03-05 |
| Rahul | 108 | 15000 | 2024-04-15 |
| Vikram | 106 | 1600 | 2024-03-10 |

This is one of the most frequently asked SQL interview questions: *"Find the top N rows per group."* The pattern is always the same: (1) use ROW_NUMBER with PARTITION BY and ORDER BY in a CTE, (2) filter WHERE rn <= N in the outer query.

> **Why not just ORDER BY + LIMIT?** Because LIMIT applies to the *entire* result set. You'd get the single most expensive order across all customers, not the most expensive order *per customer*. Window functions are the tool that lets you say "top 1 *within each group*."

### RANK()

Like ROW_NUMBER, but ties get the **same rank**. After a tie, the next rank **skips** the tied positions.

```sql
-- Imagine a salary table:
-- Alice: 80000, Bob: 80000, Charlie: 70000, Diana: 60000

SELECT name, salary,
    RANK() OVER (ORDER BY salary DESC) AS rank
FROM employees;
```

| name | salary | rank |
|------|--------|------|
| Alice | 80000 | 1 |
| Bob | 80000 | 1 |
| Charlie | 70000 | **3** |
| Diana | 60000 | 4 |

Alice and Bob are tied at rank 1. Charlie is rank **3**, not 2 — because two people are ahead of him. The rank skips 2 entirely.

### DENSE_RANK()

Like RANK, but ties get the same rank and the next rank **does not skip**.

```sql
SELECT name, salary,
    DENSE_RANK() OVER (ORDER BY salary DESC) AS dense_rank
FROM employees;
```

| name | salary | dense_rank |
|------|--------|-----------|
| Alice | 80000 | 1 |
| Bob | 80000 | 1 |
| Charlie | 70000 | **2** |
| Diana | 60000 | 3 |

Charlie is rank **2** — the next available integer after the tie. No gap.

### The Three Side by Side

```
   Salary    ROW_NUMBER    RANK    DENSE_RANK
   ──────    ──────────    ────    ──────────
   80000         1          1          1
   80000         2          1          1
   70000         3          3          2      ← the key difference
   60000         4          4          3
```

| Function | Ties get... | After a tie... | Use when... |
|----------|-----------|---------------|-------------|
| `ROW_NUMBER` | Different numbers | Continues sequentially | You need exactly one row per rank (top-N per group) |
| `RANK` | Same number | Skips (1, 1, 3) | You want competition-style ranking ("3rd place because 2 people tied for 1st") |
| `DENSE_RANK` | Same number | No skip (1, 1, 2) | You want "find the 2nd distinct value" regardless of how many tied for 1st |

> **Interview Insight:** "Find the second-highest salary" — use `DENSE_RANK`. If two people tie for the highest salary, `RANK` would make the next person rank 3, and `WHERE rank = 2` would return nothing. `DENSE_RANK` would correctly give them rank 2. `ROW_NUMBER` would arbitrarily pick one of the tied people as "2nd," which is wrong. This is a subtle distinction that interviewers specifically test.

---

## 4.18.4 LAG and LEAD — Looking at Neighboring Rows

### The Problem

"How does this month's revenue compare to last month's?" or "How much did each order change compared to the customer's previous order?"

These questions require comparing a row to the row *before* or *after* it. In a spreadsheet, you'd just look at the cell above. In SQL, rows don't have a fixed position — there's no "cell above" unless you define an order. LAG and LEAD create that reference.

### LAG() — Look Back

`LAG(column, offset, default)` returns the value of `column` from the row that is `offset` rows **before** the current row, within the same partition.

```sql
SELECT
    order_id,
    customer_id,
    order_date,
    total_amount,
    LAG(total_amount, 1, 0) OVER (PARTITION BY customer_id ORDER BY order_date) AS prev_amount
FROM orders;
```

| order_id | customer_id | order_date | total_amount | prev_amount |
|----------|------------|------------|-------------|-------------|
| 101 | 1 | 2024-01-10 | 3000 | 0 |
| 103 | 1 | 2024-02-20 | 15000 | 3000 |
| 107 | 1 | 2024-04-01 | 500 | 15000 |
| 102 | 2 | 2024-01-15 | 800 | 0 |
| 105 | 2 | 2024-03-05 | 25000 | 800 |
| 104 | 3 | 2024-02-28 | 4500 | 0 |
| 108 | 3 | 2024-04-15 | 15000 | 4500 |
| 106 | 5 | 2024-03-10 | 1600 | 0 |

- `LAG(total_amount, 1, 0)` — look back 1 row, default to 0 if there's no previous row (first row in each partition)
- Within each customer's partition, orders are sorted by date
- Aarav's second order (₹15,000) shows ₹3,000 as `prev_amount` — his first order

Now you can answer the opening question: **"How much more or less did each customer spend compared to their previous order?"**

```sql
SELECT
    order_id,
    customer_id,
    total_amount,
    LAG(total_amount) OVER (PARTITION BY customer_id ORDER BY order_date) AS prev_amount,
    total_amount - LAG(total_amount) OVER (PARTITION BY customer_id ORDER BY order_date) AS change
FROM orders;
```

| order_id | customer_id | total_amount | prev_amount | change |
|----------|------------|-------------|-------------|--------|
| 101 | 1 | 3000 | NULL | NULL |
| 103 | 1 | 15000 | 3000 | 12000 |
| 107 | 1 | 500 | 15000 | -14500 |
| 102 | 2 | 800 | NULL | NULL |
| 105 | 2 | 25000 | 800 | 24200 |
| 104 | 3 | 4500 | NULL | NULL |
| 108 | 3 | 15000 | 4500 | 10500 |
| 106 | 5 | 1600 | NULL | NULL |

Without a default value, `LAG` returns NULL for the first row in each partition (there's nothing to look back at). The `change` column is NULL for the first order and shows the difference for every subsequent order.

### LEAD() — Look Forward

`LEAD(column, offset, default)` does the opposite: it looks at the **next** row.

```sql
SELECT
    order_id,
    customer_id,
    order_date,
    total_amount,
    LEAD(total_amount) OVER (PARTITION BY customer_id ORDER BY order_date) AS next_amount
FROM orders;
```

| order_id | customer_id | order_date | total_amount | next_amount |
|----------|------------|------------|-------------|-------------|
| 101 | 1 | 2024-01-10 | 3000 | 15000 |
| 103 | 1 | 2024-02-20 | 15000 | 500 |
| 107 | 1 | 2024-04-01 | 500 | NULL |
| 102 | 2 | 2024-01-15 | 800 | 25000 |
| 105 | 2 | 2024-03-05 | 25000 | NULL |
| ... | ... | ... | ... | ... |

The last row in each partition gets NULL (there's nothing to look forward to).

> **Where this shows up:** LAG and LEAD are essential in time-series analysis, financial reporting (month-over-month growth), user behavior analysis (session-to-session changes), and churn prediction (is the user's engagement decreasing over time?). Any question of the form "compared to last time" is a LAG question.

---

## 4.18.5 Running Totals and Moving Averages — Window Frames

### Running Totals

A **running total** (also called a *cumulative sum*) adds up values as you move through the rows. After row 1, the total is the row-1 value. After row 2, it's row 1 + row 2. After row 3, it's row 1 + row 2 + row 3.

```sql
SELECT
    order_id,
    customer_id,
    order_date,
    total_amount,
    SUM(total_amount) OVER (
        PARTITION BY customer_id
        ORDER BY order_date
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM orders;
```

| order_id | customer_id | order_date | total_amount | running_total |
|----------|------------|------------|-------------|--------------|
| 101 | 1 | 2024-01-10 | 3000 | 3000 |
| 103 | 1 | 2024-02-20 | 15000 | 18000 |
| 107 | 1 | 2024-04-01 | 500 | 18500 |
| 102 | 2 | 2024-01-15 | 800 | 800 |
| 105 | 2 | 2024-03-05 | 25000 | 25800 |
| 104 | 3 | 2024-02-28 | 4500 | 4500 |
| 108 | 3 | 2024-04-15 | 15000 | 19500 |
| 106 | 5 | 2024-03-10 | 1600 | 1600 |

Aarav's running total: 3000 → 18000 (3000+15000) → 18500 (18000+500). Each row accumulates.

**The `ROWS BETWEEN` clause** defines the **window frame** — which rows relative to the current row the function should include:

```
  ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
       ↑                                    ↑
  "from the very first row             "up to and including
   in this partition"                    this row"
```

Common frame specifications:

| Frame | Meaning | Use case |
|-------|---------|----------|
| `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` | From start of partition to current row | Running totals, cumulative counts |
| `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW` | Current row and 2 rows before it | 3-period moving average |
| `ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING` | Previous row, current row, next row | Smoothing |
| `ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING` | Entire partition | Same as no frame (partition total) |

> **Default behavior:** When you specify ORDER BY in a window function but *don't* specify a frame, SQL uses `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` as the default. This is subtly different from `ROWS BETWEEN ...` — RANGE groups rows with identical ORDER BY values together. For most purposes, explicitly writing `ROWS BETWEEN ...` is safer and more predictable.

### Moving Average

A **moving average** (also called a *rolling average*) computes the average over a sliding window of N rows. It's a standard smoothing technique in time-series analysis.

**"3-order moving average of order amounts per customer":**

```sql
SELECT
    order_id,
    customer_id,
    order_date,
    total_amount,
    ROUND(AVG(total_amount) OVER (
        PARTITION BY customer_id
        ORDER BY order_date
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ), 2) AS moving_avg_3
FROM orders;
```

| order_id | customer_id | order_date | total_amount | moving_avg_3 |
|----------|------------|------------|-------------|-------------|
| 101 | 1 | 2024-01-10 | 3000 | 3000.00 |
| 103 | 1 | 2024-02-20 | 15000 | 9000.00 |
| 107 | 1 | 2024-04-01 | 500 | 6166.67 |
| 102 | 2 | 2024-01-15 | 800 | 800.00 |
| 105 | 2 | 2024-03-05 | 25000 | 12900.00 |
| ... | ... | ... | ... | ... |

For Aarav's third order: AVG(3000, 15000, 500) = 6166.67. For his second order, only two rows exist (the window can't look back further than the partition start), so it averages (3000, 15000) = 9000.

> **Where this shows up:** Moving averages are everywhere — stock price charts (7-day, 30-day moving averages), website analytics (rolling 7-day active users), sensor data smoothing, and revenue dashboards that show trends rather than daily noise.

---

## 4.18.6 Practical Pattern — Month-Over-Month Growth

Let's put several window function concepts together to solve a real analytics question: **"Show monthly revenue and the percentage change from the previous month."**

```sql
WITH monthly_revenue AS (
    SELECT
        DATE_TRUNC('month', order_date) AS month,
        SUM(total_amount) AS revenue
    FROM orders
    GROUP BY DATE_TRUNC('month', order_date)
)
SELECT
    month,
    revenue,
    LAG(revenue) OVER (ORDER BY month) AS prev_month_revenue,
    ROUND(
        (revenue - LAG(revenue) OVER (ORDER BY month)) * 100.0
        / LAG(revenue) OVER (ORDER BY month),
        1
    ) AS growth_pct
FROM monthly_revenue
ORDER BY month;
```

| month | revenue | prev_month_revenue | growth_pct |
|-------|---------|-------------------|-----------|
| 2024-01-01 | 3800 | NULL | NULL |
| 2024-02-01 | 19500 | 3800 | 413.2 |
| 2024-03-01 | 26600 | 19500 | 36.4 |
| 2024-04-01 | 15500 | 26600 | -41.7 |

The CTE aggregates orders into monthly totals. The outer query uses LAG to access the previous month's revenue and computes the percentage change. This is a standard revenue dashboard query — three lines of window function logic replacing what would be a complicated self-join.

> **Dialect note:** `DATE_TRUNC` works in PostgreSQL. In MySQL, you'd use `DATE_FORMAT(order_date, '%Y-%m-01')`. In SQL Server, `DATEFROMPARTS(YEAR(order_date), MONTH(order_date), 1)`. The function names differ; the concept doesn't.

---

## 4.18.7 Window Function Summary

```mermaid
flowchart LR
    A["Window Functions"] --> B["Ranking"]
    A --> C["Value Access"]
    A --> D["Aggregation"]

    B --> B1["ROW_NUMBER\nUnique sequential"]
    B --> B2["RANK\nTies skip"]
    B --> B3["DENSE_RANK\nTies no skip"]

    C --> C1["LAG\nPrevious row"]
    C --> C2["LEAD\nNext row"]

    D --> D1["SUM OVER\nRunning total"]
    D --> D2["AVG OVER\nMoving average"]
    D --> D3["COUNT OVER\nRunning count"]

    style A fill:#1565C0,color:#fff
    style B fill:#E65100,color:#fff
    style C fill:#2E7D32,color:#fff
    style D fill:#6A1B9A,color:#fff
```

| Function | What it does | Key use case |
|----------|-------------|-------------|
| `ROW_NUMBER()` | Unique number per row | Top-N per group |
| `RANK()` | Rank with gaps after ties | Competition ranking |
| `DENSE_RANK()` | Rank without gaps | "Nth distinct value" |
| `LAG(col, n)` | Value from n rows back | Period-over-period comparison |
| `LEAD(col, n)` | Value from n rows ahead | Forecasting, next-event analysis |
| `SUM() OVER(...)` | Cumulative or partition sum | Running totals |
| `AVG() OVER(...)` | Windowed average | Moving averages, smoothing |
| `COUNT() OVER(...)` | Windowed count | Running counts |
| `MIN/MAX() OVER(...)` | Partition or windowed min/max | All-time high/low tracking |

---

# 4.19 Views — Saved Queries

---

## 4.19.1 The Repetition Problem

You've written a beautiful query that joins three tables, computes customer metrics, and classifies spending tiers. Tomorrow, a colleague asks for the same analysis with a different filter. Next week, a dashboard needs the same base query with a different aggregation.

Are you going to copy-paste the same 30-line query everywhere?

A **view** is a saved query. You define it once, give it a name, and then query it as if it were a table. The underlying query runs every time you access the view — it's not a copy of the data, it's a shortcut to the logic.

```sql
CREATE VIEW customer_summary AS
SELECT
    c.customer_id,
    c.name,
    c.city,
    COUNT(o.order_id) AS num_orders,
    COALESCE(SUM(o.total_amount), 0) AS total_spent,
    MAX(o.order_date) AS last_order_date
FROM customers c
LEFT JOIN orders o ON c.customer_id = o.customer_id
GROUP BY c.customer_id, c.name, c.city;
```

Now anyone can query it simply:

```sql
-- All customer metrics
SELECT * FROM customer_summary;

-- Top spenders
SELECT name, total_spent FROM customer_summary ORDER BY total_spent DESC LIMIT 3;

-- Inactive customers
SELECT name, city FROM customer_summary WHERE num_orders = 0;
```

The 8-line join/group query runs under the hood every time, but the *user* never sees it. They just query `customer_summary` like any other table.

## 4.19.2 When to Use Views

| Scenario | Why a view helps |
|----------|-----------------|
| **Complex joins repeated across queries** | Define the join once; reference it everywhere |
| **Security / access control** | Give analysts a view that hides sensitive columns (salary, SSN) while exposing everything else |
| **Simplifying interfaces** | Dashboard tools and BI software can query a simple view instead of a complex query |
| **Logical abstraction** | If the underlying table structure changes, update the view — downstream queries don't break |

**Views are NOT copies of data.** They re-run the underlying query every time. For large tables, this means the view can be slow. If performance is a concern and the data doesn't change frequently, consider a **materialized view** (supported in PostgreSQL and some other databases) — this *does* store the result and refreshes it on demand or on a schedule.

```sql
-- Regular view: re-runs query every time
CREATE VIEW v AS SELECT ...;

-- Materialized view: stores the result, refresh manually
CREATE MATERIALIZED VIEW mv AS SELECT ...;
REFRESH MATERIALIZED VIEW mv;  -- update when needed
```

**Modifying views:**

```sql
-- Replace the definition of an existing view
CREATE OR REPLACE VIEW customer_summary AS
SELECT ... ;  -- new query

-- Remove a view
DROP VIEW customer_summary;

-- Check if it exists first (avoids errors)
DROP VIEW IF EXISTS customer_summary;
```

---

# 4.20 Indexes — Making Queries Fast

---

## 4.20.1 Why Some Queries Are Slow

You've written a correct query. It returns the right results. But on a table with 10 million rows, it takes 45 seconds. Why?

Because the database is doing a **full table scan** — reading every single row to find the ones that match your WHERE condition. It's checking 10 million rows to return 47.

Imagine a library with 10 million books. You want books by a specific author. Without an index (the card catalog), you'd have to walk through every aisle and read every spine. With an index, you look up the author, get the shelf number, and walk straight there.

An **index** in a database is exactly this: a separate data structure that maps values in a column to the physical locations of matching rows. It lets the database jump directly to the relevant rows instead of scanning everything.

## 4.20.2 Creating and Using Indexes

```sql
-- Create an index on the customer_id column of the orders table
CREATE INDEX idx_orders_customer_id ON orders(customer_id);

-- Create an index on a column used frequently in WHERE clauses
CREATE INDEX idx_orders_date ON orders(order_date);

-- Create a composite index (multiple columns)
CREATE INDEX idx_orders_cust_date ON orders(customer_id, order_date);
```

After creating these indexes, queries that filter or join on those columns become dramatically faster on large tables:

```sql
-- Without index: scans entire orders table
-- With index on customer_id: jumps directly to customer 1's rows
SELECT * FROM orders WHERE customer_id = 1;

-- Without index on order_date: scans everything
-- With index: jumps to February rows
SELECT * FROM orders WHERE order_date >= '2024-02-01';
```

You don't change the query — the database transparently uses the index when it helps.

## 4.20.3 When to Create Indexes (and When Not To)

**Create indexes on:**

| Column type | Why |
|------------|-----|
| **Primary keys** | Most databases create these automatically |
| **Foreign keys** | JOINs are fast when the join column is indexed |
| **Columns in WHERE clauses** | Filtering is the most common use of indexes |
| **Columns in ORDER BY** | Sorting is faster with an index |
| **Columns in GROUP BY** | Grouping benefits from sorted data |

**Don't over-index:**

| Situation | Why not |
|-----------|---------|
| **Small tables** (under ~10,000 rows) | Full scan is already fast; the index overhead isn't worth it |
| **Columns with low cardinality** | A boolean column (TRUE/FALSE) has only 2 values — an index barely helps because half the table matches each value |
| **Tables with heavy INSERT/UPDATE/DELETE** | Every write operation must also update every index. 10 indexes on a table mean 10 extra writes per INSERT |
| **Columns rarely used in queries** | An unused index wastes disk space and slows down writes for no benefit |

## 4.20.4 EXPLAIN — Seeing What the Database Does

You don't have to guess whether your query uses an index. The `EXPLAIN` command shows the database's **execution plan** — exactly how it plans to retrieve the data.

```sql
EXPLAIN SELECT * FROM orders WHERE customer_id = 1;
```

The output varies by database, but you're looking for:

| Good sign | Bad sign |
|-----------|----------|
| **Index Scan** or **Index Only Scan** | **Seq Scan** or **Full Table Scan** |
| Estimated rows are close to actual rows | Estimated rows are wildly wrong |
| Low cost estimate | High cost estimate |

If you see "Seq Scan" on a large table with a WHERE clause, you probably need an index on that column.

```sql
-- PostgreSQL: more detailed, shows actual execution time
EXPLAIN ANALYZE SELECT * FROM orders WHERE customer_id = 1;
```

`EXPLAIN ANALYZE` actually *runs* the query and reports real timing — not just the plan. Use this for diagnosing slow queries.

> **Production reality:** Index tuning is an ongoing discipline in production database work. As query patterns change, you add indexes for new queries and drop ones that are no longer used. Monitoring tools track which indexes are actually used and which are "dead weight." Over-indexing a heavily-written table can slow down INSERT/UPDATE performance more than the SELECT speedup is worth.

---

# 4.21 Practice

---

**Level 1 — Subqueries (8 problems)**

Using the same e-commerce database from Module 4a:

1. Find all orders with a `total_amount` above the average order amount.
2. Find customer details (name, city) for all customers who have placed an order (use a subquery with IN).
3. Find customers who have NOT placed any order (use NOT IN with a subquery).
4. Rewrite problem 3 using NOT EXISTS instead of NOT IN.
5. Find the average "total spending per customer" (hint: you'll need a subquery in FROM to compute per-customer totals first, then average those).
6. For each customer, show their name and order count using a correlated subquery in SELECT.
7. Find all orders where the total_amount is greater than that customer's average order amount (hint: correlated subquery in WHERE).
8. Find products that have been ordered at least once (use EXISTS).

**Level 2 — CTEs (5 problems)**

9. Rewrite problem 5 using a CTE instead of a subquery in FROM.
10. Using chained CTEs: (a) compute total spending per customer, (b) compute the average of those totals, (c) return customers whose spending exceeds the average.
11. Using a CTE, find each customer's most recent order and the amount of that order.
12. Write a CTE that computes monthly revenue, then use it to find the month with the highest revenue.
13. Using chained CTEs, rank customers by total spending, then show only the top 3.

**Level 3 — Window Functions (12 problems)**

14. Add a column showing each customer's total spending (SUM with OVER) to every order row.
15. Rank all orders by total_amount from highest to lowest using ROW_NUMBER.
16. Rank all orders by total_amount using RANK and DENSE_RANK — show both columns and identify where they differ.
17. For each customer, rank their orders by amount (most expensive first) using ROW_NUMBER with PARTITION BY.
18. Find each customer's single most expensive order (top-1 per group pattern).
19. For each customer, find their two most recent orders.
20. Add a column showing each order's previous order amount for the same customer using LAG.
21. Compute the difference between each order and the customer's previous order.
22. Compute a running total of order amounts per customer, ordered by date.
23. Compute a 2-order moving average of amounts per customer.
24. Compute monthly revenue and month-over-month percentage change.
25. For each order, show what percentage of the customer's total spending that order represents.

**Level 4 — Interview-Style (5 problems)**

26. Find the second-highest total spending customer (use DENSE_RANK).
27. For each product category, find the single most expensive order (top-1 per group with category from a JOIN).
28. Compute cumulative revenue across the entire business, ordered by date, and identify the date when cumulative revenue first exceeded ₹30,000.
29. For each customer, compute the number of days between consecutive orders.
30. Write a single query that shows each customer's name, total orders, total spending, spending rank, and whether they're above or below the median spending (hint: use PERCENTILE_CONT or approximate with NTILE).

---

# Common Mistakes

| Mistake | Why It Hurts | The Fix |
|---------|-------------|---------|
| Using NOT IN when the subquery can return NULL | `NOT IN (1, 2, NULL)` returns no rows at all — NULL makes the entire check UNKNOWN | Use NOT EXISTS or add `WHERE col IS NOT NULL` in the subquery |
| Forgetting to alias derived tables | `FROM (SELECT ...) ← missing alias` causes a syntax error in most databases | Always add `AS alias_name` after the closing parenthesis |
| Using ROW_NUMBER when DENSE_RANK is needed | ROW_NUMBER arbitrarily breaks ties — if two rows tie for 1st, one gets 2nd | Use DENSE_RANK for "Nth distinct value," ROW_NUMBER for "exactly N rows" |
| Omitting ORDER BY in window functions that need it | RANK, LAG, LEAD, running totals without ORDER BY produce unpredictable results | Always specify ORDER BY for ranking and cumulative functions |
| Using ROWS vs RANGE frame without understanding the difference | RANGE groups rows with identical ORDER BY values; ROWS treats each physical row separately | Prefer explicit `ROWS BETWEEN ...` for predictable behavior |
| Creating too many indexes | Every index slows down INSERT/UPDATE/DELETE operations | Index only columns that appear in WHERE, JOIN, ORDER BY of frequent queries |
| Querying a view expecting it to be cached | Regular views re-execute the underlying query every time | Use materialized views for expensive queries that don't need real-time data |
| Using correlated subqueries on large tables | They execute once per row — O(n²) behavior on millions of rows | Rewrite as a JOIN or CTE with a window function |

---

# Interview Insights

## Beginner

**Q: What is a subquery?**
> A subquery is a SELECT statement nested inside another SQL statement — in WHERE, FROM, or SELECT. The inner query runs first and feeds its result into the outer query. Example: `WHERE salary > (SELECT AVG(salary) FROM employees)` — the subquery computes the average, and the outer query uses it as a filter.

**Q: What's the difference between a subquery and a JOIN?**
> Both combine data from multiple places. A JOIN combines columns from different tables side by side. A subquery computes a value or set that the outer query uses. For "find customers who have orders," both work. JOINs are generally preferred for readability and performance; subqueries are better when you need a computed value (like an average) that doesn't come from a simple column lookup.

## Intermediate

**Q: Explain ROW_NUMBER vs RANK vs DENSE_RANK.**
> ROW_NUMBER gives a unique number to every row — no ties. RANK gives tied rows the same rank but skips the next (1, 1, 3). DENSE_RANK gives tied rows the same rank without skipping (1, 1, 2). Use ROW_NUMBER for "top N per group" (you want exactly N rows). Use DENSE_RANK for "Nth distinct value" (e.g., second-highest salary, regardless of ties). Use RANK for competition-style ranking.

**Q: How do window functions differ from GROUP BY?**
> GROUP BY collapses rows — you get one output row per group, and individual rows disappear. Window functions compute a value across a group of related rows but *keep every row in the output*. GROUP BY answers "what is the total per customer?" Window functions answer "for each order, what is that customer's total?" — same aggregation, but the orders stay visible.

## Senior

**Q: When would you use a materialized view vs a regular view?**
> Regular views re-execute on every query — always fresh, but potentially slow for complex queries on large tables. Materialized views store the pre-computed result — fast to query, but stale until refreshed. Use materialized views for dashboards and reports where slightly stale data is acceptable and the underlying query is expensive. Use regular views for access control, logical abstraction, and cases where real-time data is essential. Materialized views trade freshness for speed.

**Q: How do you optimize a slow analytical query?**
> (1) Check `EXPLAIN ANALYZE` for sequential scans — add indexes on filter and join columns. (2) Push filters into WHERE instead of HAVING or post-processing. (3) Replace correlated subqueries with JOINs or window functions. (4) For repeated expensive aggregations, pre-compute with materialized views or summary tables. (5) Ensure statistics are up to date (`ANALYZE` in PostgreSQL) so the query planner makes good decisions. (6) For very large datasets, consider partitioning tables by date or another high-cardinality column.

**Q: Walk me through how you'd compute user retention week-over-week using SQL.**
> This is a classic window function + CTE problem. (1) CTE to compute each user's activity per week (`DATE_TRUNC('week', event_date)`). (2) Use LAG to get each user's previous active week. (3) A user is "retained" if their previous active week is exactly 1 week before the current one. (4) Aggregate: for each week, count retained users / total active users from the previous week. The key insight is that LAG partitioned by user and ordered by week gives you the "previous active week" per user without a self-join.

---

# Key Takeaways

1. **Subqueries** embed one query inside another — in WHERE (filtering), FROM (derived tables), or SELECT (per-row computation). Use them when you need a computed value that doesn't exist in any single table.
2. **CTEs** (`WITH ... AS`) are named subqueries that make complex logic readable. Define once, reference many times. Always prefer CTEs over deeply nested subqueries.
3. **Window functions** compute values across a set of related rows *without collapsing the data*. They are the single most important SQL feature for analytics.
4. **ROW_NUMBER** for "top N per group." **DENSE_RANK** for "Nth distinct value." **RANK** for competition-style rankings with gaps.
5. **LAG** looks back, **LEAD** looks forward. Together they answer any "compared to the previous/next period" question.
6. **Running totals** use `SUM() OVER(ORDER BY ... ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)`. **Moving averages** use `AVG() OVER(... ROWS BETWEEN N PRECEDING AND CURRENT ROW)`.
7. **Views** save query logic for reuse. **Materialized views** save query *results* for speed.
8. **Indexes** dramatically speed up reads by letting the database skip irrelevant rows — but slow down writes. Index columns used in WHERE, JOIN, and ORDER BY.
9. **EXPLAIN ANALYZE** shows you exactly how the database executes your query. Use it before guessing about performance.
10. **NOT IN with NULLs is a trap.** Use NOT EXISTS instead.

---

## Concept Map — How It All Connects

```
  Module 4a (Fundamentals)           Module 4b (Advanced)
  ─────────────────────              ──────────────────────
  SELECT, WHERE, GROUP BY ──────────→ Subqueries (compute values for WHERE/FROM/SELECT)
  JOINs ─────────────────────────────→ CTEs (make complex joins readable)
  GROUP BY (collapses rows) ─────────→ Window functions (keep rows, add analytics)
  Aggregate functions ───────────────→ Window aggregates (SUM/AVG/COUNT OVER)
  CASE ──────────────────────────────→ CASE inside window functions
                                      Views (saved queries)
                                      Indexes (query performance)
                                          │
                                          ▼
                              Module 5: Data Visualization
                              (query results → charts and dashboards)
```

---

## What's Coming Next

**Module 5: Data Visualization** — You can now extract, clean, and query data. The next skill is *showing* it. A well-chosen chart communicates what a table of numbers can't — patterns, trends, outliers, relationships. You'll learn Matplotlib and Plotly, covering the core chart types (line, bar, scatter, histogram, box plot, heatmap) and the principles that make visualizations informative rather than misleading. The best data scientists don't just compute the right number — they make it impossible to misunderstand.

---

### Carry forward to next module

New terms defined in this chapter: Subquery / nested query / inner query (a SELECT statement embedded inside another SQL statement — runs first and feeds its result to the outer query), Scalar subquery (a subquery that returns exactly one value — usable with comparison operators like >, <, =), List subquery (a subquery that returns a column of values — used with IN or NOT IN), Correlated subquery (a subquery that references columns from the outer query — runs once per row of the outer query, can be slow on large tables), Derived table / inline view (a subquery in the FROM clause that creates a temporary result set the outer query treats like a table — must be aliased), EXISTS / NOT EXISTS (operators that test whether a subquery returns any rows — more NULL-safe than IN / NOT IN), CTE / Common Table Expression (a named temporary result set defined with `WITH ... AS (...)` before the main query — improves readability and allows reuse within a single query), Window function (a function that computes a value across a set of rows related to the current row without collapsing the data — uses the OVER clause), OVER clause (defines the window for a window function: PARTITION BY for grouping, ORDER BY for sorting, and an optional frame), PARTITION BY (divides rows into groups within a window function — like GROUP BY but without collapsing rows), Window frame / ROWS BETWEEN (specifies which rows relative to the current row a window function should include — e.g., UNBOUNDED PRECEDING to CURRENT ROW for running totals), ROW_NUMBER() (window function that assigns a unique sequential integer to each row within a partition — no ties), RANK() (window function that assigns the same rank to tied rows and skips the next rank — 1, 1, 3), DENSE_RANK() (window function that assigns the same rank to tied rows without skipping — 1, 1, 2), LAG(column, offset, default) (window function that returns the value from a previous row within the partition — offset defaults to 1), LEAD(column, offset, default) (window function that returns the value from a subsequent row within the partition), Running total / cumulative sum (the accumulated sum of values up to the current row — computed with SUM() OVER(ORDER BY ... ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)), Moving average / rolling average (the average over a sliding window of N rows — computed with AVG() OVER(... ROWS BETWEEN N PRECEDING AND CURRENT ROW)), View (a saved SQL query that can be queried like a table — re-executes the underlying query each time), Materialized view (a view that stores the pre-computed result — faster to query but requires manual or scheduled refresh to stay current), Index (a data structure that maps column values to row locations for faster lookups — speeds up reads but slows down writes), CREATE INDEX (SQL command to create an index on one or more columns of a table), Composite index (an index on multiple columns — useful when queries filter on combinations of those columns), EXPLAIN / EXPLAIN ANALYZE (SQL commands that show the database's execution plan — reveals whether indexes are used and where time is spent), Full table scan / sequential scan (reading every row in a table to find matches — slow on large tables, usually means a missing index), DATE_TRUNC (PostgreSQL function that truncates a timestamp to a specified precision like month or week — used for time-based grouping), COALESCE (SQL function that returns the first non-NULL argument — used to replace NULLs with default values like 0).
Notation established: `WITH cte_name AS (SELECT ...) SELECT ... FROM cte_name` for CTE syntax, `function() OVER (PARTITION BY ... ORDER BY ... ROWS BETWEEN ... AND ...)` for window function syntax, `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` for running totals, `ROWS BETWEEN N PRECEDING AND CURRENT ROW` for N+1 period moving averages, `EXPLAIN ANALYZE` for query plan inspection, `CREATE INDEX idx_name ON table(column)` for index creation.
