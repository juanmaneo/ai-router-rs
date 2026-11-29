# SQL rules

Adds to `generic_rules.md`; wins over it for SQL. Every query states its dialect (PostgreSQL by default,
SQLite, MariaDB / MySQL, DuckDB) and is checked with that engine.

## 1. Done means verified
SQL has no compiler: the check is "prepare the statement against the schema" (`EXPLAIN` never runs it).
1. Minimum: `sqlfluff parse --dialect <dialect> file.sql` (syntax only; exit 1 on a parse error).
2. Full: the CREATE TABLE statements plus `EXPLAIN <query>;` on the real engine, which fails on syntax
   errors AND on unknown tables or columns:
   | Dialect | Check |
   |---|---|
   | SQLite | `sqlite3 -bail :memory: < check.sql` |
   | DuckDB | `duckdb -bail < check.sql` |
   | PostgreSQL | throwaway `postgres:18` Docker container, `BEGIN` / `EXPLAIN` / `ROLLBACK` |
   | MariaDB / MySQL | throwaway `mariadb:lts` Docker container, scratch database per check |
   The exact Docker commands are in the repository's `ai_constraints/IDEAS.md` ("SQL validation in throwaway Docker containers").
3. Style: `sqlfluff lint --dialect <dialect>` passes (or the project's `.sqlfluff` configuration).
4. No schema given: write the CREATE TABLE statements the query assumes, and check against them.

## 2. Safety
1. Application code passes values ONLY as bound parameters (the driver's placeholders). NEVER build SQL by
   concatenating or formatting user input; identifiers that must vary come from a fixed allow-list.
2. The agent never runs `DROP`, `TRUNCATE`, `DELETE` or `UPDATE` against real data. Checks run on
   throwaway databases only.
3. `UPDATE` and `DELETE` always have a `WHERE`; a deliberate full-table change says so in a comment.
4. Least privilege: the application role gets only the rights it needs, never superuser.

## 3. Queries
1. Explicit column lists: no `SELECT *` in application code, no `INSERT` without a column list.
2. Explicit `JOIN ... ON`, never comma joins with the condition in `WHERE`.
3. NULL is not a value: `IS NULL` / `IS NOT NULL`, never `= NULL`; `NOT EXISTS` instead of `NOT IN` on a
   subquery that can return NULL; `COALESCE` only where a default really is meant.
4. Every `ORDER BY` that pagination or a "top N" depends on is deterministic (ends with a unique key).
   Keyset pagination over large `OFFSET`s.
5. Aggregates: every non-aggregated selected column is in `GROUP BY`; filter groups with `HAVING`, rows
   with `WHERE`.
6. CTEs (`WITH`) to name steps instead of nested subqueries several levels deep.
7. Several statements that must succeed together run in one transaction.

## 4. Schema
1. Every table has a primary key. Constraints carry the rules: `NOT NULL` by default, `UNIQUE`,
   `FOREIGN KEY`, `CHECK`. The database enforces invariants, not only the application.
2. Precise types: `timestamptz` (Postgres) for instants, `numeric` / `decimal` for money (never float),
   `boolean`, `uuid`, `jsonb` only for really unstructured data.
3. Index the columns used to join and filter, foreign keys included; no index without a query that uses it.
4. Names in `snake_case`, one convention for table names (singular or plural) per schema, no reserved
   words, no quoting needed.
5. Migrations are append-only: never edit a migration that has been applied; add a new one. Each migration
   is transactional where the engine allows it (Postgres yes; MariaDB DDL commits implicitly).

## 5. Style
1. Keywords in UPPER CASE, identifiers in lower case, one clause per line for anything beyond a one-liner.
2. Table aliases are meaningful short names, not `a`, `b`, `c`.
3. Comments (`--`) explain WHY a query is shaped this way (a performance trade-off, a business rule).
