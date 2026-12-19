"""Run the SQL queries in sql/queries.sql against an in-memory SQLite copy of the clean data."""
import re
import sqlite3

import pandas as pd

from .config import CLEAN_PATH, REPORTS, SQL_PATH


def load_queries(path=SQL_PATH):
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def run_queries(df):
    con = sqlite3.connect(":memory:")
    df.assign(autopay=df["autopay"].astype(int)).to_sql("customers", con, index=False)
    out = {name: pd.read_sql_query(sql, con) for name, sql in load_queries().items()}
    con.close()
    return out


def to_markdown(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    results = run_queries(pd.read_csv(CLEAN_PATH))
    sql = load_queries()
    md = ["# SQL Analysis Results\n", "Queries live in `sql/queries.sql` (SQLite; uses GROUP BY, CASE, CTEs and window functions).\n"]
    for name, df in results.items():
        md += [f"## {name.replace('_', ' ').title()}\n", f"```sql\n{sql[name]}\n```\n", to_markdown(df) + "\n"]
    (REPORTS / "sql_results.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Ran {len(results)} SQL queries -> reports/sql_results.md")


if __name__ == "__main__":
    main()
