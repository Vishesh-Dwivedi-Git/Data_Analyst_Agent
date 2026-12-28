import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator

from agent.config import DB_PATH

@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    # mode=ro: SQLite itself refuses writes, even if the LLM sends DROP TABLE
    conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

def list_tables() -> list[str]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
    return [r["name"] for r in rows]

def get_table_schema(table: str) -> str:
    # Table names can't be passed as SQL parameters, so check against the real list
    if table not in list_tables():
        raise ValueError(f"Unknown table: {table}. Available: {', '.join(list_tables())}")
    with get_connection() as conn:
        cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    col_text = ", ".join(f"{c['name']} {c['type']}" for c in cols)
    return f"{table}({col_text})"

def run_query(sql: str, max_rows: int = 50) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(sql).fetchmany(max_rows)
    return [dict(r) for r in rows]

if __name__ == "__main__":
    print(list_tables())
    print(get_table_schema("Invoice"))
    print(run_query("SELECT BillingCountry, SUM(Total) AS sales FROM Invoice "
                    "GROUP BY BillingCountry ORDER BY sales DESC", max_rows=3))
