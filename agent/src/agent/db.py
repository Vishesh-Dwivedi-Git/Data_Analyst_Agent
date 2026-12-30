import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator

from agent.config import DB_PATH
from agent.guardrails import MAX_ROWS, guarded, is_blocked_column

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
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    return [r["name"] for r in rows]

def get_table_schema(table: str) -> str:
    # Table names can't be SQL parameters, so check against the real list
    tables = list_tables()
    if table not in tables:
        raise ValueError(f"Unknown table: {table}. Available: {', '.join(tables)}")
    with get_connection() as conn:
        cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()

    visible = [c for c in cols if not is_blocked_column(table, c["name"])]
    text = f"{table}({', '.join(f'{c['name']} {c['type']}' for c in visible)})"
    hidden = len(cols) - len(visible)
    if hidden:
        text += f"  -- {hidden} personal-data columns hidden"
    return text

def run_query(sql: str, max_rows: int = MAX_ROWS) -> tuple[list[dict[str, Any]], bool]:
    """Run a guarded SELECT. Returns (rows, truncated)."""
    with get_connection() as conn, guarded(conn):
        rows = conn.execute(sql).fetchmany(max_rows + 1)  # +1 to detect truncation
    truncated = len(rows) > max_rows
    return [dict(r) for r in rows[:max_rows]], truncated

if __name__ == "__main__":
    print(list_tables())
    print(get_table_schema("Customer"))
    rows, truncated = run_query("SELECT Name FROM Track")
    print(len(rows), "rows, truncated:", truncated)
