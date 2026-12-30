import sqlite3
import time
from contextlib import contextmanager
from typing import Iterator

MAX_ROWS = 50
QUERY_TIMEOUT_S = 5.0

# Personal data the agent may never read. Aggregates like COUNT(*) still work.
BLOCKED_COLUMNS: dict[str, set[str]] = {
    "Customer": {"Email", "Phone", "Fax", "Address", "PostalCode"},
    "Employee": {"Email", "Phone", "Fax", "Address", "PostalCode", "BirthDate"},
}
_BLOCKED = {t.lower(): {c.lower() for c in cols} for t, cols in BLOCKED_COLUMNS.items()}

# The only things a query may do. Everything else is denied.
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,     # run a SELECT
    sqlite3.SQLITE_READ,       # read a column (checked against _BLOCKED)
    sqlite3.SQLITE_FUNCTION,   # SUM, COUNT, strftime, ...
    sqlite3.SQLITE_RECURSIVE,  # WITH RECURSIVE
}

class GuardrailError(Exception):
    """A query was blocked. The message is safe to send to the LLM."""

def is_blocked_column(table: str, column: str) -> bool:
    return column.lower() in _BLOCKED.get(table.lower(), set())

def _make_authorizer(violations: list[str]):
    # SQLite calls this for every action while preparing the query, before any row is read
    def authorizer(action, arg1, arg2, db_name, trigger):
        if action not in _ALLOWED_ACTIONS:
            violations.append("only read-only SELECT queries are allowed")
            return sqlite3.SQLITE_DENY

        if action == sqlite3.SQLITE_READ:
            table, column = arg1 or "", arg2 or ""
            if table.lower().startswith("sqlite_"):
                violations.append("system tables can't be queried")
                return sqlite3.SQLITE_DENY
            if is_blocked_column(table, column):
                violations.append(f"{table}.{column} is personal data and can't be queried")
                return sqlite3.SQLITE_DENY

        return sqlite3.SQLITE_OK

    return authorizer

def _make_timeout_handler(seconds: float):
    deadline = time.monotonic() + seconds

    def handler() -> int:
        return 1 if time.monotonic() > deadline else 0  # non-zero aborts the query

    return handler

@contextmanager
def guarded(conn: sqlite3.Connection) -> Iterator[None]:
    """Apply all SQL guardrails to queries run inside this block."""
    violations: list[str] = []
    conn.set_authorizer(_make_authorizer(violations))
    conn.set_progress_handler(_make_timeout_handler(QUERY_TIMEOUT_S), 10_000)
    try:
        yield
    except sqlite3.DatabaseError as e:
        if violations:
            reasons = "; ".join(dict.fromkeys(violations))  # dedupe, keep order
            raise GuardrailError(f"Blocked: {reasons}.") from e
        if "interrupted" in str(e).lower():
            raise GuardrailError(
                f"Blocked: query ran longer than {QUERY_TIMEOUT_S:.0f}s. Simplify it or filter more."
            ) from e
        raise
    finally:
        conn.set_authorizer(None)
        conn.set_progress_handler(None, 0)

if __name__ == "__main__":
    from agent.config import DB_PATH

    cases = {
        "allowed":         "SELECT FirstName, Country FROM Customer LIMIT 2",
        "aggregate ok":    "SELECT COUNT(*) AS n FROM Customer",
        "personal column": "SELECT Email FROM Customer LIMIT 2",
        "select star":     "SELECT * FROM Employee LIMIT 1",
        "hidden in WHERE": "SELECT COUNT(*) FROM Customer WHERE Email LIKE '%gmail%'",
        "write":           "DELETE FROM Customer",
        "pragma":          "PRAGMA table_info(Customer)",
        "attach":          "ATTACH DATABASE 'other.db' AS x",
        "system table":    "SELECT sql FROM sqlite_master",
        "two statements":  "SELECT 1; SELECT 2",
        "runaway query":   "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) "
                           "SELECT COUNT(*) FROM c",
    }

    conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
    for name, sql in cases.items():
        try:
            with guarded(conn):
                rows = conn.execute(sql).fetchall()
            print(f"OK       {name:16} -> {rows}")
        except GuardrailError as e:
            print(f"BLOCKED  {name:16} -> {e}")
        except sqlite3.Error as e:
            print(f"ERROR    {name:16} -> {type(e).__name__}: {e}")
    conn.close()
