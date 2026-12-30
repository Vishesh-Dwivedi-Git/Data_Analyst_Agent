import json

from langchain_core.tools import tool

from agent import db
from agent.guardrails import MAX_ROWS, GuardrailError

MAX_SQL_CHARS = 4000

@tool
def list_tables() -> str:
    """List all tables in the music store database. Call this first to see what data exists."""
    return ", ".join(db.list_tables())

@tool
def get_schema(tables: list[str]) -> str:
    """Get the column names and types for one or more tables.
    Always call this before writing SQL so you use real column names.
    Personal-data columns are hidden and can't be queried."""
    try:
        return "\n".join(db.get_table_schema(t) for t in tables)
    except ValueError as e:
        return f"Error: {e}"

@tool
def run_query(sql: str) -> str:
    """Run one read-only SQLite SELECT query and return up to 50 rows as JSON.
    Errors are returned as text so you can fix the SQL and retry.
    'Blocked:' means a safety rule stopped the query: rewrite it, don't repeat it."""
    if len(sql) > MAX_SQL_CHARS:
        return f"Error: query is longer than {MAX_SQL_CHARS} characters. Simplify it."
    try:
        rows, truncated = db.run_query(sql)
    except GuardrailError as e:
        return str(e)                    # already starts with "Blocked:"
    except Exception as e:
        return f"Error: {e}"

    if not rows:
        return "Query returned no rows."
    result = json.dumps(rows, default=str)
    if truncated:
        result += (f"\nNote: only the first {MAX_ROWS} rows are shown. "
                   "Use aggregation or a filter if you need the full picture.")
    return result

TOOLS = [list_tables, get_schema, run_query]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

if __name__ == "__main__":
    print(get_schema.invoke({"tables": ["Customer", "Employee"]}))
    print(run_query.invoke({"sql": "SELECT Name FROM Artist LIMIT 3"}))
    print(run_query.invoke({"sql": "SELECT Name FROM Track"})[-120:])       # truncated note
    print(run_query.invoke({"sql": "SELECT Email FROM Customer"}))          # blocked column
    print(run_query.invoke({"sql": "DELETE FROM Customer"}))                # blocked write
    print(run_query.invoke({"sql": "SELECT * FROM Nope"}))                  # normal SQL error
