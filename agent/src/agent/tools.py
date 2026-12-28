import json

from langchain_core.tools import tool

from agent import db

@tool
def list_tables() -> str:
    """List all tables in the music store database. Call this first to see what data exists."""
    return ", ".join(db.list_tables())

@tool
def get_schema(tables: list[str]) -> str:
    """Get the column names and types for one or more tables.
    Always call this before writing SQL so you use real column names."""
    try:
        return "\n".join(db.get_table_schema(t) for t in tables)
    except ValueError as e:
        return f"Error: {e}"

@tool
def run_query(sql: str) -> str:
    """Run a read-only SQLite SELECT query and return up to 50 rows as JSON.
    If the query fails, the error message is returned so you can fix the SQL and try again."""
    try:
        rows = db.run_query(sql)
    except Exception as e:
        return f"Error: {e}"
    if not rows:
        return "Query returned no rows."
    return json.dumps(rows, default=str)

TOOLS = [list_tables, get_schema, run_query]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

if __name__ == "__main__":
    # What the LLM sees about each tool
    for t in TOOLS:
        print(f"{t.name}: {t.args}")
    print()

    # Call the tools directly, without an LLM
    print(list_tables.invoke({}))
    print(get_schema.invoke({"tables": ["Artist", "Album"]}))
    print(get_schema.invoke({"tables": ["Songs"]}))                 # bad table name
    print(run_query.invoke({"sql": "SELECT Name FROM Artist LIMIT 3"}))
    print(run_query.invoke({"sql": "SELECT * FROM Nope"}))          # SQL error
    print(run_query.invoke({"sql": "DELETE FROM Customer"}))        # blocked by mode=ro
