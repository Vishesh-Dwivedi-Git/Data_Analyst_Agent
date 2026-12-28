import urllib.request
from agent.config import DB_PATH

URL="https://storage.googleapis.com/benchmarks-artifacts/chinook/Chinook.db"

def main() -> None:
    if DB_PATH.exists():
        print(f"Already exists: {DB_PATH}")
        return

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading Chinook database...")
    urllib.request.urlretrieve(URL, DB_PATH)
    print(f"Saved to {DB_PATH} ({DB_PATH.stat().st_size // 1024} KB)")



if __name__ == "__main__":
    main()
