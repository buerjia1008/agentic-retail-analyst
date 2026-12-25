import argparse
import os
import tempfile
import urllib.request
from pathlib import Path

from retail_agent.database import DATASET_URL, import_uci_xlsx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_ROOT / "data" / "raw" / "Online Retail.xlsx"
DATABASE_PATH = PROJECT_ROOT / "data" / "retail.sqlite3"


def download_dataset(destination, force=False):
    destination = Path(destination)
    if destination.exists() and not force:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        DATASET_URL,
        headers={"User-Agent": "agentic-retail-analyst/1.0"},
    )
    handle, temporary_name = tempfile.mkstemp(
        prefix=destination.stem + "-",
        suffix=".download",
        dir=destination.parent,
    )
    os.close(handle)
    temporary_path = Path(temporary_name)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary_path.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return destination


def main():
    parser = argparse.ArgumentParser(
        description="Download the CC BY 4.0 UCI dataset and build a local SQLite database."
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Replace the existing local XLSX before importing it.",
    )
    args = parser.parse_args()
    source = download_dataset(SOURCE_PATH, force=args.force_download)
    manifest = import_uci_xlsx(source, DATABASE_PATH)
    print(f"Imported {manifest['imported_rows']} rows into {DATABASE_PATH}")
    print(f"Source SHA-256: {manifest['source_sha256']}")


if __name__ == "__main__":
    main()
