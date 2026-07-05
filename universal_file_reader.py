"""
universal_file_reader.py
=========================
A single module to read text content out of many common file types:

    - Plain text:      .txt, .md, .log
    - CSV / TSV:       .csv, .tsv
    - JSON:            .json, .jsonl / .ndjson
    - Excel:           .xlsx, .xls, .xlsm
    - PDF:             .pdf
    - Word documents:  .docx  (legacy .doc is not supported, see note below)
    - HTML/XML:        .html, .htm, .xml
    - Parquet:         .parquet   (common "dataset" format)

Every reader returns a plain Python string containing the extracted text,
so you can feed it straight into search indexing, LLM prompts, NLP
pipelines, etc.

Install dependencies:
    pip install pypdf python-docx openpyxl pandas beautifulsoup4 lxml pyarrow

Basic usage:
    from universal_file_reader import read_file, read_folder

    text = read_file("report.pdf")
    print(text)

    # Read every supported file in a folder into a dict {path: text}
    all_texts = read_folder("my_data_folder")
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, Optional


# --------------------------------------------------------------------------
# Individual format readers
# --------------------------------------------------------------------------

def read_txt(path: str) -> str:
    """Read plain text files (.txt, .md, .log, etc.)."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def read_csv(path: str, delimiter: Optional[str] = None) -> str:
    """Read CSV/TSV files and return their contents as readable text."""
    if delimiter is None:
        delimiter = "\t" if path.lower().endswith(".tsv") else ","

    lines = []
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f, delimiter=delimiter)
        for row in reader:
            lines.append(" | ".join(row))
    return "\n".join(lines)


def read_json(path: str) -> str:
    """Read .json or .jsonl/.ndjson files and pretty-print them as text."""
    if path.lower().endswith((".jsonl", ".ndjson")):
        records = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        return json.dumps(records, indent=2, ensure_ascii=False)

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        data = json.load(f)
    return json.dumps(data, indent=2, ensure_ascii=False)


def read_excel(path: str) -> str:
    """Read Excel files (.xlsx, .xls, .xlsm) — all sheets, as text."""
    import pandas as pd

    sheets = pd.read_excel(path, sheet_name=None, dtype=str)
    parts = []
    for sheet_name, df in sheets.items():
        parts.append(f"--- Sheet: {sheet_name} ---")
        parts.append(df.fillna("").to_csv(index=False))
    return "\n".join(parts)


def read_pdf(path: str) -> str:
    """Extract text from a PDF file, page by page."""
    from pypdf import PdfReader

    reader = PdfReader(path)
    parts = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        parts.append(f"--- Page {i} ---\n{text}")
    return "\n".join(parts)


def read_docx(path: str) -> str:
    """Extract text from a Word .docx document (paragraphs + tables)."""
    import docx

    doc = docx.Document(path)
    parts = [p.text for p in doc.paragraphs]

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text for cell in row.cells]
            parts.append(" | ".join(cells))

    return "\n".join(parts)


def read_html(path: str) -> str:
    """Strip tags from an HTML/XML file and return the visible text."""
    from bs4 import BeautifulSoup

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "lxml")
    return soup.get_text(separator="\n", strip=True)


def read_parquet(path: str) -> str:
    """Read a Parquet dataset file and return it as CSV-style text."""
    import pandas as pd

    df = pd.read_parquet(path)
    return df.to_csv(index=False)


# --------------------------------------------------------------------------
# Dispatcher
# --------------------------------------------------------------------------

_EXTENSION_MAP = {
    ".txt": read_txt,
    ".md": read_txt,
    ".log": read_txt,
    ".csv": read_csv,
    ".tsv": read_csv,
    ".json": read_json,
    ".jsonl": read_json,
    ".ndjson": read_json,
    ".xlsx": read_excel,
    ".xls": read_excel,
    ".xlsm": read_excel,
    ".pdf": read_pdf,
    ".docx": read_docx,
    ".html": read_html,
    ".htm": read_html,
    ".xml": read_html,
    ".parquet": read_parquet,
}


def read_file(path: str) -> str:
    """
    Read any supported file and return its text content as a string.

    Raises:
        FileNotFoundError: if the path doesn't exist.
        ValueError: if the extension isn't supported.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = p.suffix.lower()
    reader = _EXTENSION_MAP.get(ext)

    if reader is None:
        if ext == ".doc":
            raise ValueError(
                "Legacy .doc files are not supported directly. "
                "Convert to .docx first (e.g. with LibreOffice: "
                "`soffice --headless --convert-to docx yourfile.doc`)."
            )
        raise ValueError(f"Unsupported file type: '{ext}' for file {path}")

    try:
        return reader(str(p))
    except Exception as e:
        raise RuntimeError(f"Failed to read '{path}': {e}") from e


def read_folder(folder: str, recursive: bool = True) -> Dict[str, str]:
    """
    Read every supported file inside a folder.

    Returns:
        A dict mapping {file_path: extracted_text}.
        Files that fail to read or have unsupported extensions are skipped
        and reported via a warning printed to stdout (not raised), so one
        bad file doesn't stop the whole batch.
    """
    results: Dict[str, str] = {}
    folder_path = Path(folder)
    pattern = "**/*" if recursive else "*"

    for file_path in folder_path.glob(pattern):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in _EXTENSION_MAP:
            continue
        try:
            results[str(file_path)] = read_file(str(file_path))
        except Exception as e:
            print(f"[skipped] {file_path}: {e}")

    return results


def supported_extensions() -> list:
    """Return the list of file extensions this module can read."""
    return sorted(_EXTENSION_MAP.keys())


# --------------------------------------------------------------------------
# CLI usage: `python universal_file_reader.py somefile.pdf`
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python universal_file_reader.py <file_or_folder>")
        print(f"Supported extensions: {', '.join(supported_extensions())}")
        sys.exit(1)

    target = sys.argv[1]

    if os.path.isdir(target):
        all_texts = read_folder(target)
        for fp, content in all_texts.items():
            print(f"\n===== {fp} =====")
            print(content[:2000])  # preview only
    else:
        print(read_file(target))
