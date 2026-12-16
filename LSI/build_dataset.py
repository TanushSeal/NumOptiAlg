"""Build a list of academic book titles from the DOAB (Directory of Open Access Books) export.

DOAB lists peer-reviewed open-access academic books (CC0 metadata).
Raw export:  https://directory.doabooks.org/download-export?format=csv
(data/doab/doab.csv is a partial copy of that export.)

Keeps English-language books (not chapters), removes duplicate titles, writes one title per row.

Usage:  python build_dataset.py [raw_csv] [out_csv]
"""
import csv
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "doab" / "doab.csv"
OUT = ROOT / "data" / "academic_book_titles.csv"


def read_records(raw, cols=("dc.title", "dc.language", "dc.type")):
    """Read the export row by row; stops cleanly at a truncated final record (partial download)."""
    csv.field_size_limit(sys.maxsize)
    rows = []
    with open(raw, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = [header.index(c) for c in cols]
        try:
            for row in reader:
                if len(row) == len(header):
                    rows.append([row[i] for i in idx])
        except csv.Error:  # EOF inside a quoted field: the file was cut off mid-record
            pass
    return pd.DataFrame(rows, columns=list(cols))


def build(raw=RAW, out=OUT):
    df = read_records(raw)
    n_raw = len(df)

    df = df[df["dc.type"].fillna("").str.startswith("book")]
    df = df[df["dc.language"].fillna("").str.contains("English[eng]", regex=False)]
    titles = df["dc.title"].dropna().str.replace(r"\s+", " ", regex=True).str.strip()
    titles = titles[titles != ""]
    titles = titles[~titles.str.lower().duplicated()].reset_index(drop=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    titles.rename("title").to_csv(out, index=False)
    print(f"raw records: {n_raw}  ->  titles kept: {len(titles)}  (written to {out})")
    return titles


if __name__ == "__main__":
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else RAW
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    build(raw, out)
