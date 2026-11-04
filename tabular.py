"""Loading spreadsheets (CSV / Excel) and describing them to the model.

The data agent never sees rows. It sees this schema text: table names, column
names, and the allowed values of categorical columns (so "amazon" can be mapped
to AMAZON). Queries are then run by the SQL engine in sql_engine.py.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

MAX_DISTINCT_LISTED = 40


def safe_identifier(name: str) -> str:
    """A table name that is valid unquoted SQL: 'plan 2025:Sheet1' -> 'plan_2025_Sheet1'."""
    cleaned = re.sub(r"\W+", "_", str(name)).strip("_") or "table"
    return f"t_{cleaned}" if cleaned[0].isdigit() else cleaned


def _fmt(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if pd.isna(number):
        return "n/a"
    if number.is_integer():
        return f"{int(number):,}"
    return f"{number:,.2f}"


def _looks_like_category(col: str) -> bool:
    """Numeric columns that behave like categories (months, years, flags)."""
    key = re.sub(r"[^a-z0-9]+", "", col.lower())
    return key in {"bm", "month", "year", "period", "week"} or key.endswith(("flag", "month", "year"))


class TableStore:
    """Loads every .csv / .xlsx file in a folder as a named table."""

    def __init__(self, folder: str | None = None) -> None:
        self.tables: dict[str, pd.DataFrame] = {}
        if folder:
            self.load_folder(folder)

    def load_folder(self, folder: str) -> None:
        root = Path(folder)
        if not root.is_dir():
            return
        for path in sorted(root.rglob("*")):
            if path.name.startswith(("~$", ".")):
                continue
            try:
                if path.suffix.lower() == ".csv":
                    self.add(path.stem, pd.read_csv(path))
                elif path.suffix.lower() in (".xlsx", ".xlsm"):
                    sheets = pd.read_excel(path, sheet_name=None)
                    for sheet, frame in sheets.items():
                        self.add(path.stem if len(sheets) == 1 else f"{path.stem}_{sheet}", frame)
            except Exception as exc:  # one bad file must not stop the others
                print(f"[tabular] skipped {path.name}: {exc}")

    def add(self, name: str, frame: pd.DataFrame) -> None:
        frame = frame.copy()
        frame.columns = [str(c).strip() for c in frame.columns]
        base = safe_identifier(name)
        unique, n = base, 2
        while unique in self.tables:  # two files with the same stem
            unique, n = f"{base}_{n}", n + 1
        self.tables[unique] = frame

    @property
    def available(self) -> bool:
        return bool(self.tables)

    def column_overview(self) -> str:
        """Short form (names only) for the supervisor's routing decision."""
        return "\n".join(
            f'- {name}: {", ".join(map(str, df.columns))}' for name, df in self.tables.items()
        )

    def schema_text(self) -> str:
        """Full form for the SQL writer: types, ranges and allowed text values."""
        parts = []
        for name, df in self.tables.items():
            lines = [f"TABLE {name} ({len(df):,} rows)"]
            for col in df.columns:
                series = df[col]
                if pd.api.types.is_numeric_dtype(series):
                    nunique = series.nunique(dropna=True)
                    if nunique and nunique <= 24 and _looks_like_category(col):
                        # Plain digits: "202506", not "202,506" (the model copies what it sees).
                        vals = ", ".join(str(int(v)) if float(v).is_integer() else str(v)
                                         for v in sorted(series.dropna().unique()))
                        lines.append(f'  - "{col}" (number, values: {vals})')
                    else:
                        lines.append(f'  - "{col}" (number, {_fmt(series.min())} to {_fmt(series.max())})')
                else:
                    uniques = series.dropna().astype(str).str.strip().unique()
                    if len(uniques) <= MAX_DISTINCT_LISTED:
                        lines.append(f'  - "{col}" (text, values: {", ".join(sorted(uniques))})')
                    else:
                        lines.append(f'  - "{col}" (text, {len(uniques)} distinct values)')
            parts.append("\n".join(lines))
        return "\n\n".join(parts)
