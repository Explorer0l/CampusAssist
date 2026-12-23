"""Reads the CSV files that we edit in Google Sheets or Excel."""

from pathlib import Path

import pandas as pd


class DataError(Exception):
    """A file has to be fixed by hand. The message says which one and how."""


def read_table(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read a CSV file as text and check that it has the columns we need.

    The index of the table is the row number you see in Google Sheets or Excel.
    """
    try:
        header = path.read_text(encoding="utf-8-sig").partition("\n")[0]
    except FileNotFoundError:
        raise DataError(f"{path.name} is missing. It belongs in {path.parent}.") from None
    except UnicodeDecodeError:
        raise DataError(
            f'{path.name} has the wrong encoding. In Excel, save it as "CSV UTF-8 (Comma delimited)".'
        ) from None

    # Excel writes semicolons instead of commas on computers set to some languages.
    separator = max(",;\t", key=header.count)
    too_many_columns = (
        f"{path.name} has a row with too many columns. "
        'Put text that contains a comma in double quotes, "like this, for example".'
    )
    try:
        table = pd.read_csv(
            path,
            sep=separator,
            dtype=str,
            encoding="utf-8-sig",
            keep_default_na=False,
            skip_blank_lines=False,
        )
    except pd.errors.EmptyDataError:
        raise DataError(f"{path.name} is empty. Its first row must be: {','.join(columns)}") from None
    except pd.errors.ParserError as error:
        raise DataError(f"{too_many_columns} ({error})") from None
    # When the first question has too many columns, pandas uses the extra one as the index.
    if not isinstance(table.index, pd.RangeIndex):
        raise DataError(too_many_columns)

    table.columns = [str(name).strip().lower() for name in table.columns]
    missing = [name for name in columns if name not in table.columns]
    if missing:
        raise DataError(f"{path.name} has no column called {' or '.join(missing)}.")

    table.index = table.index + 2
    table = table.fillna("").apply(lambda column: column.str.strip())
    return table[(table != "").any(axis=1)]
