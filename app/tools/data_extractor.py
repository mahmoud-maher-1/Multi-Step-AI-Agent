"""
Data Extraction Tools

Extract data from PDFs, SQLite databases, and CSV files.
"""

import sqlite3

import pandas as pd
from langchain_core.tools import tool

from app.tools.pdf.reader import read_pdf_text


@tool
def extract_pdf_text(file_path: str) -> str:
    """Extract raw text from a PDF file. Only use this tool when the user
    explicitly asks to extract or get the text content from a specific .pdf file."""

    return read_pdf_text(file_path, max_chars=15_000, include_page_markers=True)


@tool
def query_sqlite(db_path: str, sql_query: str) -> str:
    """Run a SQL query on a specific SQLite .db file. Only use this tool when the user explicitly asks to query, search, or look up data in a database file."""

    try:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql_query(sql_query, conn)
        conn.close()
    except sqlite3.OperationalError as e:
        return f"SQL Error: {e}"
    except FileNotFoundError:
        return f"Error: Database '{db_path}' not found."
    except Exception as e:
        return f"Error: {e}"

    if df.empty:
        return "Query returned no results."

    return df.to_markdown(index=False)


@tool
def read_csv(file_path: str) -> str:
    """Read a specific CSV file and return its contents as a table. Only use this tool when the user explicitly asks to open or read a .csv file and provides or mentions a filename."""

    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        return f"Error: File '{file_path}' not found."
    except Exception as e:
        return f"Error reading CSV: {e}"

    if df.empty:
        return "The CSV file is empty."

    # Truncate large datasets
    if len(df) > 50:
        preview = df.head(50).to_markdown(index=False)
        return f"{preview}\n\n... ({len(df)} total rows, showing first 50)"

    return df.to_markdown(index=False)
