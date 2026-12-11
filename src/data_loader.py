import json
from pathlib import Path
from typing import Dict, List, Union
import pandas as pd


def load_and_clean_dataset(file_source: Union[str, Path, object]) -> pd.DataFrame:
    """
    Load a CSV or JSON dataset, strip whitespace, drop empty/duplicate rows,
    and validate that textual content exists.
    """
    filename = getattr(file_source, "name", str(file_source)).lower()

    if filename.endswith(".csv"):
        df = pd.read_csv(file_source)
    elif filename.endswith(".json"):
        if hasattr(file_source, "read"):
            raw = json.load(file_source)
        else:
            with open(file_source, "r", encoding="utf-8") as f:
                raw = json.load(f)
        df = pd.DataFrame(raw)
    else:
        raise ValueError("Unsupported file format. Please provide a .csv or .json file.")

    # Drop completely empty rows and columns
    df = df.dropna(how="all").dropna(axis=1, how="all")

    # Normalize string columns and strip extra whitespace
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].fillna("").astype(str).str.strip()

    # Remove rows where all text fields are empty
    df = df[df.apply(lambda r: any(bool(str(v).strip()) for v in r), axis=1)]

    # Drop duplicate records (ignoring an 'id' column if present)
    dedup_cols = [c for c in df.columns if c.lower() != "id"]
    df = df.drop_duplicates(subset=dedup_cols if dedup_cols else None).reset_index(drop=True)

    if df.empty:
        raise ValueError("The uploaded dataset has no valid records after cleaning.")

    return df


def prepare_documents(df: pd.DataFrame) -> List[Dict]:
    """
    Convert each cleaned row into a structured searchable text chunk
    along with row metadata for source citations.
    """
    documents: List[Dict] = []
    cols_lower = {c.lower(): c for c in df.columns}

    for idx, row in df.iterrows():
        record_id = str(row[cols_lower["id"]]) if "id" in cols_lower and row[cols_lower["id"]] else f"ROW-{idx + 1}"

        # Format FAQ-style datasets cleanly while still supporting arbitrary CSV/JSON schemas
        if "question" in cols_lower and "answer" in cols_lower:
            q_col = cols_lower["question"]
            a_col = cols_lower["answer"]
            extra_parts = [
                f"{col}: {row[col]}"
                for col in df.columns
                if col not in (q_col, a_col) and str(row[col]).strip()
            ]
            header = " | ".join(extra_parts)
            text = (
                f"[{header}]\nQuestion: {row[q_col]}\nAnswer: {row[a_col]}"
                if header
                else f"Question: {row[q_col]}\nAnswer: {row[a_col]}"
            )
        else:
            parts = [f"{col}: {row[col]}" for col in df.columns if str(row[col]).strip()]
            text = "\n".join(parts)

        documents.append(
            {
                "doc_id": record_id,
                "row_index": int(idx),
                "text": text,
                "metadata": row.to_dict(),
            }
        )

    return documents