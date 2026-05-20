"""Utilities for using Kaggle/CUAD contract clauses inside the app.

ไฟล์นี้โหลด dataset ที่ดาวน์โหลดจาก Kaggle/CUAD:
- processed_contracts.csv มี clause_text, clause_type, risk_level และ source_doc
- ข้อมูลนี้ถูกใช้เป็นตัวอย่างจริงสำหรับ RAG และช่วยให้ fallback analyzer แม่นขึ้น
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


DATASET_PATH = Path("data/kaggle_datasets/processed_contracts.csv")


@dataclass(frozen=True)
class ClauseExample:
    """โครงสร้างข้อมูลของ clause หนึ่งรายการจาก dataset."""

    text: str
    clause_type: str
    risk_level: str
    source_doc: str


@lru_cache(maxsize=1)
def load_clause_examples(path: str | Path = DATASET_PATH) -> tuple[ClauseExample, ...]:
    """Load processed Kaggle clauses if the dataset exists."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        return ()

    examples: list[ClauseExample] = []
    with dataset_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            text = (row.get("clause_text") or row.get("cleaned_text") or "").strip()
            if not text:
                continue
            examples.append(
                ClauseExample(
                    text=text,
                    clause_type=(row.get("clause_type") or "Other").strip(),
                    risk_level=(row.get("risk_level") or "Low").strip().title(),
                    source_doc=(row.get("source_doc") or "").strip(),
                )
            )
    return tuple(examples)


def dataset_stats() -> dict[str, object]:
    """Return simple stats for reporting and the Streamlit sidebar."""
    examples = load_clause_examples()
    risk_counts = Counter(example.risk_level for example in examples)
    type_counts = Counter(example.clause_type for example in examples)
    return {
        "total_clauses": len(examples),
        "risk_counts": dict(risk_counts),
        "top_clause_types": dict(type_counts.most_common(8)),
    }
