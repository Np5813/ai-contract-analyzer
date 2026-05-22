"""Persistent local vector store for Kaggle/CUAD clauses.

ไฟล์นี้ทำให้โฟลเดอร์ data/vector_db ใช้งานได้จริง:
- สร้าง vector แบบ sparse feature hashing จากข้อความ clause
- บันทึก vector + metadata ลงไฟล์ JSONL ใน data/vector_db
- ค้นหา clause ที่คล้ายกับข้อความใหม่ด้วย cosine similarity

หมายเหตุ: เวอร์ชันนี้ไม่ต้องใช้ library เพิ่ม เช่น FAISS หรือ ChromaDB
เพื่อให้โปรเจค demo รันง่ายบนเครื่องเพื่อน ๆ ในกลุ่ม
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from .dataset_loader import ClauseExample, load_clause_examples


VECTOR_DB_DIR = Path("data/vector_db")
INDEX_PATH = VECTOR_DB_DIR / "clauses.jsonl"
MANIFEST_PATH = VECTOR_DB_DIR / "manifest.json"
VECTOR_DIMENSIONS = 512


@dataclass(frozen=True)
class VectorRecord:
    """หนึ่ง record ใน vector DB: vector + metadata ของ clause."""

    text: str
    clause_type: str
    risk_level: str
    source_doc: str
    vector: dict[str, float]

    def to_clause_example(self) -> ClauseExample:
        return ClauseExample(
            text=self.text,
            clause_type=self.clause_type,
            risk_level=self.risk_level,
            source_doc=self.source_doc,
        )


def _tokens(text: str) -> list[str]:
    """แยก token ภาษาอังกฤษ/ไทยแบบง่ายก่อนนำไปทำ vector."""
    return re.findall(r"[A-Za-zก-๙0-9]+", text.lower())


def _bucket_for(token: str) -> str:
    """แปลง token เป็นตำแหน่งใน vector ด้วย stable hash."""
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return str(int(digest, 16) % VECTOR_DIMENSIONS)


def embed_text(text: str) -> dict[str, float]:
    """สร้าง normalized sparse vector จากข้อความ."""
    counts: dict[str, float] = {}
    for token in _tokens(text):
        bucket = _bucket_for(token)
        counts[bucket] = counts.get(bucket, 0.0) + 1.0

    norm = math.sqrt(sum(value * value for value in counts.values()))
    if not norm:
        return {}
    return {bucket: value / norm for bucket, value in counts.items()}


def cosine_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    """คำนวณ cosine similarity ของ sparse vectors ที่ normalize แล้ว."""
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(bucket, 0.0) for bucket, value in a.items())


def build_vector_db(force: bool = False) -> dict[str, object]:
    """สร้าง vector DB จาก processed_contracts.csv แล้วบันทึกลง data/vector_db."""
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    if INDEX_PATH.exists() and not force:
        return vector_db_stats()

    examples = load_clause_examples()
    count = 0
    with INDEX_PATH.open("w", encoding="utf-8", newline="\n") as index_file:
        for example in examples:
            record = VectorRecord(
                text=example.text,
                clause_type=example.clause_type,
                risk_level=example.risk_level,
                source_doc=example.source_doc,
                vector=embed_text(f"{example.clause_type} {example.text}"),
            )
            if not record.vector:
                continue
            index_file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
            count += 1

    manifest = {
        "record_count": count,
        "vector_dimensions": VECTOR_DIMENSIONS,
        "index_file": str(INDEX_PATH),
        "source": "data/kaggle_datasets/processed_contracts.csv",
        "embedding": "local sparse feature hashing",
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    load_vector_records.cache_clear()
    return manifest


@lru_cache(maxsize=1)
def load_vector_records() -> tuple[VectorRecord, ...]:
    """โหลด vector records จาก data/vector_db ถ้ามีการ build แล้ว."""
    if not INDEX_PATH.exists():
        return ()

    records: list[VectorRecord] = []
    with INDEX_PATH.open("r", encoding="utf-8") as index_file:
        for line in index_file:
            if not line.strip():
                continue
            item = json.loads(line)
            records.append(
                VectorRecord(
                    text=item["text"],
                    clause_type=item["clause_type"],
                    risk_level=item["risk_level"],
                    source_doc=item["source_doc"],
                    vector={str(k): float(v) for k, v in item["vector"].items()},
                )
            )
    return tuple(records)


def search_vector_db_scored(query: str, top_k: int = 4) -> list[tuple[float, ClauseExample]]:
    """ค้นหา clause ที่คล้ายที่สุดจาก vector DB พร้อม similarity score."""
    records = load_vector_records()
    if not records:
        return []

    query_vector = embed_text(query)
    if not query_vector:
        return []

    scored = [
        (cosine_sparse(query_vector, record.vector), record)
        for record in records
    ]
    scored = [(score, record) for score, record in scored if score > 0]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [(score, record.to_clause_example()) for score, record in scored[:top_k]]


def search_vector_db(query: str, top_k: int = 4) -> list[ClauseExample]:
    """ค้นหา clause ที่คล้ายที่สุดจาก vector DB."""
    return [example for _, example in search_vector_db_scored(query, top_k=top_k)]


def vector_db_stats() -> dict[str, object]:
    """คืนค่าสถานะของ vector DB สำหรับแสดงใน UI/README."""
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    records = load_vector_records()
    return {
        "record_count": len(records),
        "vector_dimensions": VECTOR_DIMENSIONS,
        "index_file": str(INDEX_PATH),
        "source": "data/kaggle_datasets/processed_contracts.csv",
        "embedding": "local sparse feature hashing",
    }
