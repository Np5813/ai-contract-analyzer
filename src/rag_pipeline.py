"""Lightweight RAG helpers and legal risk taxonomy.

ไฟล์นี้คือส่วน RAG ของระบบ:
- แบ่งข้อความสัญญาออกเป็น clause
- เก็บ risk taxonomy เช่น Termination, Liability, Penalty
- ค้นหา taxonomy และตัวอย่าง clause จาก Kaggle ที่คล้ายกับข้อความที่ผู้ใช้อัปโหลด
- สร้าง context สำหรับส่งให้ LLM วิเคราะห์
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .dataset_loader import ClauseExample, load_clause_examples
from .vector_store import search_vector_db, search_vector_db_scored


@dataclass(frozen=True)
class RiskCategory:
    """หมวดความเสี่ยงที่ระบบใช้เป็น taxonomy หลัก."""

    name: str
    description: str
    keywords: tuple[str, ...]
    examples: tuple[str, ...]


# Taxonomy นี้ใช้ทั้งกับ rule-based analyzer และเป็น context ให้ OpenAI/Gemini
RISK_TAXONOMY: tuple[RiskCategory, ...] = (
    RiskCategory(
        name="Termination",
        description="สิทธิการยกเลิกสัญญา เงื่อนไขบอกเลิก หรือผลหลังเลิกสัญญา",
        keywords=("terminate", "termination", "cancel", "breach", "เลิกสัญญา", "ยกเลิก"),
        examples=(
            "Either party may terminate immediately without prior notice.",
            "คู่สัญญาสามารถยกเลิกสัญญาได้ทันทีโดยไม่ต้องแจ้งล่วงหน้า",
        ),
    ),
    RiskCategory(
        name="Liability",
        description="การจำกัดความรับผิด การชดใช้ค่าเสียหาย และ indemnity",
        keywords=("liability", "liable", "indemnify", "damages", "รับผิด", "ค่าเสียหาย"),
        examples=(
            "The provider shall not be liable for indirect or consequential damages.",
            "ผู้ให้บริการไม่ต้องรับผิดในความเสียหายทางอ้อมทุกกรณี",
        ),
    ),
    RiskCategory(
        name="Penalty",
        description="ค่าปรับ ดอกเบี้ยผิดนัด หรือค่าใช้จ่ายเพิ่มเติม",
        keywords=("penalty", "fine", "late fee", "interest", "ค่าปรับ", "เบี้ยปรับ", "ดอกเบี้ย"),
        examples=(
            "A late payment penalty of 5% per day will apply.",
            "หากชำระล่าช้าต้องเสียค่าปรับรายวัน",
        ),
    ),
    RiskCategory(
        name="Confidentiality",
        description="หน้าที่เก็บข้อมูลลับ ระยะเวลา และข้อยกเว้น",
        keywords=("confidential", "non-disclosure", "secret", "ข้อมูลลับ", "ความลับ"),
        examples=(
            "Confidentiality obligations survive indefinitely after termination.",
            "คู่สัญญาต้องรักษาความลับโดยไม่มีกำหนดสิ้นสุด",
        ),
    ),
    RiskCategory(
        name="Payment",
        description="กำหนดชำระเงิน เงื่อนไขคืนเงิน และการหักค่าใช้จ่าย",
        keywords=("payment", "invoice", "refund", "fee", "ชำระ", "คืนเงิน", "ค่าธรรมเนียม"),
        examples=(
            "All fees are non-refundable under every circumstance.",
            "ค่าบริการทั้งหมดไม่สามารถคืนได้ไม่ว่ากรณีใด",
        ),
    ),
    RiskCategory(
        name="Jurisdiction",
        description="กฎหมายที่ใช้ ศาล อนุญาโตตุลาการ และสถานที่ระงับข้อพิพาท",
        keywords=("governing law", "jurisdiction", "arbitration", "court", "กฎหมาย", "ศาล"),
        examples=(
            "Any dispute must be resolved exclusively in a foreign jurisdiction.",
            "ข้อพิพาททั้งหมดอยู่ภายใต้ศาลต่างประเทศเท่านั้น",
        ),
    ),
)


def split_into_clauses(text: str) -> list[str]:
    """Split contract text into clause-like chunks."""
    text = re.sub(r"\r\n?", "\n", text.strip())
    candidates = re.split(r"\n\s*\n|(?<=\.)\s+(?=[A-Z0-9])|(?<=ฯ)\s+", text)
    clauses = [re.sub(r"\s+", " ", item).strip() for item in candidates]
    return [clause for clause in clauses if len(clause) >= 25]


def _tokens(text: str) -> list[str]:
    """แยกคำแบบง่ายสำหรับคำนวณความคล้ายของข้อความ."""
    return re.findall(r"[A-Za-zก-๙0-9]+", text.lower())


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    """คำนวณ cosine similarity ระหว่างชุดคำของ clause กับ taxonomy/dataset."""
    shared = set(a) & set(b)
    numerator = sum(a[token] * b[token] for token in shared)
    denom_a = math.sqrt(sum(value * value for value in a.values()))
    denom_b = math.sqrt(sum(value * value for value in b.values()))
    if not denom_a or not denom_b:
        return 0.0
    return numerator / (denom_a * denom_b)


def retrieve_context(clause: str, top_k: int = 3) -> list[RiskCategory]:
    """Return taxonomy entries most relevant to a clause."""
    query = Counter(_tokens(clause))
    scored: list[tuple[float, RiskCategory]] = []
    for category in RISK_TAXONOMY:
        corpus = " ".join((category.name, category.description, *category.keywords, *category.examples))
        score = _cosine(query, Counter(_tokens(corpus)))
        keyword_hits = sum(1 for keyword in category.keywords if keyword.lower() in clause.lower())
        scored.append((score + keyword_hits * 0.35, category))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [category for score, category in scored[:top_k] if score > 0]


def retrieve_dataset_examples(clause: str, top_k: int = 4) -> list[ClauseExample]:
    """Find similar labeled clauses from vector DB first, then fallback to CSV scan."""
    matches = retrieve_dataset_example_matches(clause, top_k=top_k)
    return [example for _, example in matches]


def retrieve_dataset_example_matches(clause: str, top_k: int = 4) -> list[tuple[float, ClauseExample]]:
    """Find similar labeled clauses with similarity scores."""
    vector_results = search_vector_db_scored(clause, top_k=top_k)
    if vector_results:
        return vector_results

    examples = load_clause_examples()
    if not examples:
        return []

    query = Counter(_tokens(clause))
    scored: list[tuple[float, ClauseExample]] = []
    for example in examples:
        corpus = f"{example.clause_type} {example.risk_level} {example.text}"
        score = _cosine(query, Counter(_tokens(corpus)))
        if score > 0:
            scored.append((score, example))

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]


def taxonomy_prompt_context(categories: list[RiskCategory] | None = None) -> str:
    """Format taxonomy knowledge for an LLM prompt."""
    selected = categories or list(RISK_TAXONOMY)
    lines = []
    for category in selected:
        lines.append(
            f"- {category.name}: {category.description}; keywords: {', '.join(category.keywords)}"
        )
    return "\n".join(lines)


def dataset_prompt_context(clause: str, top_k: int = 4) -> str:
    """Format similar dataset examples for an LLM prompt."""
    examples = retrieve_dataset_examples(clause, top_k=top_k)
    if not examples:
        return "No dataset examples available."
    lines = []
    for example in examples:
        excerpt = example.text.replace("\n", " ")[:500]
        lines.append(
            f"- Type: {example.clause_type}; Risk: {example.risk_level}; Example: {excerpt}"
        )
    return "\n".join(lines)
