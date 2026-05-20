"""AI and fallback analyzers for contract risk review.

ไฟล์นี้เป็น AI Engine ของโปรเจค:
- ถ้ามี OPENAI_API_KEY จะเรียก OpenAI
- ถ้ามี GEMINI_API_KEY จะเรียก Gemini
- ถ้าไม่มี API key หรือ API error จะใช้ rule-based RAG fallback
- ผลลัพธ์ถูกจัดให้อยู่ในรูป AnalysisResult เพื่อแสดงใน Streamlit และ export JSON
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from .rag_pipeline import (
    dataset_prompt_context,
    retrieve_context,
    retrieve_dataset_examples,
    split_into_clauses,
    taxonomy_prompt_context,
)


@dataclass
class RiskFinding:
    """ผลวิเคราะห์ clause เสี่ยงหนึ่งรายการ."""

    clause: str
    risk_level: str
    category: str
    explanation: str
    suggestion: str
    confidence: float


@dataclass
class AnalysisResult:
    """ผลวิเคราะห์สัญญาทั้งฉบับ."""

    summary: str
    overall_risk: str
    findings: list[RiskFinding]
    total_clauses: int
    engine: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "overall_risk": self.overall_risk,
            "findings": [asdict(finding) for finding in self.findings],
            "total_clauses": self.total_clauses,
            "engine": self.engine,
        }


# Pattern ที่มักบ่งชี้ความเสี่ยงสูง เช่น ยกเลิกโดยไม่แจ้งล่วงหน้า หรือไม่คืนเงิน
HIGH_RISK_PATTERNS = (
    r"without (prior )?notice",
    r"sole discretion",
    r"unlimited liability",
    r"indefinitely",
    r"non-refundable",
    r"ไม่ต้องแจ้งล่วงหน้า",
    r"ดุลยพินิจแต่เพียงผู้เดียว",
    r"ไม่จำกัดความรับผิด",
    r"ไม่มีกำหนด",
    r"ไม่สามารถคืน",
)

# Pattern ที่มักบ่งชี้ความเสี่ยงระดับกลาง เช่น penalty, liability, jurisdiction
MEDIUM_RISK_PATTERNS = (
    r"penalty",
    r"late fee",
    r"interest",
    r"terminate",
    r"liability",
    r"jurisdiction",
    r"ค่าปรับ",
    r"ดอกเบี้ย",
    r"ยกเลิก",
    r"รับผิด",
    r"ศาล",
)


def _risk_score(clause: str, category_count: int) -> tuple[str, float]:
    """ให้คะแนนความเสี่ยงเบื้องต้นจาก keyword/pattern และจำนวน taxonomy ที่ match."""
    lowered = clause.lower()
    high_hits = sum(1 for pattern in HIGH_RISK_PATTERNS if re.search(pattern, lowered))
    medium_hits = sum(1 for pattern in MEDIUM_RISK_PATTERNS if re.search(pattern, lowered))
    score = high_hits * 3 + medium_hits * 1.5 + category_count
    if score >= 4:
        return "High", min(0.95, 0.66 + score / 20)
    if score >= 2:
        return "Medium", min(0.86, 0.52 + score / 20)
    return "Low", 0.45


def _suggestion_for(category: str, level: str) -> str:
    """สร้างคำแนะนำภาษาไทยตามประเภท clause และระดับความเสี่ยง."""
    suggestions = {
        "Termination": "ควรเพิ่ม notice period, cure period และเหตุที่ยกเลิกได้ให้ชัดเจน",
        "Liability": "ควรตรวจเพดานความรับผิดและข้อยกเว้น เพื่อไม่ให้ฝ่ายใดแบกรับความเสี่ยงเกินสมควร",
        "Penalty": "ควรระบุสูตรคำนวณค่าปรับ เพดานสูงสุด และเหตุยกเว้น",
        "Confidentiality": "ควรกำหนดขอบเขตข้อมูลลับ ระยะเวลา และข้อยกเว้นตามกฎหมาย",
        "Payment": "ควรตรวจเงื่อนไขคืนเงิน วันครบกำหนด และผลของการชำระล่าช้า",
        "Jurisdiction": "ควรประเมินต้นทุนและความเป็นไปได้ในการดำเนินคดีตามศาลหรือกฎหมายที่กำหนด",
    }
    base = suggestions.get(category, "ควรให้ผู้เชี่ยวชาญตรวจถ้อยคำนี้เพิ่มเติม")
    if level == "High":
        return f"{base} ก่อนลงนาม"
    return base


def analyze_with_rules(text: str) -> AnalysisResult:
    """Analyze contracts locally using taxonomy retrieval and risk keywords."""
    clauses = split_into_clauses(text)
    findings: list[RiskFinding] = []

    for clause in clauses:
        # ใช้ทั้ง taxonomy ที่กำหนดเองและตัวอย่าง clause ที่คล้ายจาก Kaggle/CUAD
        categories = retrieve_context(clause, top_k=2)
        examples = retrieve_dataset_examples(clause, top_k=3)
        if not categories and not examples:
            continue
        risk_level, confidence = _risk_score(clause, len(categories))
        if examples:
            labeled_levels = [example.risk_level for example in examples]
            if "High" in labeled_levels and risk_level != "High":
                risk_level = "Medium"
                confidence = max(confidence, 0.68)
            elif "Medium" in labeled_levels and risk_level == "Low":
                risk_level = "Medium"
                confidence = max(confidence, 0.62)
        if risk_level == "Low" and confidence < 0.5:
            continue
        category = categories[0].name if categories else examples[0].clause_type
        explanation = (
            f"พบถ้อยคำที่เกี่ยวข้องกับ {category} "
            f"ซึ่งอาจมีผลต่อสิทธิ หน้าที่ หรือค่าใช้จ่ายของคู่สัญญา"
        )
        findings.append(
            RiskFinding(
                clause=clause,
                risk_level=risk_level,
                category=category,
                explanation=explanation,
                suggestion=_suggestion_for(category, risk_level),
                confidence=round(confidence, 2),
            )
        )

    findings.sort(key=lambda item: {"High": 3, "Medium": 2, "Low": 1}[item.risk_level], reverse=True)
    overall = _overall_risk(findings)
    summary = _summary(overall, findings, len(clauses))
    return AnalysisResult(summary, overall, findings[:12], len(clauses), "Rule-based RAG fallback")


def _overall_risk(findings: list[RiskFinding]) -> str:
    """สรุปความเสี่ยงภาพรวมจากรายการ findings."""
    if any(finding.risk_level == "High" for finding in findings):
        return "High"
    if sum(1 for finding in findings if finding.risk_level == "Medium") >= 2:
        return "Medium"
    if findings:
        return "Low"
    return "Low"


def _summary(overall: str, findings: list[RiskFinding], total_clauses: int) -> str:
    """สร้าง summary สั้น ๆ สำหรับแสดงบนหน้าเว็บ."""
    if not findings:
        return f"ตรวจพบ {total_clauses} clause แต่ยังไม่พบความเสี่ยงเด่นจาก taxonomy ที่กำหนด"
    counts = Counter(finding.risk_level for finding in findings)
    return (
        f"ตรวจพบ {total_clauses} clause และพบประเด็นเสี่ยง {len(findings)} รายการ "
        f"(High {counts.get('High', 0)}, Medium {counts.get('Medium', 0)}, Low {counts.get('Low', 0)}). "
        f"ภาพรวมอยู่ระดับ {overall}."
    )


def _build_prompt(text: str) -> str:
    """สร้าง prompt สำหรับ OpenAI/Gemini โดยใส่ taxonomy และตัวอย่างจาก dataset."""
    sample_clause = split_into_clauses(text)[0] if split_into_clauses(text) else text[:1000]
    return f"""
You are a Legal Risk Auditor. Analyze this contract text and return strict JSON only.

Risk taxonomy:
{taxonomy_prompt_context()}

Similar labeled clauses from the Kaggle/CUAD dataset:
{dataset_prompt_context(sample_clause)}

Return:
{{
  "summary": "plain-language Thai summary",
  "overall_risk": "Low|Medium|High",
  "findings": [
    {{
      "clause": "exact risky clause excerpt",
      "risk_level": "Low|Medium|High",
      "category": "Termination|Liability|Penalty|Confidentiality|Payment|Jurisdiction|Other",
      "explanation": "Thai explanation",
      "suggestion": "Thai practical suggestion",
      "confidence": 0.0
    }}
  ]
}}

Contract text:
\"\"\"{text[:14000]}\"\"\"
""".strip()


def analyze_with_openai(text: str) -> AnalysisResult | None:
    """เรียก OpenAI API ถ้ามี OPENAI_API_KEY ในไฟล์ .env."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": _build_prompt(text)}],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        payload = json.loads(response.choices[0].message.content or "{}")
        return _result_from_payload(payload, text, "OpenAI")
    except Exception:
        return None


def analyze_with_gemini(text: str) -> AnalysisResult | None:
    """เรียก Gemini API ถ้ามี GEMINI_API_KEY ในไฟล์ .env."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-1.5-flash"))
        response = model.generate_content(_build_prompt(text))
        raw = re.sub(r"^```json|```$", "", response.text.strip(), flags=re.MULTILINE).strip()
        payload = json.loads(raw)
        return _result_from_payload(payload, text, "Gemini")
    except Exception:
        return None


def _result_from_payload(payload: dict[str, Any], text: str, engine: str) -> AnalysisResult:
    """แปลง JSON จาก AI provider ให้เป็น AnalysisResult ที่ app ใช้ต่อได้."""
    findings = [
        RiskFinding(
            clause=str(item.get("clause", "")),
            risk_level=str(item.get("risk_level", "Medium")).title(),
            category=str(item.get("category", "Other")),
            explanation=str(item.get("explanation", "")),
            suggestion=str(item.get("suggestion", "")),
            confidence=float(item.get("confidence", 0.7)),
        )
        for item in payload.get("findings", [])
        if item.get("clause")
    ]
    return AnalysisResult(
        summary=str(payload.get("summary", "")),
        overall_risk=str(payload.get("overall_risk", _overall_risk(findings))).title(),
        findings=findings,
        total_clauses=len(split_into_clauses(text)),
        engine=engine,
    )


def analyze_contract(text: str, preferred_engine: str = "Auto") -> AnalysisResult:
    """Analyze text with configured AI provider, falling back to local rules."""
    if preferred_engine in {"Auto", "OpenAI"}:
        result = analyze_with_openai(text)
        if result:
            return result
    if preferred_engine in {"Auto", "Gemini"}:
        result = analyze_with_gemini(text)
        if result:
            return result
    return analyze_with_rules(text)
