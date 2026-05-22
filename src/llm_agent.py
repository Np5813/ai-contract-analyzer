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
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .rag_pipeline import (
    dataset_prompt_context,
    retrieve_context,
    retrieve_dataset_example_matches,
    retrieve_dataset_examples,
    split_into_clauses,
    taxonomy_prompt_context,
)
from .risk_model import predict_risk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

PROVIDER_ERRORS: dict[str, str] = {}
PROVIDER_CALL_COUNTS: Counter[str] = Counter()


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

MITIGATING_PATTERNS = (
    r"prior written notice",
    r"\b\d+\s*\(\d+\)\s*days",
    r"\b(30|45|60|90)\s+days",
    r"cure period",
    r"reasonable",
    r"mutual",
    r"shall not exceed",
    r"capped",
    r"แจ้งล่วงหน้า",
    r"ระยะเวลาแก้ไข",
    r"สมเหตุสมผล",
    r"ไม่เกิน",
)

DATASET_RISK_VALUE = {"High": 3.0, "Medium": 2.0, "Low": 0.8}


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


def _pattern_signal(clause: str, category_count: int) -> tuple[float, list[str], int, int]:
    """คำนวณคะแนนจาก rule patterns และลดคะแนนเมื่อมีถ้อยคำลดความเสี่ยง."""
    lowered = clause.lower()
    high_hits = [pattern for pattern in HIGH_RISK_PATTERNS if re.search(pattern, lowered)]
    medium_hits = [pattern for pattern in MEDIUM_RISK_PATTERNS if re.search(pattern, lowered)]
    mitigating_hits = [pattern for pattern in MITIGATING_PATTERNS if re.search(pattern, lowered)]
    score = len(high_hits) * 2.7 + len(medium_hits) * 1.2 + category_count * 0.35
    score -= min(1.6, len(mitigating_hits) * 0.55)
    evidence = []
    if high_hits:
        evidence.append(f"high-risk keywords {len(high_hits)}")
    if medium_hits:
        evidence.append(f"medium-risk keywords {len(medium_hits)}")
    if mitigating_hits:
        evidence.append(f"mitigating terms {len(mitigating_hits)}")
    return max(score, 0.0), evidence, len(high_hits), len(mitigating_hits)


def _dataset_signal(matches) -> tuple[float, str, float, str, float]:
    """สรุป signal จาก vector DB examples โดยถ่วงน้ำหนักด้วย similarity score."""
    if not matches:
        return 0.0, "Low", 0.0, "", 0.0

    total_weight = 0.0
    weighted_score = 0.0
    risk_votes: Counter[str] = Counter()
    category_votes: Counter[str] = Counter()
    top_score = matches[0][0]

    for similarity, example in matches:
        weight = max(similarity, 0.05)
        total_weight += weight
        weighted_score += DATASET_RISK_VALUE.get(example.risk_level, 1.0) * weight
        risk_votes[example.risk_level] += weight
        category_votes[example.clause_type] += weight

    average = weighted_score / total_weight if total_weight else 0.0
    if average >= 2.45:
        level = "High"
    elif average >= 1.55:
        level = "Medium"
    else:
        level = "Low"
    category = category_votes.most_common(1)[0][0] if category_votes else ""
    confidence = min(0.92, 0.48 + top_score * 0.5 + (risk_votes[level] / total_weight) * 0.18)
    return average, level, confidence, category, top_score


def _dataset_boost(dataset_level: str, top_score: float) -> float:
    """แปลง dataset signal เป็นคะแนนเสริม โดยไม่ให้ override rule แบบแรงเกินไป."""
    if top_score < 0.12:
        return 0.0
    reliability = min(1.0, top_score * 2.2)
    if dataset_level == "High":
        return 1.35 * reliability
    if dataset_level == "Medium":
        return 0.75 * reliability
    return -0.45 * reliability


def _model_boost(model_level: str, confidence: float) -> float:
    """แปลงผลจาก dataset-trained classifier เป็นคะแนนเสริมแบบ conservative."""
    if confidence < 0.48:
        return 0.0
    if model_level == "High":
        return 1.15 * confidence
    if model_level == "Medium":
        return 0.65 * confidence
    return -0.45 * confidence


def _level_from_score(score: float, dataset_level: str, top_score: float) -> str:
    """รวมคะแนน rule และ dataset ให้เป็นระดับ Low/Medium/High."""
    if score >= 3.05 or (dataset_level == "High" and top_score >= 0.35 and score >= 2.35):
        return "High"
    if score >= 1.45 or (dataset_level in {"High", "Medium"} and top_score >= 0.32):
        return "Medium"
    return "Low"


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
        matches = retrieve_dataset_example_matches(clause, top_k=5)
        examples = [example for _, example in matches]
        if not categories and not matches:
            continue

        pattern_score, evidence, high_hit_count, mitigating_count = _pattern_signal(clause, len(categories))
        dataset_score, dataset_level, dataset_confidence, dataset_category, top_similarity = _dataset_signal(matches)
        category = categories[0].name if categories else dataset_category or examples[0].clause_type
        model_prediction = predict_risk(clause, clause_type_hint=category)
        combined_score = (
            pattern_score
            + _dataset_boost(dataset_level, top_similarity)
            + _model_boost(model_prediction.level, model_prediction.confidence)
        )
        risk_level = _level_from_score(combined_score, dataset_level, top_similarity)
        if risk_level == "High" and high_hit_count == 0 and mitigating_count >= 1:
            risk_level = "Medium"
        confidence = max(
            0.45 + min(combined_score, 4.0) * 0.1,
            dataset_confidence if top_similarity >= 0.2 else 0.0,
            model_prediction.confidence if model_prediction.level == risk_level else 0.0,
        )

        if risk_level == "Low" or combined_score < 1.0:
            continue

        evidence_text = "; ".join(evidence)
        if examples:
            evidence_text = (
                f"{evidence_text}; " if evidence_text else ""
            ) + f"similar dataset clauses suggest {dataset_level} risk"
        evidence_text = (
            f"{evidence_text}; " if evidence_text else ""
        ) + f"dataset classifier predicts {model_prediction.level}"
        explanation = (
            f"พบถ้อยคำที่เกี่ยวข้องกับ {category} "
            f"ซึ่งอาจมีผลต่อสิทธิ หน้าที่ หรือค่าใช้จ่ายของคู่สัญญา"
        )
        if evidence_text:
            explanation = f"{explanation} ({evidence_text})"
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
    if any(finding.risk_level == "Medium" for finding in findings):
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
    PROVIDER_ERRORS.pop("OpenAI", None)
    if not api_key or "your_openai" in api_key:
        PROVIDER_ERRORS["OpenAI"] = "OPENAI_API_KEY is missing or still uses the placeholder value."
        return None
    try:
        from openai import OpenAI

        PROVIDER_CALL_COUNTS["OpenAI"] += 1
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": _build_prompt(text)}],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        payload = json.loads(response.choices[0].message.content or "{}")
        return _result_from_payload(payload, text, "OpenAI")
    except Exception as exc:
        PROVIDER_ERRORS["OpenAI"] = f"{type(exc).__name__}: {exc}"
        return None


def analyze_with_gemini(text: str) -> AnalysisResult | None:
    """เรียก Gemini API ถ้ามี GEMINI_API_KEY ในไฟล์ .env."""
    api_key = os.getenv("GEMINI_API_KEY")
    PROVIDER_ERRORS.pop("Gemini", None)
    if not api_key or "your_gemini" in api_key:
        PROVIDER_ERRORS["Gemini"] = "GEMINI_API_KEY is missing or still uses the placeholder value."
        return None
    import requests

    errors: list[str] = []
    for model_name in _gemini_model_candidates():
        api_model = model_name.removeprefix("models/")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/"
            f"models/{api_model}:generateContent"
        )
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": _build_prompt(text)}],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        try:
            PROVIDER_CALL_COUNTS["Gemini"] += 1
            response = requests.post(
                url,
                headers={"x-goog-api-key": api_key},
                json=body,
                timeout=25,
            )
            if response.status_code >= 400:
                error_message = (
                    f"{api_model}: HTTP {response.status_code}: "
                    f"{_redact_secret(response.text, api_key)[:300]}"
                )
                errors.append(error_message)
                if response.status_code in {401, 403, 429}:
                    PROVIDER_ERRORS["Gemini"] = error_message
                    return None
                continue
            payload = response.json()
            raw = payload["candidates"][0]["content"]["parts"][0]["text"]
            raw = re.sub(r"^```json|```$", "", raw.strip(), flags=re.MULTILINE).strip()
            return _result_from_payload(json.loads(raw), text, f"Gemini ({api_model})")
        except Exception as exc:
            errors.append(f"{api_model}: {type(exc).__name__}: {_redact_secret(str(exc), api_key)}")

    permission_errors = [error for error in errors if "PERMISSION_DENIED" in error or "HTTP 403" in error]
    if permission_errors:
        PROVIDER_ERRORS["Gemini"] = permission_errors[0]
    else:
        PROVIDER_ERRORS["Gemini"] = " | ".join(errors[-3:]) or "No Gemini model could be used."
    return None


def _redact_secret(message: str, secret: str) -> str:
    """ซ่อน API key ใน error message ก่อนนำไปแสดงบนหน้าเว็บ."""
    if not secret:
        return message
    return message.replace(secret, "[REDACTED_API_KEY]")


def _gemini_model_candidates() -> list[str]:
    """คืนรายชื่อ Gemini model ที่ควรลอง โดยเริ่มจากค่าใน .env ก่อน."""
    configured_model = os.getenv("GEMINI_MODEL", "").strip()
    candidates: list[str] = []
    if configured_model:
        return [configured_model]

    candidates.extend(
        [
            "gemini-2.0-flash",
            "models/gemini-2.0-flash",
            "gemini-2.5-flash",
            "models/gemini-2.5-flash",
            "gemini-1.5-flash-latest",
            "models/gemini-1.5-flash-latest",
        ]
    )

    unique: list[str] = []
    seen_api_models: set[str] = set()
    for candidate in candidates:
        normalized = candidate.removeprefix("models/")
        if candidate and normalized not in seen_api_models:
            unique.append(candidate)
            seen_api_models.add(normalized)
    return unique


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
    if preferred_engine == "Auto":
        openai_key = os.getenv("OPENAI_API_KEY", "")
        gemini_key = os.getenv("GEMINI_API_KEY", "")
        if openai_key and "your_openai" not in openai_key:
            result = analyze_with_openai(text)
            return result or analyze_with_rules(text)
        if gemini_key and "your_gemini" not in gemini_key:
            result = analyze_with_gemini(text)
            return result or analyze_with_rules(text)
        return analyze_with_rules(text)

    if preferred_engine == "OpenAI":
        result = analyze_with_openai(text)
        if result:
            return result
    if preferred_engine == "Gemini":
        result = analyze_with_gemini(text)
        if result:
            return result
    return analyze_with_rules(text)


def provider_status() -> dict[str, dict[str, str | bool]]:
    """คืนสถานะ provider โดยไม่เปิดเผย API key."""
    openai_key = os.getenv("OPENAI_API_KEY", "")
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    return {
        "OpenAI": {
            "configured": bool(openai_key and "your_openai" not in openai_key),
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "last_error": PROVIDER_ERRORS.get("OpenAI", ""),
            "calls_this_session": PROVIDER_CALL_COUNTS.get("OpenAI", 0),
        },
        "Gemini": {
            "configured": bool(gemini_key and "your_gemini" not in gemini_key),
            "model": os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
            "last_error": PROVIDER_ERRORS.get("Gemini", ""),
            "calls_this_session": PROVIDER_CALL_COUNTS.get("Gemini", 0),
        },
    }
