"""Dataset-trained risk classifier for the offline analyzer.

โมดูลนี้ช่วยให้ Rule-based analyzer แม่นขึ้นโดยเรียนรู้จาก Kaggle/CUAD dataset:
- train Multinomial Naive Bayes แบบเบา ๆ จาก processed_contracts.csv
- ใช้ token จาก clause text + clause type
- คืน probability ของ Low / Medium / High เพื่อใช้รวมกับ rules และ vector DB

ข้อดีคือไม่ต้องใช้ API key และไม่ต้องติดตั้ง scikit-learn เพิ่ม
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

from .dataset_loader import load_clause_examples


RISK_LEVELS = ("Low", "Medium", "High")


def _tokens(text: str) -> list[str]:
    """ตัดคำแบบง่าย รองรับอังกฤษ/ไทย และตัด token ที่สั้นเกินไปออก."""
    raw_tokens = re.findall(r"[A-Za-zก-๙0-9]+", text.lower())
    return [token for token in raw_tokens if len(token) >= 2]


@dataclass(frozen=True)
class RiskPrediction:
    level: str
    confidence: float
    probabilities: dict[str, float]


@dataclass
class NaiveBayesRiskModel:
    class_doc_counts: Counter[str]
    token_counts: dict[str, Counter[str]]
    total_tokens: Counter[str]
    vocabulary: set[str]

    def predict(self, text: str, clause_type_hint: str = "") -> RiskPrediction:
        """ทำนาย risk level จากข้อความ clause และ optional category hint."""
        tokens = _tokens(f"{clause_type_hint} {text}")
        if not tokens:
            return RiskPrediction("Low", 0.0, {"Low": 1.0, "Medium": 0.0, "High": 0.0})

        total_docs = sum(self.class_doc_counts.values())
        vocab_size = max(len(self.vocabulary), 1)
        log_scores: dict[str, float] = {}

        for level in RISK_LEVELS:
            doc_count = self.class_doc_counts.get(level, 0)
            log_prob = math.log((doc_count + 1) / (total_docs + len(RISK_LEVELS)))
            denominator = self.total_tokens.get(level, 0) + vocab_size
            class_tokens = self.token_counts.get(level, Counter())
            for token in tokens:
                log_prob += math.log((class_tokens.get(token, 0) + 1) / denominator)
            log_scores[level] = log_prob

        max_log = max(log_scores.values())
        exp_scores = {level: math.exp(score - max_log) for level, score in log_scores.items()}
        total = sum(exp_scores.values()) or 1.0
        probabilities = {level: exp_scores[level] / total for level in RISK_LEVELS}
        level = max(probabilities, key=probabilities.get)
        return RiskPrediction(level, round(probabilities[level], 3), probabilities)


@lru_cache(maxsize=1)
def load_risk_model() -> NaiveBayesRiskModel:
    """Train model once from processed_contracts.csv and cache in memory."""
    examples = load_clause_examples()
    class_doc_counts: Counter[str] = Counter()
    token_counts: dict[str, Counter[str]] = defaultdict(Counter)
    total_tokens: Counter[str] = Counter()
    vocabulary: set[str] = set()

    for example in examples:
        level = example.risk_level if example.risk_level in RISK_LEVELS else "Low"
        text = f"{example.clause_type} {example.text}"
        tokens = _tokens(text)
        if not tokens:
            continue
        class_doc_counts[level] += 1
        token_counts[level].update(tokens)
        total_tokens[level] += len(tokens)
        vocabulary.update(tokens)

    return NaiveBayesRiskModel(
        class_doc_counts=class_doc_counts,
        token_counts=dict(token_counts),
        total_tokens=total_tokens,
        vocabulary=vocabulary,
    )


def predict_risk(text: str, clause_type_hint: str = "") -> RiskPrediction:
    """Public helper สำหรับทำนาย risk level จาก dataset-trained model."""
    return load_risk_model().predict(text, clause_type_hint=clause_type_hint)
