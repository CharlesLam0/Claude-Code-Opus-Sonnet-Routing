from __future__ import annotations

import json
import re
from typing import Callable, Dict, List

from policies import TaskClassification


HIGH_RISK_PATTERNS: Dict[str, str] = {
    r"\bsecurity\b|\bvulnerability\b|\bauth\b|\bauthorization\b": "security",
    r"\bprivacy\b|\bpii\b|\bsecret\b|\bcredential\b": "privacy",
    r"\bmigration\b|\bschema\b|\bddl\b|\bdatabase\b": "data-migration",
    r"\bincident\b|\boutage\b|\bproduction\b|\bsev\b": "production-incident",
    r"\barchitecture\b|\bdesign\b|\bmulti[- ]file\b|\brefactor\b": "architecture",
    r"\bunknown\b|\bcan't reproduce\b|\bintermittent\b": "unknown-root-cause",
}

PLANNING_INTENT_PATTERNS: Dict[str, str] = {
    r"\bplan(?:ning)?\b": "architecture",
    r"\bimplementation\s+plan\b": "architecture",
    r"\broadmap\b": "architecture",
    r"\bproposal\b": "architecture",
    r"\brequirements\b|\bspec(?:ification)?\b|\bpr[dD]\b": "architecture",
    r"\bdesign\b|\barchitecture\b|\bsystem\s+design\b": "architecture",
    r"\bdecompose\b|\bbreak\s+down\b": "architecture",
}

SIMPLE_PATTERNS = [
    r"\btypo\b",
    r"\breadme\b",
    r"\bdocs?\b",
    r"\bsmall\b",
    r"\bone file\b",
    r"\bunit test\b",
]

MEDIUM_PATTERNS = [
    r"\bbug fix\b",
    r"\bendpoint\b",
    r"\bcrud\b",
    r"\bapi\b",
    r"\bfeature flag\b",
]


def _count_pattern_hits(text: str, patterns: List[str]) -> int:
    return sum(1 for pattern in patterns if re.search(pattern, text, re.IGNORECASE))


def classify_with_rules(task: str) -> TaskClassification:
    text = task.strip()
    risk_tags: List[str] = []
    reasons: List[str] = []

    for pattern, tag in HIGH_RISK_PATTERNS.items():
        if re.search(pattern, text, re.IGNORECASE):
            risk_tags.append(tag)
            reasons.append(f"Matched risk tag: {tag}")

    simple_hits = _count_pattern_hits(text, SIMPLE_PATTERNS)
    medium_hits = _count_pattern_hits(text, MEDIUM_PATTERNS)

    if risk_tags:
        return TaskClassification(
            label="complex",
            confidence=0.9,
            risk_tags=sorted(set(risk_tags)),
            reasons=reasons or ["Risk indicators detected."],
        )

    if simple_hits >= 2:
        return TaskClassification(
            label="simple",
            confidence=0.82,
            risk_tags=[],
            reasons=[f"Detected {simple_hits} simple-task indicators."],
        )

    if medium_hits >= 1:
        return TaskClassification(
            label="medium",
            confidence=0.7,
            risk_tags=[],
            reasons=[f"Detected {medium_hits} medium-task indicators."],
        )

    if len(text.split()) < 8:
        return TaskClassification(
            label="uncertain",
            confidence=0.45,
            risk_tags=[],
            reasons=["Prompt too short; not enough context."],
        )

    return TaskClassification(
        label="medium",
        confidence=0.58,
        risk_tags=[],
        reasons=["No high-risk indicators; defaulting to medium with low confidence."],
    )


def _parse_haiku_json(raw: str) -> TaskClassification:
    payload = json.loads(raw)
    label = str(payload.get("label", "uncertain")).strip().lower()
    confidence = float(payload.get("confidence", 0.4))
    risk_tags = [str(tag).strip().lower() for tag in payload.get("risk_tags", [])]
    reasons = [str(r).strip() for r in payload.get("reasons", [])]

    if label not in {"simple", "medium", "complex", "uncertain"}:
        label = "uncertain"
        reasons.append("Haiku label was invalid; coerced to uncertain.")

    return TaskClassification(
        label=label,
        confidence=max(0.0, min(confidence, 1.0)),
        risk_tags=risk_tags,
        reasons=reasons or ["Haiku classifier returned no reason."],
    )


def detect_planning_intent(task: str) -> tuple[bool, list[str], list[str]]:
    """
    Lightweight keyword detector.

    Returns:
      - matched: bool
      - tags: risk_tags to add (lowercase)
      - reasons: human-readable matched reasons
    """
    text = task.strip()
    if not text:
        return False, [], []

    tags: List[str] = []
    reasons: List[str] = []
    for pattern, tag in PLANNING_INTENT_PATTERNS.items():
        if re.search(pattern, text, re.IGNORECASE):
            tags.append(tag)
            reasons.append(f"Matched planning keyword -> {tag}")

    matched = bool(tags)
    return matched, sorted(set(tags)), reasons


def classify_with_haiku(task: str, haiku_infer: Callable[[str], str]) -> TaskClassification:
    raw = haiku_infer(task)
    try:
        return _parse_haiku_json(raw)
    except Exception:
        fallback = classify_with_rules(task)
        fallback.reasons.append("Haiku classification parse failed; used rule-based fallback.")
        return fallback
