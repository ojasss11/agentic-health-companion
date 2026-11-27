"""Turn one scored visit into triage guidance.

Rules use the reported head probabilities, their uncertainty, symptom
severity, and the explanation's anomaly and medication flags. The result
is an ``AgentGuidance`` record with one optional follow-up question,
head-specific tests, and a fixed decision-support disclaimer.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from core.config import (
    MC_UNCERTAINTY_STD_MAX,
    MULTI_LABEL_CONDITIONS,
    RISK_HEADS,
    RISK_THRESHOLD,
    ConditionId,
    RiskHead,
)
from core.schemas import (
    AgentGuidance,
    ExplainabilityResult,
    HeadPrediction,
    SymptomInput,
    TriageLevel,
)

_VERY_HIGH_RISK = 0.80
_SEVERE_SEVERITY = 8
_DISCLAIMER = (
    "This guidance is decision support, not a diagnosis or a treatment plan. "
    "Seek in-person care for severe, worsening, or new red-flag symptoms."
)
_CHEST_RED_FLAGS: tuple[str, ...] = (
    "chest pain",
    "chest pressure",
    "chest tightness",
    "chest discomfort",
    "crushing chest",
    "pressure in the chest",
    "angina",
    "pain radiating",
    "radiating to the arm",
    "radiating to the left arm",
)
_TESTS: dict[RiskHead, tuple[str, str]] = {
    "cardio": ("ECG", "Troponin"),
    "metabolic": ("HbA1c", "Fasting Glucose"),
    "respiratory": ("Spirometry", "Chest X-ray"),
    "general": ("CBC", "CRP"),
}
_HEAD_QUESTIONS: dict[RiskHead, str] = {
    "cardio": (
        "Is the chest pain or pressure happening now, and does it spread "
        "to your arm, jaw, or back?"
    ),
    "metabolic": (
        "Have you noticed increased thirst, frequent urination, or a home "
        "glucose reading far from your usual range today?"
    ),
    "respiratory": "Are you short of breath or wheezing at rest right now?",
    "general": (
        "Do you have a fever, shaking chills, or symptoms that are clearly "
        "worse than yesterday?"
    ),
}
_CONDITION_QUESTIONS: dict[ConditionId, str] = {
    "arrhythmia_ischemia": _HEAD_QUESTIONS["cardio"],
    "hypertensive_crisis": (
        "Do you have a severe headache, a vision change, or a blood pressure "
        "reading much higher than usual?"
    ),
    "glycemic_dysregulation": _HEAD_QUESTIONS["metabolic"],
    "atherogenic_dyslipidemia": (
        "Have you been told your cholesterol is high, and is any new chest "
        "discomfort present with exertion?"
    ),
    "bronchospasm_asthma": (
        "Are you wheezing or needing a reliever inhaler more than usual right now?"
    ),
    "acute_respiratory_infection": (
        "Do you have a fever, a productive cough, or shortness of breath that is worsening?"
    ),
    "systemic_inflammation": _HEAD_QUESTIONS["general"],
    "fluid_electrolyte_imbalance": (
        "Have you been unable to keep fluids down, or do you feel much dizzier when you stand?"
    ),
}
_CARE_PATHWAYS: dict[TriageLevel, str] = {
    "Emergency": (
        "Seek emergency care now. If chest pain, severe breathing trouble, "
        "confusion, or fainting is present, contact local emergency services."
    ),
    "Consult Doctor": (
        "Arrange a clinician visit today and share this symptom record, "
        "including any home measurements you have."
    ),
    "Self-Care": (
        "Rest, hydrate, and monitor symptoms. Arrange clinical care if they "
        "worsen, last beyond a few days, or new red-flag symptoms appear."
    ),
}


# --- Triage rules -------------------------------------------------------------


def generate_guidance(
    symptom_input: SymptomInput,
    head_predictions: Sequence[HeadPrediction],
    condition_probabilities: Mapping[ConditionId, float],
    explainability: ExplainabilityResult,
) -> AgentGuidance:
    """Choose a triage level and the text that explains it.

    Emergency applies when maximum risk is at least 0.80, when elevated
    cardiovascular risk occurs with chest-pain red flags, or when severity
    is 8/10 or higher with those chest red flags. Otherwise an elevated
    head, an anomaly, a medication flag, uncertainty above
    ``MC_UNCERTAINTY_STD_MAX``, or severity of 8/10 or higher selects
    Consult Doctor. Remaining visits are Self-Care. One clarifying question
    is returned when any head is uncertain.
    """
    if not isinstance(symptom_input, SymptomInput):
        raise TypeError(f"expected SymptomInput, received {type(symptom_input).__name__}")
    if not isinstance(explainability, ExplainabilityResult):
        raise TypeError(
            f"expected ExplainabilityResult, received {type(explainability).__name__}"
        )
    heads = _validate_heads(head_predictions)
    conditions = _condition_map(condition_probabilities)
    maximum = max(item.probability for item in heads)
    mean_uncertainty = sum(item.uncertainty_std for item in heads) / len(heads)
    chest_red_flag = _has_chest_red_flag(symptom_input)
    level, reason = _triage_level(
        heads,
        maximum=maximum,
        mean_uncertainty=mean_uncertainty,
        severity=symptom_input.severity,
        chest_red_flag=chest_red_flag,
        anomaly_detected=explainability.anomaly_detected,
        medication_flags=bool(explainability.med_interaction_flags),
    )
    focus = _uncertain_head(heads)
    return AgentGuidance(
        triage_level=level,
        confidence_note=_confidence_note(
            level=level,
            reason=reason,
            maximum=maximum,
            mean_uncertainty=mean_uncertainty,
            severity=symptom_input.severity,
            top=_top_head(heads),
            conditions=conditions,
        ),
        clarifying_question=_clarifying_question(focus, conditions),
        recommended_tests=_recommended_tests(heads, level),
        care_pathway=_CARE_PATHWAYS[level],
        disclaimer=_DISCLAIMER,
    )


def _validate_heads(head_predictions: Sequence[HeadPrediction]) -> tuple[HeadPrediction, ...]:
    """Require at least one known risk head."""
    if isinstance(head_predictions, (str, bytes)) or not isinstance(head_predictions, Sequence):
        raise TypeError("head_predictions must be a sequence of HeadPrediction")
    heads: list[HeadPrediction] = []
    for item in head_predictions:
        if not isinstance(item, HeadPrediction):
            raise TypeError(f"expected HeadPrediction, received {type(item).__name__}")
        if item.head not in RISK_HEADS:
            raise ValueError(f"unknown risk head: {item.head}")
        heads.append(item)
    if not heads:
        raise ValueError("head_predictions must contain at least one head")
    return tuple(heads)


def _condition_map(
    condition_probabilities: Mapping[ConditionId, float],
) -> dict[ConditionId, float]:
    """Keep finite probabilities for known condition ids."""
    if not isinstance(condition_probabilities, Mapping):
        raise TypeError("condition_probabilities must be a mapping")
    cleaned: dict[ConditionId, float] = {}
    for key, value in condition_probabilities.items():
        if key not in MULTI_LABEL_CONDITIONS:
            continue
        parsed = _as_probability(value)
        if parsed is None:
            continue
        cleaned[key] = parsed
    return cleaned


def _as_probability(value: object) -> float | None:
    """Return a unit-interval float, or None when the value is unusable."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


def _triage_level(
    heads: Sequence[HeadPrediction],
    *,
    maximum: float,
    mean_uncertainty: float,
    severity: int,
    chest_red_flag: bool,
    anomaly_detected: bool,
    medication_flags: bool,
) -> tuple[TriageLevel, str]:
    """Apply emergency rules first, then clinician review, then self-care."""
    emergency = _emergency_reasons(
        heads,
        maximum=maximum,
        severity=severity,
        chest_red_flag=chest_red_flag,
    )
    if emergency:
        return "Emergency", _because(emergency)
    review = _review_reasons(
        heads,
        maximum=maximum,
        mean_uncertainty=mean_uncertainty,
        severity=severity,
        anomaly_detected=anomaly_detected,
        medication_flags=medication_flags,
    )
    if review:
        return "Consult Doctor", _because(review)
    return (
        "Self-Care",
        (
            f"maximum risk {maximum:.2f} is below {RISK_THRESHOLD:.2f}, "
            f"mean uncertainty {mean_uncertainty:.2f} is within {MC_UNCERTAINTY_STD_MAX:.2f}, "
            f"and severity is {severity}/10"
        ),
    )


def _emergency_reasons(
    heads: Sequence[HeadPrediction],
    *,
    maximum: float,
    severity: int,
    chest_red_flag: bool,
) -> list[str]:
    """Return the emergency clauses that apply to this visit."""
    reasons: list[str] = []
    if maximum >= _VERY_HIGH_RISK:
        reasons.append(f"maximum risk {maximum:.2f} is at or above {_VERY_HIGH_RISK:.2f}")
    cardio = _head(heads, "cardio")
    high_cardio = cardio is not None and cardio.probability >= RISK_THRESHOLD
    if high_cardio and chest_red_flag:
        reasons.append(
            "cardiovascular risk is elevated and the description includes chest-pain red flags"
        )
    # Severe chest pain is its own emergency only when the cardio-plus-chest rule did not already fire.
    if severity >= _SEVERE_SEVERITY and chest_red_flag and not (high_cardio and chest_red_flag):
        reasons.append(
            f"symptom severity is {severity}/10 and the description includes chest-pain red flags"
        )
    return reasons


def _review_reasons(
    heads: Sequence[HeadPrediction],
    *,
    maximum: float,
    mean_uncertainty: float,
    severity: int,
    anomaly_detected: bool,
    medication_flags: bool,
) -> list[str]:
    """Return clinician-review clauses. Empty means self-care remains."""
    reasons: list[str] = []
    if maximum >= RISK_THRESHOLD:
        reasons.append(f"maximum risk {maximum:.2f} is at or above {RISK_THRESHOLD:.2f}")
    if anomaly_detected:
        reasons.append("an anomaly was detected")
    if medication_flags:
        reasons.append("a medication-interaction flag is present")
    uncertain = [item for item in heads if _is_uncertain(item)]
    if mean_uncertainty > MC_UNCERTAINTY_STD_MAX:
        reasons.append(
            f"mean uncertainty {mean_uncertainty:.2f} is above {MC_UNCERTAINTY_STD_MAX:.2f}"
        )
    elif uncertain:
        lead = max(uncertain, key=lambda item: (item.uncertainty_std, -_head_order(item)))
        reasons.append(
            f"{lead.label} uncertainty {lead.uncertainty_std:.2f} is above "
            f"{MC_UNCERTAINTY_STD_MAX:.2f}"
        )
    if severity >= _SEVERE_SEVERITY:
        reasons.append(f"symptom severity is {severity}/10")
    return reasons


# --- Questions, tests, and wording -------------------------------------------


def _confidence_note(
    *,
    level: TriageLevel,
    reason: str,
    maximum: float,
    mean_uncertainty: float,
    severity: int,
    top: HeadPrediction,
    conditions: Mapping[ConditionId, float],
) -> str:
    """Explain the selected level in one short paragraph."""
    opening = (
        f"Maximum risk is {maximum:.2f} with severity {severity}/10 "
        f"and mean uncertainty {mean_uncertainty:.2f}."
    )
    if level == "Emergency":
        decision = f"Emergency care is indicated because {reason}."
    elif level == "Consult Doctor":
        decision = f"Clinician review is recommended because {reason}."
    else:
        decision = f"Self-care with monitoring is appropriate because {reason}."
    sentences = [opening, decision]
    leading = _leading_condition(top.head, conditions, minimum=RISK_THRESHOLD)
    if leading is not None:
        condition_id, probability = leading
        sentences.append(
            f"The leading {top.label.lower()} signal is "
            f"{condition_id.replace('_', ' ')} at {probability:.2f}."
        )
    return " ".join(sentences)


def _clarifying_question(
    focus: HeadPrediction | None,
    conditions: Mapping[ConditionId, float],
) -> str | None:
    """Ask one question about the most uncertain head, or none."""
    if focus is None:
        return None
    leading = _leading_condition(focus.head, conditions, minimum=RISK_THRESHOLD)
    if leading is not None and leading[0] in _CONDITION_QUESTIONS:
        return _CONDITION_QUESTIONS[leading[0]]
    return _HEAD_QUESTIONS[focus.head]


def _recommended_tests(
    heads: Sequence[HeadPrediction],
    level: TriageLevel,
) -> list[str]:
    """Suggest confirmatory tests for elevated or uncertain heads."""
    if level == "Self-Care":
        return []
    selected = [
        item
        for item in _ordered(heads)
        if item.is_elevated or _is_uncertain(item)
    ]
    if not selected:
        selected = [_top_head(heads)]
    tests: list[str] = []
    seen: set[str] = set()
    for item in selected:
        for name in _TESTS[item.head]:
            key = name.casefold()
            if key in seen:
                continue
            seen.add(key)
            tests.append(name)
    return tests


def _uncertain_head(heads: Sequence[HeadPrediction]) -> HeadPrediction | None:
    """Return the uncertain head with the largest standard deviation."""
    uncertain = [item for item in heads if _is_uncertain(item)]
    if not uncertain:
        return None
    return max(uncertain, key=lambda item: (item.uncertainty_std, -_head_order(item)))


def _leading_condition(
    head: RiskHead,
    conditions: Mapping[ConditionId, float],
    *,
    minimum: float,
) -> tuple[ConditionId, float] | None:
    """Return the strongest condition for ``head`` when it clears ``minimum``."""
    best_id: ConditionId | None = None
    best_probability = minimum
    for condition_id, owner in MULTI_LABEL_CONDITIONS.items():
        if owner != head or condition_id not in conditions:
            continue
        probability = conditions[condition_id]
        if probability >= best_probability and (
            best_id is None or probability > conditions[best_id]
        ):
            best_id = condition_id
            best_probability = probability
    if best_id is None:
        return None
    return best_id, best_probability


def _has_chest_red_flag(symptom_input: SymptomInput) -> bool:
    """Detect chest-pain language in the narrative or listed conditions."""
    narrative = _normalize(
        " ".join(
            (
                symptom_input.symptoms_text,
                *symptom_input.user_profile.chronic_conditions,
            )
        )
    )
    return _contains(narrative, _CHEST_RED_FLAGS)


def _head(heads: Sequence[HeadPrediction], name: RiskHead) -> HeadPrediction | None:
    """Return the first row for a risk head."""
    for item in heads:
        if item.head == name:
            return item
    return None


def _top_head(heads: Sequence[HeadPrediction]) -> HeadPrediction:
    """Highest probability, with ``RISK_HEADS`` order breaking ties."""
    return max(heads, key=lambda item: (item.probability, -_head_order(item)))


def _ordered(heads: Sequence[HeadPrediction]) -> list[HeadPrediction]:
    """Stable head order, keeping one row per head."""
    by_name = {item.head: item for item in heads}
    return [by_name[name] for name in RISK_HEADS if name in by_name]


def _head_order(item: HeadPrediction) -> int:
    """Index of a head in the shared taxonomy."""
    return RISK_HEADS.index(item.head)


def _is_uncertain(item: HeadPrediction) -> bool:
    """True when this head's spread exceeds the shared uncertainty limit."""
    return item.uncertainty_std > MC_UNCERTAINTY_STD_MAX


def _because(parts: Sequence[str]) -> str:
    """Join reason clauses into one grammatical phrase."""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


def _contains(text: str, phrases: tuple[str, ...]) -> bool:
    """Match a phrase on word boundaries in already-normalized text."""
    padded = f" {text} "
    return any(f" {_normalize(phrase)} " in padded for phrase in phrases)


def _normalize(text: str) -> str:
    """Lowercase and collapse hyphens, underscores, and whitespace."""
    flattened = text.casefold().replace("-", " ").replace("_", " ")
    return " ".join(flattened.split())


__all__ = ["generate_guidance"]
