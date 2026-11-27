"""Pydantic v2 request and response bodies for the future FastAPI API.

The models check shape and cross-field consistency. They do not score
risk, build explanations, or write storage. ``model_dump(mode="json")``
emits only JSON-native values.
"""

import math
from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationInfo,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from .config import (
    CONDITION_LABELS,
    MC_UNCERTAINTY_STD_MAX,
    MULTI_LABEL_CONDITIONS,
    NUM_RISK_HEADS,
    RISK_HEADS,
    RISK_THRESHOLD,
    ConditionId,
    RiskHead,
)

Gender = Literal["female", "male", "other", "unknown"]
"""Closed gender values accepted on a profile."""

TriageLevel = Literal["Self-Care", "Consult Doctor", "Emergency"]
"""Closed triage levels returned by agent guidance."""

ContributionDirection = Literal["increases_risk", "decreases_risk"]
"""Sign of a feature's effect on risk, stored beside the signed impact."""

_AGGREGATE_ABS_TOL: float = 1e-6


# --- JSON-friendly validators ------------------------------------------------


def _as_finite_float(value: object) -> float:
    """Accept an int or float and reject bools, strings, and non-finite values.

    JSON integers such as ``0`` and ``1`` are valid probabilities. ``bool``
    is excluded because it is a subclass of ``int``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("must be a real number")
    if not math.isfinite(value):
        raise ValueError("must be finite")
    return float(value)


def _as_rating(value: object) -> int:
    """Accept only the integers 1 and -1.

    ``bool`` would otherwise match ``Literal[-1, 1]`` because ``True == 1``.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 1):
        raise ValueError("rating must be the integer 1 or -1")
    return value


def _as_aware_datetime(value: object) -> datetime:
    """Accept a timezone-aware datetime or an ISO-8601 string with an offset."""
    parsed: datetime
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        if value != value.strip():
            raise ValueError("timestamp must not have surrounding whitespace")
        text = f"{value[:-1]}+00:00" if value.endswith(("Z", "z")) else value
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError("timestamp must be an ISO-8601 datetime") from exc
    else:
        raise ValueError("timestamp must be a datetime or an ISO-8601 string")
    if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
        raise ValueError("timestamp must include a timezone offset")
    return parsed


def _accept_text(value: str, *, multiline: bool) -> str:
    """Reject blank, padded, and control-character text without rewriting it."""
    if value != value.strip() or value == "":
        raise ValueError("must be non-empty and must not have surrounding whitespace")
    for char in value:
        if multiline and char in "\n\t":
            continue
        if ord(char) < 32 or ord(char) == 127:
            raise ValueError("must not contain control characters")
    return value


def _accept_single_line(value: str) -> str:
    """Reject whitespace padding and any control character, including newlines."""
    return _accept_text(value, multiline=False)


def _accept_multiline(value: str) -> str:
    """Reject whitespace padding. Newlines and tabs inside the text are kept."""
    return _accept_text(value, multiline=True)


def _reject_duplicate_text(values: list[str], info: ValidationInfo) -> list[str]:
    """Reject case-insensitive duplicate entries and preserve order."""
    seen: set[str] = set()
    for item in values:
        key = item.casefold()
        if key in seen:
            raise ValueError(f"duplicate {info.field_name}: {item}")
        seen.add(key)
    return values


EntityId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$",
        description="Stable id. Letters, digits, and . _ : - only, up to 64 characters.",
    ),
]
AgeYears = Annotated[
    int,
    Field(ge=0, le=120, description="Age in whole years."),
]
SeverityScore = Annotated[
    int,
    Field(ge=1, le=10, description="Symptom severity from 1 (mild) through 10 (worst)."),
]
DurationDays = Annotated[
    int,
    Field(
        ge=0,
        le=120 * 365,
        description="Whole days since symptom onset, capped at 120 years.",
    ),
]
Timestamp = Annotated[
    datetime,
    BeforeValidator(_as_aware_datetime),
    WithJsonSchema(
        {
            "type": "string",
            "format": "date-time",
            "description": "Timezone-aware ISO-8601 instant.",
            "examples": ["2026-11-27T03:45:00Z"],
        }
    ),
]
Probability = Annotated[
    float,
    BeforeValidator(_as_finite_float),
    Field(
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Probability in the closed interval from 0 to 1.",
    ),
]
NonNegativeFloat = Annotated[
    float,
    BeforeValidator(_as_finite_float),
    Field(ge=0.0, allow_inf_nan=False, description="Finite value of zero or greater."),
]
SignedImpact = Annotated[
    float,
    BeforeValidator(_as_finite_float),
    Field(
        allow_inf_nan=False,
        description="Signed explainer impact. Positive values increase risk.",
    ),
]
FeedbackRating = Annotated[
    Literal[-1, 1],
    BeforeValidator(_as_rating),
    Field(description="1 agrees with the record. -1 disagrees."),
]
TokenText = Annotated[
    str,
    Field(min_length=1, max_length=80),
    AfterValidator(_accept_single_line),
]
FlagText = Annotated[
    str,
    Field(min_length=1, max_length=120),
    AfterValidator(_accept_single_line),
]
SymptomsText = Annotated[
    str,
    Field(min_length=1, max_length=4000),
    AfterValidator(_accept_multiline),
]
FeatureName = Annotated[
    str,
    Field(min_length=1, max_length=64),
    AfterValidator(_accept_single_line),
]
ShortNarrative = Annotated[
    str,
    Field(min_length=1, max_length=500),
    AfterValidator(_accept_multiline),
]
LongNarrative = Annotated[
    str,
    Field(min_length=1, max_length=2000),
    AfterValidator(_accept_multiline),
]
DisclaimerText = Annotated[
    str,
    Field(min_length=20, max_length=1000),
    AfterValidator(_accept_multiline),
]
QuestionText = Annotated[
    str,
    Field(min_length=1, max_length=300),
    AfterValidator(_accept_multiline),
]
GlucoseMgDl = Annotated[
    float,
    BeforeValidator(_as_finite_float),
    Field(ge=0.0, le=1500.0, allow_inf_nan=False),
]
Percent = Annotated[
    float,
    BeforeValidator(_as_finite_float),
    Field(ge=0.0, le=100.0, allow_inf_nan=False),
]
CrpMgL = Annotated[
    float,
    BeforeValidator(_as_finite_float),
    Field(ge=0.0, le=500.0, allow_inf_nan=False),
]


# --- Shared contract ---------------------------------------------------------


class APIModel(BaseModel):
    """Shared FastAPI contract settings.

    Strict mode rejects coerced scalars. Unknown fields are rejected.
    Instances are frozen. Defaults are validated.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )


# --- Visit request -----------------------------------------------------------


class UserProfile(APIModel):
    """Patient context supplied with an assessment request."""

    user_id: EntityId
    age: AgeYears
    gender: Gender
    chronic_conditions: list[TokenText] = Field(
        default_factory=list,
        max_length=32,
        description="Patient-reported conditions. Free text, outside the model label set.",
    )
    medications: list[TokenText] = Field(
        default_factory=list,
        max_length=32,
        description="Patient-reported medications, one entry per item.",
    )
    local_adaptation_enabled: bool = Field(
        description="Explicit consent for on-device personalization."
    )

    @field_validator("chronic_conditions", "medications")
    @classmethod
    def _unique_entries(cls, values: list[str], info: ValidationInfo) -> list[str]:
        """Reject case-insensitive duplicates in profile lists."""
        return _reject_duplicate_text(values, info)


class LabValues(APIModel):
    """Optional point-of-care measurements. Omitted keys mean not measured."""

    glucose_mg_dl: GlucoseMgDl | None = Field(
        default=None,
        description="Plasma or capillary glucose in mg/dL.",
    )
    systolic_bp: Annotated[int, Field(ge=40, le=300)] | None = Field(
        default=None,
        description="Systolic blood pressure in mmHg.",
    )
    diastolic_bp: Annotated[int, Field(ge=20, le=200)] | None = Field(
        default=None,
        description="Diastolic blood pressure in mmHg.",
    )
    heart_rate_bpm: Annotated[int, Field(ge=20, le=300)] | None = Field(
        default=None,
        description="Heart rate in beats per minute.",
    )
    spo2_pct: Percent | None = Field(
        default=None,
        description="Oxygen saturation in percent.",
    )
    crp_mg_l: CrpMgL | None = Field(
        default=None,
        description="C-reactive protein in mg/L.",
    )

    @model_validator(mode="after")
    def _systolic_exceeds_diastolic(self) -> Self:
        """When both pressures are present, systolic must be strictly greater."""
        if (
            self.systolic_bp is not None
            and self.diastolic_bp is not None
            and self.systolic_bp <= self.diastolic_bp
        ):
            raise ValueError(
                "systolic_bp must be greater than diastolic_bp "
                f"({self.systolic_bp} <= {self.diastolic_bp})"
            )
        return self


class SymptomInput(APIModel):
    """One assessment request: profile, narrative, course, and labs."""

    user_profile: UserProfile
    symptoms_text: SymptomsText = Field(description="Free-text symptom narrative.")
    severity: SeverityScore
    duration_days: DurationDays
    labs: LabValues = Field(
        default_factory=LabValues,
        description="Measured labs. An empty object means none were measured.",
    )
    timestamp: Timestamp


# --- Model outputs -----------------------------------------------------------


class HeadPrediction(APIModel):
    """Monte Carlo result for one risk head.

    ``is_elevated`` is true when ``probability`` is at least ``RISK_THRESHOLD``.
    ``is_uncertain`` is true when ``uncertainty_std`` is greater than
    ``MC_UNCERTAINTY_STD_MAX``.
    """

    head: RiskHead
    label: Annotated[
        str,
        Field(
            min_length=1,
            max_length=40,
            description="Display name from CONDITION_LABELS for this head.",
        ),
        AfterValidator(_accept_single_line),
    ]
    probability: Probability
    uncertainty_std: NonNegativeFloat = Field(
        description="Standard deviation of the head probability across MC samples."
    )
    is_elevated: bool
    is_uncertain: bool

    @model_validator(mode="after")
    def _flags_match_taxonomy(self) -> Self:
        """Bind the display label and flags to the shared config thresholds."""
        expected_label = CONDITION_LABELS[self.head]
        if self.label != expected_label:
            raise ValueError(
                f"label must be {expected_label!r} for head {self.head!r}"
            )
        if self.is_elevated is not (self.probability >= RISK_THRESHOLD):
            raise ValueError("is_elevated must agree with RISK_THRESHOLD")
        if self.is_uncertain is not (self.uncertainty_std > MC_UNCERTAINTY_STD_MAX):
            raise ValueError("is_uncertain must agree with MC_UNCERTAINTY_STD_MAX")
        return self


# --- Explanation -------------------------------------------------------------


class FeatureContribution(APIModel):
    """One explainer row. ``impact`` is signed and ``direction`` must match it."""

    feature: FeatureName
    impact: SignedImpact
    direction: ContributionDirection

    @model_validator(mode="after")
    def _direction_matches_sign(self) -> Self:
        """Reject a zero impact and a direction that disagrees with the sign."""
        if self.impact == 0.0:
            raise ValueError("impact must be non-zero")
        increases = self.direction == "increases_risk"
        if increases is not (self.impact > 0.0):
            raise ValueError("direction must match the sign of impact")
        return self


class ExplainabilityResult(APIModel):
    """Explanation payload attached to a stored prediction."""

    top_contributions: list[FeatureContribution] = Field(
        min_length=1,
        max_length=8,
        description="Feature rows sorted by descending absolute impact.",
    )
    counterfactual_text: LongNarrative = Field(
        description="Plain-language change that would lower the leading risk."
    )
    med_interaction_flags: list[FlagText] = Field(
        default_factory=list,
        max_length=16,
        description="Medication-interaction warnings. Empty when none apply.",
    )
    anomaly_detected: bool
    anomaly_reason: ShortNarrative | None = Field(
        default=None,
        description="Required when anomaly_detected is true, otherwise null.",
    )
    forecast_7d: list[Probability] = Field(
        min_length=7,
        max_length=7,
        description="Risk probability for each of the next 7 days. Index 0 is day 1.",
    )

    @field_validator("med_interaction_flags")
    @classmethod
    def _unique_flags(cls, values: list[str], info: ValidationInfo) -> list[str]:
        """Reject case-insensitive duplicate interaction flags."""
        return _reject_duplicate_text(values, info)

    @model_validator(mode="after")
    def _contributions_are_ranked(self) -> Self:
        """Require unique features and descending absolute impact."""
        seen: set[str] = set()
        previous: float | None = None
        for item in self.top_contributions:
            if item.feature in seen:
                raise ValueError(f"duplicate feature: {item.feature}")
            seen.add(item.feature)
            magnitude = abs(item.impact)
            if previous is not None and magnitude > previous + _AGGREGATE_ABS_TOL:
                raise ValueError(
                    "top_contributions must be sorted by descending absolute impact"
                )
            previous = magnitude
        return self

    @model_validator(mode="after")
    def _anomaly_reason_matches_flag(self) -> Self:
        """Require a reason exactly when an anomaly is flagged."""
        if self.anomaly_detected and self.anomaly_reason is None:
            raise ValueError("anomaly_reason is required when anomaly_detected is true")
        if not self.anomaly_detected and self.anomaly_reason is not None:
            raise ValueError("anomaly_reason must be null when anomaly_detected is false")
        return self


# --- Guidance and feedback ---------------------------------------------------


class AgentGuidance(APIModel):
    """Triage guidance returned with a prediction. This is not a diagnosis."""

    triage_level: TriageLevel
    confidence_note: ShortNarrative = Field(
        description="Why this triage level was selected."
    )
    clarifying_question: QuestionText | None = Field(
        default=None,
        description="One follow-up question. Null when no question is needed.",
    )
    recommended_tests: list[FlagText] = Field(
        default_factory=list,
        max_length=16,
        description="Suggested confirmatory tests. Empty when none are suggested.",
    )
    care_pathway: ShortNarrative = Field(
        description="Next-step care pathway for this triage level."
    )
    disclaimer: DisclaimerText = Field(
        description="Required decision-support disclaimer. At least 20 characters."
    )

    @field_validator("recommended_tests")
    @classmethod
    def _unique_tests(cls, values: list[str], info: ValidationInfo) -> list[str]:
        """Reject case-insensitive duplicate test names."""
        return _reject_duplicate_text(values, info)


# --- Stored prediction -------------------------------------------------------


class PredictionRecord(APIModel):
    """Stored assessment. Head rows follow ``RISK_HEADS`` and cover every head."""

    record_id: EntityId
    user_id: EntityId
    timestamp: Timestamp
    symptoms_text: SymptomsText
    severity: SeverityScore
    head_predictions: list[HeadPrediction] = Field(
        min_length=NUM_RISK_HEADS,
        max_length=NUM_RISK_HEADS,
        description="One Monte Carlo result per risk head, in RISK_HEADS order.",
    )
    condition_probabilities: dict[ConditionId, Probability] = Field(
        description="Probability for every id in MULTI_LABEL_CONDITIONS."
    )
    max_risk: Probability = Field(
        description="Maximum probability among head_predictions."
    )
    mean_uncertainty: NonNegativeFloat = Field(
        description="Arithmetic mean of head uncertainty_std values."
    )
    explainability: ExplainabilityResult
    guidance: AgentGuidance

    @model_validator(mode="after")
    def _heads_follow_taxonomy(self) -> Self:
        """Require one row per risk head, in config order."""
        observed = tuple(item.head for item in self.head_predictions)
        if observed != RISK_HEADS:
            raise ValueError(
                "head_predictions must follow RISK_HEADS order "
                f"{RISK_HEADS}; received {observed}"
            )
        return self

    @model_validator(mode="after")
    def _conditions_are_complete(self) -> Self:
        """Require a probability for every multi-label condition and no extras."""
        expected = set(MULTI_LABEL_CONDITIONS)
        actual = set(self.condition_probabilities)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                "condition_probabilities keys must match MULTI_LABEL_CONDITIONS; "
                f"missing={missing}, extra={extra}"
            )
        return self

    @model_validator(mode="after")
    def _aggregates_match_heads(self) -> Self:
        """Require max_risk and mean_uncertainty to match the head rows."""
        probabilities = [item.probability for item in self.head_predictions]
        uncertainties = [item.uncertainty_std for item in self.head_predictions]
        expected_max = max(probabilities)
        expected_mean = sum(uncertainties) / len(uncertainties)
        if not math.isclose(
            self.max_risk,
            expected_max,
            rel_tol=0.0,
            abs_tol=_AGGREGATE_ABS_TOL,
        ):
            raise ValueError(
                "max_risk must equal the maximum head probability "
                f"({expected_max:.6f})"
            )
        if not math.isclose(
            self.mean_uncertainty,
            expected_mean,
            rel_tol=0.0,
            abs_tol=_AGGREGATE_ABS_TOL,
        ):
            raise ValueError(
                "mean_uncertainty must equal the mean head uncertainty_std "
                f"({expected_mean:.6f})"
            )
        return self


class FeedbackCreate(APIModel):
    """Feedback submitted against a stored prediction record."""

    record_id: EntityId
    rating: FeedbackRating
    comment: LongNarrative | None = Field(
        default=None,
        description="Optional free-text comment.",
    )


__all__ = [
    "AgentGuidance",
    "ContributionDirection",
    "ExplainabilityResult",
    "FeatureContribution",
    "FeedbackCreate",
    "Gender",
    "HeadPrediction",
    "LabValues",
    "PredictionRecord",
    "SymptomInput",
    "TriageLevel",
    "UserProfile",
]
