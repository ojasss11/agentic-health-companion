"""Explain one scored visit with grouped feature ablation.

The explainer runs the cached network in eval mode and zeros every active
TF-IDF term and clinical group in one batched forward. Impacts are the
change in the top reported risk head. The result also copies medication
flags, flags a risk spike or simultaneous elevation, and projects a
seven-day trend from recent history plus the current maximum risk.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch

from core.config import CONDITION_LABELS, RISK_HEADS, RiskHead
from core.schemas import (
    ExplainabilityResult,
    FeatureContribution,
    HeadPrediction,
    PredictionRecord,
    SymptomInput,
)
from ml.features import HealthFeaturePreprocessor, HealthFeatureRow, build_input_row
from ml.inference import load_artifacts
from ml.model import MultiTaskHealthNet

_MAX_CONTRIBUTIONS = 6
_ACTIVE_EPSILON = 1e-8
_IMPACT_FLOOR = 1e-6
_SPIKE_MARGIN = 0.25
_FORECAST_DAYS = 7
_SECONDS_PER_DAY = 86400.0

_LAB_GROUPS: tuple[tuple[str, str, str, int], ...] = (
    ("glucose_mg_dl", "glucose_mg_dl_imputed_scaled", "glucose_mg_dl_is_present", 0),
    ("systolic_bp", "systolic_bp_imputed_scaled", "systolic_bp_is_present", 1),
    ("diastolic_bp", "diastolic_bp_imputed_scaled", "diastolic_bp_is_present", 2),
    ("heart_rate_bpm", "heart_rate_bpm_imputed_scaled", "heart_rate_bpm_is_present", 3),
    ("spo2_pct", "spo2_pct_imputed_scaled", "spo2_pct_is_present", 4),
    ("crp_mg_l", "crp_mg_l_imputed_scaled", "crp_mg_l_is_present", 5),
)
_LAB_READABLE: dict[str, str] = {
    "glucose_mg_dl": "the measured glucose",
    "systolic_bp": "the measured systolic blood pressure",
    "diastolic_bp": "the measured diastolic blood pressure",
    "heart_rate_bpm": "the measured heart rate",
    "spo2_pct": "the measured oxygen saturation",
    "crp_mg_l": "the measured C-reactive protein",
}
_ALWAYS_ON: tuple[str, ...] = (
    "age_scaled",
    "severity_scaled",
    "duration_log1p_scaled",
)
_HISTORY_COLUMNS: tuple[str, ...] = (
    "history_cardio",
    "history_metabolic",
    "history_respiratory",
)


@dataclass(frozen=True, slots=True)
class _GroupEffect:
    """Ablation of one feature group on the top risk head."""

    feature: str
    impact: float
    perturbed: float
    kind: str


def explain_prediction(
    symptom_input: SymptomInput,
    head_predictions: Sequence[HeadPrediction],
    med_interaction_flags: Sequence[str] | None = None,
    prior_records: Sequence[PredictionRecord] | PredictionRecord | None = None,
) -> ExplainabilityResult:
    """Build a validated explanation for one scored visit.

    ``head_predictions`` selects the top risk head and supplies the reported
    probabilities used for the anomaly check and the seven-day forecast.
    Feature impacts come from a separate deterministic forward, not from the
    Monte Carlo means. The shared model is put back into Monte Carlo dropout
    mode before returning.
    """
    heads = _validate_heads(head_predictions)
    records = _prior_tuple(prior_records)
    flags = list(med_interaction_flags or [])
    top = _top_head(heads)
    maximum = max(item.probability for item in heads)
    model, preprocessor = load_artifacts()
    try:
        effects, baseline = _perturb(model, preprocessor, symptom_input, records, top.head)
    finally:
        # Attribution uses eval mode. Put dropout back so the next score stays stochastic.
        model.enable_mc_dropout()
    contributions = _contributions(effects)
    detected, reason = _anomaly(heads, records, maximum)
    return ExplainabilityResult(
        top_contributions=contributions,
        counterfactual_text=_counterfactual(effects, baseline, top),
        med_interaction_flags=flags,
        anomaly_detected=detected,
        anomaly_reason=reason,
        forecast_7d=_forecast(maximum, symptom_input.timestamp, records),
    )


def _validate_heads(head_predictions: Sequence[HeadPrediction]) -> tuple[HeadPrediction, ...]:
    """Require a non-empty sequence of head rows."""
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


def _prior_tuple(
    prior_records: Sequence[PredictionRecord] | PredictionRecord | None,
) -> tuple[PredictionRecord, ...]:
    """Normalize omitted, single, or multiple prior predictions."""
    if prior_records is None:
        return ()
    if isinstance(prior_records, PredictionRecord):
        return (prior_records,)
    if isinstance(prior_records, (str, bytes)) or not isinstance(prior_records, Sequence):
        raise TypeError("prior_records must be PredictionRecord values or None")
    records: list[PredictionRecord] = []
    for record in prior_records:
        if not isinstance(record, PredictionRecord):
            raise TypeError(f"expected PredictionRecord, received {type(record).__name__}")
        records.append(record)
    return tuple(records)


def _top_head(heads: Sequence[HeadPrediction]) -> HeadPrediction:
    """Pick the highest probability, breaking ties toward ``RISK_HEADS`` order."""
    order = {name: index for index, name in enumerate(RISK_HEADS)}
    return max(heads, key=lambda item: (item.probability, -order[item.head]))


# --- Perturbation attribution ------------------------------------------------


def _perturb(
    model: MultiTaskHealthNet,
    preprocessor: HealthFeaturePreprocessor,
    symptom_input: SymptomInput,
    records: tuple[PredictionRecord, ...],
    head: RiskHead,
) -> tuple[list[_GroupEffect], float]:
    """Compare the eval-mode baseline with every active group zeroed at once."""
    row = build_input_row(symptom_input, records if records else None)
    matrix = preprocessor.transform(row)
    names = preprocessor.get_feature_names()
    if matrix.shape != (1, len(names)):
        raise RuntimeError(
            f"feature matrix shape {matrix.shape} does not match {len(names)} names"
        )
    groups = _active_groups(row, matrix[0], names)
    baseline_row = np.ascontiguousarray(matrix, dtype=np.float32)
    if groups:
        batch = np.repeat(baseline_row, 1 + len(groups), axis=0)
        for index, group in enumerate(groups, start=1):
            batch[index, list(group.columns)] = 0.0
    else:
        batch = baseline_row
    # Dropout off: every row in the batch must share one deterministic baseline.
    model.eval()
    with torch.no_grad():
        risk, _condition = model.predict_proba(torch.from_numpy(np.ascontiguousarray(batch)))
    head_index = RISK_HEADS.index(head)
    probabilities = risk[:, head_index].detach().cpu().numpy()
    baseline = float(probabilities[0])
    effects: list[_GroupEffect] = []
    for index, group in enumerate(groups):
        perturbed = float(probabilities[index + 1])
        # Positive impact means zeroing the group lowered risk, so the group was pushing risk up.
        impact = baseline - perturbed
        if impact == 0.0 or abs(impact) < _IMPACT_FLOOR:
            continue
        effects.append(
            _GroupEffect(
                feature=group.feature,
                impact=float(impact),
                perturbed=perturbed,
                kind=group.kind,
            )
        )
    if not effects:
        effects.append(_GroupEffect("severity_scaled", _IMPACT_FLOOR, baseline, "clinical"))
    return effects, baseline


@dataclass(frozen=True, slots=True)
class _FeatureGroup:
    """Columns zeroed together, plus the name stored on a contribution."""

    feature: str
    kind: str
    columns: tuple[int, ...]


def _active_groups(
    row: HealthFeatureRow,
    vector: np.ndarray,
    names: tuple[str, ...],
) -> list[_FeatureGroup]:
    """List TF-IDF terms and clinical groups that carry a signal for this visit."""
    lookup = {name: index for index, name in enumerate(names)}
    if "severity_scaled" not in lookup:
        raise RuntimeError("preprocessor feature names do not include clinical columns")
    groups: list[_FeatureGroup] = []
    used: set[str] = set()

    def add(feature: str, kind: str, columns: list[int]) -> None:
        if not columns:
            return
        name = _unique_name(feature, used)
        groups.append(_FeatureGroup(name, kind, tuple(columns)))

    for index, name in enumerate(names):
        if not name.startswith("symptom_tfidf__") or name.startswith("symptom_tfidf__pad_"):
            continue
        if abs(float(vector[index])) <= _ACTIVE_EPSILON:
            continue
        add(name, "symptom", [index])
    for name in _ALWAYS_ON:
        add(name, "clinical", [lookup[name]])
    gender_column = f"gender_{row.gender}"
    if gender_column in lookup:
        add(gender_column, "clinical", [lookup[gender_column]])
    if row.chronic_conditions:
        add("chronic_condition_count", "clinical", [lookup["chronic_condition_count"]])
    for name in _HISTORY_COLUMNS:
        column = lookup[name]
        if float(vector[column]) > 0.5:
            add(name, "clinical", [column])
    if row.medication_count > 0.0:
        add("medication_count", "clinical", [lookup["medication_count"]])
    if row.prior_count > 0.0 or row.prior_avg_risk > 0.0:
        columns = [
            lookup[name]
            for name in ("prior_count_scaled", "prior_avg_risk_scaled")
            if name in lookup
        ]
        add("prior_history", "clinical", columns)
    for stem, value_name, present_name, present_index in _LAB_GROUPS:
        if float(row.lab_present[present_index]) != 1.0:
            continue
        add(stem, "lab", [lookup[value_name], lookup[present_name]])
    return groups


def _unique_name(feature: str, used: set[str]) -> str:
    """Fit a feature id into the 64-character schema limit without collisions."""
    compact = " ".join(feature.split())
    base = (compact[:64].rstrip() or "feature")
    candidate = base
    number = 2
    while candidate in used:
        suffix = f"_{number}"
        candidate = f"{base[: 64 - len(suffix)]}{suffix}"
        number += 1
    used.add(candidate)
    return candidate


def _contributions(effects: Sequence[_GroupEffect]) -> list[FeatureContribution]:
    """Keep up to six non-zero impacts, largest absolute value first."""
    ranked = sorted(effects, key=lambda item: (-abs(item.impact), item.feature))
    contributions: list[FeatureContribution] = []
    for item in ranked[:_MAX_CONTRIBUTIONS]:
        contributions.append(
            FeatureContribution(
                feature=item.feature,
                impact=float(item.impact),
                direction="increases_risk" if item.impact > 0.0 else "decreases_risk",
            )
        )
    return contributions


# --- Counterfactuals ---------------------------------------------------------


def _counterfactual(
    effects: Sequence[_GroupEffect],
    baseline: float,
    top: HeadPrediction,
) -> str:
    """Describe removing the strongest symptom or lab driver of the top head."""
    label = top.label or CONDITION_LABELS[top.head]
    driver = _symptom_or_lab_driver(effects)
    baseline_text = _percent(baseline)
    if driver is None:
        return (
            f"No symptom or lab input is pushing the modeled {label} risk up "
            f"from {baseline_text}."
        )
    readable = _readable_driver(driver)
    perturbed_text = _percent(driver.perturbed)
    if driver.impact > 0.0:
        return (
            f"Removing {readable} would lower the modeled {label} risk "
            f"from {baseline_text} to about {perturbed_text}."
        )
    return (
        f"Removing {readable} would not lower the modeled {label} risk. "
        f"That input currently moves the probability from {baseline_text} "
        f"toward {perturbed_text}."
    )


def _symptom_or_lab_driver(effects: Sequence[_GroupEffect]) -> _GroupEffect | None:
    """Prefer the symptom or lab whose removal lowers risk the most."""
    increasing = [
        item for item in effects if item.kind in {"symptom", "lab"} and item.impact > 0.0
    ]
    if increasing:
        return max(increasing, key=lambda item: (item.impact, item.feature))
    present = [item for item in effects if item.kind in {"symptom", "lab"}]
    if not present:
        return None
    return max(present, key=lambda item: (abs(item.impact), item.feature))


def _readable_driver(effect: _GroupEffect) -> str:
    """Turn a feature id into a short phrase for the counterfactual."""
    if effect.kind == "lab":
        return _LAB_READABLE.get(effect.feature, effect.feature.replace("_", " "))
    if effect.feature.startswith("symptom_tfidf__"):
        term = effect.feature.removeprefix("symptom_tfidf__")
        return f'the symptom term "{term}"'
    return effect.feature.replace("_", " ")


def _percent(probability: float) -> str:
    """Format a probability as a percentage inside the unit interval."""
    clipped = min(1.0, max(0.0, probability))
    return f"{clipped:.1%}"


# --- Anomaly and seven-day forecast ------------------------------------------


def _anomaly(
    heads: Sequence[HeadPrediction],
    records: tuple[PredictionRecord, ...],
    maximum: float,
) -> tuple[bool, str | None]:
    """Flag a jump of at least 0.25 over the prior mean, or two elevated heads."""
    reasons: list[str] = []
    if records:
        prior_mean = sum(record.max_risk for record in records) / len(records)
        gap = maximum - prior_mean
        if gap >= _SPIKE_MARGIN:
            reasons.append(
                f"Maximum risk {maximum:.2f} is {gap:.2f} above the prior mean of {prior_mean:.2f}."
            )
    elevated = [item for item in heads if item.is_elevated]
    ordered = sorted(elevated, key=lambda item: RISK_HEADS.index(item.head))
    unique: list[HeadPrediction] = []
    seen: set[str] = set()
    for item in ordered:
        if item.head in seen:
            continue
        seen.add(item.head)
        unique.append(item)
    if len(unique) >= 2:
        labels = _join_labels([item.label for item in unique])
        reasons.append(
            f"{len(unique)} risk heads are elevated at the same time: {labels}."
        )
    if not reasons:
        return False, None
    return True, " ".join(reasons)


def _join_labels(labels: Sequence[str]) -> str:
    """Join head labels for an anomaly sentence."""
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return ", ".join(labels[:-1]) + f", and {labels[-1]}"


def _forecast(
    maximum: float,
    current_time: datetime,
    records: tuple[PredictionRecord, ...],
) -> list[float]:
    """Project seven daily risks from the least-squares slope, anchored at now."""
    slope = _daily_slope(maximum, current_time, records)
    return [
        _clamp_unit(maximum + slope * day)
        for day in range(1, _FORECAST_DAYS + 1)
    ]


def _daily_slope(
    maximum: float,
    current_time: datetime,
    records: tuple[PredictionRecord, ...],
) -> float:
    """Return risk change per day. The visit being explained is time zero."""
    if not records:
        return 0.0
    times = [
        (record.timestamp - current_time).total_seconds() / _SECONDS_PER_DAY
        for record in records
    ]
    values = [float(record.max_risk) for record in records]
    # The visit being explained is time zero, even when priors are newer on the clock.
    times.append(0.0)
    values.append(maximum)
    return _least_squares_slope(times, values)


def _least_squares_slope(times: Sequence[float], values: Sequence[float]) -> float:
    """Ordinary least-squares slope. Equal timestamps yield a flat trend."""
    clock = np.asarray(times, dtype=np.float64)
    target = np.asarray(values, dtype=np.float64)
    centered = clock - clock.mean()
    denominator = float(np.dot(centered, centered))
    if denominator <= 1e-12 or not math.isfinite(denominator):
        return 0.0
    slope = float(np.dot(centered, target - target.mean()) / denominator)
    if not math.isfinite(slope):
        return 0.0
    return slope


def _clamp_unit(value: float) -> float:
    """Return a Python float inside the closed unit interval."""
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


__all__ = ["explain_prediction"]
