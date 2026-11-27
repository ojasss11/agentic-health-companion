"""Temporal attention and trend notes over one user's visit history.

The current visit is the query. Each prior visit is a key. Scores use
recency plus risk and severity similarity, and a softmax turns them into
attention weights that are positive and sum to 1. No network is loaded.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from core.config import CONDITION_LABELS, RISK_HEADS, RISK_THRESHOLD, RiskHead
from core.schemas import PredictionRecord, SymptomInput

_SECONDS_PER_DAY = 86400.0
# A visit 14 days earlier keeps about exp(-1) of a same-day recency score.
_RECENCY_SCALE_DAYS = 14.0
_SEVERITY_SPAN = 9.0
_TREND_MARGIN = 0.10


# --- Public scoring ----------------------------------------------------------


def score_temporal_patterns(
    prior_records: Sequence[PredictionRecord] | PredictionRecord | None,
    current_visit: SymptomInput | PredictionRecord,
    current_max_risk: float | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Weight past visits and describe worsening or recurrent risk.

    ``current_max_risk`` supplies the query risk when ``current_visit`` is a
    ``SymptomInput``. A ``PredictionRecord`` uses its own ``max_risk``.
    Priors for another user are rejected. The current record, if it also
    appears in ``prior_records``, is not used as a key.
    """
    current = _current_context(current_visit, current_max_risk)
    priors = [
        record
        for record in _coerce_priors(prior_records)
        if record.record_id != current.record_id
    ]
    for record in priors:
        if record.user_id != current.user_id:
            raise ValueError(
                "prior record "
                f"{record.record_id} belongs to user {record.user_id}, "
                f"not {current.user_id}"
            )
    ordered = tuple(sorted(priors, key=lambda record: (record.timestamp, record.record_id)))
    weights = _attention_weights(ordered, current)
    summary = _pattern_summary(ordered, current, weights)
    return weights, summary


class _CurrentVisit:
    """Query values used by attention and the trend summary."""

    __slots__ = (
        "user_id",
        "record_id",
        "timestamp",
        "severity",
        "max_risk",
        "heads",
    )

    def __init__(
        self,
        *,
        user_id: str,
        record_id: str | None,
        timestamp: datetime,
        severity: int,
        max_risk: float | None,
        heads: tuple[float, ...] | None,
    ) -> None:
        self.user_id = user_id
        self.record_id = record_id
        self.timestamp = timestamp
        self.severity = severity
        self.max_risk = max_risk
        self.heads = heads


def _current_context(
    current_visit: SymptomInput | PredictionRecord,
    current_max_risk: float | None,
) -> _CurrentVisit:
    """Read the query visit and, when needed, the caller-supplied risk."""
    if isinstance(current_visit, PredictionRecord):
        return _CurrentVisit(
            user_id=current_visit.user_id,
            record_id=current_visit.record_id,
            timestamp=current_visit.timestamp,
            severity=current_visit.severity,
            max_risk=current_visit.max_risk,
            heads=_head_vector(current_visit),
        )
    if isinstance(current_visit, SymptomInput):
        return _CurrentVisit(
            user_id=current_visit.user_profile.user_id,
            record_id=None,
            timestamp=current_visit.timestamp,
            severity=current_visit.severity,
            max_risk=_optional_risk(current_max_risk),
            heads=None,
        )
    raise TypeError(
        "current_visit must be a SymptomInput or PredictionRecord, "
        f"received {type(current_visit).__name__}"
    )


def _optional_risk(value: float | None) -> float | None:
    """Accept a probability and reject bools and non-finite numbers."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("current_max_risk must be a finite probability")
    if not math.isfinite(value) or not 0.0 <= float(value) <= 1.0:
        raise ValueError("current_max_risk must be a finite probability")
    return float(value)


def _coerce_priors(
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
            raise TypeError(
                f"expected PredictionRecord, received {type(record).__name__}"
            )
        records.append(record)
    return tuple(records)


def _head_vector(record: PredictionRecord) -> tuple[float, ...]:
    """Return head probabilities in ``RISK_HEADS`` order."""
    return tuple(item.probability for item in record.head_predictions)


# --- Softmax attention -------------------------------------------------------


def _attention_weights(
    priors: Sequence[PredictionRecord],
    current: _CurrentVisit,
) -> list[dict[str, Any]]:
    """Softmax over recency plus similarity for each prior visit.

    The current visit is the query and does not receive a weight. A negative
    lag is clipped to zero so a future-dated prior cannot outrank today.
    """
    if not priors:
        return []
    scored: list[tuple[PredictionRecord, float, float, float]] = []
    for record in priors:
        # Recency decays with a 14-day scale. Similarity is 1 when the visit
        # matches the query and 0 at opposite ends of severity or risk.
        lag_days = max(0.0, _lag_days(current.timestamp, record.timestamp))
        recency = math.exp(-lag_days / _RECENCY_SCALE_DAYS)
        similarity = _similarity(current, record)
        scored.append((record, recency, similarity, recency + similarity))
    weights = _softmax([score for _, _, _, score in scored])
    rows: list[dict[str, Any]] = []
    for (record, recency, similarity, score), weight in zip(scored, weights, strict=True):
        rows.append(
            {
                "record_id": record.record_id,
                "timestamp": record.timestamp.isoformat(),
                "weight": weight,
                "recency": recency,
                "similarity": similarity,
                "score": score,
                "severity": record.severity,
                "max_risk": record.max_risk,
            }
        )
    return rows


def _lag_days(current: datetime, prior: datetime) -> float:
    """Days from the prior visit to the current visit, using absolute time."""
    return (current.timestamp() - prior.timestamp()) / _SECONDS_PER_DAY


def _similarity(current: _CurrentVisit, record: PredictionRecord) -> float:
    """Average the similarity terms the query can support.

    Severity is always available. Risk is included only when the query has
    a maximum risk, so an unscored symptom narrative is not given a fake one.
    """
    severity_gap = abs(current.severity - record.severity) / _SEVERITY_SPAN
    terms = [1.0 - severity_gap]
    if current.max_risk is not None:
        terms.append(1.0 - abs(current.max_risk - record.max_risk))
    return sum(terms) / len(terms)


def _softmax(scores: Sequence[float]) -> list[float]:
    """Stable softmax. The returned weights are positive and sum to 1."""
    peak = max(scores)
    shifted = [math.exp(score - peak) for score in scores]
    total = sum(shifted)
    if total <= 0.0 or not math.isfinite(total):
        share = 1.0 / len(scores)
        return [share for _ in scores]
    return [value / total for value in shifted]


# --- Worsening and recurrence ------------------------------------------------


def _pattern_summary(
    priors: Sequence[PredictionRecord],
    current: _CurrentVisit,
    weights: Sequence[dict[str, Any]],
) -> str:
    """Describe attention, the risk slope, and a recurrent head if one exists."""
    if not priors:
        return (
            "No prior visits. Temporal attention is not applied, and there is "
            "no timeline on which to judge a worsening or recurrent trend."
        )
    timeline = _risk_timeline(priors, current)
    sentences = [_attention_sentence(weights)]
    if len(timeline) < 2:
        sentences.append(
            "The timeline is too short to call a worsening or recurrent trend."
        )
        return " ".join(sentences)
    sentences.append(_trend_sentence(timeline, current.max_risk is not None))
    sentences.append(_recurrence_sentence(_head_timeline(priors, current)))
    return " ".join(sentences)


def _attention_sentence(weights: Sequence[dict[str, Any]]) -> str:
    """Name the prior visit that receives the most attention."""
    count = len(weights)
    if count == 1:
        only = weights[0]
        return (
            f"Attention sits on the only prior visit {only['record_id']} "
            f"(weight {only['weight']:.2f})."
        )
    uniform = 1.0 / count
    top = max(range(count), key=lambda index: (weights[index]["weight"], index))
    chosen = weights[top]
    if chosen["weight"] <= uniform + 1e-6:
        return f"Attention is spread evenly across {count} prior visits."
    return (
        f"Attention over {count} prior visits puts the most weight on "
        f"{chosen['record_id']} ({chosen['weight']:.2f}), from recency and "
        "risk/severity similarity."
    )


def _risk_timeline(
    priors: Sequence[PredictionRecord],
    current: _CurrentVisit,
) -> list[tuple[datetime, float]]:
    """Maximum risk in time order, including the query when its risk is known."""
    points = [(record.timestamp, record.max_risk) for record in priors]
    if current.max_risk is not None:
        points.append((current.timestamp, current.max_risk))
    points.sort(key=lambda item: item[0])
    return points


def _trend_sentence(
    timeline: Sequence[tuple[datetime, float]],
    includes_current: bool,
) -> str:
    """Call worsening only when the level rose and the slope agrees.

    The slope is ordinary least squares of maximum risk against days.
    A change smaller than 0.10 stays a stable pattern.
    """
    first_risk = timeline[0][1]
    last_risk = timeline[-1][1]
    slope = _daily_slope(timeline)
    delta = last_risk - first_risk
    scope = f"{len(timeline)} visits"
    if includes_current:
        scope = f"{scope}, including the current visit"
    if delta >= _TREND_MARGIN and slope >= 0.0:
        return (
            f"Worsening trend: maximum risk rose from {first_risk:.2f} to "
            f"{last_risk:.2f} across {scope}."
        )
    if delta <= -_TREND_MARGIN and slope <= 0.0:
        return (
            f"Improving trend: maximum risk fell from {first_risk:.2f} to "
            f"{last_risk:.2f} across {scope}."
        )
    low = min(risk for _, risk in timeline)
    high = max(risk for _, risk in timeline)
    return (
        "No worsening trend: maximum risk stayed between "
        f"{low:.2f} and {high:.2f} across {scope}."
    )


def _daily_slope(timeline: Sequence[tuple[datetime, float]]) -> float:
    """OLS slope of maximum risk per day. A zero time span returns 0."""
    origin = timeline[0][0].timestamp()
    days = [(stamp.timestamp() - origin) / _SECONDS_PER_DAY for stamp, _ in timeline]
    values = [risk for _, risk in timeline]
    mean_day = sum(days) / len(days)
    mean_risk = sum(values) / len(values)
    numerator = 0.0
    denominator = 0.0
    for day, risk in zip(days, values, strict=True):
        centered_day = day - mean_day
        numerator += centered_day * (risk - mean_risk)
        denominator += centered_day * centered_day
    if denominator <= 1e-12:
        return 0.0
    return numerator / denominator


def _head_timeline(
    priors: Sequence[PredictionRecord],
    current: _CurrentVisit,
) -> list[tuple[float, ...]]:
    """Head-probability rows in time order."""
    points: list[tuple[datetime, tuple[float, ...]]] = [
        (record.timestamp, _head_vector(record)) for record in priors
    ]
    if current.heads is not None:
        points.append((current.timestamp, current.heads))
    points.sort(key=lambda item: item[0])
    return [heads for _, heads in points]


def _recurrence_sentence(timeline: Sequence[tuple[float, ...]]) -> str:
    """A head is recurrent when it is elevated, then quiet, then elevated again.

    Elevated means probability at or above ``RISK_THRESHOLD`` (0.50), the
    same rule as the stored ``is_elevated`` flag. A head that stays above
    that line is persistent, not recurrent.
    """
    if len(timeline) < 2:
        return "No recurrent pattern."
    recurrent = _pattern_heads(timeline, gap_required=True)
    if recurrent:
        label = _join_labels(recurrent)
        noun = "pattern" if len(recurrent) == 1 else "patterns"
        return (
            f"Recurrent {label} {noun}: above {RISK_THRESHOLD:.2f}, then "
            "below it, then above it again."
        )
    persistent = _pattern_heads(timeline, gap_required=False)
    if persistent:
        label = _join_labels(persistent)
        return (
            f"No recurrent pattern. {label} stays elevated across visits "
            "without a gap."
        )
    return "No recurrent pattern."


def _pattern_heads(
    timeline: Sequence[tuple[float, ...]],
    *,
    gap_required: bool,
) -> list[RiskHead]:
    """Heads elevated at least twice, optionally with a quiet visit between."""
    found: list[RiskHead] = []
    for index, head in enumerate(RISK_HEADS):
        flags = [row[index] >= RISK_THRESHOLD for row in timeline]
        if sum(flags) < 2:
            continue
        if gap_required and not _has_gap(flags):
            continue
        if not gap_required and _has_gap(flags):
            continue
        found.append(head)
    return found


def _has_gap(flags: Sequence[bool]) -> bool:
    """True when a quiet visit sits between two elevated visits."""
    seen_elevated = False
    seen_quiet_after = False
    for flag in flags:
        if flag and seen_quiet_after:
            return True
        if flag:
            seen_elevated = True
            seen_quiet_after = False
        elif seen_elevated:
            seen_quiet_after = True
    return False


def _join_labels(heads: Sequence[RiskHead]) -> str:
    """Display names in risk-head order, joined for a sentence."""
    labels = [CONDITION_LABELS[head] for head in heads]
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return ", ".join(labels[:-1]) + f", and {labels[-1]}"


__all__ = ["score_temporal_patterns"]
