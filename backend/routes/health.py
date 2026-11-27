"""Analysis, history, fairness, MLOps, and nearby-hospital routes.

``POST /api/analyze`` follows the same order as the Streamlit visit: save
the profile, score with prior visits, explain, triage, then store the
record. Temporal attention is scored on that same timeline. The response
body stays a ``PredictionRecord``, which has no field for the attention list.
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Sequence
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from agent.engine import generate_guidance
from core.config import RISK_HEADS
from core.schemas import (
    EntityId,
    Gender,
    HeadPrediction,
    PredictionRecord,
    SymptomInput,
)
from ml.explain import explain_prediction
from ml.federated import simulate_federated_round
from ml.inference import predict_health_risks
from ml.temporal import score_temporal_patterns
from ml.train import incremental_update
from storage.history import (
    AgeBucketLabel,
    FairnessDemographicSummary,
    get_fairness_demographics_summary,
    get_prediction_by_id,
    get_user_history,
    list_feedback,
    list_predictions,
    save_prediction,
    upsert_user_profile,
)

_ENTITY_ID = TypeAdapter(EntityId)

router = APIRouter(prefix="/api", tags=["health"])


class FairnessDemographicResponse(BaseModel):
    """One cell of the gender-by-age fairness grid."""

    model_config = ConfigDict(extra="forbid")

    gender: Gender
    age_bucket: AgeBucketLabel
    prediction_count: int = Field(ge=0)
    avg_max_risk: float | None = Field(default=None, ge=0.0, le=1.0)


# --- Analyze -----------------------------------------------------------------


@router.post("/analyze", response_model=PredictionRecord, status_code=201)
def analyze_visit(symptom: SymptomInput) -> PredictionRecord:
    """Score one visit and store the prediction."""
    try:
        return _analyze_visit(symptom)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _analyze_visit(symptom: SymptomInput) -> PredictionRecord:
    """Run predict, explain, triage, and temporal scoring, then save."""
    upsert_user_profile(symptom.user_profile)
    priors = get_user_history(symptom.user_profile.user_id)
    raw_heads, conditions, flags = predict_health_risks(symptom, priors)
    heads = _ordered_heads(raw_heads)
    explainability = explain_prediction(symptom, heads, flags, priors)
    guidance = generate_guidance(symptom, heads, conditions, explainability)
    probabilities = [item.probability for item in heads]
    uncertainties = [item.uncertainty_std for item in heads]
    max_risk = max(probabilities)
    # The current visit is the query. Weights are checked here and are not
    # stored, because PredictionRecord does not carry an attention field.
    weights, pattern_summary = score_temporal_patterns(
        priors,
        symptom,
        current_max_risk=max_risk,
    )
    _require_temporal(weights, pattern_summary)
    record = PredictionRecord(
        record_id=f"rec-{uuid.uuid4().hex[:20]}",
        user_id=symptom.user_profile.user_id,
        timestamp=symptom.timestamp,
        symptoms_text=symptom.symptoms_text,
        severity=symptom.severity,
        head_predictions=heads,
        condition_probabilities=conditions,
        max_risk=max_risk,
        mean_uncertainty=sum(uncertainties) / len(uncertainties),
        explainability=explainability,
        guidance=guidance,
    )
    save_prediction(record)
    return record


def _ordered_heads(heads: Sequence[HeadPrediction]) -> list[HeadPrediction]:
    """Return one prediction per risk head in config order."""
    by_name = {item.head: item for item in heads}
    missing = [name for name in RISK_HEADS if name not in by_name]
    if missing:
        raise ValueError(
            "The model did not return every risk head: " + ", ".join(missing)
        )
    return [by_name[name] for name in RISK_HEADS]


def _require_temporal(weights: list[dict[str, object]], pattern_summary: str) -> None:
    """Reject an attention result that cannot be read as a distribution."""
    if not pattern_summary.strip():
        raise RuntimeError("temporal scoring returned an empty summary")
    for item in weights:
        weight = item.get("weight")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise RuntimeError("temporal attention weight must be a real number")
        if not 0.0 <= float(weight) <= 1.0:
            raise RuntimeError("temporal attention weight must lie in [0, 1]")
    if weights:
        total = sum(float(item["weight"]) for item in weights)
        if abs(total - 1.0) > 1e-6:
            raise RuntimeError("temporal attention weights must sum to 1")


# --- History -----------------------------------------------------------------


@router.get("/history/{user_id}", response_model=list[PredictionRecord])
def read_history(user_id: str) -> list[PredictionRecord]:
    """Return newest stored predictions for one user. Unknown users are empty."""
    return get_user_history(_require_entity_id(user_id, "user_id"))


@router.get("/prediction/{record_id}", response_model=PredictionRecord)
def read_prediction(record_id: str) -> PredictionRecord:
    """Return one stored prediction."""
    identity = _require_entity_id(record_id, "record_id")
    record = get_prediction_by_id(identity)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"No prediction for record_id {identity}",
        )
    return record


def _require_entity_id(value: str, label: str) -> str:
    """Validate a path id with the same rule as the stored entities."""
    try:
        return _ENTITY_ID.validate_python(value)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=f"{label} is not a valid id") from exc


# --- Fairness ----------------------------------------------------------------


@router.get("/fairness", response_model=list[FairnessDemographicResponse])
def read_fairness() -> list[FairnessDemographicResponse]:
    """Return the full gender-by-age grid, including empty cells."""
    rows = get_fairness_demographics_summary()
    return [_fairness_row(row) for row in rows]


class FederatedRoundResponse(BaseModel):
    """Metrics from one in-memory FedAvg round. The checkpoint is not replaced."""

    model_config = ConfigDict(extra="forbid")

    clients_participated: int = Field(ge=1)
    avg_local_loss: float
    weight_delta_norm: float = Field(ge=0.0)
    privacy_preserved: Literal[True]


class RetrainResponse(BaseModel):
    """Summary from a feedback-confirmed head fine-tune."""

    model_config = ConfigDict(extra="forbid")

    updated: bool
    epochs: int = Field(ge=0)
    n_confirmed: int = Field(ge=0)
    n_rejected: int = Field(ge=0)
    n_records: int = Field(ge=0)
    n_feedback: int = Field(ge=0)
    train_loss: float | None = None
    model_path: str


@router.post("/federated-round", response_model=FederatedRoundResponse)
def run_federated_round(
    num_clients: int = Query(default=3, ge=1, le=32),
) -> FederatedRoundResponse:
    """Average synthetic client head deltas without writing the checkpoint."""
    try:
        metrics = simulate_federated_round(num_clients)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return FederatedRoundResponse.model_validate(metrics)


@router.post("/retrain", response_model=RetrainResponse)
def retrain_from_feedback() -> RetrainResponse:
    """Fine-tune task heads on stored visits whose feedback is confirmed."""
    try:
        summary = incremental_update(list_predictions(), list_feedback())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return RetrainResponse.model_validate(summary)


def _fairness_row(row: FairnessDemographicSummary) -> FairnessDemographicResponse:
    """Copy one storage summary into the response model."""
    return FairnessDemographicResponse(
        gender=row.gender,
        age_bucket=row.age_bucket,
        prediction_count=row.prediction_count,
        avg_max_risk=row.avg_max_risk,
    )


# --- Nearby hospitals --------------------------------------------------------

_OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
)
_NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
_LOOKUP_TIMEOUT_S = 10
_LOOKUP_USER_AGENT = "health-companion/1.0 (local clinical demo)"
_EARTH_RADIUS_KM = 6371.0
_MAX_PLACES = 25


class _LookupError(Exception):
    """Overpass or Nominatim could not return a usable facility list."""


class NearbyPlace(BaseModel):
    """One hospital or clinic returned by a map search."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    distance_km: float = Field(ge=0.0)
    type: str = Field(pattern="^(hospital|clinic)$")


class EmergencyContact(BaseModel):
    """A phone number or map link used when both facility searches fail."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    phone: str | None = None
    url: str | None = None


_EMERGENCY_CONTACTS = (
    EmergencyContact(name="Emergency Services", phone="112"),
    EmergencyContact(name="Ambulance", phone="108"),
    EmergencyContact(
        name="Nearest Hospital - Use Google Maps",
        url="https://www.google.com/maps/search/hospitals+near+me",
    ),
)


@router.get(
    "/hospitals",
    response_model=list[NearbyPlace | EmergencyContact],
    response_model_exclude_none=True,
)
def nearby_hospitals(
    lat: float = Query(ge=-90.0, le=90.0),
    lng: float = Query(ge=-180.0, le=180.0),
    radius: int = Query(default=5000, gt=0, le=20_000),
) -> list[NearbyPlace | EmergencyContact]:
    """Return nearby facilities. A failed lookup uses Nominatim, then emergency contacts."""
    try:
        payload = _query_overpass(lat, lng, radius)
        return _places_from_overpass(payload, lat, lng, radius)
    except _LookupError:
        pass
    try:
        return _places_from_nominatim(lat, lng)
    except _LookupError:
        return list(_EMERGENCY_CONTACTS)


def _query_overpass(lat: float, lng: float, radius_m: int) -> dict[str, object]:
    """POST a bounded Overpass query. Each interpreter gets 10 seconds."""
    last_error: _LookupError | None = None
    for endpoint in _OVERPASS_ENDPOINTS:
        try:
            return _post_overpass(endpoint, lat, lng, radius_m)
        except _LookupError as exc:
            last_error = exc
    if last_error is None:
        raise _LookupError("Overpass did not return a facility list.")
    raise last_error


def _post_overpass(endpoint: str, lat: float, lng: float, radius_m: int) -> dict[str, object]:
    """POST one interpreter. The public servers reject the default urllib agent."""
    body = urllib.parse.urlencode({"data": _overpass_query(lat, lng, radius_m)}).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
            "User-Agent": _LOOKUP_USER_AGENT,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=_LOOKUP_TIMEOUT_S) as response:
            raw = response.read()
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        raise _LookupError("Overpass request failed.") from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise _LookupError("Overpass returned an unexpected response.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("elements"), list):
        raise _LookupError("Overpass returned an unexpected response.")
    return payload


def _overpass_query(lat: float, lng: float, radius_m: int) -> str:
    """Build an around-query for hospital and clinic amenities. Coordinates are already bounded."""
    lat_text = f"{lat:.6f}"
    lng_text = f"{lng:.6f}"
    return (
        "[out:json][timeout:10];\n"
        "(\n"
        f'  node["amenity"="hospital"](around:{radius_m},{lat_text},{lng_text});\n'
        f'  way["amenity"="hospital"](around:{radius_m},{lat_text},{lng_text});\n'
        f'  node["amenity"="clinic"](around:{radius_m},{lat_text},{lng_text});\n'
        f'  way["amenity"="clinic"](around:{radius_m},{lat_text},{lng_text});\n'
        ");\n"
        "out center tags;"
    )


def _places_from_overpass(
    payload: dict[str, object],
    origin_lat: float,
    origin_lng: float,
    radius_m: int,
) -> list[NearbyPlace]:
    """Keep named facilities inside the radius and sort them by haversine distance."""
    elements = payload.get("elements")
    if not isinstance(elements, list):
        raise _LookupError("Overpass returned an unexpected response.")
    limit_km = radius_m / 1000 + 0.25
    found: list[NearbyPlace] = []
    seen: set[tuple[str, str, float, float]] = set()
    for element in elements:
        if not isinstance(element, dict):
            continue
        place = _place_from_element(element, origin_lat, origin_lng, limit_km)
        if place is None:
            continue
        key = (place.name.casefold(), place.type, round(place.lat, 4), round(place.lng, 4))
        if key in seen:
            continue
        seen.add(key)
        found.append(place)
    found.sort(key=lambda item: (item.distance_km, item.name))
    return found[:_MAX_PLACES]


def _place_from_element(
    element: dict[str, object],
    origin_lat: float,
    origin_lng: float,
    limit_km: float,
) -> NearbyPlace | None:
    """Read one Overpass element. Ways use their center point."""
    tags = element.get("tags")
    tag_map = tags if isinstance(tags, dict) else {}
    amenity = tag_map.get("amenity")
    if not isinstance(amenity, str) or amenity not in {"hospital", "clinic"}:
        return None
    point = _element_point(element)
    if point is None:
        return None
    lat, lng = point
    distance = _haversine_km(origin_lat, origin_lng, lat, lng)
    if distance > limit_km:
        return None
    raw_name = tag_map.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raw_name = tag_map.get("name:en")
    if isinstance(raw_name, str) and raw_name.strip():
        name = raw_name.strip()
    else:
        name = "Hospital" if amenity == "hospital" else "Clinic"
    return NearbyPlace(
        name=name,
        lat=round(lat, 6),
        lng=round(lng, 6),
        distance_km=round(distance, 2),
        type=amenity,
    )


def _element_point(element: dict[str, object]) -> tuple[float, float] | None:
    """Return a node coordinate, or a way/relation center."""
    lat = _coordinate(element.get("lat"))
    lng = _coordinate(element.get("lon"))
    if lat is not None and lng is not None:
        return lat, lng
    center = element.get("center")
    if not isinstance(center, dict):
        return None
    lat = _coordinate(center.get("lat"))
    lng = _coordinate(center.get("lon"))
    if lat is None or lng is None:
        return None
    return lat, lng


def _places_from_nominatim(origin_lat: float, origin_lng: float) -> list[NearbyPlace]:
    """Search Nominatim when Overpass is at capacity, slow, or unreachable."""
    query = f"hospital near {origin_lat:.6f},{origin_lng:.6f}"
    url = _NOMINATIM_URL + "?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "limit": 10}
    )
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": _LOOKUP_USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=_LOOKUP_TIMEOUT_S) as response:
            raw = response.read()
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        raise _LookupError("Nominatim request failed.") from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise _LookupError("Nominatim returned an unexpected response.") from exc
    if not isinstance(payload, list):
        raise _LookupError("Nominatim returned an unexpected response.")
    found: list[NearbyPlace] = []
    seen: set[tuple[str, float, float]] = set()
    for item in payload:
        if not isinstance(item, dict):
            continue
        place = _place_from_nominatim(item, origin_lat, origin_lng)
        if place is None:
            continue
        key = (place.name.casefold(), round(place.lat, 4), round(place.lng, 4))
        if key in seen:
            continue
        seen.add(key)
        found.append(place)
    found.sort(key=lambda item: (item.distance_km, item.name))
    return found


def _place_from_nominatim(
    item: dict[str, object],
    origin_lat: float,
    origin_lng: float,
) -> NearbyPlace | None:
    """Map one Nominatim hit onto the facility card shape."""
    lat = _coordinate(item.get("lat"))
    lng = _coordinate(item.get("lon"))
    if lat is None or lng is None:
        return None
    raw_name = item.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raw_name = item.get("display_name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    name = raw_name.split(",", 1)[0].strip()
    kind = item.get("type")
    place_type = "clinic" if kind == "clinic" else "hospital"
    return NearbyPlace(
        name=name,
        lat=round(lat, 6),
        lng=round(lng, 6),
        distance_km=round(_haversine_km(origin_lat, origin_lng, lat, lng), 2),
        type=place_type,
    )


def _coordinate(value: object) -> float | None:
    """Accept a JSON number. Booleans are ints in Python and are not coordinates."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in kilometers."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lng = math.radians(lng2 - lng1)
    chord = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lng / 2) ** 2
    )
    return 2 * _EARTH_RADIUS_KM * math.asin(math.sqrt(chord))
