"""Score one visit with Monte Carlo dropout and medication rules.

``load_artifacts`` reads the trained preprocessor and network, and calls
``train_and_save(force=False)`` only when an artifact file is missing.
``predict_health_risks`` returns head predictions, condition probabilities,
and interaction flags for a single ``SymptomInput``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from core.config import (
    CONDITION_LABELS,
    MC_DROPOUT_SAMPLES,
    MC_UNCERTAINTY_STD_MAX,
    MODEL_WEIGHTS_PATH,
    MULTI_LABEL_CONDITIONS,
    PREPROCESSOR_PATH,
    RANDOM_SEED,
    RISK_HEADS,
    RISK_THRESHOLD,
    ConditionId,
)
from core.schemas import HeadPrediction, PredictionRecord, SymptomInput
from ml.features import HealthFeaturePreprocessor, build_input_row
from ml.model import MultiTaskHealthNet
from ml.train import train_and_save

_ADAPTATION_BLEND = 0.15
_BRADYCARDIA_BPM = 60
_HIGH_SYSTOLIC = 140
_HIGH_DIASTOLIC = 90

_NSAIDS: tuple[str, ...] = (
    "ibuprofen",
    "naproxen",
    "diclofenac",
    "aspirin",
    "ketorolac",
    "celecoxib",
    "meloxicam",
    "indomethacin",
    "piroxicam",
    "ketoprofen",
    "nsaid",
    "nsaids",
)
_ANTICOAGULANTS: tuple[str, ...] = (
    "warfarin",
    "apixaban",
    "rivaroxaban",
    "dabigatran",
    "edoxaban",
    "heparin",
    "enoxaparin",
    "anticoagulant",
)
_BETA_BLOCKERS: tuple[str, ...] = (
    "metoprolol",
    "atenolol",
    "propranolol",
    "carvedilol",
    "bisoprolol",
    "labetalol",
    "nebivolol",
    "sotalol",
    "beta blocker",
    "beta blockers",
)
_METFORMIN: tuple[str, ...] = ("metformin", "glucophage")
_GI_SYMPTOMS: tuple[str, ...] = (
    "nausea",
    "nauseated",
    "nauseous",
    "vomiting",
    "vomit",
    "heartburn",
    "stomach pain",
    "abdominal pain",
    "black stool",
    "ulcer",
    "gastritis",
    "dyspepsia",
    "hematemesis",
    "melena",
    "acid reflux",
    "gi bleed",
    "gastrointestinal bleeding",
)
_CHEST_SYMPTOMS: tuple[str, ...] = (
    "chest pain",
    "chest pressure",
    "chest tightness",
    "chest discomfort",
    "crushing chest",
    "angina",
)
_BP_SYMPTOMS: tuple[str, ...] = (
    "hypertension",
    "hypertensive",
    "high blood pressure",
    "elevated blood pressure",
    "high bp",
)
_DIZZINESS: tuple[str, ...] = (
    "dizziness",
    "dizzy",
    "lightheaded",
    "light headed",
    "vertigo",
)
_BRADYCARDIA_TEXT: tuple[str, ...] = (
    "bradycardia",
    "slow heart",
    "slow pulse",
    "low heart rate",
)
_METFORMIN_SYMPTOMS: tuple[str, ...] = (
    "nausea",
    "nauseated",
    "nauseous",
    "vomiting",
    "fatigue",
    "fatigued",
    "tired",
    "tiredness",
    "weakness",
)

_FLAG_NSAID_GI = "NSAID with GI symptoms: higher bleeding and ulcer risk"
_FLAG_NSAID_CHEST = "NSAID with chest symptoms: chest pain should not be treated with an NSAID"
_FLAG_NSAID_BP = "NSAID with high blood pressure: pressure may rise further"
_FLAG_NSAID_ANTICOAGULANT = "NSAID with an anticoagulant: bleeding risk is higher"
_FLAG_BETA_DIZZINESS = "Beta-blocker with dizziness: falls and low perfusion risk"
_FLAG_BETA_RATE = "Beta-blocker with a slow heart rate: rate may fall further"
_FLAG_METFORMIN = "Metformin with nausea or fatigue: review tolerance and hydration"

_Artifacts = tuple[MultiTaskHealthNet, HealthFeaturePreprocessor]
_CACHE: _Artifacts | None = None


# --- Artifact cache ----------------------------------------------------------


def load_artifacts() -> _Artifacts:
    """Return the cached network and preprocessor, training only if needed.

    A missing weights file or preprocessor file triggers
    ``train_and_save(force=False)``. Later calls in this process return the
    same objects.
    """
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    if not MODEL_WEIGHTS_PATH.is_file() or not PREPROCESSOR_PATH.is_file():
        train_and_save(force=False)
    if not MODEL_WEIGHTS_PATH.is_file() or not PREPROCESSOR_PATH.is_file():
        raise RuntimeError("model artifacts are missing after train_and_save")
    preprocessor = HealthFeaturePreprocessor.load(PREPROCESSOR_PATH)
    checkpoint = torch.load(MODEL_WEIGHTS_PATH, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise RuntimeError("model checkpoint must be a dict")
    required = {"state_dict", "input_dim", "val_loss", "temperatures"}
    if not required <= checkpoint.keys():
        missing = sorted(required - checkpoint.keys())
        raise RuntimeError(f"model checkpoint is missing keys: {missing}")
    input_dim = checkpoint["input_dim"]
    if isinstance(input_dim, bool) or not isinstance(input_dim, int):
        raise RuntimeError("checkpoint input_dim must be an int")
    model = MultiTaskHealthNet(input_dim=input_dim)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device="cpu")
    if preprocessor.n_features_ != model.input_dim:
        raise RuntimeError(
            "preprocessor width "
            f"{preprocessor.n_features_} does not match model input_dim {model.input_dim}"
        )
    model.enable_mc_dropout()
    _CACHE = (model, preprocessor)
    return _CACHE


# --- Scoring -----------------------------------------------------------------


def predict_health_risks(
    symptom_input: SymptomInput,
    prior_records: Sequence[PredictionRecord] | PredictionRecord | None = None,
) -> tuple[list[HeadPrediction], dict[ConditionId, float], list[str]]:
    """Score one visit.

    Returns head rows in ``RISK_HEADS`` order, a probability for every
    condition id, and medication-interaction flags. Monte Carlo means use
    ``MC_DROPOUT_SAMPLES`` calibrated passes. When
    ``local_adaptation_enabled`` is true and prior records are present, each
    probability is blended 15% of the way toward that user's historical mean.
    The sample standard deviation is left unchanged.
    """
    model, preprocessor = load_artifacts()
    row = build_input_row(symptom_input, prior_records)
    features = preprocessor.transform(row)
    risk_mean, risk_std, condition_mean = _monte_carlo_means(model, features)
    records = _prior_tuple(prior_records)
    if symptom_input.user_profile.local_adaptation_enabled and records:
        risk_mean = _blend(risk_mean, _historical_heads(records))
        condition_mean = _blend(condition_mean, _historical_conditions(records))
    heads = _head_predictions(risk_mean, risk_std)
    conditions = {
        condition_id: float(value)
        for condition_id, value in zip(
            MULTI_LABEL_CONDITIONS,
            condition_mean,
            strict=True,
        )
    }
    return heads, conditions, _med_interaction_flags(symptom_input)


# --- Monte Carlo dropout -----------------------------------------------------


def _monte_carlo_means(
    model: MultiTaskHealthNet,
    features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mean risk, sample risk std, and mean condition probability.

    The CPU generator is seeded inside a forked RNG so the same visit yields
    the same 50 masks without changing the caller's random state.
    """
    if features.shape != (1, model.input_dim):
        raise RuntimeError(
            f"expected one feature row of width {model.input_dim}, received {features.shape}"
        )
    model.enable_mc_dropout()
    tensor = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
    risk_samples: list[torch.Tensor] = []
    condition_samples: list[torch.Tensor] = []
    # Fork the RNG so these masks are reproducible and the caller's seed stays put.
    with torch.random.fork_rng():
        torch.manual_seed(RANDOM_SEED)
        with torch.no_grad():
            for _ in range(MC_DROPOUT_SAMPLES):
                # predict_proba divides by the fitted temperature, then applies sigmoid.
                risk, condition = model.predict_proba(tensor)
                risk_samples.append(risk.squeeze(0))
                condition_samples.append(condition.squeeze(0))
    risk_stack = torch.stack(risk_samples, dim=0)
    condition_stack = torch.stack(condition_samples, dim=0)
    risk_mean = risk_stack.mean(dim=0).detach().cpu().numpy()
    # Sample standard deviation (N-1). A wide spread means the dropout masks disagree.
    risk_std = risk_stack.std(dim=0, unbiased=True).detach().cpu().numpy()
    condition_mean = condition_stack.mean(dim=0).detach().cpu().numpy()
    return (
        _clip_unit(risk_mean),
        np.maximum(risk_std, 0.0),
        _clip_unit(condition_mean),
    )


def _head_predictions(risk_mean: np.ndarray, risk_std: np.ndarray) -> list[HeadPrediction]:
    """Build one validated head row per risk head."""
    predictions: list[HeadPrediction] = []
    for index, head in enumerate(RISK_HEADS):
        probability = float(risk_mean[index])
        uncertainty = float(risk_std[index])
        predictions.append(
            HeadPrediction(
                head=head,
                label=CONDITION_LABELS[head],
                probability=probability,
                uncertainty_std=uncertainty,
                is_elevated=probability >= RISK_THRESHOLD,
                is_uncertain=uncertainty > MC_UNCERTAINTY_STD_MAX,
            )
        )
    return predictions


# --- Local adaptation --------------------------------------------------------


def _blend(current: np.ndarray, historical: np.ndarray) -> np.ndarray:
    """Move ``current`` a fixed fraction of the way toward ``historical``."""
    blended = (1.0 - _ADAPTATION_BLEND) * current + _ADAPTATION_BLEND * historical
    return _clip_unit(blended)


def _clip_unit(values: np.ndarray) -> np.ndarray:
    """Keep probabilities inside the closed unit interval."""
    return np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)


def _prior_tuple(
    prior_records: Sequence[PredictionRecord] | PredictionRecord | None,
) -> tuple[PredictionRecord, ...]:
    """Normalize omitted, single, or multiple prior predictions."""
    if prior_records is None:
        return ()
    if isinstance(prior_records, PredictionRecord):
        return (prior_records,)
    return tuple(prior_records)


def _historical_heads(records: tuple[PredictionRecord, ...]) -> np.ndarray:
    """Mean head probability across prior records, in ``RISK_HEADS`` order."""
    rows = [
        [item.probability for item in record.head_predictions]
        for record in records
    ]
    return np.asarray(rows, dtype=np.float64).mean(axis=0)


def _historical_conditions(records: tuple[PredictionRecord, ...]) -> np.ndarray:
    """Mean condition probability across prior records, in label order."""
    rows = [
        [record.condition_probabilities[condition_id] for condition_id in MULTI_LABEL_CONDITIONS]
        for record in records
    ]
    return np.asarray(rows, dtype=np.float64).mean(axis=0)


# --- Medication flags --------------------------------------------------------


def _med_interaction_flags(symptom_input: SymptomInput) -> list[str]:
    """Return deterministic medication cautions for this visit.

    Rules cover NSAIDs with GI, chest, or high-blood-pressure context,
    an NSAID paired with an anticoagulant, beta-blockers with dizziness
    or a slow heart rate, and metformin with nausea or fatigue.
    """
    medications = _normalize(" ".join(symptom_input.user_profile.medications))
    narrative = _normalize(
        " ".join(
            (
                symptom_input.symptoms_text,
                *symptom_input.user_profile.chronic_conditions,
            )
        )
    )
    flags: list[str] = []
    if _contains(medications, _NSAIDS):
        if _contains(narrative, _GI_SYMPTOMS):
            flags.append(_FLAG_NSAID_GI)
        if _contains(narrative, _CHEST_SYMPTOMS):
            flags.append(_FLAG_NSAID_CHEST)
        if _has_high_blood_pressure(symptom_input, narrative):
            flags.append(_FLAG_NSAID_BP)
        if _contains(medications, _ANTICOAGULANTS):
            flags.append(_FLAG_NSAID_ANTICOAGULANT)
    if _contains(medications, _BETA_BLOCKERS):
        if _contains(narrative, _DIZZINESS):
            flags.append(_FLAG_BETA_DIZZINESS)
        if _has_bradycardia(symptom_input, narrative):
            flags.append(_FLAG_BETA_RATE)
    if _contains(medications, _METFORMIN) and _contains(narrative, _METFORMIN_SYMPTOMS):
        flags.append(_FLAG_METFORMIN)
    return flags


def _has_high_blood_pressure(symptom_input: SymptomInput, narrative: str) -> bool:
    """True when the narrative or the measured pressures are hypertensive."""
    if _contains(narrative, _BP_SYMPTOMS):
        return True
    systolic = symptom_input.labs.systolic_bp
    diastolic = symptom_input.labs.diastolic_bp
    return (systolic is not None and systolic >= _HIGH_SYSTOLIC) or (
        diastolic is not None and diastolic >= _HIGH_DIASTOLIC
    )


def _has_bradycardia(symptom_input: SymptomInput, narrative: str) -> bool:
    """True when the narrative or the measured heart rate is slow."""
    if _contains(narrative, _BRADYCARDIA_TEXT):
        return True
    heart_rate = symptom_input.labs.heart_rate_bpm
    return heart_rate is not None and heart_rate < _BRADYCARDIA_BPM


def _contains(text: str, phrases: tuple[str, ...]) -> bool:
    """Match a phrase on word boundaries in already-normalized text."""
    padded = f" {text} "
    return any(f" {_normalize(phrase)} " in padded for phrase in phrases)


def _normalize(text: str) -> str:
    """Lowercase and collapse hyphens, underscores, and whitespace."""
    flattened = text.casefold().replace("-", " ").replace("_", " ")
    return " ".join(flattened.split())


__all__ = ["load_artifacts", "predict_health_risks"]
