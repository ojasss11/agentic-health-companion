"""Train the multi-task health network on deterministic synthetic visits.

The generator builds about 2,000 ``SymptomInput`` rows with history stats,
covering low-risk, cardio, metabolic, respiratory, general, and ambiguous
presentations. The preprocessor is fit on the training split only. Task
loss is ``BCEWithLogitsLoss``. Temperature buffers are fit afterwards on
the validation logits and stored in the checkpoint.

``incremental_update`` runs a 3-epoch head fine-tune on visits whose
feedback agrees with the stored prediction, then replaces the checkpoint
only after the new file reloads.
"""

from __future__ import annotations

import math
import os
import random
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.random import Generator
from torch import nn

from core.config import (
    MODEL_WEIGHTS_PATH,
    MULTI_LABEL_CONDITIONS,
    PREPROCESSOR_PATH,
    RANDOM_SEED,
    RISK_HEADS,
)
from core.schemas import FeedbackCreate, PredictionRecord, SymptomInput
from ml.features import (
    HealthFeaturePreprocessor,
    HealthFeatureRow,
    build_input_row,
    feature_width,
)
from ml.model import MultiTaskHealthNet

_N_SAMPLES = 2000
_EPOCHS = 25
_BATCH_SIZE = 128
_LEARNING_RATE = 1e-3
_WEIGHT_DECAY = 1e-4
_TRAIN_FRACTION = 0.8
_INCREMENTAL_EPOCHS = 3
_INCREMENTAL_LR = 1e-4
_INCREMENTAL_GRAD_CLIP = 1.0
_OMITTED_LAB_COUNT = 6
_TEMPERATURE_MIN = 0.05
_TEMPERATURE_MAX = 5.0
_CONDITION_IDS = tuple(MULTI_LABEL_CONDITIONS)
_RISK_INDEX = {name: index for index, name in enumerate(RISK_HEADS)}
_CONDITION_INDEX = {name: index for index, name in enumerate(_CONDITION_IDS)}

_TEXTS: dict[str, tuple[str, ...]] = {
    "low_risk": (
        "mild headache after a long workday",
        "muscle soreness following a short walk",
        "brief lightheadedness when standing up too fast",
        "occasional tiredness with a normal appetite",
    ),
    "arrhythmia_ischemia": (
        "crushing chest pain radiating to the left arm with sweating",
        "palpitations and an irregular heartbeat during mild exertion",
        "pressure in the chest at rest with shortness during walking",
    ),
    "hypertensive_crisis": (
        "sudden severe headache with visual changes and chest pressure",
        "pounding headache nausea and a racing pulse at rest",
        "severe head pain with confusion and chest tightness",
    ),
    "glycemic_dysregulation": (
        "increased thirst frequent urination and blurred vision",
        "shakiness sweating and hunger after missing a meal",
        "fatigue after meals with rising home glucose readings",
    ),
    "atherogenic_dyslipidemia": (
        "known high cholesterol with exertional fatigue and weight gain",
        "lipid clinic follow up for triglycerides and low activity tolerance",
        "abdominal weight gain and a history of abnormal cholesterol",
    ),
    "bronchospasm_asthma": (
        "wheezing chest tightness and a nighttime cough",
        "acute wheeze after allergen exposure with tight breathing",
        "recurrent wheeze and chest tightness on climbing stairs",
    ),
    "acute_respiratory_infection": (
        "fever productive cough and shortness of breath for three days",
        "sore throat fever and a worsening wet cough",
        "chills purulent cough and difficulty taking a deep breath",
    ),
    "systemic_inflammation": (
        "fever body aches and marked fatigue for several days",
        "diffuse pain with chills and feeling severely unwell",
        "persistent fever night sweats and whole body aching",
    ),
    "fluid_electrolyte_imbalance": (
        "dizziness dry mouth and very poor fluid intake",
        "lightheaded on standing with muscle cramps and thirst",
        "reduced urination dry tongue and weakness after poor intake",
    ),
}


# --- Train and save ----------------------------------------------------------


def train_and_save(force: bool = False) -> dict[str, Any]:
    """Fit the preprocessor and network, then write both artifacts.

    When ``force`` is false and both artifact files already exist, the saved
    checkpoint is returned and training is skipped.
    """
    if not force:
        existing = _load_checkpoint()
        if existing is not None:
            return _result_from_checkpoint(existing, reused=True)
    _seed_everything(RANDOM_SEED)
    rows, risk_labels, condition_labels = _synthetic_dataset(_N_SAMPLES)
    train_rows, val_rows, risk_train, risk_val, condition_train, condition_val = _split(
        rows,
        risk_labels,
        condition_labels,
    )
    preprocessor = HealthFeaturePreprocessor()
    x_train = preprocessor.fit_transform(train_rows)
    x_val = preprocessor.transform(val_rows)
    if x_train.shape[1] != feature_width() or x_val.shape[1] != x_train.shape[1]:
        raise RuntimeError("preprocessor width does not match the feature contract")
    input_dim = int(x_train.shape[1])
    torch.manual_seed(RANDOM_SEED)
    model = MultiTaskHealthNet(input_dim=input_dim).to(device=torch.device("cpu"))
    train_x = torch.from_numpy(np.ascontiguousarray(x_train))
    val_x = torch.from_numpy(np.ascontiguousarray(x_val))
    train_risk = torch.from_numpy(risk_train)
    val_risk = torch.from_numpy(risk_val)
    train_condition = torch.from_numpy(condition_train)
    val_condition = torch.from_numpy(condition_val)
    risk_criterion = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(train_risk))
    condition_criterion = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(train_condition))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=_LEARNING_RATE,
        weight_decay=_WEIGHT_DECAY,
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(RANDOM_SEED)
    best_val = math.inf
    best_epoch = 0
    best_train = math.inf
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    for epoch in range(1, _EPOCHS + 1):
        _train_epoch(
            model,
            optimizer,
            train_x,
            train_risk,
            train_condition,
            risk_criterion,
            condition_criterion,
            generator,
        )
        train_loss = _evaluate(
            model, train_x, train_risk, train_condition, risk_criterion, condition_criterion
        )
        val_loss = _evaluate(
            model, val_x, val_risk, val_condition, risk_criterion, condition_criterion
        )
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_train = train_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    unweighted_val_nll = _nll(model, val_x, val_risk, val_condition)
    calibrated_val_nll = _fit_temperatures(model, val_x, val_risk, val_condition)
    checkpoint = _checkpoint(
        model,
        input_dim=input_dim,
        val_loss=best_val,
        metrics={
            "train_loss": best_train,
            "best_epoch": best_epoch,
            "epochs": _EPOCHS,
            "n_train": int(train_x.shape[0]),
            "n_val": int(val_x.shape[0]),
            "n_samples": _N_SAMPLES,
            "unweighted_val_nll": unweighted_val_nll,
            "calibrated_val_nll": calibrated_val_nll,
            "positive_rate_risk": _positive_rates(train_risk),
            "positive_rate_condition": _positive_rates(train_condition),
            "risk_heads": list(RISK_HEADS),
            "condition_ids": list(_CONDITION_IDS),
            "learning_rate": _LEARNING_RATE,
            "batch_size": _BATCH_SIZE,
        },
    )
    preprocessor.save(PREPROCESSOR_PATH)
    MODEL_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, MODEL_WEIGHTS_PATH)
    return _result_from_checkpoint(checkpoint, reused=False)


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch before synthetic sampling and weight init."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --- Synthetic visits --------------------------------------------------------


def _synthetic_dataset(
    n_samples: int,
) -> tuple[list[HealthFeatureRow], np.ndarray, np.ndarray]:
    """Return aligned rows, risk labels, and condition labels.

    Cohort counts are fixed. Sampling inside a cohort uses ``RANDOM_SEED``.
    """
    if n_samples != _N_SAMPLES:
        raise ValueError(f"this trainer generates exactly {_N_SAMPLES} rows")
    rng = np.random.default_rng(RANDOM_SEED)
    kinds = np.array(
        ["low_risk"] * 500
        + ["cardio"] * 350
        + ["metabolic"] * 350
        + ["respiratory"] * 350
        + ["general"] * 250
        + ["ambiguous"] * 200
    )
    kinds = kinds[rng.permutation(kinds.shape[0])]
    rows: list[HealthFeatureRow] = []
    risk = np.zeros((n_samples, len(RISK_HEADS)), dtype=np.float32)
    condition = np.zeros((n_samples, len(_CONDITION_IDS)), dtype=np.float32)
    for index, kind in enumerate(kinds.tolist()):
        row, risk_row, condition_row = _sample_visit(rng, index, str(kind))
        rows.append(row)
        risk[index] = risk_row
        condition[index] = condition_row
    return rows, risk, condition


def _sample_visit(
    rng: Generator,
    index: int,
    kind: str,
) -> tuple[HealthFeatureRow, np.ndarray, np.ndarray]:
    """Sample one clinically coherent visit and its multi-task targets."""
    pattern = _pattern_for(rng, kind)
    age = int(rng.integers(25, 81))
    gender = str(rng.choice(["female", "male", "other", "unknown"]))
    severity = int(rng.integers(*_SEVERITY[pattern]))
    duration_days = int(rng.integers(*_DURATION[pattern]))
    labs = _sample_labs(rng, pattern)
    symptom = SymptomInput.model_validate(
        {
            "user_profile": {
                "user_id": f"syn-{index:04d}",
                "age": age,
                "gender": gender,
                "chronic_conditions": list(_CONDITIONS[pattern]),
                "medications": list(_MEDICATIONS[pattern]),
                "local_adaptation_enabled": False,
            },
            "symptoms_text": _symptom_text(rng, pattern),
            "severity": severity,
            "duration_days": duration_days,
            "labs": labs,
            "timestamp": datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index),
        }
    )
    prior_count, prior_avg_risk = _history_stats(rng, pattern)
    base = build_input_row(symptom)
    row = HealthFeatureRow(
        symptoms_text=base.symptoms_text,
        age=base.age,
        gender=base.gender,
        chronic_conditions=base.chronic_conditions,
        medication_count=base.medication_count,
        severity=base.severity,
        duration_days=base.duration_days,
        prior_count=prior_count,
        prior_avg_risk=prior_avg_risk,
        lab_values=base.lab_values,
        lab_present=base.lab_present,
    )
    risk = np.zeros(len(RISK_HEADS), dtype=np.float32)
    condition = np.zeros(len(_CONDITION_IDS), dtype=np.float32)
    flip = 0.35 if pattern == "ambiguous" else 0.04
    for head_name in _HEADS_FOR[pattern]:
        risk[_RISK_INDEX[head_name]] = 1.0
    for condition_id in _CONDITIONS_FOR[pattern]:
        condition[_CONDITION_INDEX[condition_id]] = 1.0
    if pattern == "ambiguous":
        risk = (rng.random(len(RISK_HEADS)) < 0.4).astype(np.float32)
        condition = (rng.random(len(_CONDITION_IDS)) < 0.25).astype(np.float32)
    risk = _flip_labels(rng, risk, flip if pattern != "ambiguous" else 0.0)
    condition = _flip_labels(rng, condition, flip if pattern != "ambiguous" else 0.0)
    return row, risk, condition


def _pattern_for(rng: Generator, kind: str) -> str:
    """Pick a concrete presentation inside a cohort."""
    if kind == "low_risk":
        return "low_risk"
    if kind == "cardio":
        return "hypertensive_crisis" if rng.random() < 0.5 else "arrhythmia_ischemia"
    if kind == "metabolic":
        return "atherogenic_dyslipidemia" if rng.random() < 0.5 else "glycemic_dysregulation"
    if kind == "respiratory":
        return (
            "acute_respiratory_infection" if rng.random() < 0.5 else "bronchospasm_asthma"
        )
    if kind == "general":
        return "fluid_electrolyte_imbalance" if rng.random() < 0.5 else "systemic_inflammation"
    return "ambiguous"


_SEVERITY: dict[str, tuple[int, int]] = {
    "low_risk": (1, 4),
    "ambiguous": (3, 8),
}
_DURATION: dict[str, tuple[int, int]] = {
    "low_risk": (0, 5),
    "ambiguous": (0, 15),
}
for _name in (
    "arrhythmia_ischemia",
    "hypertensive_crisis",
    "glycemic_dysregulation",
    "atherogenic_dyslipidemia",
    "bronchospasm_asthma",
    "acute_respiratory_infection",
    "systemic_inflammation",
    "fluid_electrolyte_imbalance",
):
    _SEVERITY[_name] = (5, 10)
    _DURATION[_name] = (1, 21)

_CONDITIONS: dict[str, tuple[str, ...]] = {
    "low_risk": (),
    "arrhythmia_ischemia": ("atrial fibrillation",),
    "hypertensive_crisis": ("hypertension",),
    "glycemic_dysregulation": ("type 2 diabetes",),
    "atherogenic_dyslipidemia": ("hyperlipidemia",),
    "bronchospasm_asthma": ("asthma",),
    "acute_respiratory_infection": ("copd",),
    "systemic_inflammation": (),
    "fluid_electrolyte_imbalance": (),
    "ambiguous": (),
}
_MEDICATIONS: dict[str, tuple[str, ...]] = {
    "low_risk": (),
    "arrhythmia_ischemia": ("metoprolol",),
    "hypertensive_crisis": ("amlodipine", "aspirin"),
    "glycemic_dysregulation": ("metformin",),
    "atherogenic_dyslipidemia": ("atorvastatin",),
    "bronchospasm_asthma": ("albuterol",),
    "acute_respiratory_infection": ("azithromycin",),
    "systemic_inflammation": ("acetaminophen",),
    "fluid_electrolyte_imbalance": (),
    "ambiguous": ("acetaminophen",),
}
_HEADS_FOR: dict[str, tuple[str, ...]] = {
    "low_risk": (),
    "arrhythmia_ischemia": ("cardio",),
    "hypertensive_crisis": ("cardio",),
    "glycemic_dysregulation": ("metabolic",),
    "atherogenic_dyslipidemia": ("metabolic",),
    "bronchospasm_asthma": ("respiratory",),
    "acute_respiratory_infection": ("respiratory",),
    "systemic_inflammation": ("general",),
    "fluid_electrolyte_imbalance": ("general",),
    "ambiguous": (),
}
_CONDITIONS_FOR: dict[str, tuple[str, ...]] = {
    "low_risk": (),
    "arrhythmia_ischemia": ("arrhythmia_ischemia",),
    "hypertensive_crisis": ("hypertensive_crisis",),
    "glycemic_dysregulation": ("glycemic_dysregulation",),
    "atherogenic_dyslipidemia": ("atherogenic_dyslipidemia",),
    "bronchospasm_asthma": ("bronchospasm_asthma",),
    "acute_respiratory_infection": ("acute_respiratory_infection",),
    "systemic_inflammation": ("systemic_inflammation",),
    "fluid_electrolyte_imbalance": ("fluid_electrolyte_imbalance",),
    "ambiguous": (),
}


def _symptom_text(rng: Generator, pattern: str) -> str:
    """Choose a template, mixing two cohorts when the visit is ambiguous."""
    if pattern != "ambiguous":
        return str(rng.choice(_TEXTS[pattern]))
    left = str(rng.choice(_TEXTS["low_risk"]))
    disease_key = str(
        rng.choice(
            [
                "arrhythmia_ischemia",
                "glycemic_dysregulation",
                "bronchospasm_asthma",
                "systemic_inflammation",
            ]
        )
    )
    right = str(rng.choice(_TEXTS[disease_key]))
    return f"{left} and {right}"


def _sample_labs(rng: Generator, pattern: str) -> dict[str, float | int | None]:
    """Draw a lab panel and randomly omit non-defining measurements."""
    if pattern == "low_risk":
        systolic, diastolic = _blood_pressure(rng, 105, 128, 65, 82)
        values: dict[str, float | int | None] = {
            "glucose_mg_dl": round(float(rng.uniform(78, 112)), 1),
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "heart_rate_bpm": int(rng.integers(58, 86)),
            "spo2_pct": round(float(rng.uniform(97, 99.5)), 1),
            "crp_mg_l": round(float(rng.uniform(0.2, 2.5)), 2),
        }
        keep = 0.65
    elif pattern == "hypertensive_crisis":
        systolic, diastolic = _blood_pressure(rng, 180, 220, 105, 130)
        values = {
            "glucose_mg_dl": round(float(rng.uniform(85, 140)), 1),
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "heart_rate_bpm": int(rng.integers(88, 125)),
            "spo2_pct": round(float(rng.uniform(96, 99)), 1),
            "crp_mg_l": round(float(rng.uniform(0.4, 8)), 2),
        }
        keep = 0.9
    elif pattern == "arrhythmia_ischemia":
        systolic, diastolic = _blood_pressure(rng, 130, 165, 78, 98)
        values = {
            "glucose_mg_dl": round(float(rng.uniform(85, 150)), 1),
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "heart_rate_bpm": int(rng.integers(95, 140)),
            "spo2_pct": round(float(rng.uniform(95, 99)), 1),
            "crp_mg_l": round(float(rng.uniform(0.5, 10)), 2),
        }
        keep = 0.85
    elif pattern == "glycemic_dysregulation":
        systolic, diastolic = _blood_pressure(rng, 120, 155, 72, 94)
        values = {
            "glucose_mg_dl": round(float(rng.uniform(190, 360)), 1),
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "heart_rate_bpm": int(rng.integers(75, 110)),
            "spo2_pct": round(float(rng.uniform(96, 99)), 1),
            "crp_mg_l": round(float(rng.uniform(0.5, 8)), 2),
        }
        keep = 0.9
    elif pattern == "atherogenic_dyslipidemia":
        systolic, diastolic = _blood_pressure(rng, 128, 160, 76, 96)
        values = {
            "glucose_mg_dl": round(float(rng.uniform(110, 180)), 1),
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "heart_rate_bpm": int(rng.integers(70, 100)),
            "spo2_pct": round(float(rng.uniform(96, 99)), 1),
            "crp_mg_l": round(float(rng.uniform(1, 12)), 2),
        }
        keep = 0.8
    elif pattern == "bronchospasm_asthma":
        systolic, diastolic = _blood_pressure(rng, 110, 140, 68, 88)
        values = {
            "glucose_mg_dl": round(float(rng.uniform(80, 130)), 1),
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "heart_rate_bpm": int(rng.integers(90, 125)),
            "spo2_pct": round(float(rng.uniform(90, 95)), 1),
            "crp_mg_l": round(float(rng.uniform(0.4, 8)), 2),
        }
        keep = 0.9
    elif pattern == "acute_respiratory_infection":
        systolic, diastolic = _blood_pressure(rng, 105, 145, 64, 90)
        values = {
            "glucose_mg_dl": round(float(rng.uniform(90, 160)), 1),
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "heart_rate_bpm": int(rng.integers(96, 130)),
            "spo2_pct": round(float(rng.uniform(88, 94)), 1),
            "crp_mg_l": round(float(rng.uniform(25, 90)), 1),
        }
        keep = 0.9
    elif pattern == "systemic_inflammation":
        systolic, diastolic = _blood_pressure(rng, 100, 140, 60, 86)
        values = {
            "glucose_mg_dl": round(float(rng.uniform(90, 160)), 1),
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "heart_rate_bpm": int(rng.integers(95, 125)),
            "spo2_pct": round(float(rng.uniform(94, 98)), 1),
            "crp_mg_l": round(float(rng.uniform(40, 140)), 1),
        }
        keep = 0.9
    elif pattern == "fluid_electrolyte_imbalance":
        systolic, diastolic = _blood_pressure(rng, 86, 108, 54, 70)
        values = {
            "glucose_mg_dl": round(float(rng.uniform(80, 140)), 1),
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "heart_rate_bpm": int(rng.integers(100, 130)),
            "spo2_pct": round(float(rng.uniform(96, 99)), 1),
            "crp_mg_l": round(float(rng.uniform(0.3, 4)), 2),
        }
        keep = 0.85
    else:
        systolic, diastolic = _blood_pressure(rng, 100, 170, 60, 100)
        values = {
            "glucose_mg_dl": round(float(rng.uniform(70, 240)), 1),
            "systolic_bp": systolic,
            "diastolic_bp": diastolic,
            "heart_rate_bpm": int(rng.integers(55, 130)),
            "spo2_pct": round(float(rng.uniform(90, 99)), 1),
            "crp_mg_l": round(float(rng.uniform(0.4, 50)), 2),
        }
        keep = 0.7
    signal_fields = _SIGNAL_LABS.get(pattern, ())
    observed: dict[str, float | int | None] = {}
    for field_name, measured in values.items():
        probability = 0.95 if field_name in signal_fields else keep
        if rng.random() <= probability:
            observed[field_name] = measured
        else:
            observed[field_name] = None
    return observed


_SIGNAL_LABS: dict[str, tuple[str, ...]] = {
    "hypertensive_crisis": ("systolic_bp", "diastolic_bp"),
    "arrhythmia_ischemia": ("heart_rate_bpm",),
    "glycemic_dysregulation": ("glucose_mg_dl",),
    "bronchospasm_asthma": ("spo2_pct",),
    "acute_respiratory_infection": ("spo2_pct", "crp_mg_l"),
    "systemic_inflammation": ("crp_mg_l",),
    "fluid_electrolyte_imbalance": ("heart_rate_bpm", "systolic_bp"),
}


def _blood_pressure(
    rng: Generator,
    systolic_low: int,
    systolic_high: int,
    diastolic_low: int,
    diastolic_high: int,
) -> tuple[int, int]:
    """Draw a pair with systolic strictly above diastolic."""
    systolic = int(rng.integers(systolic_low, systolic_high))
    diastolic = int(rng.integers(diastolic_low, min(diastolic_high, systolic)))
    if diastolic >= systolic:
        diastolic = systolic - 12
    return systolic, diastolic


def _history_stats(rng: Generator, pattern: str) -> tuple[float, float]:
    """Prior visit count and mean max-risk for this presentation."""
    if pattern == "low_risk":
        count = int(rng.integers(0, 3))
        average = float(rng.uniform(0.02, 0.2)) if count else 0.0
    elif pattern == "ambiguous":
        count = int(rng.integers(0, 5))
        average = float(rng.uniform(0.25, 0.6)) if count else 0.0
    else:
        count = int(rng.integers(1, 7))
        average = float(rng.uniform(0.55, 0.9))
    return float(count), float(np.clip(average, 0.0, 1.0))


def _flip_labels(rng: Generator, labels: np.ndarray, rate: float) -> np.ndarray:
    """Flip each bit with ``rate`` so the targets are not a hard rule."""
    if rate <= 0.0:
        return labels
    flips = rng.random(labels.shape[0]) < rate
    flipped = labels.copy()
    flipped[flips] = 1.0 - flipped[flips]
    return flipped


def _split(
    rows: list[HealthFeatureRow],
    risk: np.ndarray,
    condition: np.ndarray,
) -> tuple[
    list[HealthFeatureRow],
    list[HealthFeatureRow],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Shuffle once and hold out 20 percent for validation."""
    rng = np.random.default_rng(RANDOM_SEED + 1)
    order = rng.permutation(len(rows))
    n_train = int(len(rows) * _TRAIN_FRACTION)
    train_index = order[:n_train]
    val_index = order[n_train:]
    train_rows = [rows[int(index)] for index in train_index]
    val_rows = [rows[int(index)] for index in val_index]
    return (
        train_rows,
        val_rows,
        risk[train_index],
        risk[val_index],
        condition[train_index],
        condition[val_index],
    )


def _pos_weight(targets: torch.Tensor) -> torch.Tensor:
    """Balance rare positive labels, capped so one class cannot dominate."""
    positives = targets.sum(dim=0)
    negatives = targets.shape[0] - positives
    weight = torch.ones_like(positives)
    present = positives > 0
    weight[present] = negatives[present] / positives[present]
    return weight.clamp(max=20.0)


def _train_epoch(
    model: MultiTaskHealthNet,
    optimizer: torch.optim.Optimizer,
    features: torch.Tensor,
    risk_targets: torch.Tensor,
    condition_targets: torch.Tensor,
    risk_criterion: nn.BCEWithLogitsLoss,
    condition_criterion: nn.BCEWithLogitsLoss,
    generator: torch.Generator,
) -> None:
    """Run one shuffled Adam pass."""
    model.train()
    order = torch.randperm(features.shape[0], generator=generator)
    for start in range(0, features.shape[0], _BATCH_SIZE):
        batch = order[start : start + _BATCH_SIZE]
        optimizer.zero_grad(set_to_none=True)
        risk_logits, condition_logits = model(features[batch])
        loss = risk_criterion(risk_logits, risk_targets[batch]) + condition_criterion(
            condition_logits,
            condition_targets[batch],
        )
        loss.backward()
        optimizer.step()


def _evaluate(
    model: MultiTaskHealthNet,
    features: torch.Tensor,
    risk_targets: torch.Tensor,
    condition_targets: torch.Tensor,
    risk_criterion: nn.BCEWithLogitsLoss,
    condition_criterion: nn.BCEWithLogitsLoss,
) -> float:
    """Weighted task loss without dropout."""
    model.eval()
    with torch.no_grad():
        risk_logits, condition_logits = model(features)
        loss = risk_criterion(risk_logits, risk_targets) + condition_criterion(
            condition_logits,
            condition_targets,
        )
    return float(loss.detach().cpu())


def _nll(
    model: MultiTaskHealthNet,
    features: torch.Tensor,
    risk_targets: torch.Tensor,
    condition_targets: torch.Tensor,
) -> float:
    """Unweighted validation NLL used to judge temperature scaling."""
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    with torch.no_grad():
        risk_logits, condition_logits = model(features)
        loss = criterion(risk_logits, risk_targets) + criterion(
            condition_logits,
            condition_targets,
        )
    return float(loss.detach().cpu())


# --- Temperature calibration -------------------------------------------------


def _fit_temperatures(
    model: MultiTaskHealthNet,
    features: torch.Tensor,
    risk_targets: torch.Tensor,
    condition_targets: torch.Tensor,
) -> float:
    """Minimize validation NLL over positive temperatures and store them.

    The network weights stay frozen. A temperature of 1 is kept when the
    search does not improve the unweighted NLL.
    """
    model.eval()
    with torch.no_grad():
        risk_logits, condition_logits = model(features)
    # Detach the logits so LBFGS can move only the temperature scalars.
    risk_logits = risk_logits.detach().clone()
    condition_logits = condition_logits.detach().clone()
    criterion = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        baseline = criterion(risk_logits, risk_targets) + criterion(
            condition_logits,
            condition_targets,
        )
    raw_head = torch.zeros(len(RISK_HEADS), dtype=torch.float32, requires_grad=True)
    raw_condition = torch.zeros((), dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [raw_head, raw_condition],
        lr=0.5,
        max_iter=25,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        head_temperature = _bounded_temperature(raw_head)
        condition_temperature = _bounded_temperature(raw_condition)
        loss = criterion(risk_logits / head_temperature, risk_targets) + criterion(
            condition_logits / condition_temperature,
            condition_targets,
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        head_temperature = _bounded_temperature(raw_head)
        condition_temperature = _bounded_temperature(raw_condition)
        tuned = criterion(risk_logits / head_temperature, risk_targets) + criterion(
            condition_logits / condition_temperature,
            condition_targets,
        )
        if float(tuned) <= float(baseline) + 1e-6:
            model.set_temperatures(head_temperature, condition_temperature)
            return float(tuned.detach().cpu())
        # Calibration did not beat T = 1, so leave the buffers at one.
        model.set_temperatures(
            torch.ones_like(model.head_temperatures),
            torch.ones_like(model.condition_temperature),
        )
        return float(baseline.detach().cpu())


def _bounded_temperature(raw: torch.Tensor) -> torch.Tensor:
    """Map an unconstrained tensor to a temperature inside ``[0.05, 5]``.

    ``exp(raw)`` stays positive. A temperature below 1 sharpens probabilities;
    a temperature above 1 softens them.
    """
    return torch.exp(raw).clamp(_TEMPERATURE_MIN, _TEMPERATURE_MAX)


def _positive_rates(targets: torch.Tensor) -> list[float]:
    """Column-wise positive frequency on the training targets."""
    return [float(value) for value in targets.mean(dim=0).detach().cpu()]


def _checkpoint(
    model: MultiTaskHealthNet,
    *,
    input_dim: int,
    val_loss: float,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Build the on-disk checkpoint without sharing live parameter storage."""
    temperatures = {
        "head_temperatures": [
            float(value) for value in model.head_temperatures.detach().cpu()
        ],
        "condition_temperature": float(model.condition_temperature.detach().cpu()),
    }
    return {
        "state_dict": {
            key: value.detach().cpu().clone() for key, value in model.state_dict().items()
        },
        "input_dim": input_dim,
        "val_loss": val_loss,
        "temperatures": temperatures,
        "metrics": metrics,
    }


def _load_checkpoint() -> dict[str, Any] | None:
    """Return a complete checkpoint, or ``None`` when artifacts are absent."""
    if not MODEL_WEIGHTS_PATH.is_file() or not PREPROCESSOR_PATH.is_file():
        return None
    loaded = torch.load(MODEL_WEIGHTS_PATH, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        return None
    required = {"state_dict", "input_dim", "val_loss", "temperatures"}
    if not required <= loaded.keys():
        return None
    return loaded


def _result_from_checkpoint(checkpoint: dict[str, Any], *, reused: bool) -> dict[str, Any]:
    """Public training summary. ``reused`` is true when artifacts were kept."""
    metrics = checkpoint.get("metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    return {
        "reused": reused,
        "input_dim": int(checkpoint["input_dim"]),
        "val_loss": float(checkpoint["val_loss"]),
        "temperatures": checkpoint["temperatures"],
        "train_loss": metrics.get("train_loss"),
        "best_epoch": metrics.get("best_epoch"),
        "epochs": metrics.get("epochs"),
        "n_train": metrics.get("n_train"),
        "n_val": metrics.get("n_val"),
        "n_samples": metrics.get("n_samples"),
        "unweighted_val_nll": metrics.get("unweighted_val_nll"),
        "calibrated_val_nll": metrics.get("calibrated_val_nll"),
        "positive_rate_risk": metrics.get("positive_rate_risk"),
        "positive_rate_condition": metrics.get("positive_rate_condition"),
        "model_path": str(MODEL_WEIGHTS_PATH),
        "preprocessor_path": str(PREPROCESSOR_PATH),
    }


# --- Incremental update ------------------------------------------------------


def incremental_update(
    records: Sequence[object] | object | None,
    feedback_rows: Sequence[object] | object | None,
) -> dict[str, Any]:
    """Fine-tune the task heads for 3 epochs on feedback-confirmed visits.

    A visit is confirmed when its feedback ratings are all ``+1``. A ``-1``
    vetoes that visit, so a rejected prediction is not used as a label.
    Targets are the stored probabilities (soft labels), not hard 0/1 flags.
    The backbone and the temperature buffers stay frozen. The checkpoint is
    replaced only after a fresh network reloads the temporary file.
    """
    examples = _unique_examples(_coerce_call_items(records, label="records"))
    feedback = [
        _parse_feedback(item)
        for item in _coerce_call_items(feedback_rows, label="feedback_rows")
    ]
    known_ids = {record.record_id for record, _symptom in examples}
    confirmed_ids, n_rejected = _confirmed_ids(feedback, known_ids)
    summary = {
        "updated": False,
        "epochs": 0,
        "n_confirmed": 0,
        "n_rejected": n_rejected,
        "n_records": len(examples),
        "n_feedback": len(feedback),
        "train_loss": None,
        "model_path": str(MODEL_WEIGHTS_PATH),
    }
    if not confirmed_ids:
        return summary
    checkpoint = _load_checkpoint()
    if checkpoint is None:
        raise RuntimeError(
            "incremental_update needs the saved checkpoint and preprocessor"
        )
    confirmed = [
        item
        for item in examples
        if item[0].record_id in confirmed_ids
    ]
    confirmed.sort(key=lambda item: (item[0].timestamp, item[0].record_id))
    preprocessor = HealthFeaturePreprocessor.load(PREPROCESSOR_PATH)
    features, risk_targets, condition_targets = _confirmed_tensors(
        confirmed,
        preprocessor,
        input_dim=int(checkpoint["input_dim"]),
    )
    model = MultiTaskHealthNet(input_dim=int(checkpoint["input_dim"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device="cpu")
    # Fork the RNG so the shuffle seed does not change later Monte Carlo masks.
    with torch.random.fork_rng():
        train_loss = _fine_tune_heads(model, features, risk_targets, condition_targets)
    metrics = checkpoint.get("metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    metrics = dict(metrics)
    metrics["incremental_epochs"] = _INCREMENTAL_EPOCHS
    metrics["incremental_n"] = len(confirmed)
    metrics["incremental_train_loss"] = train_loss
    updated = dict(checkpoint)
    updated.update(
        _checkpoint(
            model,
            input_dim=int(checkpoint["input_dim"]),
            val_loss=float(checkpoint["val_loss"]),
            metrics=metrics,
        )
    )
    _replace_checkpoint(MODEL_WEIGHTS_PATH, updated)
    _refresh_inference_cache(MODEL_WEIGHTS_PATH)
    summary.update(
        {
            "updated": True,
            "epochs": _INCREMENTAL_EPOCHS,
            "n_confirmed": len(confirmed),
            "train_loss": train_loss,
        }
    )
    return summary


def _coerce_call_items(value: object, *, label: str) -> list[object]:
    """Accept one item, a sequence, or None. Reject bare strings."""
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be rows, not a string")
    if isinstance(value, Mapping) or not isinstance(value, Sequence):
        return [value]
    return list(value)


def _unique_examples(
    items: Sequence[object],
) -> list[tuple[PredictionRecord, SymptomInput | None]]:
    """Validate records and keep one row per record id."""
    unique: list[tuple[PredictionRecord, SymptomInput | None]] = []
    seen: dict[str, PredictionRecord] = {}
    for item in items:
        record, symptom = _parse_record_item(item)
        if symptom is not None and symptom.user_profile.user_id != record.user_id:
            raise ValueError(
                f"symptom_input user {symptom.user_profile.user_id} does not match "
                f"record {record.record_id}"
            )
        previous = seen.get(record.record_id)
        if previous is not None and previous != record:
            raise ValueError(
                f"record_id {record.record_id} was supplied twice with different contents"
            )
        if previous is not None:
            continue
        seen[record.record_id] = record
        unique.append((record, symptom))
    return unique


def _parse_record_item(item: object) -> tuple[PredictionRecord, SymptomInput | None]:
    """Accept a prediction, its JSON object, or ``{record, symptom_input}``."""
    if isinstance(item, PredictionRecord):
        return item, None
    if isinstance(item, Mapping):
        if "record" in item:
            nested = item["record"]
            record = (
                nested
                if isinstance(nested, PredictionRecord)
                else PredictionRecord.model_validate(dict(nested))
            )
            raw_symptom = item.get("symptom_input")
            if raw_symptom is None:
                return record, None
            symptom = (
                raw_symptom
                if isinstance(raw_symptom, SymptomInput)
                else SymptomInput.model_validate(dict(raw_symptom))
            )
            return record, symptom
        return PredictionRecord.model_validate(dict(item)), None
    raise TypeError(
        f"expected PredictionRecord, received {type(item).__name__}"
    )


def _parse_feedback(item: object) -> FeedbackCreate:
    """Validate one feedback row, ignoring storage columns beyond the contract."""
    if isinstance(item, FeedbackCreate):
        return item
    if not isinstance(item, Mapping):
        raise TypeError(f"expected FeedbackCreate, received {type(item).__name__}")
    try:
        record_id = item["record_id"]
        rating = item["rating"]
    except KeyError as exc:
        raise ValueError("feedback row must include record_id and rating") from exc
    comment = item.get("comment")
    if comment is not None and not isinstance(comment, str):
        raise ValueError("feedback comment must be a string or null")
    if isinstance(comment, str) and comment.strip() == "":
        comment = None
    return FeedbackCreate.model_validate(
        {"record_id": record_id, "rating": rating, "comment": comment}
    )


def _confirmed_ids(
    feedback: Sequence[FeedbackCreate],
    known_ids: set[str],
) -> tuple[set[str], int]:
    """Return record ids accepted by feedback, and how many were vetoed.

    ``+1`` confirms the stored probabilities. ``-1`` vetoes the visit even
    when another row agreed. Feedback for an unknown record id is ignored.
    """
    ratings: dict[str, set[int]] = {}
    for row in feedback:
        ratings.setdefault(row.record_id, set()).add(int(row.rating))
    confirmed: set[str] = set()
    rejected = 0
    for record_id, marks in ratings.items():
        if record_id not in known_ids:
            continue
        if -1 in marks:
            rejected += 1
            continue
        if 1 in marks:
            confirmed.add(record_id)
    return confirmed, rejected


def _confirmed_tensors(
    confirmed: Sequence[tuple[PredictionRecord, SymptomInput | None]],
    preprocessor: HealthFeaturePreprocessor,
    *,
    input_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build features and soft targets for the confirmed visits."""
    rows: list[HealthFeatureRow] = []
    risk = np.zeros((len(confirmed), len(RISK_HEADS)), dtype=np.float32)
    condition = np.zeros((len(confirmed), len(_CONDITION_IDS)), dtype=np.float32)
    for index, (record, symptom) in enumerate(confirmed):
        if symptom is None:
            # Age and duration are not stored on a prediction. Place them at
            # the training center so the update learns from the symptom text
            # and the known severity, not from a fictional age or zero duration.
            # Omitted labs use the same missingness flags as a visit with no labs.
            rows.append(_neutral_context_row(record, preprocessor))
        else:
            rows.append(build_input_row(symptom))
        for head_index, prediction in enumerate(record.head_predictions):
            risk[index, head_index] = np.float32(prediction.probability)
        for condition_index, condition_id in enumerate(_CONDITION_IDS):
            condition[index, condition_index] = np.float32(
                record.condition_probabilities[condition_id]
            )
    matrix = preprocessor.transform(rows)
    if matrix.shape != (len(confirmed), input_dim):
        raise RuntimeError(
            f"confirmed feature shape {matrix.shape} does not match {(len(confirmed), input_dim)}"
        )
    return (
        torch.from_numpy(np.ascontiguousarray(matrix)),
        torch.from_numpy(risk),
        torch.from_numpy(condition),
    )


def _neutral_context_row(
    record: PredictionRecord,
    preprocessor: HealthFeaturePreprocessor,
) -> HealthFeatureRow:
    """Feature row whose unknown clinical columns sit at the training center."""
    age_mean = float(np.asarray(preprocessor.age_scaler_.mean_, dtype=np.float64).reshape(-1)[0])
    age = min(120.0, max(0.0, age_mean))
    # Column 1 of the course scaler is log1p(duration), matching _course_matrix.
    log_duration = float(
        np.asarray(preprocessor.course_scaler_.mean_, dtype=np.float64).reshape(-1)[1]
    )
    duration = math.expm1(log_duration)
    if not math.isfinite(duration) or duration < 0.0:
        duration = 0.0
    missing = float("nan")
    return HealthFeatureRow(
        symptoms_text=record.symptoms_text,
        age=age,
        gender="unknown",
        chronic_conditions=(),
        medication_count=0.0,
        severity=float(record.severity),
        duration_days=duration,
        prior_count=0.0,
        prior_avg_risk=0.0,
        lab_values=tuple(missing for _ in range(_OMITTED_LAB_COUNT)),
        lab_present=tuple(0.0 for _ in range(_OMITTED_LAB_COUNT)),
    )


def _fine_tune_heads(
    model: MultiTaskHealthNet,
    features: torch.Tensor,
    risk_targets: torch.Tensor,
    condition_targets: torch.Tensor,
) -> float:
    """Move only the task heads for ``_INCREMENTAL_EPOCHS`` epochs.

    Dropout stays off and the backbone is frozen, so three short steps cannot
    rewrite the representation ``predict_health_risks`` already uses. Temperature
    buffers are not Adam parameters and must still match the loaded checkpoint.
    The saved weights are the best of the three epochs under dropout-free loss.
    """
    for parameter in model.backbone.parameters():
        parameter.requires_grad_(False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("incremental update found no trainable head parameters")
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(trainable, lr=_INCREMENTAL_LR)
    original_temperatures = (
        model.head_temperatures.detach().clone(),
        model.condition_temperature.detach().clone(),
    )
    best_loss = math.inf
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    generator = torch.Generator(device="cpu")
    generator.manual_seed(RANDOM_SEED)
    model.eval()
    for _epoch in range(1, _INCREMENTAL_EPOCHS + 1):
        order = torch.randperm(features.shape[0], generator=generator)
        for start in range(0, int(features.shape[0]), _BATCH_SIZE):
            batch = order[start : start + _BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            risk_logits, condition_logits = model(features[batch])
            loss = criterion(risk_logits, risk_targets[batch]) + criterion(
                condition_logits,
                condition_targets[batch],
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    "incremental update produced a non-finite loss; checkpoint left unchanged"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, _INCREMENTAL_GRAD_CLIP)
            optimizer.step()
        epoch_loss = _evaluate(
            model,
            features,
            risk_targets,
            condition_targets,
            criterion,
            criterion,
        )
        if not math.isfinite(epoch_loss):
            raise RuntimeError(
                "incremental update produced a non-finite loss; checkpoint left unchanged"
            )
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
    model.load_state_dict(best_state)
    if not torch.equal(model.head_temperatures, original_temperatures[0]):
        raise RuntimeError(
            "incremental update changed head temperatures; checkpoint left unchanged"
        )
    if not torch.equal(model.condition_temperature, original_temperatures[1]):
        raise RuntimeError(
            "incremental update changed the condition temperature; checkpoint left unchanged"
        )
    for value in model.state_dict().values():
        if not torch.isfinite(value).all():
            raise RuntimeError(
                "incremental update produced a non-finite weight; checkpoint left unchanged"
            )
    return float(best_loss)


def _replace_checkpoint(path: Path, checkpoint: dict[str, Any]) -> None:
    """Atomically replace ``path`` after the temporary file reloads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(checkpoint, temporary)
        loaded = torch.load(temporary, map_location="cpu", weights_only=False)
        required = {"state_dict", "input_dim", "val_loss", "temperatures"}
        if not isinstance(loaded, dict) or not required <= loaded.keys():
            raise RuntimeError("temporary checkpoint failed verification")
        input_dim = loaded["input_dim"]
        if isinstance(input_dim, bool) or not isinstance(input_dim, int):
            raise RuntimeError("temporary checkpoint input_dim must be an int")
        probe = MultiTaskHealthNet(input_dim=input_dim)
        probe.load_state_dict(loaded["state_dict"])
        os.replace(temporary, path)
    except Exception:
        if temporary.is_file():
            temporary.unlink()
        raise


def _refresh_inference_cache(path: Path) -> None:
    """Drop the cached network when the live weights file was just replaced.

    ``predict_health_risks`` keeps the loaded module in this process. Clearing
    it makes the next call read the new checkpoint. A write to any other path
    leaves that cache alone.
    """
    from core import config as core_config

    if path.resolve() != core_config.MODEL_WEIGHTS_PATH.resolve():
        return
    import ml.inference as inference

    inference._CACHE = None


def main() -> None:
    """Train or reload, then print the summary without the weight tensors."""
    import json

    print(json.dumps(train_and_save(), indent=2))


if __name__ == "__main__":
    main()
