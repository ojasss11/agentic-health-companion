"""Fixed-width features for the multi-task risk network.

``HealthFeaturePreprocessor`` turns a ``SymptomInput`` and optional prior
predictions into one ``float32`` row. Text is a 96-column TF-IDF block.
The remaining 26 columns are profile, course, history, and lab features.
The fitted object is a scikit-learn estimator and can be written with
joblib to ``PREPROCESSOR_PATH``.
"""

from collections.abc import Sequence
from numbers import Integral
from pathlib import Path
from typing import Final, get_args

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from core.config import MULTI_LABEL_CONDITIONS, PREPROCESSOR_PATH
from core.schemas import Gender, PredictionRecord, SymptomInput

TFIDF_FEATURE_COUNT: Final[int] = 96
"""Default and deployed width of the symptom TF-IDF block."""

_GENDERS: Final[tuple[Gender, ...]] = get_args(Gender)
_HISTORY_HEADS: Final[tuple[str, ...]] = ("cardio", "metabolic", "respiratory")
_LAB_FIELDS: Final[tuple[str, ...]] = (
    "glucose_mg_dl",
    "systolic_bp",
    "diastolic_bp",
    "heart_rate_bpm",
    "spo2_pct",
    "crp_mg_l",
)
# Used only when a lab is missing from every training row.
_LAB_MEDIAN_FALLBACKS: Final[tuple[float, ...]] = (100.0, 120.0, 80.0, 75.0, 98.0, 1.0)
_CLINICAL_TERMS: Final[dict[str, tuple[str, ...]]] = {
    "cardio": (
        "arrhythmia",
        "ischemia",
        "ischaemia",
        "ischemic",
        "ischaemic",
        "hypertension",
        "hypertensive",
        "high blood pressure",
        "coronary",
        "angina",
        "atrial fibrillation",
        "afib",
        "heart failure",
        "heart attack",
        "myocardial",
        "cardiovascular",
        "chf",
        "cad",
        "mi",
        "htn",
    ),
    "metabolic": (
        "diabetes",
        "diabetic",
        "prediabetes",
        "glycemic",
        "glycaemia",
        "glycemia",
        "dyslipidemia",
        "dyslipidaemia",
        "hyperlipidemia",
        "hyperlipidaemia",
        "cholesterol",
        "insulin resistance",
        "metabolic syndrome",
        "hyperglycemia",
        "hyperglycaemia",
        "hypoglycemia",
        "hypoglycaemia",
        "dm",
        "t1dm",
        "t2dm",
    ),
    "respiratory": (
        "asthma",
        "bronchospasm",
        "copd",
        "emphysema",
        "bronchitis",
        "pneumonia",
        "pulmonary",
        "sleep apnea",
        "sleep apnoea",
        "respiratory infection",
        "osa",
    ),
}
_HEAD_PHRASES: Final[dict[str, tuple[str, ...]]] = {
    head: _CLINICAL_TERMS[head]
    + tuple(
        condition_id.replace("_", " ")
        for condition_id, owner in MULTI_LABEL_CONDITIONS.items()
        if owner == head
    )
    for head in _HISTORY_HEADS
}

STRUCTURED_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "age_scaled",
    "gender_female",
    "gender_male",
    "gender_other",
    "gender_unknown",
    "chronic_condition_count",
    "history_cardio",
    "history_metabolic",
    "history_respiratory",
    "medication_count",
    "severity_scaled",
    "duration_log1p_scaled",
    "prior_count_scaled",
    "prior_avg_risk_scaled",
    "glucose_mg_dl_imputed_scaled",
    "systolic_bp_imputed_scaled",
    "diastolic_bp_imputed_scaled",
    "heart_rate_bpm_imputed_scaled",
    "spo2_pct_imputed_scaled",
    "crp_mg_l_imputed_scaled",
    "glucose_mg_dl_is_present",
    "systolic_bp_is_present",
    "diastolic_bp_is_present",
    "heart_rate_bpm_is_present",
    "spo2_pct_is_present",
    "crp_mg_l_is_present",
)
STRUCTURED_FEATURE_COUNT: Final[int] = len(STRUCTURED_FEATURE_NAMES)


# --- Feature width -----------------------------------------------------------


def feature_width(max_features: int = TFIDF_FEATURE_COUNT) -> int:
    """Return the matrix width for a TF-IDF block of ``max_features`` columns."""
    return int(max_features) + STRUCTURED_FEATURE_COUNT


class HealthFeatureRow:
    """One assessment after history aggregation and before scaling.

    Lab values use ``NaN`` where the measurement was omitted. Presence
    flags stay ``1.0`` or ``0.0`` so imputation does not hide missingness.
    """

    __slots__ = (
        "symptoms_text",
        "age",
        "gender",
        "chronic_conditions",
        "medication_count",
        "severity",
        "duration_days",
        "prior_count",
        "prior_avg_risk",
        "lab_values",
        "lab_present",
    )

    def __init__(
        self,
        *,
        symptoms_text: str,
        age: float,
        gender: str,
        chronic_conditions: tuple[str, ...],
        medication_count: float,
        severity: float,
        duration_days: float,
        prior_count: float,
        prior_avg_risk: float,
        lab_values: tuple[float, ...],
        lab_present: tuple[float, ...],
    ) -> None:
        self.symptoms_text = symptoms_text
        self.age = float(age)
        self.gender = gender
        self.chronic_conditions = tuple(chronic_conditions)
        self.medication_count = float(medication_count)
        self.severity = float(severity)
        self.duration_days = float(duration_days)
        self.prior_count = float(prior_count)
        self.prior_avg_risk = float(prior_avg_risk)
        self.lab_values = tuple(float(value) for value in lab_values)
        self.lab_present = tuple(float(value) for value in lab_present)
        self._validate()

    def _validate(self) -> None:
        """Reject a row that cannot occupy the fixed clinical columns."""
        if not isinstance(self.symptoms_text, str) or self.symptoms_text.strip() == "":
            raise ValueError("symptoms_text must be a non-empty string")
        if self.gender not in _GENDERS:
            raise ValueError(f"gender must be one of {_GENDERS}")
        if not 0.0 <= self.age <= 120.0:
            raise ValueError("age must be between 0 and 120")
        if not 1.0 <= self.severity <= 10.0:
            raise ValueError("severity must be between 1 and 10")
        if self.duration_days < 0.0 or not np.isfinite(self.duration_days):
            raise ValueError("duration_days must be finite and zero or greater")
        if self.medication_count < 0.0 or not np.isfinite(self.medication_count):
            raise ValueError("medication_count must be finite and zero or greater")
        if self.prior_count < 0.0 or not np.isfinite(self.prior_count):
            raise ValueError("prior_count must be finite and zero or greater")
        if not 0.0 <= self.prior_avg_risk <= 1.0:
            raise ValueError("prior_avg_risk must be between 0 and 1")
        if len(self.lab_values) != len(_LAB_FIELDS) or len(self.lab_present) != len(_LAB_FIELDS):
            raise ValueError(f"labs must contain {len(_LAB_FIELDS)} values and presence flags")
        for value, flag in zip(self.lab_values, self.lab_present, strict=True):
            if flag not in (0.0, 1.0):
                raise ValueError("lab presence flags must be 0 or 1")
            if flag == 1.0 and not np.isfinite(value):
                raise ValueError("a present lab must be finite")
            if flag == 0.0 and np.isfinite(value):
                raise ValueError("a missing lab must be NaN")
        for condition in self.chronic_conditions:
            if not isinstance(condition, str) or condition.strip() == "":
                raise ValueError("chronic conditions must be non-empty strings")


# --- One visit row -----------------------------------------------------------


def build_input_row(
    symptom_input: SymptomInput,
    prior_records: Sequence[PredictionRecord] | PredictionRecord | None = None,
) -> HealthFeatureRow:
    """Build one raw feature row from an assessment and optional prior predictions.

    ``prior_records`` is the caller's history for this user, excluding the
    assessment being featurized. ``None`` or an empty sequence yields
    ``prior_count`` 0 and ``prior_avg_risk`` 0. A record for another user
    is rejected.
    """
    if not isinstance(symptom_input, SymptomInput):
        raise TypeError(
            f"expected SymptomInput, received {type(symptom_input).__name__}"
        )
    records = _coerce_prior_records(prior_records)
    user_id = symptom_input.user_profile.user_id
    for record in records:
        if record.user_id != user_id:
            raise ValueError(
                "prior record "
                f"{record.record_id} belongs to user {record.user_id}, "
                f"not {user_id}"
            )
    prior_count = float(len(records))
    if records:
        prior_avg_risk = float(sum(record.max_risk for record in records) / len(records))
    else:
        prior_avg_risk = 0.0
    lab_values: list[float] = []
    lab_present: list[float] = []
    for field_name in _LAB_FIELDS:
        measured = getattr(symptom_input.labs, field_name)
        if measured is None:
            lab_values.append(float("nan"))
            lab_present.append(0.0)
        else:
            lab_values.append(float(measured))
            lab_present.append(1.0)
    profile = symptom_input.user_profile
    return HealthFeatureRow(
        symptoms_text=symptom_input.symptoms_text,
        age=float(profile.age),
        gender=profile.gender,
        chronic_conditions=tuple(profile.chronic_conditions),
        medication_count=float(len(profile.medications)),
        severity=float(symptom_input.severity),
        duration_days=float(symptom_input.duration_days),
        prior_count=prior_count,
        prior_avg_risk=prior_avg_risk,
        lab_values=tuple(lab_values),
        lab_present=tuple(lab_present),
    )


# --- 122-wide feature matrix: 96 TF-IDF columns, then 26 clinical columns ----


class HealthFeaturePreprocessor(TransformerMixin, BaseEstimator):
    """TF-IDF plus scaled clinical columns for the multi-task network.

    Parameters
    ----------
    max_features:
        Width of the symptom TF-IDF block. The deployed setting is 96.
        Shorter vocabularies are zero-padded to this width.
    ngram_range:
        Inclusive word-ngram bounds passed to ``TfidfVectorizer``.
        The deployed setting is unigrams and bigrams.
    """

    def __init__(
        self,
        max_features: int = TFIDF_FEATURE_COUNT,
        ngram_range: tuple[int, int] = (1, 2),
    ) -> None:
        self.max_features = max_features
        self.ngram_range = ngram_range

    def fit(
        self,
        rows: HealthFeatureRow | SymptomInput | Sequence[HealthFeatureRow | SymptomInput],
        y: object = None,
    ) -> "HealthFeaturePreprocessor":
        """Learn TF-IDF terms, lab medians, and standardizers from ``rows``.

        ``y`` is accepted so the estimator can sit in a scikit-learn pipeline.
        It does not affect the fit. A ``SymptomInput`` contributes zero prior
        history; pass ``HealthFeatureRow`` values from ``build_input_row``
        when prior predictions should be included.
        """
        del y
        prepared = _coerce_rows(rows)
        if not prepared:
            raise ValueError("fit requires at least one symptom row")
        width, ngram_range = _validated_text_settings(self.max_features, self.ngram_range)
        self.tfidf_width_ = width
        self.symptom_vectorizer_ = TfidfVectorizer(
            max_features=width,
            ngram_range=ngram_range,
            stop_words="english",
            lowercase=True,
            norm="l2",
            use_idf=True,
            dtype=np.float64,
        )
        try:
            self.symptom_vectorizer_.fit([row.symptoms_text for row in prepared])
        except ValueError as exc:
            if "empty vocabulary" not in str(exc).lower():
                raise
            self.symptom_vectorizer_ = None
        self.tfidf_feature_names_ = _tfidf_names(self.symptom_vectorizer_, width)
        self.age_scaler_ = StandardScaler().fit(_column(prepared, "age"))
        self.course_scaler_ = StandardScaler().fit(_course_matrix(prepared))
        labs = _lab_matrix(prepared)
        self.lab_imputer_ = SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        )
        imputed = self.lab_imputer_.fit_transform(_prepare_lab_matrix(labs))
        self.lab_medians_ = np.asarray(self.lab_imputer_.statistics_, dtype=np.float64).copy()
        if not np.isfinite(self.lab_medians_).all():
            raise RuntimeError("lab medians must be finite")
        self.lab_scaler_ = StandardScaler().fit(imputed)
        self.feature_names_ = self.tfidf_feature_names_ + STRUCTURED_FEATURE_NAMES
        self.n_features_ = len(self.feature_names_)
        return self

    def transform(
        self,
        rows: HealthFeatureRow | SymptomInput | Sequence[HealthFeatureRow | SymptomInput],
    ) -> np.ndarray:
        """Return a contiguous ``float32`` matrix with one row per assessment."""
        check_is_fitted(self, "feature_names_")
        prepared = _coerce_rows(rows)
        if not prepared:
            return np.zeros((0, self.n_features_), dtype=np.float32)
        matrix = np.hstack(
            [
                self._tfidf_block(prepared),
                self.age_scaler_.transform(_column(prepared, "age")),
                _gender_block(prepared),
                _profile_count_block(prepared),
                self.course_scaler_.transform(_course_matrix(prepared)),
                self.lab_scaler_.transform(
                    self.lab_imputer_.transform(_lab_matrix(prepared))
                ),
                _lab_presence_block(prepared),
            ]
        )
        output = np.ascontiguousarray(matrix, dtype=np.float32)
        if output.shape != (len(prepared), self.n_features_):
            raise RuntimeError(
                f"feature matrix shape {output.shape} does not match "
                f"(n_rows, {self.n_features_})"
            )
        if not np.isfinite(output).all():
            raise RuntimeError("feature matrix contains non-finite values")
        return output

    def fit_transform(
        self,
        rows: HealthFeatureRow | SymptomInput | Sequence[HealthFeatureRow | SymptomInput],
        y: object = None,
    ) -> np.ndarray:
        """Fit on ``rows`` and return their feature matrix."""
        return self.fit(rows, y).transform(rows)

    def get_feature_names(self) -> tuple[str, ...]:
        """Return column names in matrix order. Available after ``fit``."""
        check_is_fitted(self, "feature_names_")
        return self.feature_names_

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """scikit-learn name hook. ``input_features`` is ignored."""
        del input_features
        return np.asarray(self.get_feature_names(), dtype=object)

    def save(self, path: Path | None = None) -> Path:
        """Write this fitted preprocessor with joblib.

        The default destination is ``PREPROCESSOR_PATH``.
        """
        check_is_fitted(self, "feature_names_")
        target = PREPROCESSOR_PATH if path is None else Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "HealthFeaturePreprocessor":
        """Load a preprocessor written by ``save``."""
        source = PREPROCESSOR_PATH if path is None else Path(path)
        loaded = joblib.load(source)
        if not isinstance(loaded, cls):
            raise TypeError(f"expected {cls.__name__}, received {type(loaded).__name__}")
        return loaded

    def _tfidf_block(self, rows: Sequence[HealthFeatureRow]) -> np.ndarray:
        """Return the L2-normalized TF-IDF block, padded to the fitted width."""
        width = self.tfidf_width_
        if self.symptom_vectorizer_ is None:
            return np.zeros((len(rows), width), dtype=np.float64)
        transformed = self.symptom_vectorizer_.transform(
            [row.symptoms_text for row in rows]
        ).toarray()
        if transformed.shape[1] == width:
            return transformed
        if transformed.shape[1] > width:
            return transformed[:, :width]
        padding = np.zeros(
            (transformed.shape[0], width - transformed.shape[1]),
            dtype=np.float64,
        )
        return np.hstack([transformed, padding])


def _validated_text_settings(
    max_features: int,
    ngram_range: tuple[int, int],
) -> tuple[int, tuple[int, int]]:
    """Return a positive TF-IDF width and an ordered n-gram pair."""
    if isinstance(max_features, bool) or not isinstance(max_features, Integral):
        raise ValueError("max_features must be a positive int")
    width = int(max_features)
    if width < 1:
        raise ValueError("max_features must be a positive int")
    if (
        not isinstance(ngram_range, tuple)
        or len(ngram_range) != 2
        or isinstance(ngram_range[0], bool)
        or isinstance(ngram_range[1], bool)
        or not isinstance(ngram_range[0], Integral)
        or not isinstance(ngram_range[1], Integral)
    ):
        raise ValueError("ngram_range must be a pair of positive integers")
    start = int(ngram_range[0])
    end = int(ngram_range[1])
    if start < 1 or end < start:
        raise ValueError("ngram_range must be a pair of positive integers")
    return width, (start, end)


def _coerce_prior_records(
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


def _coerce_rows(
    rows: HealthFeatureRow | SymptomInput | Sequence[HealthFeatureRow | SymptomInput],
) -> tuple[HealthFeatureRow, ...]:
    """Accept one assessment or a sequence, and wrap bare symptom inputs."""
    if isinstance(rows, HealthFeatureRow):
        return (rows,)
    if isinstance(rows, SymptomInput):
        return (build_input_row(rows),)
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be HealthFeatureRow or SymptomInput values")
    prepared: list[HealthFeatureRow] = []
    for row in rows:
        if isinstance(row, HealthFeatureRow):
            prepared.append(row)
        elif isinstance(row, SymptomInput):
            prepared.append(build_input_row(row))
        else:
            raise TypeError(
                f"expected HealthFeatureRow or SymptomInput, received {type(row).__name__}"
            )
    return tuple(prepared)


def _normalize_condition(condition: str) -> str:
    """Case-fold a condition and turn punctuation into word spaces."""
    characters = [
        " " if (not char.isalnum() and char != " ") else char.casefold()
        for char in condition
    ]
    return " ".join("".join(characters).split())


def _history_flags(conditions: Sequence[str]) -> tuple[float, float, float]:
    """Return cardio, metabolic, and respiratory history flags.

    A flag is 1 when any chronic condition matches that head's condition id
    or a whole clinical phrase. General conditions stay in the count only.
    """
    found = {head: 0.0 for head in _HISTORY_HEADS}
    for condition in conditions:
        normalized = _normalize_condition(condition)
        owner = MULTI_LABEL_CONDITIONS.get(normalized.replace(" ", "_"))
        if owner in found:
            found[str(owner)] = 1.0
        padded = f" {normalized} "
        for head in _HISTORY_HEADS:
            if found[head] == 1.0:
                continue
            if any(f" {phrase} " in padded for phrase in _HEAD_PHRASES[head]):
                found[head] = 1.0
    return (found["cardio"], found["metabolic"], found["respiratory"])


def _column(rows: Sequence[HealthFeatureRow], name: str) -> np.ndarray:
    """Return one clinical column as shape ``(n_rows, 1)``."""
    return np.asarray([getattr(row, name) for row in rows], dtype=np.float64).reshape(-1, 1)


def _course_matrix(rows: Sequence[HealthFeatureRow]) -> np.ndarray:
    """Return severity, log1p(duration), prior count, and prior average risk."""
    duration = np.asarray([row.duration_days for row in rows], dtype=np.float64)
    return np.column_stack(
        [
            np.asarray([row.severity for row in rows], dtype=np.float64),
            np.log1p(duration),
            np.asarray([row.prior_count for row in rows], dtype=np.float64),
            np.asarray([row.prior_avg_risk for row in rows], dtype=np.float64),
        ]
    )


def _lab_matrix(rows: Sequence[HealthFeatureRow]) -> np.ndarray:
    """Return raw labs with NaN where ``is_present`` is 0."""
    return np.asarray([row.lab_values for row in rows], dtype=np.float64)


def _prepare_lab_matrix(labs: np.ndarray) -> np.ndarray:
    """Fill labs that were never observed so the median imputer keeps six columns."""
    prepared = np.array(labs, dtype=np.float64, copy=True)
    observed = np.isfinite(prepared)
    for index, fallback in enumerate(_LAB_MEDIAN_FALLBACKS):
        if not observed[:, index].any():
            prepared[:, index] = fallback
    return prepared


def _gender_block(rows: Sequence[HealthFeatureRow]) -> np.ndarray:
    """One-hot gender in ``female, male, other, unknown`` order."""
    block = np.zeros((len(rows), len(_GENDERS)), dtype=np.float64)
    for row_index, row in enumerate(rows):
        block[row_index, _GENDERS.index(row.gender)] = 1.0
    return block


def _profile_count_block(rows: Sequence[HealthFeatureRow]) -> np.ndarray:
    """Chronic-condition count, three history flags, and medication count."""
    flags = np.asarray(
        [_history_flags(row.chronic_conditions) for row in rows],
        dtype=np.float64,
    )
    return np.column_stack(
        [
            np.asarray([len(row.chronic_conditions) for row in rows], dtype=np.float64),
            flags[:, 0],
            flags[:, 1],
            flags[:, 2],
            np.asarray([row.medication_count for row in rows], dtype=np.float64),
        ]
    )


def _lab_presence_block(rows: Sequence[HealthFeatureRow]) -> np.ndarray:
    """Return the six missingness flags in lab-field order."""
    return np.asarray([row.lab_present for row in rows], dtype=np.float64)


def _tfidf_names(vectorizer: TfidfVectorizer | None, width: int) -> tuple[str, ...]:
    """Name real n-grams first, then zero-pad columns out to ``width``."""
    if vectorizer is None:
        observed: tuple[str, ...] = ()
    else:
        observed = tuple(
            f"symptom_tfidf__{term}" for term in vectorizer.get_feature_names_out()
        )
    if len(observed) > width:
        return observed[:width]
    digits = max(len(str(width - 1)), 1)
    padding = tuple(
        f"symptom_tfidf__pad_{index:0{digits}d}" for index in range(len(observed), width)
    )
    return observed + padding


__all__ = [
    "STRUCTURED_FEATURE_COUNT",
    "STRUCTURED_FEATURE_NAMES",
    "TFIDF_FEATURE_COUNT",
    "HealthFeaturePreprocessor",
    "HealthFeatureRow",
    "build_input_row",
    "feature_width",
]
