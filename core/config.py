"""Filesystem layout, risk taxonomy, and Monte Carlo dropout settings.

Paths are resolved from this file so imports do not depend on the process
working directory. ``MULTI_LABEL_CONDITIONS`` is the ordered multi-label
target map. No model is constructed and no directory is created on import.
"""

from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, Mapping, get_args

# --- Risk head identifier ----------------------------------------------------


RiskHead = Literal["cardio", "metabolic", "respiratory", "general"]
"""Stable identifier for one model output head."""

# --- Paths -------------------------------------------------------------------


BASE_DIR: Final[Path] = Path(__file__).resolve().parent.parent
"""Repository root: the parent of the ``core`` package."""

ARTIFACTS_DIR: Final[Path] = BASE_DIR / "ml" / "artifacts"
"""Directory for serialized weights and fitted preprocessors."""

DB_PATH: Final[Path] = BASE_DIR / "storage" / "health_companion.db"
"""SQLite file for local health-companion state."""

# --- Risk taxonomy -----------------------------------------------------------


RISK_HEADS: Final[tuple[RiskHead, ...]] = (
    "cardio",
    "metabolic",
    "respiratory",
    "general",
)
"""Model output order. Index ``i`` is the probability for ``RISK_HEADS[i]``."""

NUM_RISK_HEADS: Final[int] = len(RISK_HEADS)
"""Width of the multi-head risk output."""

CONDITION_LABELS: Final[Mapping[RiskHead, str]] = MappingProxyType(
    {
        "cardio": "Cardiovascular",
        "metabolic": "Metabolic",
        "respiratory": "Respiratory",
        "general": "General",
    }
)
"""Display name for each risk head. Keys are exactly ``RISK_HEADS``."""

ConditionId = Literal[
    "arrhythmia_ischemia",
    "hypertensive_crisis",
    "glycemic_dysregulation",
    "atherogenic_dyslipidemia",
    "bronchospasm_asthma",
    "acute_respiratory_infection",
    "systemic_inflammation",
    "fluid_electrolyte_imbalance",
]
"""Stable id for one multi-label target."""

MULTI_LABEL_CONDITIONS: Final[Mapping[ConditionId, RiskHead]] = MappingProxyType(
    {
        "arrhythmia_ischemia": "cardio",
        "hypertensive_crisis": "cardio",
        "glycemic_dysregulation": "metabolic",
        "atherogenic_dyslipidemia": "metabolic",
        "bronchospasm_asthma": "respiratory",
        "acute_respiratory_infection": "respiratory",
        "systemic_inflammation": "general",
        "fluid_electrolyte_imbalance": "general",
    }
)
"""Multi-label targets in output order, each mapped to its owning risk head.

Iteration order is the sigmoid output order. Cardio owns rhythm/ischemia
and hypertensive crisis. Metabolic owns glucose and atherogenic lipids.
Respiratory owns bronchospasm and acute infection. General owns systemic
inflammation and fluid/electrolyte imbalance.
"""

# --- Monte Carlo dropout and decision thresholds -----------------------------


RANDOM_SEED: Final[int] = 42
"""Seed for NumPy, PyTorch, and scikit-learn."""

MC_DROPOUT_RATE: Final[float] = 0.2
"""Dropout probability left enabled during Monte Carlo inference."""

MC_DROPOUT_SAMPLES: Final[int] = 50
"""Stochastic forward passes used to estimate mean risk and spread."""

RISK_THRESHOLD: Final[float] = 0.5
"""Mean probability at or above which a head counts as elevated risk."""

MC_UNCERTAINTY_STD_MAX: Final[float] = 0.1
"""Largest acceptable standard deviation across MC samples for a head.

The unit is probability, on the same scale as the head output. A larger
sample standard deviation marks that head as uncertain.
"""

# --- Saved artifacts ---------------------------------------------------------


MODEL_WEIGHTS_FILENAME: Final[str] = "risk_model.pt"
"""Filename of the multi-head network state dict inside ``ARTIFACTS_DIR``."""

PREPROCESSOR_FILENAME: Final[str] = "preprocessor.joblib"
"""Filename of the fitted feature preprocessor inside ``ARTIFACTS_DIR``."""

MODEL_WEIGHTS_PATH: Final[Path] = ARTIFACTS_DIR / MODEL_WEIGHTS_FILENAME
"""Absolute path of the multi-head network weights."""

PREPROCESSOR_PATH: Final[Path] = ARTIFACTS_DIR / PREPROCESSOR_FILENAME
"""Absolute path of the fitted feature preprocessor."""


def _validate_config() -> None:
    """Reject a taxonomy or numeric setting that later stages cannot trust."""
    if len(RISK_HEADS) != len(set(RISK_HEADS)):
        raise RuntimeError("RISK_HEADS ids must be unique")
    if set(RISK_HEADS) != set(CONDITION_LABELS):
        raise RuntimeError("CONDITION_LABELS keys must match RISK_HEADS")
    if not 0.0 < MC_DROPOUT_RATE < 1.0:
        raise RuntimeError("MC_DROPOUT_RATE must be between 0 and 1")
    if MC_DROPOUT_SAMPLES < 2:
        raise RuntimeError("MC_DROPOUT_SAMPLES must be at least 2")
    if not 0.0 < RISK_THRESHOLD < 1.0:
        raise RuntimeError("RISK_THRESHOLD must be between 0 and 1")
    if MC_UNCERTAINTY_STD_MAX <= 0.0:
        raise RuntimeError("MC_UNCERTAINTY_STD_MAX must be positive")
    condition_ids = tuple(MULTI_LABEL_CONDITIONS)
    if not 6 <= len(condition_ids) <= 8:
        raise RuntimeError("MULTI_LABEL_CONDITIONS must contain 6 to 8 conditions")
    if set(get_args(ConditionId)) != set(condition_ids):
        raise RuntimeError("ConditionId must match MULTI_LABEL_CONDITIONS")
    unknown_heads = set(MULTI_LABEL_CONDITIONS.values()) - set(RISK_HEADS)
    if unknown_heads:
        raise RuntimeError(
            "MULTI_LABEL_CONDITIONS references unknown heads: "
            f"{sorted(unknown_heads)}"
        )
    missing_heads = set(RISK_HEADS) - set(MULTI_LABEL_CONDITIONS.values())
    if missing_heads:
        raise RuntimeError(
            "every risk head must own a condition; "
            f"missing: {sorted(missing_heads)}"
        )


_validate_config()

__all__ = [
    "ARTIFACTS_DIR",
    "BASE_DIR",
    "CONDITION_LABELS",
    "DB_PATH",
    "MC_DROPOUT_RATE",
    "MC_DROPOUT_SAMPLES",
    "MC_UNCERTAINTY_STD_MAX",
    "MODEL_WEIGHTS_FILENAME",
    "MODEL_WEIGHTS_PATH",
    "MULTI_LABEL_CONDITIONS",
    "NUM_RISK_HEADS",
    "PREPROCESSOR_FILENAME",
    "PREPROCESSOR_PATH",
    "RANDOM_SEED",
    "RISK_HEADS",
    "RISK_THRESHOLD",
    "ConditionId",
    "RiskHead",
]
