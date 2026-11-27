"""SQLite history for profiles, predictions, and feedback.

Each public call opens its own connection, enables foreign keys, and
commits or rolls back through a context manager. Prediction bodies are
stored as the validated JSON from ``PredictionRecord``. Indexed columns
are copied from that same object.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final, Literal

from pydantic import ConfigDict, TypeAdapter

from core.config import DB_PATH
from core.schemas import (
    EntityId,
    FeedbackCreate,
    Gender,
    PredictionRecord,
    UserProfile,
)

_SCHEMA_VERSION: Final[int] = 1
_MAX_HISTORY_LIMIT: Final[int] = 500
_PAYLOAD_RISK_TOLERANCE: Final[float] = 1e-6

AgeBucketLabel = Literal["0-17", "18-39", "40-64", "65-120"]


@dataclass(frozen=True, slots=True)
class _AgeBucket:
    """Inclusive age range used by the fairness summary."""

    label: AgeBucketLabel
    minimum_age: int
    maximum_age: int


_AGE_BUCKETS: Final[tuple[_AgeBucket, ...]] = (
    _AgeBucket("0-17", 0, 17),
    _AgeBucket("18-39", 18, 39),
    _AgeBucket("40-64", 40, 64),
    _AgeBucket("65-120", 65, 120),
)
_GENDERS: Final[tuple[Gender, ...]] = ("female", "male", "other", "unknown")
_BUCKET_LABELS: Final[frozenset[str]] = frozenset(bucket.label for bucket in _AGE_BUCKETS)
_ENTITY_ID: Final[TypeAdapter[str]] = TypeAdapter(
    EntityId,
    config=ConfigDict(strict=True),
)


class HistoryStoreError(Exception):
    """Raised when a write breaks a history invariant."""


@dataclass(frozen=True, slots=True)
class FairnessDemographicSummary:
    """Prediction volume and mean ``max_risk`` for one gender and age bucket.

    ``prediction_count`` counts stored predictions, so a person with three
    records contributes three. ``avg_max_risk`` is ``None`` when the count
    is zero. Age and gender come from the current user profile.
    """

    gender: Gender
    age_bucket: AgeBucketLabel
    prediction_count: int
    avg_max_risk: float | None


# --- Public store ------------------------------------------------------------


def init_db() -> None:
    """Create the database file, tables, and indexes when they are absent.

    The call is safe to repeat. Every other public function also ensures
    the schema before it reads or writes.
    """
    with _connect():
        return


def upsert_user_profile(profile: UserProfile) -> None:
    """Insert a profile or replace its mutable fields for the same user id."""
    _require_instance(profile, UserProfile)
    payload = profile.model_dump(mode="json")
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO user_profiles (
                user_id,
                age,
                gender,
                chronic_conditions_json,
                medications_json,
                local_adaptation_enabled,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                age = excluded.age,
                gender = excluded.gender,
                chronic_conditions_json = excluded.chronic_conditions_json,
                medications_json = excluded.medications_json,
                local_adaptation_enabled = excluded.local_adaptation_enabled,
                updated_at = excluded.updated_at
            """,
            (
                payload["user_id"],
                payload["age"],
                payload["gender"],
                json.dumps(payload["chronic_conditions"], ensure_ascii=False),
                json.dumps(payload["medications"], ensure_ascii=False),
                int(payload["local_adaptation_enabled"]),
                _utc_stamp(datetime.now(timezone.utc)),
            ),
        )


def get_user_profile(user_id: str) -> UserProfile | None:
    """Return the stored profile, or ``None`` when the user id is absent."""
    identity = _require_entity_id(user_id)
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT
                user_id,
                age,
                gender,
                chronic_conditions_json,
                medications_json,
                local_adaptation_enabled
            FROM user_profiles
            WHERE user_id = ?
            """,
            (identity,),
        ).fetchone()
    if row is None:
        return None
    return _profile_from_row(row)


def save_prediction(record: PredictionRecord) -> None:
    """Append one immutable prediction.

    The user profile must already exist. A repeated ``record_id`` is rejected.
    """
    _require_instance(record, PredictionRecord)
    payload_json = record.model_dump_json()
    with _connect() as connection:
        profile = connection.execute(
            "SELECT 1 FROM user_profiles WHERE user_id = ?",
            (record.user_id,),
        ).fetchone()
        if profile is None:
            raise HistoryStoreError(f"No user profile for user_id {record.user_id}")
        try:
            connection.execute(
                """
                INSERT INTO predictions (
                    record_id,
                    user_id,
                    timestamp,
                    max_risk,
                    triage_level,
                    payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.record_id,
                    record.user_id,
                    _utc_stamp(record.timestamp),
                    record.max_risk,
                    record.guidance.triage_level,
                    payload_json,
                ),
            )
        except sqlite3.IntegrityError as exc:
            detail = str(exc).lower()
            if "unique" in detail:
                raise HistoryStoreError(
                    f"Prediction {record.record_id} already exists"
                ) from exc
            if "foreign key" in detail:
                raise HistoryStoreError(
                    f"No user profile for user_id {record.user_id}"
                ) from exc
            raise HistoryStoreError(
                f"Prediction {record.record_id} was rejected by the database"
            ) from exc


def get_user_history(user_id: str, limit: int = 50) -> list[PredictionRecord]:
    """Return newest predictions first for one user.

    ``limit`` must be an integer from 1 through 500. An unknown user
    returns an empty list.
    """
    identity = _require_entity_id(user_id)
    row_limit = _require_limit(limit)
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT record_id, user_id, max_risk, triage_level, payload_json
            FROM predictions
            WHERE user_id = ?
            ORDER BY timestamp DESC, record_id DESC
            LIMIT ?
            """,
            (identity, row_limit),
        ).fetchall()
    return [_record_from_row(row) for row in rows]


def list_predictions() -> list[PredictionRecord]:
    """Return every stored prediction, oldest first."""
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT record_id, user_id, max_risk, triage_level, payload_json
            FROM predictions
            ORDER BY timestamp ASC, record_id ASC
            """
        ).fetchall()
    return [_record_from_row(row) for row in rows]


def list_feedback() -> list[FeedbackCreate]:
    """Return every feedback row, oldest first."""
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT record_id, rating, comment
            FROM feedback
            ORDER BY feedback_id ASC
            """
        ).fetchall()
    return [
        FeedbackCreate.model_validate(
            {
                "record_id": row["record_id"],
                "rating": row["rating"],
                "comment": row["comment"],
            }
        )
        for row in rows
    ]


def get_prediction_by_id(record_id: str) -> PredictionRecord | None:
    """Return one prediction, or ``None`` when the record id is absent."""
    identity = _require_entity_id(record_id)
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT record_id, user_id, max_risk, triage_level, payload_json
            FROM predictions
            WHERE record_id = ?
            """,
            (identity,),
        ).fetchone()
    if row is None:
        return None
    return _record_from_row(row)


def save_feedback(feedback: FeedbackCreate) -> None:
    """Append feedback for an existing prediction.

    Several feedback rows may belong to one record. The comment is stored
    as SQL NULL when it was omitted.
    """
    _require_instance(feedback, FeedbackCreate)
    with _connect() as connection:
        prediction = connection.execute(
            "SELECT 1 FROM predictions WHERE record_id = ?",
            (feedback.record_id,),
        ).fetchone()
        if prediction is None:
            raise HistoryStoreError(
                f"No prediction for record_id {feedback.record_id}"
            )
        connection.execute(
            """
            INSERT INTO feedback (record_id, rating, comment, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                feedback.record_id,
                feedback.rating,
                feedback.comment,
                _utc_stamp(datetime.now(timezone.utc)),
            ),
        )


def get_fairness_demographics_summary() -> tuple[FairnessDemographicSummary, ...]:
    """Count predictions and average ``max_risk`` for every gender and age bucket.

    The grid always contains 16 rows. Groups with no predictions have a
    count of zero and ``avg_max_risk`` of ``None``. Buckets use the
    profile's current age and gender.
    """
    case_sql, case_params = _age_bucket_case()
    with _connect() as connection:
        rows = connection.execute(
            f"""
            SELECT
                profiles.gender AS gender,
                {case_sql} AS age_bucket,
                COUNT(predictions.record_id) AS prediction_count,
                AVG(predictions.max_risk) AS avg_max_risk
            FROM predictions
            INNER JOIN user_profiles AS profiles
                ON profiles.user_id = predictions.user_id
            GROUP BY profiles.gender, age_bucket
            """,
            case_params,
        ).fetchall()
    return _fill_fairness_grid(rows)


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """Open ``DB_PATH``, apply the schema, then commit or roll back."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=5.0, isolation_level=None)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA journal_mode = WAL")
        foreign_keys = connection.execute("PRAGMA foreign_keys").fetchone()
        if foreign_keys is None or int(foreign_keys[0]) != 1:
            raise HistoryStoreError("SQLite foreign keys could not be enabled")
        connection.execute("BEGIN IMMEDIATE")
        try:
            _ensure_schema(connection)
            yield connection
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
    finally:
        connection.close()


def _ensure_schema(connection: sqlite3.Connection) -> None:
    """Create version 1 tables when the database has not been initialized."""
    version_row = connection.execute("PRAGMA user_version").fetchone()
    version = 0 if version_row is None else int(version_row[0])
    if version == _SCHEMA_VERSION:
        return
    if version > _SCHEMA_VERSION:
        raise HistoryStoreError(
            f"Database schema version {version} is newer than {_SCHEMA_VERSION}"
        )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS user_profiles (
            user_id TEXT PRIMARY KEY,
            age INTEGER NOT NULL CHECK (age >= 0 AND age <= 120),
            gender TEXT NOT NULL CHECK (
                gender IN ('female', 'male', 'other', 'unknown')
            ),
            chronic_conditions_json TEXT NOT NULL,
            medications_json TEXT NOT NULL,
            local_adaptation_enabled INTEGER NOT NULL CHECK (
                local_adaptation_enabled IN (0, 1)
            ),
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            record_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            max_risk REAL NOT NULL CHECK (max_risk >= 0.0 AND max_risk <= 1.0),
            triage_level TEXT NOT NULL CHECK (
                triage_level IN ('Self-Care', 'Consult Doctor', 'Emergency')
            ),
            payload_json TEXT NOT NULL CHECK (length(payload_json) > 0),
            FOREIGN KEY (user_id) REFERENCES user_profiles (user_id)
                ON DELETE RESTRICT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback (
            feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_id TEXT NOT NULL,
            rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
            comment TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (record_id) REFERENCES predictions (record_id)
                ON DELETE RESTRICT
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_predictions_user_id ON predictions (user_id)"
    )
    # Lexical order matches time order because every stamp is fixed-width UTC.
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_predictions_timestamp ON predictions (timestamp)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_predictions_max_risk ON predictions (max_risk)"
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_predictions_triage_level
        ON predictions (triage_level)
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_feedback_record_id ON feedback (record_id)"
    )
    connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")


def _require_instance(value: object, expected: type[object]) -> None:
    """Reject a dict or other stand-in for a schema model."""
    if not isinstance(value, expected):
        raise TypeError(f"expected {expected.__name__}, received {type(value).__name__}")


def _require_entity_id(value: str) -> str:
    """Return a schema-valid id, or raise ``ValidationError`` / ``TypeError``."""
    if not isinstance(value, str):
        raise TypeError("id must be a string")
    return _ENTITY_ID.validate_python(value)


def _require_limit(limit: int) -> int:
    """Accept an integer limit from 1 through ``_MAX_HISTORY_LIMIT``."""
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit must be an int")
    if not 1 <= limit <= _MAX_HISTORY_LIMIT:
        raise ValueError(f"limit must be between 1 and {_MAX_HISTORY_LIMIT}")
    return limit


# --- UTC index keys ----------------------------------------------------------


def _utc_stamp(value: datetime) -> str:
    """Format an aware datetime as sortable UTC text with microsecond precision.

    The indexed column is ``YYYY-MM-DDTHH:MM:SS.ffffffZ``. Fixed width and the
    trailing ``Z`` make SQLite text order the same as time order. The JSON
    payload keeps the original offset.
    """
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError("timestamp must include a timezone offset")
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _profile_from_row(row: sqlite3.Row) -> UserProfile:
    """Rebuild a profile from columns and validate it again on the way out."""
    return UserProfile.model_validate(
        {
            "user_id": row["user_id"],
            "age": row["age"],
            "gender": row["gender"],
            "chronic_conditions": json.loads(row["chronic_conditions_json"]),
            "medications": json.loads(row["medications_json"]),
            "local_adaptation_enabled": bool(row["local_adaptation_enabled"]),
        }
    )


def _record_from_row(row: sqlite3.Row) -> PredictionRecord:
    """Load a prediction and require the indexed columns to match the payload."""
    record = PredictionRecord.model_validate_json(row["payload_json"])
    if record.record_id != row["record_id"] or record.user_id != row["user_id"]:
        raise HistoryStoreError(
            f"Prediction {row['record_id']} payload does not match its key columns"
        )
    if record.guidance.triage_level != row["triage_level"]:
        raise HistoryStoreError(
            f"Prediction {row['record_id']} triage_level does not match its payload"
        )
    stored_risk = float(row["max_risk"])
    if abs(record.max_risk - stored_risk) > _PAYLOAD_RISK_TOLERANCE:
        raise HistoryStoreError(
            f"Prediction {row['record_id']} max_risk does not match its payload"
        )
    return record


def _age_bucket_case() -> tuple[str, tuple[int | str, ...]]:
    """Build a parameterized CASE expression from ``_AGE_BUCKETS``."""
    clauses: list[str] = []
    params: list[int | str] = []
    for bucket in _AGE_BUCKETS:
        clauses.append("WHEN profiles.age BETWEEN ? AND ? THEN ?")
        params.extend((bucket.minimum_age, bucket.maximum_age, bucket.label))
    sql = "CASE " + " ".join(clauses) + " ELSE NULL END"
    return sql, tuple(params)


def _fill_fairness_grid(
    rows: list[sqlite3.Row],
) -> tuple[FairnessDemographicSummary, ...]:
    """Expand aggregate rows into the full gender-by-bucket grid."""
    found: dict[tuple[str, str], tuple[int, float | None]] = {}
    for row in rows:
        gender = str(row["gender"])
        bucket = row["age_bucket"]
        if bucket is None or gender not in _GENDERS or bucket not in _BUCKET_LABELS:
            raise HistoryStoreError(
                "A prediction fell outside the fairness gender and age buckets"
            )
        count = int(row["prediction_count"])
        average = None if row["avg_max_risk"] is None else float(row["avg_max_risk"])
        found[(gender, str(bucket))] = (count, average)
    summaries: list[FairnessDemographicSummary] = []
    for gender in _GENDERS:
        for bucket in _AGE_BUCKETS:
            count, average = found.get((gender, bucket.label), (0, None))
            summaries.append(
                FairnessDemographicSummary(
                    gender=gender,
                    age_bucket=bucket.label,
                    prediction_count=count,
                    avg_max_risk=average,
                )
            )
    return tuple(summaries)


__all__ = [
    "AgeBucketLabel",
    "FairnessDemographicSummary",
    "HistoryStoreError",
    "get_fairness_demographics_summary",
    "get_prediction_by_id",
    "list_feedback",
    "list_predictions",
    "get_user_history",
    "get_user_profile",
    "init_db",
    "save_feedback",
    "save_prediction",
    "upsert_user_profile",
]
