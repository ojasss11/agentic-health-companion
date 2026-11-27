"""Smoke coverage for storage setup and one scored visit."""

from __future__ import annotations

import gc
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from agent.engine import generate_guidance
from core.config import MULTI_LABEL_CONDITIONS, RISK_HEADS
from core.schemas import AgentGuidance, ExplainabilityResult, SymptomInput
from ml.explain import explain_prediction
from ml.inference import predict_health_risks
from storage.history import init_db


# --- Smoke path: schema, then one predict / explain / guidance pass ----------


class PipelineSmokeTest(unittest.TestCase):
    """init_db, then one predict / explain / guidance pass."""

    def test_init_db_and_one_visit(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            # A temporary file keeps this check off the demo database.
            self._assert_schema(Path(tmp) / "smoke.db")

        symptom = SymptomInput.model_validate(
            {
                "user_profile": {
                    "user_id": "smoke-user",
                    "age": 34,
                    "gender": "female",
                    "chronic_conditions": [],
                    "medications": [],
                    "local_adaptation_enabled": False,
                },
                "symptoms_text": "mild headache after a long workday",
                "severity": 2,
                "duration_days": 1,
                "timestamp": datetime.now(timezone.utc),
            }
        )
        heads, conditions, flags = predict_health_risks(symptom)
        self.assertEqual(tuple(item.head for item in heads), RISK_HEADS)
        self.assertEqual(set(conditions), set(MULTI_LABEL_CONDITIONS))
        self.assertIsInstance(flags, list)
        for probability in conditions.values():
            self.assertGreaterEqual(probability, 0.0)
            self.assertLessEqual(probability, 1.0)
        for head in heads:
            self.assertGreaterEqual(head.probability, 0.0)
            self.assertLessEqual(head.probability, 1.0)
            self.assertGreaterEqual(head.uncertainty_std, 0.0)

        explanation = explain_prediction(symptom, heads, flags)
        self.assertIsInstance(explanation, ExplainabilityResult)
        self.assertEqual(len(explanation.forecast_7d), 7)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in explanation.forecast_7d))
        self.assertGreaterEqual(len(explanation.top_contributions), 1)
        self.assertGreaterEqual(len(explanation.counterfactual_text), 1)

        guidance = generate_guidance(symptom, heads, conditions, explanation)
        self.assertIsInstance(guidance, AgentGuidance)
        self.assertIn(
            guidance.triage_level,
            ("Self-Care", "Consult Doctor", "Emergency"),
        )
        self.assertGreaterEqual(len(guidance.disclaimer), 20)

    def _assert_schema(self, db_path: Path) -> None:
        """Create the tables twice, then require the three history tables."""
        with patch("storage.history.DB_PATH", db_path):
            init_db()
            init_db()
        connection = sqlite3.connect(db_path)
        try:
            names = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        finally:
            connection.close()
        gc.collect()
        self.assertTrue({"user_profiles", "predictions", "feedback"} <= names)


if __name__ == "__main__":
    unittest.main()
