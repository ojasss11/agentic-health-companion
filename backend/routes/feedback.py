"""Feedback route.

``POST /api/feedback`` stores one ``FeedbackCreate`` against an existing
prediction. Several rows may belong to the same record.
"""

from __future__ import annotations

from fastapi import APIRouter

from core.schemas import FeedbackCreate
from storage.history import save_feedback

router = APIRouter(prefix="/api", tags=["feedback"])


@router.post("/feedback", response_model=FeedbackCreate, status_code=201)
def create_feedback(feedback: FeedbackCreate) -> FeedbackCreate:
    """Append feedback for a stored prediction."""
    save_feedback(feedback)
    return feedback
