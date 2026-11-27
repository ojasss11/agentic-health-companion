"""Streamlit presentation app for symptom triage and visit monitoring.

The sidebar edits the profile, labs, and demo presets. Symptom Assessment
validates one visit, scores it, explains it, stores it, and keeps the
latest result in ``st.session_state``. History & Monitoring charts that
user's saved risk, anomalies, prior visits, and the fairness summary.
"""

from __future__ import annotations

import html
import math
import uuid
from datetime import datetime, timedelta, timezone

import plotly.graph_objects as go
import streamlit as st
from pydantic import ValidationError

from agent.engine import generate_guidance
from core.config import RISK_HEADS, RISK_THRESHOLD
from core.schemas import (
    ExplainabilityResult,
    FeedbackCreate,
    HeadPrediction,
    PredictionRecord,
    SymptomInput,
)
from ml.explain import explain_prediction
from ml.inference import load_artifacts, predict_health_risks
from storage.history import (
    FairnessDemographicSummary,
    HistoryStoreError,
    get_fairness_demographics_summary,
    get_user_history,
    init_db,
    save_feedback,
    save_prediction,
    upsert_user_profile,
)

st.set_page_config(page_title="Agentic Health Companion", layout="wide")

# --- Demo presets and session defaults ---------------------------------------

_GENDERS: tuple[str, ...] = ("female", "male", "other", "unknown")
_MAX_SYMPTOM_CHARS = 4000
_BANNER_COLORS: dict[str, tuple[str, str, str]] = {
    "Emergency": ("#FDECEC", "#7A1020", "#E7B4BC"),
    "Consult Doctor": ("#FFF6E8", "#7A4E00", "#E6D0A3"),
    "Self-Care": ("#E7F5F1", "#0F6E56", "#B7DDD2"),
}
_DEFAULTS: dict[str, object] = {
    "user_id": "demo-user",
    "age": 40,
    "gender": "female",
    "chronic_conditions": "",
    "medications": "",
    "local_adaptation_enabled": False,
    "labs_enabled": False,
    "glucose_mg_dl": "",
    "systolic_bp": "",
    "diastolic_bp": "",
    "heart_rate_bpm": "",
    "spo2_pct": "",
    "crp_mg_l": "",
    "symptoms_text": "",
    "severity": 3,
    "duration_days": 1,
    "clarifying_answer": "",
    "form_error": None,
    "assessment": None,
    "pending_reanalysis": False,
    "run_analysis_now": False,
}
_PRESETS: dict[str, dict[str, object]] = {
    "low": {
        "user_id": "demo-low",
        "age": 34,
        "gender": "female",
        "chronic_conditions": "",
        "medications": "",
        "local_adaptation_enabled": False,
        "labs_enabled": False,
        "glucose_mg_dl": "",
        "systolic_bp": "",
        "diastolic_bp": "",
        "heart_rate_bpm": "",
        "spo2_pct": "",
        "crp_mg_l": "",
        "symptoms_text": "mild headache after a long workday",
        "severity": 2,
        "duration_days": 1,
    },
    "uncertain": {
        "user_id": "demo-uncertain",
        "age": 48,
        "gender": "male",
        "chronic_conditions": "",
        "medications": "acetaminophen",
        "local_adaptation_enabled": False,
        "labs_enabled": False,
        "glucose_mg_dl": "",
        "systolic_bp": "",
        "diastolic_bp": "",
        "heart_rate_bpm": "",
        "spo2_pct": "",
        "crp_mg_l": "",
        "symptoms_text": (
            "brief lightheadedness when standing up too fast and increased "
            "thirst with fatigue after meals"
        ),
        "severity": 5,
        "duration_days": 4,
    },
    "emergency": {
        "user_id": "demo-emergency",
        "age": 67,
        "gender": "male",
        "chronic_conditions": "atrial fibrillation",
        "medications": "metoprolol",
        "local_adaptation_enabled": False,
        "labs_enabled": True,
        "glucose_mg_dl": "",
        "systolic_bp": "168",
        "diastolic_bp": "98",
        "heart_rate_bpm": "112",
        "spo2_pct": "",
        "crp_mg_l": "",
        "symptoms_text": "crushing chest pain radiating to the left arm with sweating",
        "severity": 8,
        "duration_days": 1,
    },
}


# --- Cached startup ----------------------------------------------------------


@st.cache_resource(show_spinner="Preparing local storage...")
def _initialize_database() -> bool:
    """Create the SQLite tables once per Streamlit process."""
    init_db()
    return True


@st.cache_resource(show_spinner="Loading the clinical model...")
def _load_model_artifacts() -> tuple[object, object]:
    """Load the preprocessor and network once per Streamlit process."""
    return load_artifacts()


# --- Session state -----------------------------------------------------------
# Preset buttons and the follow-up answer write widget keys before those
# widgets are created. Streamlit rejects a widget-key write after the widget.


def _ensure_session() -> None:
    """Fill widget keys that the user has not set yet."""
    for key, value in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _apply_preset(name: str) -> None:
    """Copy one demo visit into session state before the widgets render."""
    for key, value in _PRESETS[name].items():
        st.session_state[key] = value
    st.session_state.clarifying_answer = ""
    st.session_state.form_error = None
    st.session_state.assessment = None


def _queue_reanalysis() -> None:
    """Ask the next run to append the answer and score the visit again."""
    st.session_state.pending_reanalysis = True


def _consume_pending_answer() -> None:
    """Append a follow-up answer before the symptom box is created."""
    if not st.session_state.get("pending_reanalysis"):
        return
    st.session_state.pending_reanalysis = False
    answer = str(st.session_state.get("clarifying_answer", "")).strip()
    if not answer:
        st.session_state.form_error = "Enter an answer before re-analyzing."
        return
    base = str(st.session_state.get("symptoms_text", "")).strip()
    combined = f"{base}\n{answer}".strip()
    if len(combined) > _MAX_SYMPTOM_CHARS:
        st.session_state.form_error = "The symptom text would exceed 4000 characters."
        return
    st.session_state.symptoms_text = combined
    st.session_state.clarifying_answer = ""
    st.session_state.form_error = None
    st.session_state.run_analysis_now = True


# --- Visit validation and stored record --------------------------------------


def _split_terms(value: str) -> list[str]:
    """Split a comma-separated field into stripped, unique entries."""
    terms: list[str] = []
    seen: set[str] = set()
    for raw in value.split(","):
        item = raw.strip()
        if not item:
            continue
        key = item.casefold()
        if key in seen:
            continue
        seen.add(key)
        terms.append(item)
    return terms


def _optional_int(value: str, label: str) -> int | None:
    """Parse a blank or whole-number lab field."""
    cleaned = value.strip()
    if not cleaned:
        return None
    if not cleaned.isdecimal():
        raise ValueError(f"{label} must be a whole number.")
    return int(cleaned)


def _optional_float(value: str, label: str) -> float | None:
    """Parse a blank or finite decimal lab field."""
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        number = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


def _format_validation(exc: ValidationError) -> str:
    """Flatten Pydantic errors into one readable sentence."""
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error["loc"])
        message = str(error["msg"])
        parts.append(f"{location}: {message}" if location else message)
    return " ".join(parts) if parts else "The visit could not be validated."


def _ordered_heads(heads: list[HeadPrediction]) -> list[HeadPrediction]:
    """Return one prediction per risk head in config order."""
    by_name = {item.head: item for item in heads}
    missing = [name for name in RISK_HEADS if name not in by_name]
    if missing:
        raise ValueError(f"The model did not return every risk head: {', '.join(missing)}.")
    return [by_name[name] for name in RISK_HEADS]


def _run_analysis() -> None:
    """Validate the form, score the visit, and store the prediction."""
    try:
        symptom = _symptom_from_form()
        upsert_user_profile(symptom.user_profile)
        priors = get_user_history(symptom.user_profile.user_id)
        with st.spinner("Analyzing symptoms..."):
            raw_heads, conditions, flags = predict_health_risks(symptom, priors)
            heads = _ordered_heads(list(raw_heads))
            explainability = explain_prediction(symptom, heads, flags, priors)
            guidance = generate_guidance(symptom, heads, conditions, explainability)
            record = _prediction_record(symptom, heads, conditions, explainability, guidance)
            save_prediction(record)
    except ValidationError as exc:
        st.session_state.form_error = _format_validation(exc)
        return
    except (HistoryStoreError, ValueError) as exc:
        st.session_state.form_error = str(exc)
        return
    st.session_state.form_error = None
    st.session_state.assessment = {
        "record_id": record.record_id,
        "heads": heads,
        "conditions": conditions,
        "explainability": explainability,
        "guidance": guidance,
        "feedback": None,
    }


def _symptom_from_form() -> SymptomInput:
    """Build a validated visit from stripped session-state fields."""
    user_id = str(st.session_state.user_id).strip()
    symptoms = str(st.session_state.symptoms_text).strip()
    if not user_id:
        raise ValueError("Enter a user id.")
    if not symptoms:
        raise ValueError("Enter a symptom description.")
    labs: dict[str, float | int] = {}
    if st.session_state.labs_enabled:
        glucose = _optional_float(str(st.session_state.glucose_mg_dl), "Glucose")
        systolic = _optional_int(str(st.session_state.systolic_bp), "Systolic blood pressure")
        diastolic = _optional_int(str(st.session_state.diastolic_bp), "Diastolic blood pressure")
        heart_rate = _optional_int(str(st.session_state.heart_rate_bpm), "Heart rate")
        spo2 = _optional_float(str(st.session_state.spo2_pct), "Oxygen saturation")
        crp = _optional_float(str(st.session_state.crp_mg_l), "CRP")
        if glucose is not None:
            labs["glucose_mg_dl"] = glucose
        if systolic is not None:
            labs["systolic_bp"] = systolic
        if diastolic is not None:
            labs["diastolic_bp"] = diastolic
        if heart_rate is not None:
            labs["heart_rate_bpm"] = heart_rate
        if spo2 is not None:
            labs["spo2_pct"] = spo2
        if crp is not None:
            labs["crp_mg_l"] = crp
    return SymptomInput.model_validate(
        {
            "user_profile": {
                "user_id": user_id,
                "age": int(st.session_state.age),
                "gender": str(st.session_state.gender).strip(),
                "chronic_conditions": _split_terms(str(st.session_state.chronic_conditions)),
                "medications": _split_terms(str(st.session_state.medications)),
                "local_adaptation_enabled": bool(st.session_state.local_adaptation_enabled),
            },
            "symptoms_text": symptoms,
            "severity": int(st.session_state.severity),
            "duration_days": int(st.session_state.duration_days),
            "labs": labs,
            "timestamp": datetime.now(timezone.utc),
        }
    )


def _prediction_record(
    symptom: SymptomInput,
    heads: list[HeadPrediction],
    conditions: dict[str, float],
    explainability: ExplainabilityResult,
    guidance: object,
) -> PredictionRecord:
    """Assemble the stored record from the scored visit."""
    probabilities = [item.probability for item in heads]
    uncertainties = [item.uncertainty_std for item in heads]
    return PredictionRecord(
        record_id=f"rec-{uuid.uuid4().hex[:20]}",
        user_id=symptom.user_profile.user_id,
        timestamp=symptom.timestamp,
        symptoms_text=symptom.symptoms_text,
        severity=symptom.severity,
        head_predictions=heads,
        condition_probabilities=conditions,
        max_risk=max(probabilities),
        mean_uncertainty=sum(uncertainties) / len(uncertainties),
        explainability=explainability,
        guidance=guidance,
    )


def _record_feedback(rating: int) -> str | None:
    """Save one thumbs vote for the current prediction."""
    assessment = st.session_state.assessment
    if not isinstance(assessment, dict) or assessment.get("feedback") is not None:
        return None
    try:
        save_feedback(FeedbackCreate(record_id=str(assessment["record_id"]), rating=rating))
    except ValidationError as exc:
        return _format_validation(exc)
    except HistoryStoreError as exc:
        return str(exc)
    assessment["feedback"] = rating
    return None


# --- Symptom assessment ------------------------------------------------------


def _render_sidebar() -> None:
    """Profile, optional labs, and the three demo presets."""
    with st.sidebar:
        st.header("Profile")
        st.text_input("User ID", key="user_id")
        st.number_input("Age", min_value=0, max_value=120, step=1, key="age")
        st.selectbox("Gender", list(_GENDERS), key="gender")
        st.text_input(
            "Chronic conditions",
            key="chronic_conditions",
            placeholder="Comma-separated",
        )
        st.text_input(
            "Medications",
            key="medications",
            placeholder="Comma-separated",
        )
        st.checkbox(
            "Local adaptation enabled",
            key="local_adaptation_enabled",
            help="Nudge probabilities slightly toward this user's saved visits.",
        )
        st.divider()
        st.header("Labs")
        labs_enabled = st.checkbox("Include lab values", key="labs_enabled")
        if labs_enabled:
            st.text_input("Glucose (mg/dL)", key="glucose_mg_dl", placeholder="Optional")
            st.text_input("Systolic BP (mmHg)", key="systolic_bp", placeholder="Optional")
            st.text_input("Diastolic BP (mmHg)", key="diastolic_bp", placeholder="Optional")
            st.text_input("Heart rate (bpm)", key="heart_rate_bpm", placeholder="Optional")
            st.text_input("SpO2 (%)", key="spo2_pct", placeholder="Optional")
            st.text_input("CRP (mg/L)", key="crp_mg_l", placeholder="Optional")
        else:
            st.caption("Labs stay omitted until this is turned on.")
        st.divider()
        st.header("Demo presets")
        st.caption("Presets fill the form. Analyze scores the visit.")
        st.button(
            "Low Risk",
            on_click=_apply_preset,
            args=("low",),
            width="stretch",
        )
        st.button(
            "High Uncertainty",
            on_click=_apply_preset,
            args=("uncertain",),
            width="stretch",
        )
        st.button(
            "Emergency Cardio",
            on_click=_apply_preset,
            args=("emergency",),
            width="stretch",
        )


def _render_results() -> None:
    """Draw the stored assessment in presentation sections."""
    assessment = st.session_state.assessment
    if not isinstance(assessment, dict):
        return
    guidance = assessment["guidance"]
    heads: list[HeadPrediction] = assessment["heads"]
    explainability: ExplainabilityResult = assessment["explainability"]
    _render_banner(guidance.triage_level, guidance.confidence_note, guidance.care_pathway)
    metric_columns = st.columns(4, gap="small")
    for column, head in zip(metric_columns, heads, strict=True):
        column.metric(head.label, f"{head.probability:.0%}")
        state = "Elevated" if head.is_elevated else f"Below {RISK_THRESHOLD:.2f}"
        spread = f"SD {head.uncertainty_std:.2f}"
        if head.is_uncertain:
            spread = f"Uncertain · {spread}"
        column.caption(f"{state} · {spread}")
    risk_column, detail_column = st.columns(2, gap="medium")
    with risk_column:
        with st.container(border=True):
            st.markdown("**Risk heads**")
            st.plotly_chart(_risk_head_chart(heads), width="stretch")
            st.caption(
                "Error bars are the Monte Carlo standard deviation. "
                f"The dashed line is the elevated threshold at {RISK_THRESHOLD:.2f}."
            )
    with detail_column:
        with st.container(border=True):
            st.markdown("**Conditions**")
            _render_condition_pills(assessment["conditions"])
            st.markdown("**Recommended tests**")
            _render_test_pills(list(guidance.recommended_tests))
            if guidance.clarifying_question:
                st.markdown("**Clarifying question**")
                st.info(guidance.clarifying_question)
                # A form submits the answer with the button, before the next run appends it.
                with st.form("clarifying_answer_form"):
                    st.text_input(
                        "Your answer",
                        key="clarifying_answer",
                        placeholder="Add the missing detail",
                    )
                    st.form_submit_button(
                        "Re-analyze with Answer",
                        type="primary",
                        on_click=_queue_reanalysis,
                    )
    driver_column, pathway_column = st.columns(2, gap="medium")
    with driver_column:
        with st.container(border=True):
            st.markdown("**What moved the risk**")
            st.plotly_chart(_contribution_chart(explainability), width="stretch")
            st.caption("Bars to the right increase the top-head risk. Bars to the left decrease it.")
    with pathway_column:
        with st.container(border=True):
            st.markdown("**Counterfactual**")
            st.info(explainability.counterfactual_text)
            if explainability.med_interaction_flags:
                for flag in explainability.med_interaction_flags:
                    st.warning(flag)
            else:
                st.caption("No medication interaction flags for this visit.")
            st.markdown(
                "<div class='disclaimer'>"
                f"{html.escape(guidance.disclaimer)}</div>",
                unsafe_allow_html=True,
            )
            st.caption(f"Saved as {assessment['record_id']}")
            left, right = st.columns(2)
            feedback_error = None
            if left.button("👍 Helpful", width="stretch"):
                feedback_error = _record_feedback(1)
            if right.button("👎 Not helpful", width="stretch"):
                feedback_error = _record_feedback(-1)
            if feedback_error:
                st.error(feedback_error)
            if assessment.get("feedback") == 1:
                st.caption("Thanks. The helpful vote was saved.")
            elif assessment.get("feedback") == -1:
                st.caption("Thanks. The not-helpful vote was saved.")


def _render_banner(level: str, note: str, pathway: str) -> None:
    """Show the triage level, why it was chosen, and the next step."""
    background, foreground, border = _BANNER_COLORS.get(level, _BANNER_COLORS["Self-Care"])
    st.markdown(
        (
            f"<div class='triage-banner' style='background:{background};"
            f"color:{foreground};border-color:{border}'>"
            "<div class='triage-kicker'>Triage</div>"
            f"<div class='triage-title'>{html.escape(level)}</div>"
            f"<p>{html.escape(note)}</p>"
            f"<p><strong>Next step.</strong> {html.escape(pathway)}</p>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


# --- Charts and presentation chrome ------------------------------------------


def _risk_head_chart(heads: list[HeadPrediction]) -> go.Figure:
    """Four risk probabilities with uncertainty bars and the elevated threshold."""
    labels = [head.label for head in heads]
    probabilities = [head.probability for head in heads]
    spreads = [head.uncertainty_std for head in heads]
    colors = ["#9B2335" if head.is_elevated else "#0F6E56" for head in heads]
    ceiling = max(1.0, max(prob + spread for prob, spread in zip(probabilities, spreads, strict=True)))
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=probabilities,
            error_y={
                "type": "data",
                "array": spreads,
                "visible": True,
                "color": "#3D4C57",
                "thickness": 1.5,
                "width": 5,
            },
            marker_color=colors,
            customdata=spreads,
            hovertemplate="%{x}<br>%{y:.0%} ± %{customdata:.2f}<extra></extra>",
        )
    )
    figure.add_hline(
        y=RISK_THRESHOLD,
        line_dash="dash",
        line_color="#7A4E00",
        line_width=1.5,
        annotation_text=f"Threshold {RISK_THRESHOLD:.2f}",
        annotation_position="top left",
        annotation_font_color="#7A4E00",
    )
    figure.update_layout(
        margin={"l": 8, "r": 8, "t": 28, "b": 8},
        height=320,
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#14202B", "family": "sans-serif"},
        yaxis={
            "range": [0, min(1.2, ceiling + 0.04)],
            "tickformat": ".0%",
            "title": "Probability",
        },
        xaxis={"title": ""},
    )
    return figure


def _render_condition_pills(conditions: dict[str, float]) -> None:
    """Show every condition probability as a colored pill, highest first."""
    ranked = sorted(conditions.items(), key=lambda item: item[1], reverse=True)
    chips: list[str] = []
    for condition_id, probability in ranked:
        tone = "pill-condition-high" if probability >= RISK_THRESHOLD else "pill-condition"
        label = f"{condition_id.replace('_', ' ').title()} {probability:.0%}"
        chips.append(f"<span class='pill {tone}'>{html.escape(label)}</span>")
    st.markdown(f"<div class='pill-row'>{''.join(chips)}</div>", unsafe_allow_html=True)


def _render_test_pills(tests: list[str]) -> None:
    """Show recommended tests as pills."""
    if not tests:
        st.caption("No confirmatory tests suggested for this visit.")
        return
    chips = "".join(f"<span class='pill pill-test'>{html.escape(test)}</span>" for test in tests)
    st.markdown(f"<div class='pill-row'>{chips}</div>", unsafe_allow_html=True)


def _render_architecture() -> None:
    """Collapsed summary of the scoring pipeline for a live walkthrough."""
    with st.expander("System & ML Architecture", expanded=False):
        st.markdown(
            """
            **Features.** The visit text, profile, optional labs, and this user's prior visits
            become one 122-wide row: 96 TF-IDF terms plus scaled age, gender, chronic and
            medication counts, history flags, severity, duration, prior-visit stats, and six
            labs with a measured or missing flag.

            **Model.** A shared backbone feeds four risk heads (cardiovascular, metabolic,
            respiratory, general) and eight condition labels. Temperature scaling calibrates
            the logits. Fifty Monte Carlo dropout passes produce each head's mean probability
            and standard deviation. When local adaptation is on, probabilities move 15% of the
            way toward this user's saved visits.

            **Explanation.** One deterministic perturbation of the leading head ranks the
            feature impacts, writes a counterfactual, flags an anomaly, and projects risk
            across the next seven days.

            **Triage.** Maximum risk, uncertainty, severity, chest-pain red flags, anomalies,
            and medication flags choose Self-Care, Consult Doctor, or Emergency, plus one
            clarifying question when a head is uncertain.

            **Memory.** The profile, prediction, and feedback are stored in SQLite. History
            charts saved maximum risk with the latest seven-day projection. The fairness
            table counts predictions by the profile's current gender and age bucket.
            """
        )


def _contribution_chart(explainability: ExplainabilityResult) -> go.Figure:
    """Horizontal impact bars, with the largest absolute impact at the top."""
    rows = list(reversed(explainability.top_contributions))
    labels = [_feature_label(item.feature) for item in rows]
    impacts = [item.impact for item in rows]
    colors = ["#9B2335" if impact > 0 else "#0F6E56" for impact in impacts]
    figure = go.Figure(
        go.Bar(
            x=impacts,
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>impact %{x:.3f}<extra></extra>",
        )
    )
    figure.update_layout(
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        height=340,
        xaxis_title="Impact on the top risk head",
        yaxis_title="",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#14202B", "family": "sans-serif"},
    )
    figure.update_xaxes(zeroline=True, zerolinecolor="#D5DEE0")
    return figure


def _feature_label(feature: str) -> str:
    """Show a symptom term or a readable clinical name."""
    if feature.startswith("symptom_tfidf__"):
        return feature.removeprefix("symptom_tfidf__")
    return feature.replace("_", " ")


def _inject_styles() -> None:
    """Presentation styling: tighter page, hero, cards, and pills."""
    st.markdown(
        """
        <style>
        [data-testid="stMainBlockContainer"] {
            padding-top: 1.35rem !important;
            padding-bottom: 1.6rem !important;
            max-width: 1240px;
        }
        .hero {
            background: linear-gradient(135deg, #0F6E56 0%, #147864 58%, #1C6B84 100%);
            color: #F7FBFA;
            border-radius: 16px;
            padding: 1.05rem 1.35rem 0.95rem 1.35rem;
            margin: 0 0 0.75rem 0;
            box-shadow: 0 10px 24px rgba(15, 110, 86, 0.16);
        }
        .hero-kicker {
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            opacity: 0.82;
        }
        .hero-title {
            margin-top: 0.12rem;
            font-size: 1.85rem;
            font-weight: 680;
            line-height: 1.15;
            color: #FFFFFF;
        }
        .hero-subtitle {
            margin-top: 0.28rem;
            color: #E7F5F1;
            font-size: 1rem;
        }
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #D5E4DF;
            border-radius: 14px;
            padding: 0.7rem 0.85rem 0.45rem 0.85rem;
            box-shadow: 0 1px 2px rgba(20, 32, 43, 0.05);
        }
        [data-testid="stMetricLabel"] {
            color: #3D4C57;
        }
        [data-testid="stMetricValue"] {
            color: #14202B;
            font-size: 1.55rem;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin: 0.15rem 0 0.85rem 0;
        }
        .pill {
            display: inline-block;
            border-radius: 999px;
            padding: 0.28rem 0.72rem;
            font-size: 0.84rem;
            font-weight: 640;
            line-height: 1.35;
            border: 1px solid transparent;
        }
        .pill-condition {
            background: #E7F5F1;
            color: #0F6E56;
            border-color: #B7DDD2;
        }
        .pill-condition-high {
            background: #FDECEC;
            color: #7A1020;
            border-color: #E7B4BC;
        }
        .pill-test {
            background: #FFF6E8;
            color: #7A4E00;
            border-color: #E6D0A3;
        }
        .triage-banner {
            border: 1px solid;
            border-radius: 12px;
            padding: 1.05rem 1.2rem 0.4rem 1.2rem;
            margin: 0.15rem 0 0.85rem 0;
        }
        .triage-kicker {
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            opacity: 0.8;
        }
        .triage-title {
            font-size: 1.7rem;
            font-weight: 650;
            margin: 0.1rem 0 0.4rem 0;
        }
        .disclaimer {
            margin-top: 0.8rem;
            padding: 0.8rem 1rem;
            border-radius: 8px;
            background: #EEF2F1;
            color: #3D4C57;
            font-size: 0.95rem;
        }
        .anomaly-row {
            margin: 0.35rem 0 0.7rem 0;
            padding: 0.7rem 0.9rem;
            border: 1px solid #E7B4BC;
            border-radius: 10px;
            background: #FDECEC;
            color: #14202B;
        }
        .anomaly-badge {
            display: inline-block;
            margin-right: 0.45rem;
            padding: 0.08rem 0.5rem;
            border-radius: 999px;
            background: #7A1020;
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 650;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }
        .anomaly-reason {
            margin-top: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --- History and monitoring --------------------------------------------------


def _render_monitoring() -> None:
    """Chart saved risk, list anomalies and visits, then show fairness."""
    st.subheader("History & Monitoring")
    user_id = str(st.session_state.user_id).strip()
    shown_id = user_id or "this profile"
    st.caption(f"Saved visits for {shown_id}. Times are UTC.")
    records, history_error = _load_history(user_id)
    if history_error:
        st.error(history_error)
    elif not records:
        with st.container(border=True):
            st.info("No saved visits for this user yet. Analyze a symptom visit to start the timeline.")
    else:
        chart_column, alert_column = st.columns([1.45, 1], gap="medium")
        with chart_column:
            with st.container(border=True):
                st.plotly_chart(_history_chart(records), width="stretch")
                st.caption(
                    "The solid line is saved maximum risk. "
                    "The dashed line is the 7-day projection from the latest visit."
                )
        with alert_column:
            with st.container(border=True):
                _render_anomalies(records)
        _render_history_table(records)
    with st.container(border=True):
        _render_fairness()


def _load_history(user_id: str) -> tuple[list[PredictionRecord], str | None]:
    """Load one user's visits, or a message when the id cannot be queried."""
    if not user_id:
        return [], "Enter a user id to load visit history."
    try:
        return get_user_history(user_id), None
    except ValidationError as exc:
        return [], _format_validation(exc)
    except (HistoryStoreError, TypeError, ValueError) as exc:
        return [], str(exc)


def _history_chart(records: list[PredictionRecord]) -> go.Figure:
    """Saved maximum risk, oldest first, plus the latest 7-day projection."""
    ordered = list(reversed(records))
    observed_x = [_as_utc_naive(item.timestamp) for item in ordered]
    observed_y = [item.max_risk for item in ordered]
    triage = [item.guidance.triage_level for item in ordered]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=observed_x,
            y=observed_y,
            mode="lines+markers",
            name="Saved max risk",
            customdata=triage,
            line={"color": "#0F6E56", "width": 2.5},
            marker={"size": 9, "color": "#0F6E56"},
            hovertemplate=(
                "%{x|%Y-%m-%d %H:%M} UTC<br>max risk %{y:.0%}<br>%{customdata}<extra></extra>"
            ),
        )
    )
    flagged = [item for item in ordered if item.explainability.anomaly_detected]
    if flagged:
        figure.add_trace(
            go.Scatter(
                x=[_as_utc_naive(item.timestamp) for item in flagged],
                y=[item.max_risk for item in flagged],
                mode="markers",
                name="Anomaly",
                marker={
                    "size": 14,
                    "symbol": "diamond-open",
                    "color": "#7A1020",
                    "line": {"width": 2},
                },
                hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>anomaly %{y:.0%}<extra></extra>",
            )
        )
    latest = records[0]
    anchor = _as_utc_naive(latest.timestamp)
    forecast_x = [anchor] + [anchor + timedelta(days=day) for day in range(1, 8)]
    forecast_y = [latest.max_risk, *latest.explainability.forecast_7d]
    figure.add_trace(
        go.Scatter(
            x=forecast_x,
            y=forecast_y,
            mode="lines+markers",
            name="7-day projection",
            line={"color": "#7A4E00", "width": 2.5, "dash": "dash"},
            marker={"size": 8, "symbol": "diamond", "color": "#7A4E00"},
            hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>projected %{y:.0%}<extra></extra>",
        )
    )
    figure.update_layout(
        margin={"l": 8, "r": 8, "t": 36, "b": 8},
        height=380,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#14202B", "family": "sans-serif"},
        hovermode="x unified",
        yaxis={"range": [0, 1], "tickformat": ".0%", "title": "Maximum risk"},
        xaxis={"title": "Time (UTC)"},
    )
    return figure


def _render_anomalies(records: list[PredictionRecord]) -> None:
    """Show a badge and reason for every flagged visit, newest first."""
    st.subheader("Anomaly alerts")
    flagged = [item for item in records if item.explainability.anomaly_detected]
    if not flagged:
        st.caption("No anomaly flags in these saved visits.")
        return
    for record in flagged:
        reason = record.explainability.anomaly_reason or "Anomaly flagged."
        stamp = _format_timestamp(record.timestamp)
        st.markdown(
            "<div class='anomaly-row'>"
            "<span class='anomaly-badge'>Anomaly</span>"
            f"{html.escape(stamp)} · {html.escape(record.guidance.triage_level)}"
            f"<div class='anomaly-reason'>{html.escape(reason)}</div>"
            "</div>",
            unsafe_allow_html=True,
        )


def _render_history_table(records: list[PredictionRecord]) -> None:
    """Expandable table of timestamp, triage, risk, conditions, and guidance."""
    rows = [
        {
            "Timestamp": _format_timestamp(record.timestamp),
            "Triage": record.guidance.triage_level,
            "Max risk": f"{record.max_risk:.0%}",
            "Conditions": _condition_summary(record),
            "Guidance": record.guidance.care_pathway,
        }
        for record in records
    ]
    with st.expander(f"Prior visits ({len(rows)})", expanded=True):
        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            column_config={
                "Timestamp": st.column_config.TextColumn("Timestamp", width="medium"),
                "Triage": st.column_config.TextColumn("Triage", width="small"),
                "Max risk": st.column_config.TextColumn("Max risk", width="small"),
                "Conditions": st.column_config.TextColumn("Conditions", width="large"),
                "Guidance": st.column_config.TextColumn("Guidance", width="large"),
            },
        )


def _render_fairness() -> None:
    """Show the full gender-by-age-bucket prediction summary."""
    st.subheader("Fairness & Bias")
    st.caption(
        "Prediction counts and average maximum risk for every gender and age bucket. "
        "A dash means that group has no saved visits. Age and gender follow each profile's current values."
    )
    try:
        summaries = get_fairness_demographics_summary()
    except HistoryStoreError as exc:
        st.error(str(exc))
        return
    st.dataframe(
        [_fairness_row(item) for item in summaries],
        hide_index=True,
        width="stretch",
        column_config={
            "Gender": st.column_config.TextColumn("Gender", width="small"),
            "Age bucket": st.column_config.TextColumn("Age bucket", width="small"),
            "Predictions": st.column_config.NumberColumn("Predictions", width="small"),
            "Average max risk": st.column_config.TextColumn("Average max risk", width="small"),
        },
    )


def _fairness_row(item: FairnessDemographicSummary) -> dict[str, str | int]:
    """Format one fairness cell for the summary table."""
    average = "—" if item.avg_max_risk is None else f"{item.avg_max_risk:.0%}"
    return {
        "Gender": item.gender.title(),
        "Age bucket": item.age_bucket,
        "Predictions": item.prediction_count,
        "Average max risk": average,
    }


def _condition_summary(record: PredictionRecord) -> str:
    """List leading conditions, keeping every condition at or above 0.50."""
    ranked = sorted(
        record.condition_probabilities.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    leading = [item for item in ranked if item[1] >= 0.50]
    chosen = leading or ranked[:1]
    return ", ".join(
        f"{condition_id.replace('_', ' ').title()} {probability:.0%}"
        for condition_id, probability in chosen
    )


def _format_timestamp(value: datetime) -> str:
    """Format an aware timestamp as UTC minute text."""
    return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _as_utc_naive(value: datetime) -> datetime:
    """Drop the offset after converting to UTC so the chart axis stays in UTC."""
    return value.astimezone(timezone.utc).replace(tzinfo=None)


# --- Page entry --------------------------------------------------------------


def main() -> None:
    """Render the profile sidebar, symptom assessment, and monitoring tab."""
    _initialize_database()
    _load_model_artifacts()
    _ensure_session()
    _consume_pending_answer()
    _inject_styles()
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Clinical decision support</div>
            <div class="hero-title">Agentic Health Companion</div>
            <div class="hero-subtitle">Score a visit, explain the risk, and review saved visits.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_architecture()
    _render_sidebar()
    assessment_tab, monitoring_tab = st.tabs(["Symptom Assessment", "History & Monitoring"])
    with assessment_tab:
        symptom_column, course_column = st.columns([1.4, 1], gap="medium")
        with symptom_column:
            with st.container(border=True):
                st.markdown("**Symptoms**")
                st.text_area(
                    "Symptoms",
                    key="symptoms_text",
                    height=148,
                    placeholder="Describe what the person is feeling.",
                    label_visibility="collapsed",
                )
        with course_column:
            with st.container(border=True):
                st.markdown("**Course**")
                st.slider("Severity", min_value=1, max_value=10, key="severity")
                st.number_input(
                    "Duration (days)",
                    min_value=0,
                    max_value=120 * 365,
                    step=1,
                    key="duration_days",
                )
                analyze = st.button("Analyze", type="primary", width="stretch")
        if analyze or st.session_state.pop("run_analysis_now", False):
            _run_analysis()
        if st.session_state.form_error:
            st.error(str(st.session_state.form_error))
        _render_results()
    with monitoring_tab:
        _render_monitoring()


main()
