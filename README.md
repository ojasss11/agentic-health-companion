# Agentic Health Companion

Local clinical decision support for one symptom visit. A multi-task network scores cardiovascular, metabolic, respiratory, and general risk, explains what moved the score, and an agentic layer chooses a triage pathway. Visits, feedback, and a fairness summary stay in SQLite on this machine.

This guidance is decision support. It is not a diagnosis or a treatment plan.

## Architecture

Next.js on port 3000 rewrites `/api/*` to FastAPI on port 8000. FastAPI runs the multi-task model, the explainer, and the agentic engine, then reads and writes SQLite. Streamlit on port 8501 calls that same Python pipeline in process, so a Streamlit session does not send HTTP to FastAPI.

```mermaid
flowchart LR
  nextjs["Next.js :3000"] --> api["FastAPI :8000"]
  streamlit["Streamlit :8501"] --> engine["Multi-Task ML and Agentic Engine"]
  api --> engine
  engine --> sqlite[("SQLite")]
```

The engine is `ml.inference`, `ml.explain`, `ml.temporal`, `ml.federated`, and `agent.engine`. The database file is `storage/health_companion.db`.

## Repository layout

```
health-companion/
├── app.py                      Streamlit assessment and history UI
├── package.json                npm run api, frontend, dev, test, train
├── requirements.txt            Python 3.12+ pins, including FastAPI and Uvicorn
├── .streamlit/config.toml
├── agent/
│   └── engine.py               Triage, clarifying question, tests, disclaimer
├── backend/
│   ├── main.py                 FastAPI app, CORS, storage errors
│   └── routes/
│       ├── health.py           Analyze, history, fairness, hospitals, MLOps
│       └── feedback.py         POST /api/feedback
├── core/
│   ├── config.py               Paths, risk heads, Monte Carlo constants
│   └── schemas.py              Pydantic request and response models
├── frontend/
│   ├── next.config.ts          /api rewrite to 127.0.0.1:8000
│   └── src/
│       ├── app/page.tsx        Dashboard
│       ├── app/history/page.tsx
│       ├── app/layout.tsx      Nav, theme boot
│       ├── components/         Cards, charts, voice, hospitals, theme
│       └── lib/                Typed API client and visit presets
├── ml/
│   ├── features.py             122-wide feature row and preprocessor
│   ├── model.py                MultiTaskHealthNet
│   ├── train.py                Synthetic training and incremental_update
│   ├── inference.py            Monte Carlo scoring and medication flags
│   ├── explain.py              Attributions, counterfactual, forecast
│   ├── temporal.py             Attention weights and trend summary
│   ├── federated.py            In-memory FedAvg round
│   └── artifacts/              Gitignored weights and preprocessor
├── storage/
│   └── history.py              Profiles, predictions, feedback, fairness
└── tests/
    └── test_smoke.py           Schema plus one scored visit
```

`ml/artifacts/*.pt`, `ml/artifacts/*.joblib`, and `storage/*.db` are gitignored. The first `predict_health_risks` call trains a small CPU model when those artifacts are missing. `npm run train` fits and saves them on purpose.

## Feature blueprint

All 25 blueprint items are present in this tree. Training rows are synthetic. The federated round clones head weights onto synthetic client cohorts, averages the deltas in memory, and leaves the live checkpoint unchanged. `incremental_update` is the path that replaces the checkpoint, and only for visits whose feedback is confirmed.

| # | Feature | Module | Status |
| --- | --- | --- | --- |
| 1 | Clinical request and response contracts | `core/schemas.py` | Implemented |
| 2 | 122-wide text, profile, history, and lab fusion | `ml/features.py` | Implemented |
| 3 | Temporal pattern and trend detection | `ml/temporal.py` | Implemented |
| 4 | Four risk heads and an eight-label condition head | `ml/model.py` | Implemented |
| 5 | Post-hoc temperature calibration | `ml/train.py` | Implemented |
| 6 | Monte Carlo dropout mean and uncertainty | `ml/inference.py` | Implemented |
| 7 | Per-user local probability adaptation | `ml/inference.py` | Implemented |
| 8 | Three-epoch fine-tune on feedback-confirmed visits | `ml/train.py` | Implemented |
| 9 | Privacy-preserving FedAvg personalization | `ml/federated.py` | Implemented |
| 10 | Rule-based medication interaction flags | `ml/inference.py` | Implemented |
| 11 | Single-pass perturbation attributions | `ml/explain.py` | Implemented |
| 12 | Softmax temporal attention over prior visits | `ml/temporal.py` | Implemented |
| 13 | Counterfactual sentence from the top driver | `ml/explain.py` | Implemented |
| 14 | Anomaly flag for a risk spike or multiple elevated heads | `ml/explain.py` | Implemented |
| 15 | Clamped seven-day risk forecast | `ml/explain.py` | Implemented |
| 16 | Triage: Self-Care, Consult Doctor, or Emergency | `agent/engine.py` | Implemented |
| 17 | Clarifying question when a head is uncertain | `agent/engine.py` | Implemented |
| 18 | Head-specific recommended tests | `agent/engine.py` | Implemented |
| 19 | SQLite profiles, predictions, and feedback | `storage/history.py` | Implemented |
| 20 | Gender by age-bucket fairness grid | `storage/history.py` | Implemented |
| 21 | Analyze, history, prediction, feedback, and fairness API | `backend/routes/health.py`, `backend/routes/feedback.py` | Implemented |
| 22 | Streamlit and Next.js visit workspaces | `app.py`, `frontend/src/app/page.tsx` | Implemented |
| 23 | Browser speech input for the symptom text | `frontend/src/components/VoiceInput.tsx` | Implemented |
| 24 | Nearby hospitals with Overpass, Nominatim, and emergency contacts | `backend/routes/health.py` | Implemented |
| 25 | History charts plus incremental and federated MLOps controls | `frontend/src/app/history/page.tsx` | Implemented |

Feature 12 is computed during `POST /api/analyze` and is not stored on `PredictionRecord`, which has no attention field. Feature 24 also renders in `frontend/src/components/NearbyHospitals.tsx` when triage is Consult Doctor or Emergency. Feature 25 calls `POST /api/retrain` and `POST /api/federated-round`.

## Quick start

Python 3.12 or newer, plus Node.js for the Next.js app. Install once from the repository root:

```bash
python -m pip install -r requirements.txt
npm install --prefix frontend
```

`npm run api` expects the `uvicorn` executable on `PATH` (the Scripts directory of the same Python environment).

Use separate terminals for the long-running servers.

```bash
npm run api
```

FastAPI at http://127.0.0.1:8000. CORS allows http://localhost:3000.

```bash
npm run frontend
```

Next.js at http://localhost:3000. Dashboard is `/`. History and the MLOps card are `/history`.

```bash
npm run dev
```

Streamlit at http://localhost:8501. Symptom Assessment and History & Monitoring are the two tabs.

```bash
npm test
```

Smoke test: SQLite schema, one `predict_health_risks` call, explainability, and guidance.

```bash
npm run train
```

Fits the synthetic corpus and writes `ml/artifacts/`. Re-running keeps the saved checkpoint unless training is forced from Python with `train_and_save(force=True)`.

## API

| Method | Path | Role |
| --- | --- | --- |
| POST | `/api/analyze` | Score one visit and store a `PredictionRecord` |
| GET | `/api/history/{user_id}` | Newest saved visits first |
| GET | `/api/prediction/{record_id}` | One stored visit |
| POST | `/api/feedback` | Rating `1` or `-1` for a stored visit |
| GET | `/api/fairness` | 16-cell gender by age-bucket grid |
| GET | `/api/hospitals` | Nearby places, or three emergency contacts if lookup fails |
| POST | `/api/federated-round` | In-memory FedAvg metrics; checkpoint is not replaced |
| POST | `/api/retrain` | `incremental_update` on stored feedback-confirmed visits |

## Streamlit Community Cloud

Push the repository with the database and model artifacts untracked. Create the app at [share.streamlit.io](https://share.streamlit.io), set the main file to `app.py`, and select Python 3.12 or newer. The first session trains the CPU model because the weights are not in the repository. The free tier is memory-limited, so PyTorch plus that first training run may be too large there. The commands above are the supported way to run the full stack on a normal machine.
