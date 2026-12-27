# CIPS - Cricket IPL Prediction System

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT) [![Python: 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/) [![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/) [![React](https://img.shields.io/badge/React-20232A?style=flat&logo=react&logoColor=61DAFB)](https://reactjs.org/) [![Vite](https://img.shields.io/badge/Vite-646CFF?style=flat&logo=vite&logoColor=white)](https://vitejs.dev/) [![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-38B2AC?style=flat&logo=tailwind-css&logoColor=white)](https://tailwindcss.com/) [![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=flat&logo=docker&logoColor=white)](https://www.docker.com/) [![SQLite](https://img.shields.io/badge/sqlite-%2307405e.svg?style=flat&logo=sqlite&logoColor=white)](https://www.sqlite.org/) [![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/) [![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/) [![XGBoost](https://img.shields.io/badge/XGBoost-EB5424?style=flat)](https://xgboost.ai/) [![Ruff](https://img.shields.io/badge/Ruff-FCC21B?style=flat&logo=ruff&logoColor=black)](https://beta.ruff.rs/docs/) [![Mypy](https://img.shields.io/badge/Mypy-blue?style=flat)](http://mypy-lang.org/) [![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=flat&logo=pytest&logoColor=white)](https://docs.pytest.org/)

During a run chase, "who is actually winning?" is usually a commentator's gut call. CIPS answers it with a number: enter the teams, ground, score, wickets and overs, and it returns each side's chance of winning, ball by ball. On matches it had never seen, it names the eventual winner about **79%** of the time — rising to **83%** in the closing five overs, when the game is tightest and the audience most engaged. That makes it usable for a live scoreboard graphic, a second-screen app, or any fan following a chase. Every prediction is timestamped and stored, so each call can be checked against what actually happened.

A **FastAPI** backend serves a **Logistic Regression** classifier inside a **scikit-learn Pipeline**, so encoding and features apply identically at training and inference. Trained on **100,508 deliveries from 426 IPL matches** (2008–2019), it was chosen over Random Forest, Gradient Boosting and XGBoost on a **match-grouped split**, where no match appears in both training and test. It lifts accuracy **+54.7% over always backing the chasing team** and **+29.3% over the standard run-rate heuristic**, answering in **9 ms** from a 3 KB model. Predictions persist via **SQLModel** into SQLite; a **React/Vite/Tailwind** frontend calls the API; **Ruff**, **Mypy**, **Pytest** and **Docker**-based CI keep it reproducible. Full results and limitations: **[Model Card](#model-card)**.

[![Project demo video](https://github.com/user-attachments/assets/f5a8305e-a504-4148-865d-e6ff3bf21784)](https://github.com/user-attachments/assets/f5a8305e-a504-4148-865d-e6ff3bf21784)

![Project Screenshot](https://github.com/user-attachments/assets/328b5109-61d2-4e6e-bc1e-25bd1e7e6a1e)

---

## Project Structure

```text
CIPS/
├── .github/                      # CI/CD Workflows
│   └── workflows/
│       └── main.yml
│             
├── backend/                      
│   ├── app/                      # Application Package
│   │   ├── __init__.py
│   │   ├── main.py               # FastAPI Entry Point
│   │   ├── db.py                 # Database Configuration
│   │   ├── models.py             # Data Models (Pydantic & SQLModel)
│   │   ├── api/                  # API Layer
│   │   │   ├── __init__.py
│   │   │   └── endpoints.py      # predict endpoint with logic & logging
│   │   ├── core/                 # Core Infrastructure
│   │   │   ├── __init__.py
│   │   │   ├── config.py         # App Settings & Environment Variables
│   │   │   └── logging_config.py # Structured Logging System
│   │   ├── ml_model/             # Machine Learning Artifacts
│   │   │   └── pipe.pkl          # Serialized ML Pipeline
│   │   ├── services/             # Background & ML Services
│   │   │   ├── data_collection.py # Dataset fetching & loading
│   │   │   ├── evaluate.py        # Evaluation harness (metrics, charts, report)
│   │   │   ├── model_evaluation.py # Model training & metric reporting
│   │   │   └── preprocessing.py   # Complex data transformation pipelines
│   │   └── utils/                # Utility Functions
│   │       └── eda.py            # Exploratory Data Analysis & Visualization
│   ├── data/                     # Data Storage
│   │   ├── cips.db               # SQLite Database for Prediction History
│   │   ├── deliveries.csv        # Historical Ball-by-Ball Data
│   │   └── matches.csv           # Historical Match Summaries
│   ├── logs/                     # Application Logs
│   │   └── app.log               
│   ├── notebook/                 # Research & Development
│   │   └── experiment.ipynb      
│   ├── reports/                  # Generated Evaluation Output
│   │   ├── metrics.json          # All metrics, machine-readable
│   │   ├── evaluation.md         # Full evaluation report
│   │   ├── random_split/         # Same report under the row-level split
│   │   └── *.png                 # ROC, calibration & confusion matrix
│   ├── tests/                    # Backend Testing Suite
│   │   ├── conftest.py           # Headless matplotlib backend for tests
│   │   ├── test_api.py           # API Integration Tests
│   │   ├── test_db.py            # Database Logic Tests
│   │   ├── test_endpoints_fail.py # ML Failure Scenario Tests
│   │   ├── test_evaluate.py      # Evaluation Harness Tests
│   │   ├── test_services.py      # Preprocessing & Service Logic Tests
│   │   └── test_utils.py         # EDA Utility Tests
│   ├── Dockerfile                # Dockerfile
│   ├── pyproject.toml            # Python Tooling Config
│   ├── requirements.txt          # Dependencies
│   └── setup.py                  # Package Metadata
│
├── frontend/                     # Frontend Root (Vite + React)
│   ├── src/
│   │   ├── components/           # Reusable UI components
│   │   │   ├── Footer.jsx
│   │   │   └── PredictionForm.jsx # Main Prediction Interface
│   │   ├── pages/                # High-level Pages
│   │   │   └── Home.jsx
│   │   ├── services/             # Frontend APIs
│   │   │   └── api.js            
│   │   ├── App.jsx               # Application Layout
│   │   ├── constants.js          
│   │   ├── main.jsx              # React DOM Entry
│   │   └── index.css
│   ├── public/                   # Static Assets
│   ├── Dockerfile                # Frontend Dockerfile
│   ├── package.json              # NPM Dependencies & Scripts
│   ├── tailwind.config.js        # Design System Config
│   └── vite.config.js            # Build Tool Config
│
├── docker-compose.yml            # Multi-container orchestration
├── .gitignore                    
├── demo.png                       # Project Picture
├── demo.mp4                       # Project Video
├── LICENSE                       
├── README.md                     
└── run.py                        # Main Execution Script
```

---

## Model Architecture
```mermaid
graph TD
    A["deliveries.csv + matches.csv"] --> B["preprocessing.py<br/>2nd innings, DL filter, team names"]
    B --> C["Features<br/>runs_left, balls_left, wickets, crr, rrr"]
    C --> D["Split by match_id<br/>no match in both sides"]
    D --> E["model_evaluation.py<br/>train Logistic Regression"]
    D --> F["evaluate.py<br/>compare 5 models + 2 baselines"]
    F --> G["reports/<br/>metrics.json, evaluation.md, charts"]
    E --> H["pipe.pkl<br/>OneHotEncoder + LogisticRegression"]
    H --> I["FastAPI /predict<br/>predict_proba"]
    I --> J["React frontend"]
    I --> K["SQLite audit trail"]
```

---

## Dataset
IPL Match Data (2008-2020) containing:
- 800+ matches
- 10+ features including:
  - Batting/Bowling teams
  - Current score
  - Wickets fallen
  - Overs completed
  - Venue information

Dataset available at: [Kaggle IPL Dataset](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020)

---

## Feature Engineering

The preprocessing engine turns raw ball-by-ball rows into the nine features the model sees:

- **Batting / Bowling Teams**: Categorical encoding of participants.
- **City**: Venue factor for home/away advantage.
- **Runs Left**: Target minus current score.
- **Balls Left**: Remaining balls in the 2nd innings.
- **Wickets Left**: Crucial factor for the chasing team's stability.
- **Current Run Rate (CRR)**: Performance indicator.
- **Required Run Rate (RRR)**: Pressure indicator.
- **Target**: The first-innings total being chased.

Model details, training data and measured results are in the [Model Card](#model-card).

---

### Training Data

IPL ball-by-ball history, 2008–2019 ([Kaggle](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020)).

| | |
|---|---|
| Deliveries after preprocessing | 100,508 |
| Matches | 426 |
| Teams | 8 |
| Train / test | 80,418 rows (340 matches) / 20,090 rows (86 matches) |
| Class balance | Chasing team won 53.5% of rows |

Filters applied: second innings only, Duckworth-Lewis matches dropped, `balls_left == 0` dropped. Franchise renames normalised (Deccan Chargers → Sunrisers Hyderabad, Delhi Daredevils → Delhi Capitals).

### Evaluation

Split by `match_id` — no match contributes rows to both train and test.

```bash
cd backend
python -m app.services.evaluate            # match-grouped split (default)
python -m app.services.evaluate --cv 5     # add 5-fold cross-validation
python -m app.services.evaluate --split random
```

Writes `backend/reports/` → `metrics.json`, `evaluation.md`.

#### Results

Held-out test set: 20,090 deliveries across 86 unseen matches. Lower is better for log loss; higher for the other five.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Log loss |
|---|---|---|---|---|---|---|
| Baseline — majority class | 0.5123 | 0.5123 | 1.0000 | 0.6775 | 0.5000 | 0.6928 |
| Baseline — run-rate rule | 0.6129 | 0.5977 | 0.7481 | 0.6645 | — | — |
| **Logistic Regression** | **0.7924** | 0.8150 | 0.7693 | **0.7915** | **0.8883** | **0.4202** |
| Decision Tree | 0.7771 | 0.7849 | 0.7782 | 0.7815 | 0.8278 | 1.2953 |
| Random Forest | 0.7696 | 0.8220 | 0.7024 | 0.7575 | 0.8641 | 0.5246 |
| Gradient Boosting | 0.7562 | 0.8202 | 0.6714 | 0.7384 | 0.8607 | 0.5313 |
| XGBoost | 0.7497 | 0.8351 | 0.6373 | 0.7229 | 0.8553 | 0.6626 |

#### Accuracy by stage of the chase

| Phase | Deliveries | Accuracy | Log loss |
|---|---|---|---|
| 16–20 overs left | 5,226 | 0.7599 | 0.4878 |
| 11–15 overs left | 5,314 | 0.7926 | 0.4178 |
| 6–10 overs left | 5,174 | 0.7951 | 0.4058 |
| 1–5 overs left | 4,352 | **0.8279** | **0.3591** |

#### Split sensitivity

Accuracy under the match-grouped split vs a row-level random split, which places deliveries from the same match on both sides:

| Model | Match-grouped | Row-level random |
|---|---|---|
| Logistic Regression | 0.7924 | 0.8202 |
| Decision Tree | 0.7771 | 0.8497 |
| Random Forest | 0.7696 | 0.9911 |
| Gradient Boosting | 0.7562 | 0.9742 |
| XGBoost | **0.7497** | **0.9970** |

Every number reported in this README uses the match-grouped column.

### Serving

Single-row `predict_proba`, as the API calls it, over 200 runs.

| | |
|---|---|
| Latency p50 | 9.4 ms |
| Latency p95 | 13.5 ms |
| Model size | 3 KB (XGBoost pipeline: 827 KB) |

---

## Operations Guide

### 1. Running the Project Locally
The easiest way is using the root `run.py` script:
```bash
# 1. Install Backend Deps
pip install -r backend/requirements.txt

# 2. Setup Frontend
cd frontend && npm install && cd ..

# 3. Start Both
python run.py
```

### 2. Testing

**Using PowerShell (Windows):**
```powershell
# From the project root (CIPS/)
$env:PYTHONPATH="."; pytest backend/tests/ --cov=backend/app --cov-report=term-missing
```

**Alternative (Recommended):**
Install the backend in editable mode once, and then you can run `pytest` from anywhere without setting `PYTHONPATH`.
```bash
pip install -e backend
pytest backend/tests/
```

### 3. Docker Deployment
Standard containerized workflow:
```bash
# Build & Run via Compose
docker-compose up --build

# Backend only
docker build -t cips-backend -f backend/Dockerfile .
docker run -p 8000:8000 cips-backend
```

### 4. CI/CD (GitHub Actions)
Our `main.yml` automatically performs:
- **Linting & Formatting**: Using `Ruff`.
- **Type Checking**: Using `Mypy`.
- **Integrated Tests**: Runs `pytest` inside the built Docker container.
- **Docker Build**: Verifies image integrity.

---

## Tech Stack

- **Backend**: Python 3.9, FastAPI, SQLModel, Uvicorn.
- **ML**: Scikit-learn, Pandas, XGBoost, Numpy.
- **Frontend**: React 18, Vite, Tailwind CSS, DaisyUI.
- **Quality**: Ruff (Linter/Formatter), Mypy (Types), Pytest (Testing).
- **Environment**: Docker, Docker Compose, GitHub Actions.

---

## Author

**Md Emon Hasan**  
**Email:** emon.mlengineer@gmail.com
**Portfolio:** [Md-Emon-Hasan](https://emonlabs-ai.hitechparks.com)
**WhatsApp:** [+8801834363533](https://wa.me/8801834363533)  
**GitHub:** [Md-Emon-Hasan](https://github.com/Md-Emon-Hasan)  
**LinkedIn:** [Md Emon Hasan](https://www.linkedin.com/in/md-emon-hasan-695483237)  
**Facebook:** [Md Emon Hasan](https://www.facebook.com/mdemon.hasan2001/)