# Data Center Cooling Failure Prediction Using ANN

An end-to-end predictive maintenance project for estimating server inlet temperature 30 and 60 minutes ahead, identifying cooling risk, and presenting monitoring information through an API and React dashboard.

> **Readiness:** This is an experimental demonstration, not an operational forecasting system. The only included dataset is synthetic, and the trained ANN performs worse than a persistence baseline on its chronological synthetic holdout. Do not use its forecasts for real cooling decisions. Representative real sensor data and operational validation are required.

## Technology

- Python, Pandas, NumPy, Scikit-learn
- TensorFlow/Keras ANN
- FastAPI, Pydantic, SQLAlchemy
- PostgreSQL
- React, Vite, Tailwind CSS, Recharts
- MQTT, Mosquitto
- MLflow, Docker, Prometheus, Grafana

## Project structure

```text
data-center-cooling-predictor/
├── alerts/
├── backend/
├── data/raw/
├── data/processed/
├── data/synthetic/
├── data/predictions/
├── deployment/
├── frontend/
├── ml/
├── mlops/
├── monitoring/
├── mqtt/
├── notebooks/
└── tests/
```

## Phase 1: Environment setup

Python 3.11 is recommended for TensorFlow compatibility.

```powershell
cd "data-center-cooling-predictor"
$venv = Join-Path $env:LOCALAPPDATA "venvs\data-center-cooling-predictor-py311"
py -3.11 -m venv $venv
& "$venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
copy .env.example .env
```

Frontend setup (Node.js 24 LTS):

```powershell
cd frontend
npm install
npm run dev
```

Docker setup (when Docker Desktop is running):

```powershell
docker compose up --build
```

The local `.env.example` uses SQLite so the API can run without a PostgreSQL service. Docker Compose overrides `DATABASE_URL` to use its PostgreSQL service.

## Phase 2: Dataset instructions

Place a real, licensed dataset in `data/raw/`. The validator reports schema and data-quality issues; it does not silently rename or invent columns.

Current local data inventory:

- `data/synthetic/cooling_sensors_synthetic.csv` is the only dataset present; no real source datasets are included in `data/raw/`.
- It contains 5,000 synthetic rows sampled every 5 minutes, 10 sensor features, two future-temperature targets, and a `data_source=synthetic` label on every row.
- The 30-minute and 60-minute target columns have 6 and 12 missing values at the end of the series respectively, because future labels are unavailable past the final observation.
- The proposal report describes compressor pressure in PSI, while the synthetic schema names `compressor_pressure_bar`. Confirm and convert units only from real dataset documentation before combining sources.

Candidate public data sources for future investigation include:

- UCI Machine Learning Repository data-center/server telemetry collections
- Numenta Anomaly Benchmark (NAB), when applicable to time-series anomaly work
- Public cloud-provider infrastructure datasets and accompanying data dictionaries

Use an appropriate dataset only after reviewing its license, schema, units, timestamp frequency, and target availability. A server-temperature target must be available or derived from a documented timestamp-shifted temperature series.

Generate demo-only data:

```powershell
python ml/generate_synthetic_dataset.py
python ml/data_validation.py data/synthetic/cooling_sensors_synthetic.csv
```

The synthetic file is simulated and must never be presented as operational data.

## Current evaluation status

The configured 12-step, 10-feature ANN was evaluated on a chronological holdout from the synthetic dataset. On this holdout, ANN MAE was 2.684 C at 30 minutes and 2.794 C at 60 minutes; the persistence baseline MAE was 0.206 C and 0.229 C respectively. The ANN is retained as an experimental pipeline example, not selected as a useful forecaster. These figures describe only this synthetic run and are not real-world performance claims.

## Expected features

| Feature | Units |
|---|---|
| server_inlet_temperature_c | deg C |
| server_outlet_temperature_c | deg C |
| room_humidity_percent | percent |
| airflow_rate_cfm | CFM |
| cooling_power_kw | kW |
| it_equipment_power_kw | kW |
| compressor_pressure_bar | bar |
| fan_speed_rpm | RPM |
| outside_temperature_c | deg C |
| cooling_setpoint_c | deg C |

## Model training

Use Python 3.11 for TensorFlow compatibility:

```powershell
$venv = Join-Path $env:LOCALAPPDATA "venvs\data-center-cooling-predictor-py311"
& "$venv\Scripts\Activate.ps1"
python ml/generate_synthetic_dataset.py
python -m ml.training.train
python -c "from ml.evaluation.evaluate import evaluate_ann; print(evaluate_ann('ml/artifacts/ann_model.keras','ml/artifacts/scaler.joblib','data/synthetic/cooling_sensors_synthetic.csv','ml/artifacts/evaluation'))"
```

Training outputs and evaluation files are written only to `ml/artifacts/` and `ml/artifacts/evaluation/`.

## Backend

```powershell
copy .env.example .env
uvicorn backend.app.main:app --env-file .env --reload --port 8000
```

Open:

- API docs: `http://localhost:8000/docs`
- Health: `http://localhost:8000/health`
- Database health: `http://localhost:8000/db-health`
- Prometheus: `http://localhost:8000/prometheus`

API endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Application status |
| GET | `/health` | Service health |
| POST | `/predict` | Predict 30/60-minute temperature |
| GET | `/predictions` | Prediction history |
| GET | `/sensors` | Sensor history |
| GET | `/alerts` | Cooling alerts |
| GET | `/metrics` | Stored model metrics |

The prediction endpoint returns HTTP 503 until a trained `ann_model.keras` and matching scaler exist.

The dashboard has separate Overview, Live Sensors, Temperature Prediction, Cooling Health, Risk Alerts, Historical Analytics, and Model Performance views. It polls the API every five seconds and labels sensor sources as simulated or real.

## MQTT simulator

Train the ANN first so predictions can be generated. Start Mosquitto, then run each command in its own PowerShell terminal:

```powershell
python -m mqtt.mqtt_subscriber
```

```powershell
python -m mqtt.mqtt_publisher
```

Both MQTT processes label every reading as `synthetic`. The publisher defaults to one message every 300 seconds and advances the synthetic timestamp by the configured five-minute sampling interval per message. Set `MQTT_PUBLISH_INTERVAL_SECONDS` lower for an accelerated demo clock; 12 samples are needed before the first forecast. Real hardware ingest must use an explicit real-data validation and authentication path.

## Docker

Set secrets in `.env`, including `POSTGRES_PASSWORD` and `GRAFANA_ADMIN_PASSWORD`.

```powershell
docker compose up --build
```

Services:

- Frontend: `http://localhost:5173`
- Backend: `http://localhost:8000`
- PostgreSQL: `localhost:5432`
- MQTT: `localhost:1883`
- MLflow: `http://localhost:5000`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`

Stop services:

```powershell
docker compose down
```

## Testing

```powershell
python -m pytest tests -q
```

The validator also supports common aliases and reports unmapped fields rather than guessing.