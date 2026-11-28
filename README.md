# Predictive Maintenance Dashboard with Real-Time Alerts

A beginner-friendly demonstration project using simulated industrial sensor data,
a Random Forest classifier, a Streamlit dashboard, and optional email/webhook alerts.

## 1. Requirements
- Python 3.10 or newer
- Internet connection for installing packages

## 2. Run locally (Windows)
Open Command Prompt or VS Code terminal inside this project folder:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The dashboard should open in your browser at `http://localhost:8501`.

## 3. What the project does
- Simulates five sensor metrics: temperature, vibration, pressure, RPM, humidity.
- Creates synthetic historical labels for failure within the next 24 hours.
- Trains a Random Forest binary classifier.
- Displays live simulated readings and predicted failure probability.
- Creates an alert when probability reaches the selected threshold (default 70%).
- Supports optional webhook and SMTP email alerts.
- Includes a Dockerfile for containerized deployment.

## 4. Optional webhook alert
Set `ALERT_WEBHOOK_URL` to a webhook endpoint that accepts a JSON POST body.
The app sends `{"text": "alert message"}` when a machine crosses the threshold.

## 5. Optional email alert (SMTP)
Set these environment variables before starting Streamlit:
- `SMTP_HOST`
- `SMTP_PORT` (default 465)
- `SMTP_USER`
- `SMTP_PASSWORD`
- `ALERT_TO`

For example, use your email provider's SMTP settings and an app password where required.
Never put passwords directly in source code or upload them to GitHub.

## 6. Run with Docker
```bash
docker build -t predictive-maintenance .
docker run --rm -p 8501:8501 predictive-maintenance
```
Open `http://localhost:8501`.

## 7. Important limitations
This is a learning prototype. The data is simulated and the labels are generated
from a synthetic rule, not actual factory history. Its accuracy does not prove
real-world predictive performance. For production use, replace the generated
data with validated, timestamped equipment data and independently evaluate the
model with domain experts.
