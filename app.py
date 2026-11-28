import os
import random
import smtplib
import time
from datetime import datetime
from email.message import EmailMessage

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="Predictive Maintenance", page_icon="🛠️", layout="wide")

MODEL_PATH = "maintenance_model.joblib"
FEATURES = ["temperature", "vibration", "pressure", "rpm", "humidity"]

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)["model"]

def create_sensor_reading(machine_id):
    """Generate one simulated live sensor reading."""
    abnormal = random.random() < 0.22
    if abnormal:
        values = {
            "temperature": random.uniform(82, 112),
            "vibration": random.uniform(7.0, 12.5),
            "pressure": random.choice([random.uniform(45, 65), random.uniform(140, 165)]),
            "rpm": random.uniform(650, 950),
            "humidity": random.uniform(65, 90),
        }
    else:
        values = {
            "temperature": random.uniform(48, 76),
            "vibration": random.uniform(1.0, 5.0),
            "pressure": random.uniform(85, 118),
            "rpm": random.uniform(1250, 1750),
            "humidity": random.uniform(30, 65),
        }
    values["machine_id"] = machine_id
    values["timestamp"] = datetime.now()
    return values

def send_alert(machine_id, probability):
    """Optional webhook and SMTP email. Configure secrets as environment variables."""
    message = (
        f"Predictive Maintenance Alert: {machine_id} has "
        f"{probability:.1%} predicted failure probability within 24 hours."
    )

    webhook_url = os.getenv("ALERT_WEBHOOK_URL")
    if webhook_url:
        try:
            requests.post(webhook_url, json={"text": message}, timeout=5)
        except requests.RequestException as exc:
            st.warning(f"Webhook alert failed: {exc}")

    smtp_host = os.getenv("SMTP_HOST")
    smtp_user = os.getenv("SMTP_USER")
    smtp_password = os.getenv("SMTP_PASSWORD")
    alert_to = os.getenv("ALERT_TO")
    if all([smtp_host, smtp_user, smtp_password, alert_to]):
        try:
            email = EmailMessage()
            email["Subject"] = f"Machine failure risk alert: {machine_id}"
            email["From"] = smtp_user
            email["To"] = alert_to
            email.set_content(message)
            with smtplib.SMTP_SSL(smtp_host, int(os.getenv("SMTP_PORT", "465"))) as server:
                server.login(smtp_user, smtp_password)
                server.send_message(email)
        except Exception as exc:
            st.warning(f"Email alert failed: {exc}")

model = load_model()
st.title("🛠️ Predictive Maintenance Dashboard")
st.caption("Simulated industrial sensor monitoring • 24-hour machine failure prediction")

if model is None:
    st.error("Model file not found. Run `python train_model.py` first, then restart the app.")
    st.stop()

with st.sidebar:
    st.header("Dashboard settings")
    threshold = st.slider("Alert threshold", 0.10, 0.95, 0.70, 0.05)
    refresh_seconds = st.selectbox("Refresh interval", [2, 3, 5, 10], index=1)
    st.caption("Demo mode: sensor readings are simulated, not connected to real equipment.")
    if st.button("Clear alert history"):
        st.session_state.alerts = []
        st.session_state.last_alert_time = {}
        st.rerun()

if "history" not in st.session_state:
    st.session_state.history = []
if "alerts" not in st.session_state:
    st.session_state.alerts = []
if "last_alert_time" not in st.session_state:
    st.session_state.last_alert_time = {}

# Refresh the dashboard periodically.
st_autorefresh(interval=refresh_seconds * 1000, key="sensor_refresh")

machines = ["M-101", "M-102", "M-103", "M-104", "M-105"]
new_rows = []
for machine in machines:
    row = create_sensor_reading(machine)
    x = pd.DataFrame([{k: row[k] for k in FEATURES}])
    probability = float(model.predict_proba(x)[0, 1])
    row["failure_probability"] = probability
    row["status"] = "CRITICAL" if probability >= threshold else "HEALTHY"
    new_rows.append(row)

    # Avoid sending repeated alerts for the same machine more than once per 60 seconds.
    now = time.time()
    previous = st.session_state.last_alert_time.get(machine, 0)
    if probability >= threshold and now - previous >= 60:
        alert = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "machine": machine,
            "probability": probability,
            "message": f"{machine}: predicted failure risk is above {threshold:.0%}"
        }
        st.session_state.alerts.insert(0, alert)
        st.session_state.last_alert_time[machine] = now
        send_alert(machine, probability)

st.session_state.history.extend(new_rows)
st.session_state.history = st.session_state.history[-250:]
current = pd.DataFrame(new_rows)
history = pd.DataFrame(st.session_state.history)

critical_count = int((current["failure_probability"] >= threshold).sum())
healthy_count = len(current) - critical_count
average_risk = float(current["failure_probability"].mean())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Machines monitored", len(machines))
c2.metric("Healthy machines", healthy_count)
c3.metric("Critical machines", critical_count)
c4.metric("Average failure risk", f"{average_risk:.1%}")

st.divider()
left, right = st.columns([1.35, 1])
with left:
    st.subheader("Live machine status")
    display = current[["machine_id", "temperature", "vibration", "pressure",
                       "rpm", "humidity", "failure_probability", "status"]].copy()
    display["failure_probability"] = display["failure_probability"].map(lambda x: f"{x:.1%}")
    st.dataframe(display, use_container_width=True, hide_index=True)

with right:
    st.subheader("Failure probability by machine")
    chart = px.bar(
        current, x="machine_id", y="failure_probability",
        color="status", range_y=[0, 1],
        labels={"machine_id": "Machine", "failure_probability": "Failure probability"},
        color_discrete_map={"HEALTHY": "#16a34a", "CRITICAL": "#dc2626"}
    )
    chart.add_hline(y=threshold, line_dash="dash", annotation_text=f"Alert threshold {threshold:.0%}")
    st.plotly_chart(chart, use_container_width=True)

st.subheader("Sensor trends")
selected_machine = st.selectbox("Choose machine", machines)
machine_history = history[history["machine_id"] == selected_machine].copy()
if not machine_history.empty:
    sensor = st.selectbox("Choose sensor", FEATURES,
                          format_func=lambda x: x.replace("_", " ").title())
    trend = px.line(machine_history, x="timestamp", y=sensor, markers=True,
                    title=f"{selected_machine} — {sensor.replace('_', ' ').title()}")
    st.plotly_chart(trend, use_container_width=True)

st.subheader("Real-time alerts")
if st.session_state.alerts:
    alert_df = pd.DataFrame(st.session_state.alerts)
    alert_df["probability"] = alert_df["probability"].map(lambda x: f"{x:.1%}")
    st.dataframe(alert_df, use_container_width=True, hide_index=True)
else:
    st.success(f"No alerts right now. Alert threshold is {threshold:.0%}.")

st.caption("Educational demo only. Synthetic data and a demonstration model must not be used to make real industrial safety decisions.")
