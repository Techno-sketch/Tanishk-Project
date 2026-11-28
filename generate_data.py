import numpy as np
import pandas as pd

def make_dataset(n_samples=12000, random_state=42):
    """Create synthetic, labelled industrial sensor readings for a demo project."""
    rng = np.random.default_rng(random_state)

    temperature = rng.normal(65, 14, n_samples).clip(25, 125)
    vibration = rng.normal(4.0, 2.0, n_samples).clip(0.1, 15)
    pressure = rng.normal(100, 18, n_samples).clip(35, 180)
    rpm = rng.normal(1500, 280, n_samples).clip(500, 3000)
    humidity = rng.normal(50, 18, n_samples).clip(5, 100)

    # A synthetic risk score: abnormal sensor values increase failure likelihood.
    risk = (
        0.035 * np.maximum(temperature - 70, 0)
        + 0.22 * np.maximum(vibration - 4.5, 0)
        + 0.012 * np.maximum(np.abs(pressure - 100) - 20, 0)
        + 0.0015 * np.maximum(np.abs(rpm - 1500) - 350, 0)
        + 0.006 * np.maximum(humidity - 65, 0)
        - 1.0
    )
    probability = 1 / (1 + np.exp(-risk))
    # Label means failure occurs within the next 24 hours.
    failure_24h = (rng.random(n_samples) < probability).astype(int)

    return pd.DataFrame({
        "temperature": temperature.round(2),
        "vibration": vibration.round(2),
        "pressure": pressure.round(2),
        "rpm": rpm.round(0),
        "humidity": humidity.round(2),
        "failure_24h": failure_24h,
    })

if __name__ == "__main__":
    df = make_dataset()
    df.to_csv("sensor_history.csv", index=False)
    print(f"Created sensor_history.csv with {len(df)} rows.")
    print(df["failure_24h"].value_counts(normalize=True).rename("fraction"))
