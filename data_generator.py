import numpy as np
import pandas as pd
import datetime

def generate_synthetic_data(num_logs=5000, seed=42):
    """
    Generates a realistic time-stamped dataset simulating physical robotic arm sensor data.
    Injects physical failures based on multi-variate continuous streams of sensor data:
    1. Thermal Overload & Friction: High Temperature + Low Torque (Torque Degradation)
    2. Bearing Wear: Extreme Vibration + Low Rotational Speed
    3. Overload Stall: Extreme Torque Spike + Rotational Speed drop to near zero
    """
    np.random.seed(seed)
    
    # 1. Generate timestamps
    start_time = datetime.datetime(2026, 1, 1, 0, 0, 0)
    timestamps = [start_time + datetime.timedelta(minutes=10 * i) for i in range(num_logs)]
    
    # 2. Base normal operating distributions
    # Vibration (mm/s): normal mechanical jitter
    vibration = np.random.normal(loc=2.5, scale=0.4, size=num_logs)
    # Temperature (°C): thermal baseline + minor work cycle variations
    temperature = np.random.normal(loc=45.0, scale=2.5, size=num_logs)
    # Torque (Nm): nominal operational loads
    torque = np.random.normal(loc=35.0, scale=3.0, size=num_logs)
    # Rotational Speed (RPM): nominal motor rotations
    rotational_speed = np.random.normal(loc=1500.0, scale=40.0, size=num_logs)
    
    # Add daily cyclic effect to temperature and torque (operational cycles)
    for i in range(num_logs):
        hour = timestamps[i].hour
        # Temperature is warmer during high-load peak afternoon times
        temperature[i] += 3.0 * np.sin(2 * np.pi * hour / 24)
        # Torque increases slightly during startup sequences
        torque[i] += 1.5 * np.cos(2 * np.pi * hour / 24)
        # Rotational speed shifts slightly under cyclical load
        rotational_speed[i] -= 15.0 * np.sin(2 * np.pi * hour / 24)
        
    # Add minor mechanical wear (slow drift over the 5000 logs)
    wear_drift = np.linspace(0, 0.4, num_logs)
    vibration += wear_drift
    temperature += wear_drift * 5.0
    
    # Initialize labels
    failure = np.zeros(num_logs, dtype=int)
    failure_type = ["Normal"] * num_logs
    
    # 3. Inject Intermittent Physics-Informed Anomaly Signatures
    # We will inject three classes of physical failures that develop over short windows (e.g., 5-12 logs)
    # to simulate progressive mechanical degradation leading to an shutdown / failure event.
    
    # Anomaly Mode 1: Thermal Overload & Friction (Friction wear leads to overheating and efficiency loss)
    # Occurs at roughly 3.0% of the timeline
    num_mode1 = int(num_logs * 0.03)
    mode1_indices = np.random.choice(np.arange(100, num_logs - 150), size=num_mode1, replace=False)
    for idx in mode1_indices:
        window_size = np.random.randint(5, 12)
        for w in range(window_size):
            curr_idx = idx + w
            progress = (w + 1) / window_size
            # Temperature spikes significantly
            temperature[curr_idx] = 45.0 + (35.0 * progress) + np.random.normal(0, 1.0)
            # Torque degrades (motor loses efficiency / friction robs torque capability)
            torque[curr_idx] = 35.0 - (18.0 * progress) + np.random.normal(0, 1.2)
            # Speed fluctuates down
            rotational_speed[curr_idx] -= (200.0 * progress)
            # Failure label is set at the end of the developing anomaly window
            if w >= window_size - 3:
                failure[curr_idx] = 1
                failure_type[curr_idx] = "Thermal Overload"
                
    # Anomaly Mode 2: Bearing Wear / Mechanical Jolt (High vibration, speed drop)
    # Occurs at roughly 2.5% of the timeline
    num_mode2 = int(num_logs * 0.025)
    mode2_indices = np.random.choice(np.arange(150, num_logs - 100), size=num_mode2, replace=False)
    for idx in mode2_indices:
        # Prevent overlapping with existing anomalies
        if any(failure[idx:idx+10] == 1):
            continue
        window_size = np.random.randint(4, 10)
        for w in range(window_size):
            curr_idx = idx + w
            progress = (w + 1) / window_size
            # Vibration spikes to extreme levels
            vibration[curr_idx] = 2.5 + (5.0 * progress) + np.random.normal(0, 0.3)
            # Speed drops significantly due to physical resistance
            rotational_speed[curr_idx] = 1500.0 - (450.0 * progress) + np.random.normal(0, 15.0)
            # Torque rises as controller fights resistance, then drops
            if progress < 0.7:
                torque[curr_idx] += 8.0 * progress
            else:
                torque[curr_idx] -= 12.0 * (progress - 0.7)
            if w >= window_size - 2:
                failure[curr_idx] = 1
                failure_type[curr_idx] = "Bearing Failure"
                
    # Anomaly Mode 3: Overload Stall (Massive torque spike, speed plummets to near zero)
    # Occurs at roughly 2.0% of the timeline
    num_mode3 = int(num_logs * 0.02)
    mode3_indices = np.random.choice(np.arange(200, num_logs - 50), size=num_mode3, replace=False)
    for idx in mode3_indices:
        # Prevent overlapping
        if any(failure[idx:idx+8] == 1):
            continue
        window_size = np.random.randint(3, 8)
        for w in range(window_size):
            curr_idx = idx + w
            progress = (w + 1) / window_size
            # Torque spikes extremely high (joint meets immovable obstacle)
            torque[curr_idx] = 35.0 + (30.0 * progress) + np.random.normal(0, 1.5)
            # Rotational speed drops to near zero
            rotational_speed[curr_idx] = 1500.0 - (1400.0 * progress) + np.random.normal(0, 10.0)
            # Vibration increases due to grinding gears
            vibration[curr_idx] += 1.8 * progress
            if w >= window_size - 2:
                failure[curr_idx] = 1
                failure_type[curr_idx] = "Overload Stall"

    # Assemble into DataFrame
    df = pd.DataFrame({
        "Timestamp": timestamps,
        "Vibration": vibration,
        "Temperature": temperature,
        "Torque": torque,
        "Rotational_Speed": rotational_speed,
        "Failure": failure,
        "Failure_Type": failure_type
    })
    
    # Ensure there are no physically impossible negative speeds or torque values
    df["Rotational_Speed"] = df["Rotational_Speed"].clip(lower=0.0)
    df["Torque"] = df["Torque"].clip(lower=0.0)
    df["Vibration"] = df["Vibration"].clip(lower=0.0)
    
    return df

if __name__ == "__main__":
    print("Generating physics-informed synthetic sensor data...")
    df = generate_synthetic_data(num_logs=5000, seed=42)
    
    # Print statistics
    total_samples = len(df)
    total_failures = df["Failure"].sum()
    failure_pct = (total_failures / total_samples) * 100
    
    print(f"Dataset generated successfully!")
    print(f"Total Logs: {total_samples}")
    print(f"Total Failures: {total_failures} ({failure_pct:.2f}%)")
    print("\nFailure breakdown by simulated type:")
    print(df[df["Failure"] == 1]["Failure_Type"].value_counts())
    
    # Save to CSV
    output_path = "sensor_data.csv"
    df.to_csv(output_path, index=False)
    print(f"\nSaved synthetic dataset to: '{output_path}'")
